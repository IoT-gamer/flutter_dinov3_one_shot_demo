import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;
import 'package:bloc/bloc.dart';
import 'package:camera/camera.dart';
import 'package:equatable/equatable.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_dinov3_one_shot_demo/constants.dart';
import 'package:image_picker/image_picker.dart';
import 'package:integral_isolates/integral_isolates.dart';
import 'package:path_provider/path_provider.dart';
import 'package:path/path.dart' as p;
import '../segmentation_isolate.dart';
import 'package:image/image.dart' as img;

part 'segmentation_state.dart';

class SegmentationCubit extends Cubit<SegmentationState> {
  SegmentationCubit() : super(const SegmentationState());

  late final StatefulIsolate _isolate;
  bool _isModelReady = false;
  bool _isProcessing = false;

  Future<void> initialize() async {
    emit(state.copyWith(status: SegmentationStatus.loadingModel));
    _isolate = StatefulIsolate();
    try {
      final byteData = await rootBundle.load(
        'assets/${AppConstants.modelFilename}',
      );
      final directory = await getApplicationDocumentsDirectory();
      final modelPath = p.join(directory.path, AppConstants.modelFilename);
      await File(modelPath).writeAsBytes(byteData.buffer.asUint8List());
      final token = RootIsolateToken.instance!;
      _isModelReady = await _isolate.compute(initializeSession, {
        'path': modelPath,
        'token': token,
      });
      emit(state.copyWith(status: SegmentationStatus.modelReady));
    } catch (e) {
      emit(
        state.copyWith(
          status: SegmentationStatus.error,
          errorMessage: 'Failed to initialize model: $e',
        ),
      );
    }
  }

  Future<void> setReferencePrototype() async {
    if (!_isModelReady ||
        state.status == SegmentationStatus.creatingPrototype) {
      return;
    }
    emit(state.copyWith(status: SegmentationStatus.creatingPrototype));

    try {
      final XFile? pickedFile = await ImagePicker().pickImage(
        source: ImageSource.gallery,
      );
      if (pickedFile == null) {
        emit(state.copyWith(status: SegmentationStatus.modelReady));
        return;
      }

      final fileBytes = await pickedFile.readAsBytes();
      final image = img.decodePng(fileBytes);
      if (image == null || image.numChannels != 4) {
        emit(
          state.copyWith(
            status: SegmentationStatus.error,
            errorMessage:
                'Invalid file. Please select a PNG with transparency (RGBA).',
          ),
        );
        emit(
          state.copyWith(
            status: SegmentationStatus.modelReady,
            errorMessage: null,
          ),
        );
        return;
      }

      final numAngles = await _isolate.compute(createSpatialTemplateBank, {
        'bytes': fileBytes,
        'kernelPatches': state.kernelPatches,
        'angleStepDeg': state.angleStepDeg,
      });

      if (numAngles > 0) {
        emit(
          state.copyWith(
            status: SegmentationStatus.prototypeReady,
            templateCount: numAngles,
          ),
        );
      } else {
        emit(
          state.copyWith(
            status: SegmentationStatus.error,
            errorMessage:
                'Could not create template bank from the selected image.',
          ),
        );
        emit(
          state.copyWith(
            status: SegmentationStatus.modelReady,
            errorMessage: null,
          ),
        );
      }

      final prototype = await _isolate.compute(createPrototype, {
        'bytes': fileBytes,
        'inputSize': state.selectedInputSize,
      });

      if (prototype.isNotEmpty) {
        emit(
          state.copyWith(
            status: SegmentationStatus.prototypeReady,
            objectPrototype: prototype,
          ),
        );
      } else {
        emit(
          state.copyWith(
            status: SegmentationStatus.error,
            errorMessage: 'Could not create prototype from the selected image.',
          ),
        );
        emit(
          state.copyWith(
            status: SegmentationStatus.modelReady,
            errorMessage: null,
          ),
        );
      }
    } catch (e) {
      emit(
        state.copyWith(
          status: SegmentationStatus.error,
          errorMessage: 'An error occurred: $e',
        ),
      );
      emit(
        state.copyWith(
          status: SegmentationStatus.modelReady,
          errorMessage: null,
        ),
      );
    }
  }

  void processCameraImage(CameraImage cameraImage) {
    if (!state.isSegmenting ||
        _isProcessing ||
        state.templateCount == 0 ||
        !_isModelReady) {
      return;
    }
    _isProcessing = true;

    _isolate
        .compute(runSpatialTemplateMatching, {
          'planes': cameraImage.planes.map((p) => p.bytes).toList(),
          'width': cameraImage.width,
          'height': cameraImage.height,
          'format': cameraImage.format.group,
          'inputSize': state.selectedInputSize,
        })
        .then((result) {
          if (state.isSegmenting && result.isNotEmpty) {
            final w = result['width'] as int;
            final h = result['height'] as int;
            final bestScore = result['bestScore'] as double;
            final isMatch = bestScore >= state.similarityThreshold;

            _updateOverlay(
              result['scores'] as List<double>,
              w,
              h,
              detectedAngle: isMatch ? result['angle'] as double : null,
              detectedScore: bestScore,
              detectedCenter: isMatch && w > 0 && h > 0
                  ? ui.Offset(
                      ((result['bestX'] as int) + 0.5) / w,
                      ((result['bestY'] as int) + 0.5) / h,
                    )
                  : null,
            );
          }
          _isProcessing = false;
        });
  }

  void updateAngleStep(double newStep) {
    if (newStep != state.angleStepDeg) {
      emit(
        state.copyWith(
          angleStepDeg: newStep,
          isSegmenting: false,
          status: SegmentationStatus.modelReady,
          templateCount: 0,
          clearOverlay: true,
          clearDetection: true,
        ),
      );
    }
  }

  void _updateOverlay(
    List<double> scores,
    int width,
    int height, {
    double? detectedAngle,
    double? detectedScore,
    ui.Offset? detectedCenter,
  }) {
    final pixels = Uint8List(width * height * 4);
    final double thresh = state.similarityThreshold;

    for (int i = 0; i < scores.length; i++) {
      if (scores[i] >= thresh) {
        // Scale alpha by how far above threshold the response is (soft heatmap)
        final double norm = ((scores[i] - thresh) / (1.0 - thresh)).clamp(
          0.0,
          1.0,
        );
        pixels[i * 4 + 0] = 30; // R
        pixels[i * 4 + 1] = 255; // G
        pixels[i * 4 + 2] = 150; // B
        pixels[i * 4 + 3] = (80 + (140 * norm)).toInt(); // A (80..220)
      }
    }

    ui.decodeImageFromPixels(pixels, width, height, ui.PixelFormat.rgba8888, (
      img,
    ) {
      if (isClosed || !state.isSegmenting) {
        img.dispose();
        return;
      }
      emit(
        state.copyWith(
          overlayImage: img,
          detectedAngle: detectedAngle,
          detectedScore: detectedScore,
          detectedCenter: detectedCenter,
          clearDetection: detectedAngle == null,
        ),
      );
    });
  }

  void toggleSegmentation() {
    if (state.status != SegmentationStatus.prototypeReady) return;
    final newIsSegmenting = !state.isSegmenting;
    emit(
      state.copyWith(
        isSegmenting: newIsSegmenting,
        clearOverlay: !newIsSegmenting,
        clearDetection: true,
      ),
    );
  }

  void updateInputSize(int newSize) {
    if (newSize != state.selectedInputSize) {
      emit(
        state.copyWith(
          selectedInputSize: newSize,
          isSegmenting: false,
          status: SegmentationStatus.modelReady,
          templateCount: 0,
          clearPrototype: true,
          clearOverlay: true,
          clearDetection: true,
        ),
      );
    }
  }

  void updateThreshold(double value) =>
      emit(state.copyWith(similarityThreshold: value));
  void toggleLargestAreaOnly() =>
      emit(state.copyWith(showLargestAreaOnly: !state.showLargestAreaOnly));
  void toggleSliderVisibility() =>
      emit(state.copyWith(showSlider: !state.showSlider));

  @override
  Future<void> close() {
    _isolate.dispose();
    return super.close();
  }
}
