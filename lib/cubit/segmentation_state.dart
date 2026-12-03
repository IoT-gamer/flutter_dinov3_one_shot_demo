part of 'segmentation_cubit.dart';

enum SegmentationStatus {
  initial,
  loadingModel,
  modelReady,
  creatingPrototype,
  prototypeReady,
  error,
}

@immutable
class SegmentationState extends Equatable {
  const SegmentationState({
    this.status = SegmentationStatus.initial,
    this.objectPrototype,
    this.overlayImage,
    this.isSegmenting = false,
    this.similarityThreshold = 0.5,
    this.selectedInputSize = 320,
    this.showLargestAreaOnly = false,
    this.showSlider = false,
    this.errorMessage,
    this.angleStepDeg = 15.0,
    this.kernelPatches = 6,
    this.templateCount = 0,
    this.detectedAngle,
    this.detectedScore,
    this.detectedCenter,
    this.clearDetection = false,
  });

  final SegmentationStatus status;
  final List<double>? objectPrototype;
  final ui.Image? overlayImage;
  final bool isSegmenting;
  final double similarityThreshold;
  final int selectedInputSize;
  final bool showLargestAreaOnly;
  final bool showSlider;
  final String? errorMessage;
  final double angleStepDeg; // e.g. 15.0 (24 templates) or 30.0 (12 templates)
  final int kernelPatches; // e.g. 6 (6x6 patch kernel)
  final int templateCount; // > 0 when native template bank is ready
  final double? detectedAngle; // 0..360 degrees
  final double? detectedScore; // mean cosine similarity at peak
  final ui.Offset? detectedCenter; // normalized [0..1, 0..1] in patch grid
  final bool clearDetection; // true when detection should be cleared

  SegmentationState copyWith({
    SegmentationStatus? status,
    List<double>? objectPrototype,
    ui.Image? overlayImage,
    bool? isSegmenting,
    double? similarityThreshold,
    int? selectedInputSize,
    bool? showLargestAreaOnly,
    bool? showSlider,
    String? errorMessage,
    bool clearPrototype = false,
    bool clearOverlay = false,
    double? angleStepDeg,
    int? kernelPatches,
    int? templateCount,
    double? detectedAngle,
    double? detectedScore,
    ui.Offset? detectedCenter,
    bool clearDetection = false,
  }) {
    return SegmentationState(
      status: status ?? this.status,
      objectPrototype: clearPrototype
          ? null
          : objectPrototype ?? this.objectPrototype,
      overlayImage: clearOverlay ? null : overlayImage ?? this.overlayImage,
      isSegmenting: isSegmenting ?? this.isSegmenting,
      similarityThreshold: similarityThreshold ?? this.similarityThreshold,
      selectedInputSize: selectedInputSize ?? this.selectedInputSize,
      showLargestAreaOnly: showLargestAreaOnly ?? this.showLargestAreaOnly,
      showSlider: showSlider ?? this.showSlider,
      errorMessage: errorMessage ?? this.errorMessage,
      angleStepDeg: angleStepDeg ?? this.angleStepDeg,
      kernelPatches: kernelPatches ?? this.kernelPatches,
      templateCount: templateCount ?? this.templateCount,
      detectedAngle: clearDetection
          ? null
          : detectedAngle ?? this.detectedAngle,
      // Keeps live score visible below threshold, clears to null on stop/reset
      detectedScore: clearDetection
          ? detectedScore
          : detectedScore ?? this.detectedScore,
      detectedCenter: clearDetection
          ? null
          : detectedCenter ?? this.detectedCenter,
    );
  }

  @override
  List<Object?> get props => [
    status,
    objectPrototype,
    overlayImage,
    isSegmenting,
    similarityThreshold,
    selectedInputSize,
    showLargestAreaOnly,
    showSlider,
    errorMessage,
    angleStepDeg,
    kernelPatches,
    templateCount,
    detectedAngle,
    detectedScore,
    detectedCenter,
    clearDetection,
  ];
}
