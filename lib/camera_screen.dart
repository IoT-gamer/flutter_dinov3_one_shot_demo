import 'dart:math' as math;
import 'dart:ui' as ui;
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';
import 'package:flutter_dinov3_one_shot_demo/constants.dart';
import 'cubit/segmentation_cubit.dart';

class CameraScreen extends StatelessWidget {
  const CameraScreen({super.key, required this.camera});
  final CameraDescription camera;

  @override
  Widget build(BuildContext context) {
    return BlocProvider(
      create: (_) => SegmentationCubit()..initialize(),
      child: CameraView(camera: camera),
    );
  }
}

class CameraView extends StatefulWidget {
  const CameraView({super.key, required this.camera});
  final CameraDescription camera;

  @override
  State<CameraView> createState() => _CameraViewState();
}

class _CameraViewState extends State<CameraView> {
  late CameraController _controller;
  late Future<void> _initializeControllerFuture;
  int _frameCounter = 0;

  @override
  void initState() {
    super.initState();
    _controller = CameraController(
      widget.camera,
      ResolutionPreset.high,
      enableAudio: false,
    );

    _initializeControllerFuture = _controller.initialize().then((_) {
      _controller.startImageStream(_processCameraImage);
    });
  }

  void _processCameraImage(CameraImage cameraImage) {
    _frameCounter++;
    // Forward the image to the cubit for processing
    if (mounted) {
      context.read<SegmentationCubit>().processCameraImage(cameraImage);
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    // Cubit is closed by BlocProvider, no need to call close here.
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return BlocConsumer<SegmentationCubit, SegmentationState>(
      // Only listen when the status changes.
      listenWhen: (previous, current) => previous.status != current.status,
      listener: (context, state) {
        if (state.status == SegmentationStatus.error &&
            state.errorMessage != null) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('❌ ${state.errorMessage}'),
              backgroundColor: Colors.red,
            ),
          );
        } else if (state.status == SegmentationStatus.prototypeReady) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('✅ Reference prototype created!')),
          );
        }
      },
      builder: (context, state) {
        final cubit = context.read<SegmentationCubit>();
        final bool isPrototypeReady =
            state.status == SegmentationStatus.prototypeReady;
        final bool isCreatingPrototype =
            state.status == SegmentationStatus.creatingPrototype;

        return Scaffold(
          appBar: AppBar(
            title: const Text('DINOv3 One-Shot Segmentation'),
            actions: [
              PopupMenuButton<int>(
                initialValue: state.selectedInputSize,
                tooltip: 'Select Input Size',
                onSelected: cubit.updateInputSize,
                itemBuilder: (BuildContext context) {
                  return [320, 400, 512, 768].map((int size) {
                    return PopupMenuItem<int>(
                      value: size,
                      child: Text('Input Size: $size'),
                    );
                  }).toList();
                },
                icon: const Icon(Icons.aspect_ratio),
              ),
              PopupMenuButton<double>(
                initialValue: state.angleStepDeg,
                tooltip: 'Rotation Step (Degrees)',
                onSelected: cubit.updateAngleStep,
                icon: const Icon(Icons.rotate_right),
                itemBuilder: (context) => [10.0, 15.0, 30.0, 45.0].map((step) {
                  final count = (360 / step).floor();
                  return PopupMenuItem<double>(
                    value: step,
                    child: Text('Step: ${step.toInt()}° ($count templates)'),
                  );
                }).toList(),
              ),
              IconButton(
                icon: Icon(
                  Icons.tune,
                  color: state.showSlider
                      ? Theme.of(context).colorScheme.secondary
                      : null,
                ),
                tooltip: 'Toggle Threshold Slider',
                onPressed: cubit.toggleSliderVisibility,
              ),
            ],
          ),
          body: FutureBuilder<void>(
            future: _initializeControllerFuture,
            builder: (context, snapshot) {
              if (snapshot.connectionState == ConnectionState.done) {
                return Stack(
                  fit: StackFit.expand,
                  children: [
                    CameraPreview(_controller),
                    if (state.overlayImage != null)
                      FittedBox(
                        fit: BoxFit.cover,
                        child: SizedBox(
                          width: state.overlayImage!.width.toDouble(),
                          height: state.overlayImage!.height.toDouble(),
                          child: CustomPaint(
                            painter: OverlayPainter(
                              image: state.overlayImage!,
                              detectedAngle: state.detectedAngle,
                              detectedCenter: state.detectedCenter,
                            ),
                          ),
                        ),
                      ),
                    // Live Angle & Score HUD
                    if (state.isSegmenting)
                      Positioned(
                        top: 16,
                        left: 16,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 10,
                          ),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.65),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(
                              color: state.detectedAngle != null
                                  ? Colors.greenAccent
                                  : Colors.white24,
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Text(
                                state.detectedAngle != null
                                    ? '${state.detectedAngle!.toStringAsFixed(1)}°'
                                    : 'No match',
                                style: TextStyle(
                                  color: state.detectedAngle != null
                                      ? Colors.greenAccent
                                      : Colors.white70,
                                  fontSize: 22,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                              if (state.detectedScore != null)
                                Text(
                                  'Score: ${state.detectedScore!.toStringAsFixed(2)}',
                                  style: const TextStyle(
                                    color: Colors.white70,
                                    fontSize: 13,
                                  ),
                                ),
                            ],
                          ),
                        ),
                      ),
                    if (state.showSlider)
                      Positioned(
                        bottom: 120,
                        left: 20,
                        right: 20,
                        child: Container(
                          padding: const EdgeInsets.symmetric(horizontal: 16),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.5),
                            borderRadius: BorderRadius.circular(20),
                          ),
                          child: Row(
                            children: [
                              const Icon(Icons.tune, color: Colors.white),
                              Expanded(
                                child: Slider(
                                  value: state.similarityThreshold,
                                  min: 0.3,
                                  max: 0.9,
                                  divisions: 8,
                                  label: state.similarityThreshold
                                      .toStringAsFixed(2),
                                  onChanged: cubit.updateThreshold,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                  ],
                );
              } else {
                return const Center(child: CircularProgressIndicator());
              }
            },
          ),
          floatingActionButton: Column(
            mainAxisAlignment: MainAxisAlignment.end,
            children: [
              FloatingActionButton(
                onPressed: isCreatingPrototype
                    ? null
                    : cubit.setReferencePrototype,
                tooltip: 'Set Reference',
                child: isCreatingPrototype
                    ? const CircularProgressIndicator(
                        valueColor: AlwaysStoppedAnimation<Color>(Colors.white),
                      )
                    : const Icon(Icons.upload_file),
              ),
              const SizedBox(height: 16),
              FloatingActionButton(
                onPressed: isCreatingPrototype
                    ? null
                    : () {
                        if (!isPrototypeReady) {
                          ScaffoldMessenger.of(context).showSnackBar(
                            const SnackBar(
                              content: Text('Please set a reference first!'),
                            ),
                          );
                          return;
                        }
                        cubit.toggleSegmentation();
                      },
                tooltip: 'Toggle Segmentation',
                backgroundColor: isCreatingPrototype ? Colors.grey : null,
                child: Icon(state.isSegmenting ? Icons.stop : Icons.play_arrow),
              ),
              const SizedBox(height: 16),
              FloatingActionButton(
                onPressed: cubit.toggleLargestAreaOnly,
                tooltip: 'Toggle Largest Area Only',
                backgroundColor: state.showLargestAreaOnly
                    ? Theme.of(context).primaryColor
                    : Colors.grey,
                child: const Icon(Icons.filter_center_focus),
              ),
            ],
          ),
        );
      },
    );
  }
}

class OverlayPainter extends CustomPainter {
  final ui.Image image;
  final double? detectedAngle;
  final ui.Offset? detectedCenter;

  OverlayPainter({
    required this.image,
    this.detectedAngle,
    this.detectedCenter,
  });

  @override
  void paint(Canvas canvas, Size size) {
    paintImage(
      canvas: canvas,
      rect: Rect.fromLTWH(0, 0, size.width, size.height),
      image: image,
      fit: BoxFit.fill,
    );

    if (detectedAngle == null || detectedCenter == null) return;

    final center = Offset(
      detectedCenter!.dx * size.width,
      detectedCenter!.dy * size.height,
    );

    // 0° points straight up; positive angles rotate clockwise
    final double rad = (detectedAngle! - 90.0) * math.pi / 180.0;
    final double arrowLen = size.width * 0.22;
    final double headLen = arrowLen * 0.35;
    final tip = Offset(
      center.dx + arrowLen * math.cos(rad),
      center.dy + arrowLen * math.sin(rad),
    );

    final linePaint = Paint()
      ..color = Colors.amberAccent
      ..strokeWidth = size.width * 0.02
      ..strokeCap = StrokeCap.round
      ..style = PaintingStyle.stroke;

    final dotPaint = Paint()
      ..color = Colors.redAccent
      ..style = PaintingStyle.fill;

    // Center marker and shaft
    canvas.drawCircle(center, size.width * 0.03, dotPaint);
    canvas.drawLine(center, tip, linePaint);

    // Arrowhead wings
    const double wingAngle = 2.5; // ~143° back from tip direction
    final leftWing = Offset(
      tip.dx + headLen * math.cos(rad + wingAngle),
      tip.dy + headLen * math.sin(rad + wingAngle),
    );
    final rightWing = Offset(
      tip.dx + headLen * math.cos(rad - wingAngle),
      tip.dy + headLen * math.sin(rad - wingAngle),
    );
    canvas.drawLine(tip, leftWing, linePaint);
    canvas.drawLine(tip, rightWing, linePaint);
  }

  @override
  bool shouldRepaint(covariant OverlayPainter oldDelegate) =>
      oldDelegate.image != image ||
      oldDelegate.detectedAngle != detectedAngle ||
      oldDelegate.detectedCenter != detectedCenter;
}
