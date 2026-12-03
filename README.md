# DINOv3 One-Shot Segmentation & Angle Estimation Flutter Demo

> ⚠️ **Notice:** iOS support is temporarily disabled in this version while the native build system is migrated to the new high-performance C++ FFI architecture. Currently, only Android is supported.

This repository contains a Flutter application demonstrating real-time, one-shot object detection, segmentation, and **2D in-plane rotation (angle) estimation** using a DINOv3 feature extractor model. The app uses the device's camera feed, allowing users to define a target object with a single reference image and track both its location and orientation live.

## 📷 Screenshots
<img src="docs/images/1.jpg" alt="drawing" height="200"/> <img src="docs/images/2.jpg" alt="drawing" height="200"/>

## 📋 Features

* **One-Shot Learning:** Define a target object using just one example image (the "prototype").

* **Real-Time 2D Angle Estimation:** Uses DINOv3 spatial patch `Conv2D` template matching in feature space to jointly estimate object position $(x, y)$ and in-plane rotation ($0^\circ\text{–}360^\circ$).

* **Configurable Rotation Steps:** Choose the prototype rotation increment (e.g., $10^\circ$, $15^\circ$, $30^\circ$, $45^\circ$) to balance enrollment speed against angular resolution.

* **Sub-Step Parabolic Refinement:** Applies 3-point circular parabolic interpolation around the peak template response to recover smooth, sub-step angular precision without needing a dense 360-template bank.

* **Live Angle HUD & Orientation Arrow:** Displays a real-time angle and confidence score badge alongside an orientation vector drawn directly over the detected object.

* **Zero-Copy Native Pipeline:** Utilizes a custom C++ FFI bridge connecting directly to OpenCV (with NEON-accelerated `cv::gemm`) and ONNX Runtime, keeping the rotated template bank resident in native memory for low-latency execution.

* **Adjustable Sensitivity:** Fine-tune the matching similarity threshold in real-time using an on-screen slider.

* **Adjustable Model Resolution:** Select the model's input size on-the-fly to balance between processing speed and spatial accuracy.

* **Hardware Acceleration:** Leverages platform-specific accelerators like NNAPI on Android for maximum inference performance.

* **Responsive UI:** Performs heavy model inference and template bank creation on a separate isolate to prevent UI jank and ensure a smooth user experience.

## ⚙️ How It Works

The application performs one-shot spatial template matching and angle estimation directly in DINOv3 feature space at the native C++ level:

* **Create a Rotated Template Bank:** The user selects an RGBA PNG reference image from their gallery. The C++ backend tightly crops the opaque foreground, composites it onto an ImageNet-mean gray square canvas (preventing black-corner rotation artifacts), and rotates it across $0^\circ\text{–}360^\circ$ at the user-selected degree step.

* **Extract Spatial Patch Weights (Native):** DINOv3 extracts a spatial patch grid for each rotated prototype. Foreground patches are L2-normalized, masked by the rotated alpha channel, and packed into per-offset weight matrices kept resident in native memory.

* **Process Camera Feed (Zero-Copy):** The app continuously receives frames from the camera. Raw YUV byte pointers are passed directly to C++ without Dart-side serialization.

* **Spatial Patch `Conv2D` Matching (Native):** For each frame, DINOv3 runs once to extract the live L2-normalized patch map. OpenCV's `cv::gemm` computes the masked 2D spatial correlation across all rotated templates simultaneously, finding the global peak $(x, y, \theta)$ and refining $\theta$ via 3-point parabolic interpolation.

* **Visualize Heatmap & Orientation:** The winning angle's response heatmap, peak score, center coordinates, and refined angle are returned to Flutter to render the live overlay, orientation arrow, and angle HUD.

## 🚀 Getting Started

Follow these steps to get the demo up and running on your local machine.

1. Prerequisites
    * Flutter SDK (Dart SDK >= 3.10.0)
    * An IDE like VS Code or Android Studio
    * A physical device (Android) for testing camera features.
    * **CMake**
        * **macOS:** `brew install cmake`
        * **Linux:** `sudo apt-get install cmake`

2. Clone the Repository
    ```bash
    git clone https://github.com/IoT-gamer/flutter_dinov3_one_shot_demo.git
    cd flutter_dinov3_one_shot_demo
    ```

3. Get the ONNX Model
    This project requires a `dinov3_feature_extractor.onnx` model.
    * You can export your own model by following the steps in this Jupyter Notebook:
[DINOv3 ONNX Export Notebook](https://github.com/IoT-gamer/segment-anything-dinov3-onnx/blob/main/notebooks/dinov3_onnx_export.ipynb)
    * Place the exported `dinov3_feature_extractor.onnx` file inside the `assets/` folder in the root of the project.

4. Install Dependencies
    ```bash
    flutter pub get
    ```

5. Run the App
    Connect your device and run:
    ```bash
    flutter run
    ```

## 📱 App Usage

1. Create a Reference Image
You need a reference image of the object you want to track. The image must be a PNG with a transparent background (RGBA format), where only the object is visible.

    * You can easily create such images using the Flutter Segment Anything App:
    https://github.com/IoT-gamer/flutter_segment_anything_app

2. Configure Rotation Step (Optional)
    1. Tap the **Rotate** icon in the top-right corner of the app bar.

    2. Select a degree step (e.g., `15°` for 24 templates or `30°` for 12 templates). Smaller steps increase angular density at the cost of slightly longer prototype creation time.

3. Set the Reference Prototype
    1. Launch the app.

    2. Tap the **Upload File** icon on the floating action button.

    3. Select the RGBA reference image you created from your device's gallery.

    4. A success message "✅ Reference prototype created!" will appear once the rotated template bank is built. If the image is invalid (e.g., not a PNG with transparency), an error will be shown.

4. Start Live Tracking & Angle Estimation
    1. After setting a prototype, tap the **Play** icon.

    2. Point your camera at the target object. When the match score exceeds the threshold, the app highlights the response heatmap, draws an orientation arrow from the object's center, and displays the estimated angle and score in the top-left HUD.

    3. Tap the **Stop** icon to pause tracking.

5. Adjust Matching Sensitivity
    1. Tap the **Tune** icon in the top-right corner of the app bar to show or hide the sensitivity slider.

    2. Drag the slider to adjust the similarity threshold in real-time while watching the live `Score` readout in the HUD.

6. Change Model Input Size
    1. Tap the **Aspect Ratio** icon in the top-right corner of the app bar.

    2. Select a different resolution from the menu. Smaller sizes (e.g., 320) are faster, while larger sizes provide finer spatial grids.

    3. **Note:** Changing the input size or rotation step will stop tracking and clear the current template bank. Set a new reference prototype before starting again.

## 🙏 Acknowledgements
This work builds upon the official implementations and research from the following projects:

**DINOv3:** [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)

## 📜 License

This project is licensed under the MIT License. See the LICENSE file for details.