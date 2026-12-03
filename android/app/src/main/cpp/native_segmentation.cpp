#include <onnxruntime_cxx_api.h>
#include <nnapi_provider_factory.h>
#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <cmath>
#include <cstring>
#include <memory>

#include <android/log.h>
#define LOG_TAG "DINOv3_Native"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {
constexpr int PATCH_SIZE = 16;
constexpr float MEAN_R = 0.485f * 255.0f;
constexpr float MEAN_G = 0.456f * 255.0f;
constexpr float MEAN_B = 0.406f * 255.0f;
constexpr float STD_R = 0.229f;
constexpr float STD_G = 0.224f;
constexpr float STD_B = 0.225f;

Ort::Env* g_env = nullptr;
Ort::Session* g_session = nullptr;

// Helper to preprocess RGB cv::Mat into normalized NCHW ONNX blob
cv::Mat preprocess_image(const cv::Mat& rgb, int input_size, int& out_w_patches, int& out_h_patches) {
    int h_patches = input_size / PATCH_SIZE;
    int w_patches = (rgb.cols * input_size) / (rgb.rows * PATCH_SIZE);
    if (w_patches % 2 != 0) w_patches -= 1;

    out_w_patches = w_patches;
    out_h_patches = h_patches;

    int new_w = w_patches * PATCH_SIZE;
    int new_h = h_patches * PATCH_SIZE;

    // Resize image (bicubic interpolation)
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_CUBIC);

    // Convert HWC uint8 -> NCHW float32 and subtract ImageNet mean
    cv::Mat blob = cv::dnn::blobFromImage(
        resized,
        1.0 / 255.0,
        cv::Size(new_w, new_h),
        cv::Scalar(MEAN_R, MEAN_G, MEAN_B),
        false, // swapRB (already RGB)
        false  // crop
    );

    // Fast vectorized channel-specific std division using OpenCV matrix views
    cv::Mat ch0(new_h, new_w, CV_32F, blob.ptr<float>(0, 0));
    ch0 /= STD_R;

    cv::Mat ch1(new_h, new_w, CV_32F, blob.ptr<float>(0, 1));
    ch1 /= STD_G;

    cv::Mat ch2(new_h, new_w, CV_32F, blob.ptr<float>(0, 2));
    ch2 /= STD_B;

    return blob;
}

// Runs inference on an NCHW blob and returns the output tensor
std::vector<Ort::Value> run_inference(const cv::Mat& blob, int new_w, int new_h) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_alloc = g_session->GetInputNameAllocated(0, allocator);
    auto output_name_alloc = g_session->GetOutputNameAllocated(0, allocator);

    const char* input_names[] = { input_name_alloc.get() };
    const char* output_names[] = { output_name_alloc.get() };

    std::vector<int64_t> input_shape = {1, 3, new_h, new_w};
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        reinterpret_cast<float*>(blob.data),
        blob.total(),
        input_shape.data(),
        input_shape.size()
    );

    return g_session->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );
}

struct SpatialTemplateBank {
    int num_angles = 0;
    float angle_step = 15.0f;
    int kernel_patches = 0; // kH = kW
    int feature_dim = 0;

    // For each spatial kernel cell k = ky * kW + kx:
    // weights[k] has shape [num_angles, feature_dim] (CV_32F).
    // Empty cv::Mat if no angle has foreground at offset k.
    std::vector<cv::Mat> offset_weights;
};

SpatialTemplateBank g_template_bank;

// Preprocesses a square RGB image to exact (k_patches * 16) x (k_patches * 16)
cv::Mat preprocess_square(const cv::Mat& rgb, int k_patches) {
    int dim = k_patches * PATCH_SIZE;
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(dim, dim), 0, 0, cv::INTER_CUBIC);

    cv::Mat blob = cv::dnn::blobFromImage(
        resized,
        1.0 / 255.0,
        cv::Size(dim, dim),
        cv::Scalar(MEAN_R, MEAN_G, MEAN_B),
        false,
        false
    );

    cv::Mat ch0(dim, dim, CV_32F, blob.ptr<float>(0, 0)); ch0 /= STD_R;
    cv::Mat ch1(dim, dim, CV_32F, blob.ptr<float>(0, 1)); ch1 /= STD_G;
    cv::Mat ch2(dim, dim, CV_32F, blob.ptr<float>(0, 2)); ch2 /= STD_B;
    return blob;
}

// L2-normalizes each row of a [N, C] CV_32F matrix in-place
void l2_normalize_rows(cv::Mat& mat) {
    for (int r = 0; r < mat.rows; ++r) {
        float* row = mat.ptr<float>(r);
        float sq_sum = 0.0f;
        for (int c = 0; c < mat.cols; ++c) sq_sum += row[c] * row[c];
        float inv_norm = (sq_sum > 1e-12f) ? (1.0f / std::sqrt(sq_sum)) : 0.0f;
        for (int c = 0; c < mat.cols; ++c) row[c] *= inv_norm;
    }
}
} // namespace

extern "C" {

__attribute__((visibility("default"))) __attribute__((used))
void init_session(const char* model_path) {
    try {
        if (g_session != nullptr) {
            delete g_session;
            g_session = nullptr;
        }
        if (g_env != nullptr) {
            delete g_env;
            g_env = nullptr;
        }

        g_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "DINOv3_Native");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(4);

        #if defined(__ANDROID__)
        // If NNAPI fails or is unsupported on this device/chipset, log and continue with CPU
        OrtStatus* status = OrtSessionOptionsAppendExecutionProvider_Nnapi((OrtSessionOptions*)session_options, 0);
        if (status != nullptr) {
            const auto& api = Ort::GetApi();
            LOGE("NNAPI Provider registration failed: %s", api.GetErrorMessage(status));
            api.ReleaseStatus(status);
        }
        #endif

        g_session = new Ort::Session(*g_env, model_path, session_options);
        LOGE("Session successfully created for model: %s", model_path);
    } catch (const Ort::Exception& e) {
        LOGE("ONNX Runtime Exception in init_session: %s", e.what());
    } catch (const std::exception& e) {
        LOGE("Standard Exception in init_session: %s", e.what());
    }
}

__attribute__((visibility("default"))) __attribute__((used))
float* create_prototype(uint8_t* rgba_data, int length, int input_size, int* out_feature_dim) {
    if (!g_session || !rgba_data || length <= 0) {
        *out_feature_dim = 0;
        return nullptr;
    }

    // Decode image buffer from memory (PNG with transparency)
    cv::Mat buffer(1, length, CV_8UC1, rgba_data);
    cv::Mat decoded = cv::imdecode(buffer, cv::IMREAD_UNCHANGED);
    if (decoded.empty() || decoded.channels() != 4) {
        *out_feature_dim = 0;
        return nullptr;
    }

    // Separate RGB and Alpha channels
    cv::Mat rgb, mask;
    std::vector<cv::Mat> channels;
    cv::split(decoded, channels);
    mask = channels[3]; // Alpha channel (0 = transparent, 255 = opaque)
    cv::cvtColor(decoded, rgb, cv::COLOR_BGRA2RGB);

    // Preprocess RGB image
    int w_patches = 0, h_patches = 0;
    cv::Mat blob = preprocess_image(rgb, input_size, w_patches, h_patches);
    int new_w = w_patches * PATCH_SIZE;
    int new_h = h_patches * PATCH_SIZE;

    // Downscale alpha mask to patch grid using nearest-neighbor interpolation
    cv::Mat resized_mask;
    cv::resize(mask, resized_mask, cv::Size(w_patches, h_patches), 0, 0, cv::INTER_NEAREST);

    // Run ONNX inference
    auto output_tensors = run_inference(blob, new_w, new_h);
    const float* all_features = output_tensors.front().GetTensorData<float>();
    size_t total_elements = output_tensors.front().GetTensorTypeAndShapeInfo().GetElementCount();

    int num_patches = w_patches * h_patches;
    int feature_dim = static_cast<int>(total_elements / num_patches);

    // Aggregate features from foreground patches (Alpha > 127)
    std::vector<float> prototype(feature_dim, 0.0f);
    int fg_count = 0;

    for (int i = 0; i < num_patches; ++i) {
        if (resized_mask.data[i] > 127) {
            const float* patch_feat = all_features + (i * feature_dim);
            for (int d = 0; d < feature_dim; ++d) {
                prototype[d] += patch_feat[d];
            }
            fg_count++;
        }
    }

    if (fg_count == 0) {
        *out_feature_dim = 0;
        return nullptr;
    }

    for (int d = 0; d < feature_dim; ++d) {
        prototype[d] /= static_cast<float>(fg_count);
    }

    // Allocate memory returning to Dart (Dart will free this via free_pointer)
    float* result = new float[feature_dim];
    std::memcpy(result, prototype.data(), feature_dim * sizeof(float));
    *out_feature_dim = feature_dim;

    return result;
}

__attribute__((visibility("default"))) __attribute__((used))
float* run_segmentation(
    uint8_t* yuv_data,
    int width,
    int height,
    float* prototype,
    int feature_dim,
    double threshold,
    int input_size,
    bool largest_only,
    int* out_w,
    int* out_h
) {
    if (!g_session || !yuv_data || !prototype) {
        *out_w = 0;
        *out_h = 0;
        return nullptr;
    }

    // Convert YUV420 to RGB and rotate 90 degrees clockwise (camera portrait orientation)
    cv::Mat yuv(height * 3 / 2, width, CV_8UC1, yuv_data);
    cv::Mat rgb;
    cv::cvtColor(yuv, rgb, cv::COLOR_YUV2RGB_I420);
    cv::Mat rotated;
    cv::rotate(rgb, rotated, cv::ROTATE_90_CLOCKWISE);

    // Preprocess rotated image
    int w_patches = 0, h_patches = 0;
    cv::Mat blob = preprocess_image(rotated, input_size, w_patches, h_patches);
    *out_w = w_patches;
    *out_h = h_patches;
    int num_patches = w_patches * h_patches;

    // Run ONNX Inference
    auto output_tensors = run_inference(blob, w_patches * PATCH_SIZE, h_patches * PATCH_SIZE);
    const float* test_features = output_tensors.front().GetTensorData<float>();

    // Compute Cosine Similarity between reference prototype and each patch
    float* similarity_scores = new float[num_patches];

    // Precalculate prototype magnitude once
    float proto_mag = 0.0f;
    for (int d = 0; d < feature_dim; ++d) {
        proto_mag += prototype[d] * prototype[d];
    }
    proto_mag = std::sqrt(proto_mag);

    for (int i = 0; i < num_patches; ++i) {
        const float* patch_feat = test_features + (i * feature_dim);
        float dot = 0.0f;
        float patch_mag = 0.0f;

        for (int d = 0; d < feature_dim; ++d) {
            dot += patch_feat[d] * prototype[d];
            patch_mag += patch_feat[d] * patch_feat[d];
        }
        patch_mag = std::sqrt(patch_mag);

        similarity_scores[i] = (proto_mag > 0.0f && patch_mag > 0.0f)
            ? (dot / (proto_mag * patch_mag))
            : 0.0f;
    }

    // Largest Area Filtering (Connected Components)
    if (largest_only) {
        cv::Mat mask_mat(h_patches, w_patches, CV_8UC1);
        for (int i = 0; i < num_patches; ++i) {
            mask_mat.data[i] = (similarity_scores[i] > threshold) ? 255 : 0;
        }

        cv::Mat labels, stats, centroids;
        int n_labels = cv::connectedComponentsWithStats(
            mask_mat,
            labels,
            stats,
            centroids,
            8,
            CV_32S,
            cv::CCL_DEFAULT
        );

        if (stats.rows > 1) {
            int max_area = 0;
            int largest_component_label = 0;

            // Start from 1 to skip background (label 0)
            for (int i = 1; i < stats.rows; ++i) {
                int area = stats.at<int>(i, cv::CC_STAT_AREA);
                if (area > max_area) {
                    max_area = area;
                    largest_component_label = i;
                }
            }

            if (largest_component_label != 0) {
                const int* labels_data = reinterpret_cast<const int*>(labels.data);
                for (int i = 0; i < num_patches; ++i) {
                    if (labels_data[i] != largest_component_label) {
                        similarity_scores[i] = 0.0f;
                    }
                }
            }
        }
    }

    return similarity_scores;
}

__attribute__((visibility("default"))) __attribute__((used))
void free_pointer(void* ptr) {
    if (ptr != nullptr) {
        delete[] reinterpret_cast<float*>(ptr);
    }
}

// Returns the number of generated angle templates (0 on failure)
__attribute__((visibility("default"))) __attribute__((used))
int create_spatial_template_bank(
    uint8_t* rgba_data,
    int length,
    int kernel_patches, // e.g., 6 or 8 (must be even and <= frame patch dims)
    float angle_step_deg
) {
    if (!g_session || !rgba_data || length <= 0 || angle_step_deg <= 0.0f) {
        return 0;
    }

    // Ensure kernel_patches is even (required by DINOv3 RoPE grid) and >= 2
    if (kernel_patches < 2) kernel_patches = 2;
    if (kernel_patches % 2 != 0) kernel_patches -= 1;

    cv::Mat buffer(1, length, CV_8UC1, rgba_data);
    cv::Mat decoded = cv::imdecode(buffer, cv::IMREAD_UNCHANGED);
    if (decoded.empty() || decoded.channels() != 4) {
        return 0;
    }

    std::vector<cv::Mat> ch;
    cv::split(decoded, ch);
    cv::Mat alpha = ch[3];
    cv::Mat rgb;
    cv::cvtColor(decoded, rgb, cv::COLOR_BGRA2RGB);

    // 1. Tightly crop to foreground bounding box
    cv::Mat fg_binary;
    cv::threshold(alpha, fg_binary, 127, 255, cv::THRESH_BINARY);
    cv::Rect bbox = cv::boundingRect(fg_binary);
    if (bbox.width == 0 || bbox.height == 0) return 0;

    cv::Mat crop_rgb = rgb(bbox);
    cv::Mat crop_alpha = alpha(bbox);

    // 2. Composite foreground onto ImageNet-mean gray so rotation doesn't bleed black fringes
    const cv::Scalar mean_gray(124, 116, 104);
    int diag = static_cast<int>(std::ceil(std::hypot(bbox.width, bbox.height)));
    cv::Mat canvas_rgb(diag, diag, CV_8UC3, mean_gray);
    cv::Mat canvas_alpha(diag, diag, CV_8UC1, cv::Scalar(0));

    int ox = (diag - bbox.width) / 2;
    int oy = (diag - bbox.height) / 2;
    crop_rgb.copyTo(canvas_rgb(cv::Rect(ox, oy, bbox.width, bbox.height)), fg_binary(bbox));
    crop_alpha.copyTo(canvas_alpha(cv::Rect(ox, oy, bbox.width, bbox.height)));

    // 3. Build rotated template bank
    int num_angles = static_cast<int>(std::floor(360.0f / angle_step_deg));
    if (num_angles <= 0) return 0;

    int k_total = kernel_patches * kernel_patches;
    int template_px = kernel_patches * PATCH_SIZE;
    cv::Point2f center(diag * 0.5f, diag * 0.5f);

    SpatialTemplateBank new_bank;
    new_bank.num_angles = num_angles;
    new_bank.angle_step = 360.0f / static_cast<float>(num_angles);
    new_bank.kernel_patches = kernel_patches;
    new_bank.offset_weights.resize(k_total);

    std::vector<bool> offset_has_fg(k_total, false);

    for (int a = 0; a < num_angles; ++a) {
        // Negative angle in OpenCV = clockwise rotation
        float angle_deg = a * new_bank.angle_step;
        cv::Mat rot_mat = cv::getRotationMatrix2D(center, -angle_deg, 1.0);

        cv::Mat rot_rgb, rot_alpha;
        cv::warpAffine(canvas_rgb, rot_rgb, rot_mat, canvas_rgb.size(),
                       cv::INTER_CUBIC, cv::BORDER_CONSTANT, mean_gray);
        cv::warpAffine(canvas_alpha, rot_alpha, rot_mat, canvas_alpha.size(),
                       cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));

        cv::Mat blob = preprocess_square(rot_rgb, kernel_patches);
        auto outputs = run_inference(blob, template_px, template_px);
        const float* feat_ptr = outputs.front().GetTensorData<float>();
        size_t total_elems = outputs.front().GetTensorTypeAndShapeInfo().GetElementCount();
        int feat_dim = static_cast<int>(total_elems / k_total);

        if (a == 0) {
            new_bank.feature_dim = feat_dim;
            for (int k = 0; k < k_total; ++k) {
                new_bank.offset_weights[k] = cv::Mat::zeros(num_angles, feat_dim, CV_32F);
            }
        }

        // Downscale rotated alpha mask to kernel patch grid
        cv::Mat patch_mask;
        cv::resize(rot_alpha, patch_mask, cv::Size(kernel_patches, kernel_patches),
                   0, 0, cv::INTER_AREA);

        int fg_count = 0;
        for (int k = 0; k < k_total; ++k) {
            if (patch_mask.data[k] > 127) fg_count++;
        }
        if (fg_count == 0) continue;

        float inv_fg = 1.0f / static_cast<float>(fg_count);

        // L2-normalize each foreground patch and scale by 1/fg_count so Conv2D outputs mean cosine sim
        for (int k = 0; k < k_total; ++k) {
            if (patch_mask.data[k] <= 127) continue;

            const float* src = feat_ptr + (k * feat_dim);
            float sq_sum = 0.0f;
            for (int d = 0; d < feat_dim; ++d) sq_sum += src[d] * src[d];
            float scale = (sq_sum > 1e-12f) ? (inv_fg / std::sqrt(sq_sum)) : 0.0f;

            float* dst = new_bank.offset_weights[k].ptr<float>(a);
            for (int d = 0; d < feat_dim; ++d) dst[d] = src[d] * scale;
            offset_has_fg[k] = true;
        }
    }

    // Release empty corner offsets so inference skips them completely
    for (int k = 0; k < k_total; ++k) {
        if (!offset_has_fg[k]) new_bank.offset_weights[k].release();
    }

    g_template_bank = std::move(new_bank);
    LOGE("Spatial template bank ready: %d angles (step %.1f deg), %dx%d patches, dim %d",
         g_template_bank.num_angles, g_template_bank.angle_step,
         g_template_bank.kernel_patches, g_template_bank.kernel_patches,
         g_template_bank.feature_dim);
    return g_template_bank.num_angles;
}

__attribute__((visibility("default"))) __attribute__((used))
float* run_spatial_template_matching(
    uint8_t* yuv_data,
    int width,
    int height,
    int input_size,
    int* out_w,
    int* out_h,
    float* out_best_angle,
    float* out_best_score,
    int* out_best_x,
    int* out_best_y
) {
    if (!g_session || !yuv_data || g_template_bank.num_angles == 0) {
        *out_w = 0;
        *out_h = 0;
        return nullptr;
    }

    // 1. YUV420 -> RGB -> Rotate 90 CW (matches existing pipeline)
    cv::Mat yuv(height * 3 / 2, width, CV_8UC1, yuv_data);
    cv::Mat rgb, rotated;
    cv::cvtColor(yuv, rgb, cv::COLOR_YUV2RGB_I420);
    cv::rotate(rgb, rotated, cv::ROTATE_90_CLOCKWISE);

    int W = 0, H = 0;
    cv::Mat blob = preprocess_image(rotated, input_size, W, H);
    *out_w = W;
    *out_h = H;
    int HW = H * W;

    // 2. Run DINOv3 once on live frame
    auto outputs = run_inference(blob, W * PATCH_SIZE, H * PATCH_SIZE);
    float* live_ptr = outputs.front().GetTensorMutableData<float>();

    int C = g_template_bank.feature_dim;
    int N = g_template_bank.num_angles;
    int K = g_template_bank.kernel_patches;
    int half_k = K / 2;

    // Wrap live features as [HW, C] and L2-normalize every patch
    cv::Mat F(HW, C, CV_32F, live_ptr);
    l2_normalize_rows(F);

    // 3. Offset-accumulated Conv2D via NEON-accelerated GEMM
    // score_maps: [N, HW]
    cv::Mat score_maps = cv::Mat::zeros(N, HW, CV_32F);
    cv::Mat partial; // reused buffer [N, HW]

    for (int ky = 0; ky < K; ++ky) {
        int dy = ky - half_k;
        int fy_start = std::max(0, dy);
        int fy_end = std::min(H, H + dy);

        for (int kx = 0; kx < K; ++kx) {
            const cv::Mat& W_off = g_template_bank.offset_weights[ky * K + kx];
            if (W_off.empty()) continue;

            int dx = kx - half_k;
            int fx_start = std::max(0, dx);
            int fx_end = std::min(W, W + dx);
            int span_x = fx_end - fx_start;
            if (span_x <= 0) continue;

            // [N, C] * [HW, C]^T -> [N, HW]
            cv::gemm(W_off, F, 1.0, cv::Mat(), 0.0, partial, cv::GEMM_2_T);

            // Accumulate shifted contribution into score_maps
            for (int a = 0; a < N; ++a) {
                const float* p_row = partial.ptr<float>(a);
                float* s_row = score_maps.ptr<float>(a);

                for (int fy = fy_start; fy < fy_end; ++fy) {
                    int oy = fy - dy;
                    const float* p_line = p_row + fy * W + fx_start;
                    float* s_line = s_row + oy * W + (fx_start - dx);
                    for (int i = 0; i < span_x; ++i) {
                        s_line[i] += p_line[i];
                    }
                }
            }
        }
    }

    // 4. Global argmax over (angle, y, x)
    int best_a = 0, best_idx = 0;
    float best_score = -2.0f;
    for (int a = 0; a < N; ++a) {
        const float* s_row = score_maps.ptr<float>(a);
        for (int idx = 0; idx < HW; ++idx) {
            if (s_row[idx] > best_score) {
                best_score = s_row[idx];
                best_a = a;
                best_idx = idx;
            }
        }
    }

    // 5. 3-point circular parabolic interpolation for sub-step angle precision
    float refined_angle = best_a * g_template_bank.angle_step;
    if (N >= 3) {
        int prev_a = (best_a - 1 + N) % N;
        int next_a = (best_a + 1) % N;
        float s_prev = score_maps.at<float>(prev_a, best_idx);
        float s_curr = best_score;
        float s_next = score_maps.at<float>(next_a, best_idx);
        float denom = s_prev - 2.0f * s_curr + s_next;
        if (std::abs(denom) > 1e-6f) {
            float delta = std::clamp(0.5f * (s_prev - s_next) / denom, -0.5f, 0.5f);
            refined_angle = std::fmod((best_a + delta) * g_template_bank.angle_step + 360.0f, 360.0f);
        }
    }

    *out_best_angle = refined_angle;
    *out_best_score = best_score;
    *out_best_x = best_idx % W;
    *out_best_y = best_idx / W;

    // Return the winning angle's [H * W] response heatmap to Dart
    float* result = new float[HW];
    std::memcpy(result, score_maps.ptr<float>(best_a), HW * sizeof(float));
    return result;
}

} // extern "C"