// Native Waifu2x Vulkan FP16 JNI Engine using Tencent/ncnn (BSD-3-Clause)
// and waifu2x-ncnn-vulkan shaders/tiling (MIT License, Copyright (C) 2020 nihui).
#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "command.h"
#include "cpu.h"
#include "gpu.h"
#include "layer.h"
#include "mat.h"
#include "net.h"
#include "pipeline.h"

#define LOG_TAG "Waifu2xNcnn"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

static const char* kWaifu2xPreprocGlsl = R"GLSL(#version 450
#if NCNN_int8_storage
#extension GL_EXT_shader_8bit_storage: require
#endif
layout (constant_id = 0) const int bgr = 0;
#if NCNN_int8_storage
layout (binding = 0) readonly buffer bottom_blob { uint8_t bottom_blob_data[]; };
#else
layout (binding = 0) readonly buffer bottom_blob { float bottom_blob_data[]; };
#endif
layout (binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };
layout (binding = 2) writeonly buffer alpha_blob { sfp alpha_blob_data[]; };
layout (push_constant) uniform parameter
{
    int w;
    int h;
    int cstep;
    int outw;
    int outh;
    int outcstep;
    int pad_top;
    int pad_left;
    int crop_x;
    int crop_y;
    int channels;
    int alphaw;
    int alphah;
} p;
void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);
    if (gx >= p.outw || gy >= p.outh || gz >= p.channels)
        return;
    int x = gx + p.crop_x - p.pad_left;
    int y = gy + p.crop_y - p.pad_top;
    x = clamp(x, 0, p.w - 1);
    y = clamp(y, 0, p.h - 1);
#if NCNN_int8_storage
    int v_offset = y * p.w + x;
    float v;
    if (bgr == 1 && gz != 3)
        v = float(uint(bottom_blob_data[v_offset * p.channels + 2 - gz]));
    else
        v = float(uint(bottom_blob_data[v_offset * p.channels + gz]));
#else
    int v_offset = gz * p.cstep + y * p.w + x;
    float v = bottom_blob_data[v_offset];
#endif
    if (gz == 3)
    {
        gx -= p.pad_left;
        gy -= p.pad_top;
        if (gx >= 0 && gx < p.alphaw && gy >= 0 && gy < p.alphah)
        {
            buffer_st1(alpha_blob_data, gy * p.alphaw + gx, v);
        }
    }
    else
    {
        const float norm_val = 1 / 255.f;
        buffer_st1(top_blob_data, gz * p.outcstep + gy * p.outw + gx, v * norm_val);
    }
}
)GLSL";

static const char* kWaifu2xPostprocGlsl = R"GLSL(#version 450
#if NCNN_int8_storage
#extension GL_EXT_shader_8bit_storage: require
#endif
layout (constant_id = 0) const int bgr = 0;
layout (binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout (binding = 1) readonly buffer alpha_blob { sfp alpha_blob_data[]; };
#if NCNN_int8_storage
layout (binding = 2) writeonly buffer top_blob { uint8_t top_blob_data[]; };
#else
layout (binding = 2) writeonly buffer top_blob { float top_blob_data[]; };
#endif
layout (push_constant) uniform parameter
{
    int w;
    int h;
    int cstep;
    int outw;
    int outh;
    int outcstep;
    int offset_x;
    int gx_max;
    int channels;
    int alphaw;
    int alphah;
} p;
void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);
    if (gx >= p.gx_max || gy >= p.outh || gz >= p.channels)
        return;
    float v;
    if (gz == 3)
    {
        v = buffer_ld1(alpha_blob_data, gy * p.alphaw + gx);
    }
    else
    {
        v = buffer_ld1(bottom_blob_data, gz * p.cstep + gy * p.w + gx);
        const float denorm_val = 255.f;
        v = v * denorm_val;
    }
    const float clip_eps = 0.5f;
    v = v + clip_eps;
#if NCNN_int8_storage
    int v_offset = gy * p.outw + gx + p.offset_x;
    uint v32 = clamp(uint(floor(v)), 0, 255);
    if (bgr == 1 && gz != 3)
        top_blob_data[v_offset * p.channels + 2 - gz] = uint8_t(v32);
    else
        top_blob_data[v_offset * p.channels + gz] = uint8_t(v32);
#else
    int v_offset = gz * p.outcstep + gy * p.outw + gx + p.offset_x;
    top_blob_data[v_offset] = v;
#endif
}
)GLSL";

static std::once_flag g_gpu_init_flag;
static bool g_gpu_ready = false;

static bool ensure_vulkan_ready()
{
    std::call_once(g_gpu_init_flag, []() {
        if (ncnn::create_gpu_instance() == 0 && ncnn::get_gpu_count() > 0)
        {
            g_gpu_ready = true;
        }
    });
    return g_gpu_ready;
}

struct Waifu2xNcnnSession
{
    ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::Net net;
    ncnn::Pipeline* preproc = nullptr;
    ncnn::Pipeline* postproc = nullptr;
    ncnn::Layer* bicubic_2x = nullptr;
    int scale = 2;
    int prepadding = 18;
    bool use_int8_path = false;
    bool fp16_arith_enabled = false;

    ~Waifu2xNcnnSession()
    {
        delete preproc;
        delete postproc;
        if (bicubic_2x)
        {
            bicubic_2x->destroy_pipeline(net.opt);
            delete bicubic_2x;
        }
        net.clear();
    }
};

// Binary-compatible with OrtDawnCacheInterface (version 1) in ONNX Runtime webgpu_provider_factory.h.
struct DawnDiskCacheInterface
{
    uint32_t version;
    size_t (*load)(const void* key, size_t key_size, void* value, size_t value_size, void* userdata);
    void (*store)(const void* key, size_t key_size, const void* value, size_t value_size, void* userdata);
    void* userdata;
    const char* isolation_key;
};

static std::mutex g_dawn_cache_mu;
static std::string g_dawn_cache_dir;
static std::atomic<bool> g_dawn_cache_ready{false};
static std::atomic<uint64_t> g_dawn_cache_hits{0};
static std::atomic<uint64_t> g_dawn_cache_misses{0};
static std::atomic<uint64_t> g_dawn_tmp_seq{0};

static constexpr size_t kMaxDawnBlobBytes = 16u * 1024u * 1024u;

static std::string make_dawn_cache_path(const void* key, size_t key_size)
{
    const auto* bytes = static_cast<const uint8_t*>(key);
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < key_size; ++i)
    {
        h1 ^= static_cast<uint64_t>(bytes[i]);
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(bytes[i]) + 0x9E3779B9ULL + (h2 << 6) + (h2 >> 2);
    }
    char name[64];
    std::snprintf(
        name,
        sizeof(name),
        "%016llx%016llx_%zu.bin",
        static_cast<unsigned long long>(h1),
        static_cast<unsigned long long>(h2),
        key_size);
    return g_dawn_cache_dir + "/" + name;
}

static size_t dawn_cache_load(
    const void* key,
    size_t key_size,
    void* value,
    size_t value_size,
    void*)
{
    if (!g_dawn_cache_ready.load(std::memory_order_acquire) || !key || key_size == 0u)
    {
        return 0u;
    }
    std::string path = make_dawn_cache_path(key, key_size);
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
    {
        if (value == nullptr)
        {
            g_dawn_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        }
        return 0u;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size > kMaxDawnBlobBytes)
    {
        if (value == nullptr)
        {
            g_dawn_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        }
        return 0u;
    }
    if (value == nullptr)
    {
        return file_size;
    }
    if (value_size != file_size)
    {
        g_dawn_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        return 0u;
    }
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp)
    {
        g_dawn_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        return 0u;
    }
    const size_t nread = std::fread(value, 1u, file_size, fp);
    std::fclose(fp);
    if (nread != file_size)
    {
        g_dawn_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        return 0u;
    }
    g_dawn_cache_hits.fetch_add(1u, std::memory_order_relaxed);
    return file_size;
}

static void dawn_cache_store(
    const void* key,
    size_t key_size,
    const void* value,
    size_t value_size,
    void*)
{
    if (!g_dawn_cache_ready.load(std::memory_order_acquire) ||
        !key || key_size == 0u || !value || value_size == 0u || value_size > kMaxDawnBlobBytes)
    {
        return;
    }
    std::string dst = make_dawn_cache_path(key, key_size);
    const uint64_t seq = g_dawn_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), ".tmp.%llu", static_cast<unsigned long long>(seq));
    std::string tmp = dst + suffix;

    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return;
    const size_t written = std::fwrite(value, 1u, value_size, fp);
    const int closed = std::fclose(fp);
    if (written == value_size && closed == 0)
    {
        if (std::rename(tmp.c_str(), dst.c_str()) != 0)
        {
            unlink(tmp.c_str());
        }
    }
    else
    {
        unlink(tmp.c_str());
    }
}

static DawnDiskCacheInterface g_dawn_cache_iface = {
    1u,
    &dawn_cache_load,
    &dawn_cache_store,
    nullptr,
    "aiplayground_waifu2x_v1",
};

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeIsVulkanAvailable(
    JNIEnv*, jclass)
{
    return ensure_vulkan_ready() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeGetVulkanHeapBudgetMb(
    JNIEnv*, jclass)
{
    if (!ensure_vulkan_ready()) return 0;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return 0;
    return static_cast<jint>(vkdev->get_heap_budget());
}

JNIEXPORT jint JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeGetVulkanVendorId(
    JNIEnv*, jclass)
{
    if (!ensure_vulkan_ready()) return 0;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return 0;
    return static_cast<jint>(vkdev->info.vendor_id());
}

JNIEXPORT jint JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeGetVulkanMaxStorageBufMb(
    JNIEnv*, jclass)
{
    if (!ensure_vulkan_ready()) return 0;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return 0;
    const uint32_t max_bytes = vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    return static_cast<jint>(max_bytes / (1024u * 1024u));
}

JNIEXPORT jlong JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeInitDawnCache(
    JNIEnv* env, jclass, jstring jCacheDir)
{
    if (!jCacheDir) return 0L;
    const char* cstr = env->GetStringUTFChars(jCacheDir, nullptr);
    if (!cstr) return 0L;
    std::string dir(cstr);
    env->ReleaseStringUTFChars(jCacheDir, cstr);
    if (dir.empty()) return 0L;

    std::lock_guard<std::mutex> lock(g_dawn_cache_mu);
    if (!g_dawn_cache_ready.load(std::memory_order_acquire))
    {
        mkdir(dir.c_str(), 0700);
        struct stat st{};
        if (stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
        {
            return 0L;
        }
        g_dawn_cache_dir = dir;
        g_dawn_cache_ready.store(true, std::memory_order_release);
    }
    return reinterpret_cast<jlong>(&g_dawn_cache_iface);
}

JNIEXPORT jlong JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeGetDawnCacheHits(
    JNIEnv*, jclass)
{
    return static_cast<jlong>(g_dawn_cache_hits.load(std::memory_order_relaxed));
}

JNIEXPORT jlong JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeGetDawnCacheMisses(
    JNIEnv*, jclass)
{
    return static_cast<jlong>(g_dawn_cache_misses.load(std::memory_order_relaxed));
}

JNIEXPORT jboolean JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeSupportsFp16Arithmetic(
    JNIEnv*, jclass)
{
    if (!ensure_vulkan_ready()) return JNI_FALSE;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return JNI_FALSE;
    return vkdev->info.support_fp16_arithmetic() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeRecommendedTileSize(
    JNIEnv*, jclass)
{
    if (!ensure_vulkan_ready()) return 128;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return 128;
    uint32_t heap_budget = vkdev->get_heap_budget();
    // Scale-2x square recommendation; Waifu2xTilePlanner further bounds by /proc/meminfo
    // MemAvailable, Java heap strip budget, and scale=1x/2x balanced rectangular dimensions.
    if (heap_budget >= 2400) return 640;
    if (heap_budget >= 1600) return 512;
    if (heap_budget >= 1000) return 400;
    if (heap_budget >= 600) return 320;
    if (heap_budget >= 350) return 256;
    if (heap_budget >= 200) return 192;
    return 128;
}

JNIEXPORT jlong JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeCreate(
    JNIEnv* env,
    jclass,
    jstring jParamPath,
    jstring jBinPath,
    jint scale,
    jint prepadding,
    jint accelTier)
{
    if (!ensure_vulkan_ready()) return 0L;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);
    if (!vkdev) return 0L;

    const char* param_cstr = env->GetStringUTFChars(jParamPath, nullptr);
    const char* bin_cstr = env->GetStringUTFChars(jBinPath, nullptr);
    if (!param_cstr || !bin_cstr)
    {
        if (param_cstr) env->ReleaseStringUTFChars(jParamPath, param_cstr);
        if (bin_cstr) env->ReleaseStringUTFChars(jBinPath, bin_cstr);
        return 0L;
    }
    std::string param_path(param_cstr);
    std::string bin_path(bin_cstr);
    env->ReleaseStringUTFChars(jParamPath, param_cstr);
    env->ReleaseStringUTFChars(jBinPath, bin_cstr);

    Waifu2xNcnnSession* sess = new Waifu2xNcnnSession();
    sess->vkdev = vkdev;
    sess->scale = (scale == 1) ? 1 : 2;
    sess->prepadding = (prepadding > 0) ? prepadding : 18;

    sess->net.opt.use_vulkan_compute = true;
    sess->net.opt.use_fp16_packed = vkdev->info.support_fp16_packed();
    sess->net.opt.use_fp16_storage = vkdev->info.support_fp16_storage();
    // accelTier >= 1 enables FP16 arithmetic only, after the Kotlin crash-guard has verified it
    // on this device. Subgroup ops / cooperative matrix stay disabled: they are the paths that
    // triggered vkCreateComputePipelines driver crashes on Android Vulkan drivers.
    const bool enable_fp16_arith = (accelTier >= 1) && vkdev->info.support_fp16_arithmetic();
    sess->net.opt.use_fp16_arithmetic = enable_fp16_arith;
    sess->net.opt.use_fp16_uniform = false;
    sess->net.opt.use_int8_storage = vkdev->info.support_int8_storage();
    sess->net.opt.use_winograd_convolution = true;
    sess->net.opt.use_sgemm_convolution = true;
    sess->net.opt.use_shader_local_memory = vkdev->info.prefer_shader_local_memory();
    sess->net.opt.use_subgroup_ops = false;
    sess->net.opt.use_cooperative_matrix = false;
    // More recording threads shorten Vulkan command-buffer build time; capped to limit heat.
    sess->net.opt.num_threads = std::max(2, std::min(4, ncnn::get_big_cpu_count()));
    sess->net.set_vulkan_device(vkdev);
    sess->fp16_arith_enabled = sess->net.opt.use_fp16_arithmetic;

    sess->use_int8_path = (sess->net.opt.use_fp16_storage || sess->net.opt.use_fp16_packed) && sess->net.opt.use_int8_storage;

    if (sess->net.load_param(param_path.c_str()) != 0 || sess->net.load_model(bin_path.c_str()) != 0)
    {
        LOGE("Failed to load ncnn model: %s / %s", param_path.c_str(), bin_path.c_str());
        delete sess;
        return 0L;
    }

    std::vector<ncnn::vk_specialization_type> specializations(1);
    specializations[0].i = 0; // RGB / RGBA order

    std::vector<uint32_t> preproc_spv;
    if (ncnn::compile_spirv_module(kWaifu2xPreprocGlsl, sess->net.opt, preproc_spv) != 0 || preproc_spv.empty())
    {
        LOGE("Failed to compile waifu2x preproc SPIR-V");
        delete sess;
        return 0L;
    }
    sess->preproc = new ncnn::Pipeline(vkdev);
    sess->preproc->set_optimal_local_size_xyz(8, 8, 3);
    if (sess->preproc->create(preproc_spv.data(), preproc_spv.size() * 4, specializations) != 0)
    {
        LOGE("Failed to create waifu2x preproc pipeline");
        delete sess;
        return 0L;
    }

    std::vector<uint32_t> postproc_spv;
    if (ncnn::compile_spirv_module(kWaifu2xPostprocGlsl, sess->net.opt, postproc_spv) != 0 || postproc_spv.empty())
    {
        LOGE("Failed to compile waifu2x postproc SPIR-V");
        delete sess;
        return 0L;
    }
    sess->postproc = new ncnn::Pipeline(vkdev);
    sess->postproc->set_optimal_local_size_xyz(8, 8, 3);
    if (sess->postproc->create(postproc_spv.data(), postproc_spv.size() * 4, specializations) != 0)
    {
        LOGE("Failed to create waifu2x postproc pipeline");
        delete sess;
        return 0L;
    }

    sess->bicubic_2x = ncnn::create_layer("Interp");
    if (sess->bicubic_2x)
    {
        sess->bicubic_2x->vkdev = vkdev;
        ncnn::ParamDict pd;
        pd.set(0, 3); // bicubic
        pd.set(1, 2.f);
        pd.set(2, 2.f);
        sess->bicubic_2x->load_param(pd);
        sess->bicubic_2x->create_pipeline(sess->net.opt);
    }

    return reinterpret_cast<jlong>(sess);
}

JNIEXPORT jboolean JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeIsFp16ArithmeticActive(
    JNIEnv*, jclass, jlong handle)
{
    Waifu2xNcnnSession* sess = reinterpret_cast<Waifu2xNcnnSession*>(handle);
    return (sess && sess->fp16_arith_enabled) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeDestroy(
    JNIEnv*, jclass, jlong handle)
{
    Waifu2xNcnnSession* sess = reinterpret_cast<Waifu2xNcnnSession*>(handle);
    delete sess;
}

JNIEXPORT jint JNICALL
Java_com_minashin1120_aiplayground_data_Waifu2xNcnnNative_nativeProcessImage(
    JNIEnv* env,
    jclass,
    jlong handle,
    jintArray jArgbPixels,
    jint w,
    jint h,
    jint channels,
    jint tileSizeX,
    jint tileSizeY,
    jobject callback)
{
    Waifu2xNcnnSession* sess = reinterpret_cast<Waifu2xNcnnSession*>(handle);
    if (!sess || !sess->vkdev || !jArgbPixels || !callback) return -1;
    if (w <= 0 || h <= 0 || (channels != 3 && channels != 4)) return -1;

    jclass cb_cls = env->GetObjectClass(callback);
    jmethodID on_progress = env->GetMethodID(cb_cls, "onProgress", "(II)Z");
    jmethodID on_strip_ready = env->GetMethodID(cb_cls, "onStripReady", "([BI)Z");
    if (!on_progress || !on_strip_ready) return -1;

    const jsize total_in_pixels = env->GetArrayLength(jArgbPixels);
    const size_t expected_in_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (total_in_pixels <= 0 || static_cast<size_t>(total_in_pixels) < expected_in_pixels) return -1;

    const int scale = sess->scale;
    const int prepadding = sess->prepadding;
    const int max_tile_dim = (scale == 1) ? 1536 : 1024;
    const int TILE_SIZE_X = std::max(32, std::min(max_tile_dim, (tileSizeX / 4) * 4));
    const int TILE_SIZE_Y = std::max(32, std::min(max_tile_dim, (tileSizeY / 4) * 4));
    constexpr size_t kMaxNativeStripBytes = 128u * 1024u * 1024u;

    ncnn::VulkanDevice* vkdev = sess->vkdev;
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt = sess->net.opt;
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    const int xtiles = (w + TILE_SIZE_X - 1) / TILE_SIZE_X;
    const int ytiles = (h + TILE_SIZE_Y - 1) / TILE_SIZE_Y;
    const int total_tiles = xtiles * ytiles;
    int done_tiles = 0;

    const size_t in_out_tile_elemsize = (opt.use_fp16_storage || opt.use_fp16_packed) ? 2u : 4u;
    // Keep single-stream GPU submission on mobile Vulkan: concurrent tile workers double peak VRAM
    // and share out_gpu writes, risking lmkd kills and driver crashes on large images.
    const bool use_parallel_gpu = false;
    (void)use_parallel_gpu;
    int status = 0;
    std::vector<jint> strip_argb;
    std::vector<unsigned char> strip_in;

    for (int yi = 0; yi < ytiles && status == 0; yi++)
    {
        const int tile_h_nopad = std::min((yi + 1) * TILE_SIZE_Y, h) - yi * TILE_SIZE_Y;

        int prepadding_bottom = prepadding;
        if (scale == 1)
        {
            prepadding_bottom += (tile_h_nopad + 3) / 4 * 4 - tile_h_nopad;
        }
        else
        {
            prepadding_bottom += (tile_h_nopad + 1) / 2 * 2 - tile_h_nopad;
        }

        const int in_tile_y0 = std::max(yi * TILE_SIZE_Y - prepadding, 0);
        const int in_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y + prepadding_bottom, h);
        const int in_band_h = in_tile_y1 - in_tile_y0;
        const size_t in_band_px_offset = static_cast<size_t>(in_tile_y0) * static_cast<size_t>(w);
        const size_t in_band_px_count = static_cast<size_t>(in_band_h) * static_cast<size_t>(w);
        if (in_band_px_offset + in_band_px_count > static_cast<size_t>(total_in_pixels))
        {
            status = -1;
            break;
        }
        // Guard native vector allocations before resize() since CMake compiles with -fno-exceptions.
        if (in_band_px_count == 0u || in_band_px_count > kMaxNativeStripBytes / 8u)
        {
            status = -8;
            break;
        }
        strip_argb.resize(in_band_px_count);
        env->GetIntArrayRegion(
            jArgbPixels,
            static_cast<jsize>(in_band_px_offset),
            static_cast<jsize>(in_band_px_count),
            strip_argb.data());
        if (env->ExceptionCheck())
        {
            env->ExceptionClear();
            status = -1;
            break;
        }
        strip_in.resize(in_band_px_count * static_cast<size_t>(channels));
        unsigned char* dst = strip_in.data();
        const jint* src = strip_argb.data();
        if (channels == 4)
        {
            for (size_t i = 0; i < in_band_px_count; i++)
            {
                const uint32_t px = static_cast<uint32_t>(src[i]);
                dst[0] = static_cast<unsigned char>((px >> 16) & 0xFFu);
                dst[1] = static_cast<unsigned char>((px >> 8) & 0xFFu);
                dst[2] = static_cast<unsigned char>(px & 0xFFu);
                dst[3] = static_cast<unsigned char>((px >> 24) & 0xFFu);
                dst += 4;
            }
        }
        else
        {
            for (size_t i = 0; i < in_band_px_count; i++)
            {
                const uint32_t px = static_cast<uint32_t>(src[i]);
                dst[0] = static_cast<unsigned char>((px >> 16) & 0xFFu);
                dst[1] = static_cast<unsigned char>((px >> 8) & 0xFFu);
                dst[2] = static_cast<unsigned char>(px & 0xFFu);
                dst += 3;
            }
        }

        ncnn::Mat in;
        if (sess->use_int8_path)
        {
            in = ncnn::Mat(
                w,
                in_band_h,
                strip_in.data(),
                static_cast<size_t>(channels),
                1);
        }
        else
        {
            in = ncnn::Mat::from_pixels(
                strip_in.data(),
                channels == 4 ? ncnn::Mat::PIXEL_RGBA : ncnn::Mat::PIXEL_RGB,
                w,
                in_band_h);
        }

        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat in_gpu;
        cmd.record_clone(in, in_gpu, opt);
        if (in_gpu.empty())
        {
            status = -8;
            break;
        }
        if (xtiles > 1)
        {
            if (cmd.submit_and_wait() != 0)
            {
                status = -3;
                break;
            }
            cmd.reset();
        }

        const int out_tile_y0 = yi * TILE_SIZE_Y;
        const int out_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h);
        const int out_band_h = (out_tile_y1 - out_tile_y0) * scale;
        const int out_w = w * scale;

        ncnn::VkMat out_gpu;
        if (sess->use_int8_path)
        {
            out_gpu.create(out_w, out_band_h, static_cast<size_t>(channels), 1, blob_vkallocator);
        }
        else
        {
            out_gpu.create(out_w, out_band_h, channels, static_cast<size_t>(4u), 1, blob_vkallocator);
        }
        if (out_gpu.empty())
        {
            status = -8;
            break;
        }

        auto run_single_tile = [&](
            int xi,
            ncnn::VkCompute& t_cmd,
            ncnn::VkAllocator* t_blob,
            ncnn::VkAllocator* t_staging,
            const ncnn::Option& t_opt,
            bool submit_each) -> int
        {
            const int tile_w_nopad = std::min((xi + 1) * TILE_SIZE_X, w) - xi * TILE_SIZE_X;
            int prepadding_right = prepadding;
            if (scale == 1)
            {
                prepadding_right += (tile_w_nopad + 3) / 4 * 4 - tile_w_nopad;
            }
            else
            {
                prepadding_right += (tile_w_nopad + 1) / 2 * 2 - tile_w_nopad;
            }

            ncnn::VkMat in_tile_gpu;
            ncnn::VkMat in_alpha_tile_gpu;
            {
                const int tile_x0 = xi * TILE_SIZE_X - prepadding;
                const int tile_x1 = std::min((xi + 1) * TILE_SIZE_X, w) + prepadding_right;
                const int tile_y0 = yi * TILE_SIZE_Y - prepadding;
                const int tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h) + prepadding_bottom;

                in_tile_gpu.create(tile_x1 - tile_x0, tile_y1 - tile_y0, 3, in_out_tile_elemsize, 1, t_blob);
                if (in_tile_gpu.empty()) return -8;
                if (channels == 4)
                {
                    in_alpha_tile_gpu.create(tile_w_nopad, tile_h_nopad, 1, in_out_tile_elemsize, 1, t_blob);
                    if (in_alpha_tile_gpu.empty()) return -8;
                }

                std::vector<ncnn::VkMat> bindings(3);
                bindings[0] = in_gpu;
                bindings[1] = in_tile_gpu;
                bindings[2] = in_alpha_tile_gpu;

                std::vector<ncnn::vk_constant_type> constants(13);
                constants[0].i = in_gpu.w;
                constants[1].i = in_gpu.h;
                constants[2].i = in_gpu.cstep;
                constants[3].i = in_tile_gpu.w;
                constants[4].i = in_tile_gpu.h;
                constants[5].i = in_tile_gpu.cstep;
                constants[6].i = prepadding;
                constants[7].i = prepadding;
                constants[8].i = xi * TILE_SIZE_X;
                constants[9].i = std::min(yi * TILE_SIZE_Y, prepadding);
                constants[10].i = channels;
                constants[11].i = in_alpha_tile_gpu.w;
                constants[12].i = in_alpha_tile_gpu.h;

                ncnn::VkMat dispatcher;
                dispatcher.w = in_tile_gpu.w;
                dispatcher.h = in_tile_gpu.h;
                dispatcher.c = channels;
                t_cmd.record_pipeline(sess->preproc, bindings, constants, dispatcher);
            }

            ncnn::VkMat out_tile_gpu;
            {
                ncnn::Extractor ex = sess->net.create_extractor();
                ex.set_blob_vkallocator(t_blob);
                ex.set_workspace_vkallocator(t_blob);
                ex.set_staging_vkallocator(t_staging);
                ex.input("Input1", in_tile_gpu);
                if (ex.extract("Eltwise4", out_tile_gpu, t_cmd) != 0 || out_tile_gpu.empty())
                {
                    return -4;
                }
            }

            ncnn::VkMat out_alpha_tile_gpu;
            if (channels == 4)
            {
                if (scale == 1)
                {
                    out_alpha_tile_gpu = in_alpha_tile_gpu;
                }
                else if (sess->bicubic_2x)
                {
                    sess->bicubic_2x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, t_cmd, t_opt);
                }
                if (out_alpha_tile_gpu.empty()) return -8;
            }

            {
                std::vector<ncnn::VkMat> bindings(3);
                bindings[0] = out_tile_gpu;
                bindings[1] = out_alpha_tile_gpu;
                bindings[2] = out_gpu;

                const int gx_max = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);
                std::vector<ncnn::vk_constant_type> constants(11);
                constants[0].i = out_tile_gpu.w;
                constants[1].i = out_tile_gpu.h;
                constants[2].i = out_tile_gpu.cstep;
                constants[3].i = out_gpu.w;
                constants[4].i = out_gpu.h;
                constants[5].i = out_gpu.cstep;
                constants[6].i = xi * TILE_SIZE_X * scale;
                constants[7].i = gx_max;
                constants[8].i = channels;
                constants[9].i = out_alpha_tile_gpu.w;
                constants[10].i = out_alpha_tile_gpu.h;

                ncnn::VkMat dispatcher;
                dispatcher.w = gx_max;
                dispatcher.h = out_gpu.h;
                dispatcher.c = channels;
                t_cmd.record_pipeline(sess->postproc, bindings, constants, dispatcher);
            }

            if (submit_each)
            {
                if (t_cmd.submit_and_wait() != 0)
                {
                    return -5;
                }
                t_cmd.reset();
            }
            done_tiles += 1;
            return 0;
        };

        for (int xi = 0; xi < xtiles && status == 0; xi++)
        {
            if (env->CallBooleanMethod(callback, on_progress, done_tiles, total_tiles) == JNI_FALSE ||
                env->ExceptionCheck())
            {
                if (env->ExceptionCheck()) env->ExceptionClear();
                status = -2;
                break;
            }
            status = run_single_tile(xi, cmd, blob_vkallocator, staging_vkallocator, opt, xtiles > 1);
        }

        if (status != 0) break;

        // Download completed strip to Java ByteArray and emit directly to StreamingPngEncoder
        const size_t strip_bytes_len = static_cast<size_t>(out_w) * static_cast<size_t>(out_band_h) * static_cast<size_t>(channels);
        if (strip_bytes_len == 0u || strip_bytes_len > kMaxNativeStripBytes)
        {
            status = -6;
            break;
        }
        jbyteArray jStrip = env->NewByteArray(static_cast<jsize>(strip_bytes_len));
        if (!jStrip || env->ExceptionCheck())
        {
            if (env->ExceptionCheck()) env->ExceptionClear();
            if (jStrip) env->DeleteLocalRef(jStrip);
            status = -6;
            break;
        }
        jbyte* strip_ptr = env->GetByteArrayElements(jStrip, nullptr);
        if (!strip_ptr)
        {
            if (env->ExceptionCheck()) env->ExceptionClear();
            env->DeleteLocalRef(jStrip);
            status = -6;
            break;
        }

        ncnn::Mat out;
        if (sess->use_int8_path)
        {
            out = ncnn::Mat(out_w, out_band_h, reinterpret_cast<unsigned char*>(strip_ptr), static_cast<size_t>(channels), 1, opt.blob_allocator);
        }
        cmd.record_clone(out_gpu, out, opt);
        if (cmd.submit_and_wait() != 0)
        {
            env->ReleaseByteArrayElements(jStrip, strip_ptr, JNI_ABORT);
            env->DeleteLocalRef(jStrip);
            status = -7;
            break;
        }

        if (!sess->use_int8_path)
        {
            out.to_pixels(
                reinterpret_cast<unsigned char*>(strip_ptr),
                channels == 4 ? ncnn::Mat::PIXEL_RGBA : ncnn::Mat::PIXEL_RGB);
        }
        env->ReleaseByteArrayElements(jStrip, strip_ptr, 0);

        jboolean keep_going = env->CallBooleanMethod(callback, on_strip_ready, jStrip, out_band_h);
        env->DeleteLocalRef(jStrip);
        if (keep_going == JNI_FALSE || env->ExceptionCheck())
        {
            if (env->ExceptionCheck()) env->ExceptionClear();
            status = -2;
            break;
        }
    }

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);
    return status;
}

} // extern "C"
