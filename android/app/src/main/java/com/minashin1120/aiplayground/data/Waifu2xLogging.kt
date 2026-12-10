// Privacy-safe structured telemetry helpers for local Waifu2x on Android.
// Emits only allowlisted numbers, booleans, fixed enums, and random operation UUIDs via ActivityLog.
package com.minashin1120.aiplayground.data

import ai.onnxruntime.OrtException
import kotlinx.coroutines.CancellationException
import java.io.IOException

internal data class Waifu2xNcnnRunOutput(
    val pngBytes: ByteArray,
    val tileSize: Int,
    val totalTiles: Int,
    val parallelGpu: Boolean,
    val fp16Arith: Boolean,
    val optCacheHit: Boolean,
    val initMs: Long,
    val inferMs: Long,
    val encodeMs: Long,
)

internal data class Waifu2xStripRunOutput(
    val pngBytes: ByteArray,
    val totalTiles: Int,
    val inferMs: Long,
    val encodeMs: Long,
    val firstTileMs: Long = 0L,
    val runMs: Long = 0L,
    val packMs: Long = 0L,
    val readbackMs: Long = 0L,
    val blendMs: Long = 0L,
)

internal fun OnnxProviderTier.toWaifu2xLogBackend(): String = when (this) {
    OnnxProviderTier.WEBGPU_VULKAN_FP16 -> "webgpu_fp16"
    OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT -> "webgpu_fp16_compat"
    OnnxProviderTier.WEBGPU_VULKAN_MAX -> "webgpu_max"
    OnnxProviderTier.WEBGPU_VULKAN_COMPAT -> "webgpu_compat"
    OnnxProviderTier.NNAPI_GPU_STRICT -> "nnapi_gpu"
    OnnxProviderTier.NNAPI_COMPAT -> "nnapi_compat"
    OnnxProviderTier.CPU_MAX -> "cpu_max"
    OnnxProviderTier.CPU_STANDARD -> "cpu_std"
}

internal fun waifu2xErrorEnum(t: Throwable): String = when (t) {
    is Waifu2xException -> "Waifu2xException"
    is OutOfMemoryError -> "OutOfMemoryError"
    is CancellationException -> "CancellationException"
    is IOException -> "IOException"
    is IllegalStateException -> "IllegalStateException"
    is IllegalArgumentException -> "IllegalArgumentException"
    is RuntimeException -> "RuntimeException"
    else -> "Error"
}

internal fun waifu2xOrtErrorCode(t: Throwable): Int {
    val ort = (t as? OrtException) ?: (t.cause as? OrtException) ?: return 0
    return when (ort.code) {
        OrtException.OrtErrorCode.ORT_OK -> 0
        OrtException.OrtErrorCode.ORT_FAIL -> 1
        OrtException.OrtErrorCode.ORT_INVALID_ARGUMENT -> 2
        OrtException.OrtErrorCode.ORT_NO_SUCHFILE -> 3
        OrtException.OrtErrorCode.ORT_NO_MODEL -> 4
        OrtException.OrtErrorCode.ORT_ENGINE_ERROR -> 5
        OrtException.OrtErrorCode.ORT_RUNTIME_EXCEPTION -> 6
        OrtException.OrtErrorCode.ORT_INVALID_PROTOBUF -> 7
        OrtException.OrtErrorCode.ORT_MODEL_LOADED -> 8
        OrtException.OrtErrorCode.ORT_NOT_IMPLEMENTED -> 9
        OrtException.OrtErrorCode.ORT_INVALID_GRAPH -> 10
        OrtException.OrtErrorCode.ORT_EP_FAIL -> 11
        OrtException.OrtErrorCode.ORT_MODEL_LOAD_CANCELED -> 12
        OrtException.OrtErrorCode.ORT_MODEL_REQUIRES_COMPILATION -> 13
        OrtException.OrtErrorCode.ORT_NOT_FOUND -> 14
        OrtException.OrtErrorCode.ORT_DEVICE_RESET -> 15
        else -> -1
    }
}

internal fun logWaifu2xStart(
    op: String,
    options: Waifu2xOptions,
    w: Int,
    h: Int,
    inputBytes: Int,
    hasAlpha: Boolean,
    regionDecode: Boolean,
    vulkanHeapMb: Int,
    sysAvailMb: Int = 0,
    javaAvailMb: Int = 0,
    javaMaxMb: Int = 0,
    maxStorageBufMb: Int = 0,
    gpuVendor: String = "other",
) {
    ActivityLog.log(
        "waifu2x.start",
        "op" to op,
        "arch" to options.arch,
        "style" to options.style,
        "scale" to options.scale,
        "noise" to options.noise,
        "compute_mode" to options.computeMode,
        "w" to w,
        "h" to h,
        "input_bytes" to inputBytes,
        "alpha" to hasAlpha,
        "region_decode" to regionDecode,
        "vulkan_heap_mb" to vulkanHeapMb,
        "sys_avail_mb" to sysAvailMb,
        "java_avail_mb" to javaAvailMb,
        "java_max_mb" to javaMaxMb,
        "max_storage_buf_mb" to maxStorageBufMb,
        "gpu_vendor" to gpuVendor,
    )
}

internal fun logWaifu2xFallback(
    op: String,
    backend: String,
    tileSize: Int,
    batch: Int,
    stage: String,
    error: Throwable,
    reasonCode: Int = 0,
    completedTiles: Int = 0,
    graphCapture: Boolean = false,
    graphStats: OnnxGraphStats? = null,
    initMs: Long = 0L,
    firstTileMs: Long = 0L,
    elapsedMs: Long = 0L,
) {
    val ortErrCode = waifu2xOrtErrorCode(error)
    ActivityLog.log(
        "waifu2x.fallback",
        "op" to op,
        "backend" to backend,
        "tile_size" to tileSize,
        "batch" to batch,
        "stage" to stage,
        "error" to waifu2xErrorEnum(error),
        "error_code" to ortErrCode,
        "reason_code" to reasonCode,
        "tiles" to completedTiles,
        "graph_capture" to graphCapture,
        "graph_nodes" to (graphStats?.totalNodes ?: 0),
        "cpu_memcpy_nodes" to (graphStats?.cpuMemcpyNodes ?: 0),
        "fused_gelu_nodes" to (graphStats?.fusedGeluNodes ?: 0),
        "scatter_nodes" to (graphStats?.scatterNodes ?: 0),
        "init_ms" to initMs,
        "first_tile_ms" to firstTileMs,
        "ms" to elapsedMs,
    )
}

internal fun logWaifu2xDone(
    op: String,
    spec: Waifu2xModelSpec,
    backend: String,
    w: Int,
    h: Int,
    outW: Int,
    outH: Int,
    inputBytes: Int,
    outputBytes: Int,
    hasAlpha: Boolean,
    regionDecode: Boolean,
    tileSize: Int,
    tiles: Int,
    batch: Int,
    parallelGpu: Boolean,
    fp16Arith: Boolean,
    cacheHit: Boolean,
    optCacheHit: Boolean,
    vulkanHeapMb: Int,
    decodeMs: Long,
    modelMs: Long,
    fp16ConvertMs: Long,
    initMs: Long,
    inferMs: Long,
    encodeMs: Long,
    totalMs: Long,
    sysAvailMb: Int = 0,
    javaAvailMb: Int = 0,
    javaMaxMb: Int = 0,
    maxSafeTile: Int = 0,
    appliedTile: Int = 0,
    graphCapture: Boolean = false,
    graphStats: OnnxGraphStats? = null,
    dawnCacheHits: Long = 0L,
    dawnCacheMisses: Long = 0L,
    firstTileMs: Long = 0L,
    runMs: Long = 0L,
    packMs: Long = 0L,
    readbackMs: Long = 0L,
    blendMs: Long = 0L,
    maxStorageBufMb: Int = 0,
    gpuVendor: String = "other",
) {
    val tileAvgMs = if (tiles > 0) inferMs / tiles else 0L
    ActivityLog.log(
        "waifu2x.done",
        "op" to op,
        "arch" to spec.arch,
        "scale" to spec.scale,
        "backend" to backend,
        "w" to w,
        "h" to h,
        "width" to outW,
        "height" to outH,
        "input_bytes" to inputBytes,
        "output_bytes" to outputBytes,
        "alpha" to hasAlpha,
        "region_decode" to regionDecode,
        "tile_size" to tileSize,
        "tiles" to tiles,
        "batch" to batch,
        "parallel_gpu" to parallelGpu,
        "fp16_arith" to fp16Arith,
        "cache_hit" to cacheHit,
        "opt_cache_hit" to optCacheHit,
        "vulkan_heap_mb" to vulkanHeapMb,
        "sys_avail_mb" to sysAvailMb,
        "java_avail_mb" to javaAvailMb,
        "java_max_mb" to javaMaxMb,
        "max_safe_tile" to maxSafeTile,
        "applied_tile" to appliedTile,
        "graph_capture" to graphCapture,
        "graph_nodes" to (graphStats?.totalNodes ?: 0),
        "cpu_memcpy_nodes" to (graphStats?.cpuMemcpyNodes ?: 0),
        "fused_gelu_nodes" to (graphStats?.fusedGeluNodes ?: 0),
        "scatter_nodes" to (graphStats?.scatterNodes ?: 0),
        "dawn_cache_hits" to dawnCacheHits,
        "dawn_cache_misses" to dawnCacheMisses,
        "max_storage_buf_mb" to maxStorageBufMb,
        "gpu_vendor" to gpuVendor,
        "decode_ms" to decodeMs,
        "model_ms" to modelMs,
        "fp16_convert_ms" to fp16ConvertMs,
        "init_ms" to initMs,
        "infer_ms" to inferMs,
        "first_tile_ms" to firstTileMs,
        "run_ms" to runMs,
        "pack_ms" to packMs,
        "readback_ms" to readbackMs,
        "blend_ms" to blendMs,
        "encode_ms" to encodeMs,
        "tile_avg_ms" to tileAvgMs,
        "ms" to totalMs,
    )
}

internal fun logWaifu2xCancelled(op: String, stage: String, totalMs: Long) {
    ActivityLog.log(
        "waifu2x.cancelled",
        "op" to op,
        "stage" to stage,
        "ms" to totalMs,
    )
}

internal fun logWaifu2xError(op: String, stage: String, error: Throwable, totalMs: Long) {
    ActivityLog.log(
        "waifu2x.error",
        "op" to op,
        "stage" to stage,
        "error" to waifu2xErrorEnum(error),
        "ms" to totalMs,
    )
}
