// Local Waifu2x Super-Resolution & Denoising Engine (Android — ONNX Runtime + SeamBlending)
// Ported from nagadomi/nunif (MIT License, Copyright (C) 2019-2023 nagadomi).
// Inference runtime: ONNX Runtime Android (MIT License, Copyright (c) Microsoft Corporation).
package com.minashin1120.aiplayground.data

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.net.Uri
import android.os.Process
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import java.util.UUID
import java.util.zip.Deflater
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

class Waifu2xException(message: String, cause: Throwable? = null) : IOException(message, cause)

data class Waifu2xSeamConfig(
    val yW: Int,
    val yH: Int,
    val hBlocks: Int,
    val wBlocks: Int,
    val padLeft: Int,
    val padTop: Int,
    val inputTileStep: Int,
    val outputTileStep: Int,
    val outTileSize: Int,
)

data class Waifu2xResult(
    val pngBytes: ByteArray,
    val inputWidth: Int,
    val inputHeight: Int,
    val width: Int,
    val height: Int,
    val elapsedMs: Long,
    val spec: Waifu2xModelSpec,
    val backendLabel: String = "GPU最大 (Vulkan)",
)

class Waifu2xEngine(
    private val modelStore: Waifu2xModelStore,
) {
    private class DecodedBand(
        val pixels: IntArray,
        val bandTop: Int,
        val bandH: Int,
    )

    private class TileWork(
        val hi: Int,
        val wi: Int,
        val band: DecodedBand,
    )

    private class StripRunProgress(
        var completedTiles: Int = 0,
        var firstTileMs: Long = 0L,
        var runMs: Long = 0L,
        var packMs: Long = 0L,
        var readbackMs: Long = 0L,
        var blendMs: Long = 0L,
    )

    private val ncnnRunner = Waifu2xNcnnRunner(modelStore.optimizedCacheDir)
    private var session: OrtSession? = null
    private var sessionKey: String? = null
    private var sessionTier: OnnxProviderTier = OnnxProviderTier.CPU_STANDARD
    private var sessionDynamicBatch: Boolean = false
    private var sessionFixedBatch: Int? = null
    private var sessionFixedTile: Int? = null
    private var sessionGraphCapture: Boolean = false
    private var sessionGraphStats: OnnxGraphStats? = null
    private var sessionOptFileBytes: Long = 0L

    @Synchronized
    private fun ensureSession(
        spec: Waifu2xModelSpec,
        modelFile: File,
        tiers: List<OnnxProviderTier>,
        fixedBatchSize: Int?,
        fixedTileSize: Int?,
        symDims: OnnxInputSymbolicDims,
        preferNchw: Boolean = false,
        optimizedModelFile: File? = null,
        enableGraphCapture: Boolean = false,
        dawnCacheInterfaceAddress: Long = 0L,
        enableGeluApproximation: Boolean = false,
    ): LocalOnnxSession {
        val wantKey = "${spec.key}|${tiers.first().name}|t=${fixedTileSize ?: 0}|b=${fixedBatchSize ?: 0}|nchw=$preferNchw|gc=$enableGraphCapture"
        val current = session
        if (current != null && sessionKey == wantKey && sessionTier in tiers) {
            return LocalOnnxSession(
                session = current,
                tier = sessionTier,
                dynamicBatch = sessionDynamicBatch,
                fixedBatchSize = sessionFixedBatch,
                fixedTileSize = sessionFixedTile,
                graphCaptureEnabled = sessionGraphCapture,
                graphStats = sessionGraphStats,
                optFileBytes = sessionOptFileBytes,
            )
        }
        closeOnnxSession()
        var lastErr: Throwable? = null
        for (tier in tiers) {
            val hadCachedOpt = optimizedModelFile != null && optimizedModelFile.isFile && optimizedModelFile.length() > 0L
            try {
                val active = try {
                    createLocalOnnxSession(
                        modelFile = modelFile,
                        tier = tier,
                        primaryInputFallback = "x",
                        fixedBatchSize = fixedBatchSize,
                        fixedTileSize = fixedTileSize,
                        symbolicDims = symDims,
                        preferNchw = preferNchw,
                        optimizedModelFile = optimizedModelFile,
                        enableGraphCapture = enableGraphCapture,
                        dawnCacheInterfaceAddress = dawnCacheInterfaceAddress,
                        enableGeluApproximation = enableGeluApproximation,
                    )
                } catch (firstErr: Throwable) {
                    if (hadCachedOpt) {
                        Log.w(TAG, "Cached optimized ONNX failed to load; regenerating: ${optimizedModelFile?.name}", firstErr)
                        createLocalOnnxSession(
                            modelFile = modelFile,
                            tier = tier,
                            primaryInputFallback = "x",
                            fixedBatchSize = fixedBatchSize,
                            fixedTileSize = fixedTileSize,
                            symbolicDims = symDims,
                            preferNchw = preferNchw,
                            optimizedModelFile = optimizedModelFile,
                            enableGraphCapture = enableGraphCapture,
                            dawnCacheInterfaceAddress = dawnCacheInterfaceAddress,
                            enableGeluApproximation = enableGeluApproximation,
                        )
                    } else {
                        throw firstErr
                    }
                }
                session = active.session
                sessionKey = wantKey
                sessionTier = active.tier
                sessionDynamicBatch = active.dynamicBatch
                sessionFixedBatch = active.fixedBatchSize
                sessionFixedTile = active.fixedTileSize
                sessionGraphCapture = active.graphCaptureEnabled
                sessionGraphStats = active.graphStats
                sessionOptFileBytes = active.optFileBytes
                return active
            } catch (t: Throwable) {
                lastErr = t
            }
        }
        throw Waifu2xException("Waifu2x 推論セッションを初期化できませんでした。", lastErr)
    }

    @Synchronized
    private fun closeOnnxSession() {
        runCatching { session?.close() }
        session = null
        sessionKey = null
        sessionTier = OnnxProviderTier.CPU_STANDARD
        sessionDynamicBatch = false
        sessionFixedBatch = null
        sessionFixedTile = null
        sessionGraphCapture = false
        sessionGraphStats = null
        sessionOptFileBytes = 0L
    }

    @Synchronized
    fun close() {
        closeOnnxSession()
        ncnnRunner.close()
    }

    suspend fun upscale(
        imageBytes: ByteArray,
        options: Waifu2xOptions = Waifu2xOptions(),
        checkCancel: () -> Unit = {},
        onProgress: suspend (label: String, progress: Float) -> Unit = { _, _ -> },
    ): Waifu2xResult {
        val startMs = System.currentTimeMillis()
        val op = UUID.randomUUID().toString()
        var currentStage = "decode"
        checkCancel()
        val norm = Waifu2xCatalog.normalizeOptions(options)
        val spec = Waifu2xCatalog.resolve(norm)
        val isUpconv7Fast = norm.arch == Waifu2xCatalog.ARCH_UP_CONV7
        val gpuMax = norm.computeMode == Waifu2xCatalog.COMPUTE_GPU_MAX
        val vulkanHeapMb = Waifu2xNcnnNative.vulkanHeapBudgetMb()
        val maxStorageBufMb = Waifu2xNcnnNative.vulkanMaxStorageBufMb()
        val gpuVendor = Waifu2xNcnnNative.vulkanVendorEnum()

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, bounds)
        var w = bounds.outWidth
        var h = bounds.outHeight
        if (w <= 0 || h <= 0) {
            val probeBmp = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                ?: throw Waifu2xException("画像をデコードできませんでした。")
            w = probeBmp.width
            h = probeBmp.height
            probeBmp.recycle()
        }
        validateDimensions(w, h, spec.scale)

        val useRegion = w.toLong() * h.toLong() > LOCAL_REGION_DECODE_THRESHOLD_PIXELS
        val regionDecoder: BitmapRegionDecoder? = if (useRegion) createLocalRegionDecoder(imageBytes) else null
        var fullOrigPixels: IntArray? = null
        val hasAlpha: Boolean
        var activeBackendForLog: String? = null
        var activeTileForLog = 0
        var activeAppliedTileForLog = 0
        var activeMaxSafeTileForLog = 0
        var activeOptCacheHitForLog = false
        var activeGraphCaptureForLog = false
        var activeGraphStatsForLog: OnnxGraphStats? = null
        var activeOptBytesForLog = 0L
        var activeInitMsForLog = 0L
        var activeDawnHitsStartForLog = 0L
        var activeDawnMissesStartForLog = 0L
        var activeProgressForLog: StripRunProgress? = null

        try {
            if (regionDecoder != null) {
                hasAlpha = probeImageHasAlpha(imageBytes)
            } else {
                val decoded = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                    ?: throw Waifu2xException("画像をデコードできませんでした。")
                val source = if (decoded.config == Bitmap.Config.ARGB_8888) {
                    decoded
                } else {
                    val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
                    decoded.recycle()
                    converted ?: throw Waifu2xException("画像の形式変換に失敗しました。")
                }
                val pixels = IntArray(w * h)
                try {
                    source.getPixels(pixels, 0, w, 0, 0, w, h)
                } finally {
                    if (!source.isRecycled) source.recycle()
                }
                hasAlpha = bleedTransparentRgbInPlace(pixels, w, h)
                fullOrigPixels = pixels
            }
            val decodeMs = System.currentTimeMillis() - startMs
            val memory = Waifu2xTilePlanner.captureMemorySnapshot(vulkanHeapMb, maxStorageBufMb)
            val javaAvailMb = (memory.javaAvailBytes / (1024L * 1024L)).toInt()
            val javaMaxMb = (memory.javaMaxBytes / (1024L * 1024L)).toInt()
            logWaifu2xStart(
                op = op,
                options = norm,
                w = w,
                h = h,
                inputBytes = imageBytes.size,
                hasAlpha = hasAlpha,
                regionDecode = regionDecoder != null,
                vulkanHeapMb = vulkanHeapMb,
                sysAvailMb = memory.systemAvailMb,
                javaAvailMb = javaAvailMb,
                javaMaxMb = javaMaxMb,
                maxStorageBufMb = maxStorageBufMb,
                gpuVendor = gpuVendor,
            )

            // Native Tencent/ncnn Vulkan FP16 fast path for CUNet and the UpConv7 fast models
            // (matches waifu2x-ncnn-vulkan speed).
            val ncnnSpec = if (gpuMax && fullOrigPixels != null) Waifu2xNcnnCatalog.resolve(spec.key) else null
            if (isUpconv7Fast && ncnnSpec == null) {
                throw Waifu2xException(
                    if (regionDecoder != null) {
                        "UpConv7（高速）は1677万画素を超える画像には対応していません。CUnet または SwinUNet を選んでください。"
                    } else {
                        "UpConv7（高速）を開始できませんでした。CUnet または SwinUNet を選んでください。"
                    },
                )
            }
            if (isUpconv7Fast && !Waifu2xNcnnNative.isVulkanAvailable()) {
                throw Waifu2xException(
                    "UpConv7（高速）は Vulkan GPU が必要です。CUnet または SwinUNet を選んでください。",
                )
            }
            if (ncnnSpec != null && Waifu2xNcnnNative.isVulkanAvailable()) {
                // Release any cached ONNX Vulkan session before allocating ncnn Vulkan buffers.
                closeOnnxSession()
                var ncnnSubStage = "ncnn_model"
                try {
                    currentStage = "ncnn_model"
                    val ncnnCached = modelStore.ncnnParamFile(ncnnSpec).isFile && modelStore.ncnnBinFile(ncnnSpec).isFile
                    val modelStart = System.currentTimeMillis()
                    onProgress("モデルを確認中...", 0.03f)
                    val (paramFile, binFile) = modelStore.ensureNcnnModel(ncnnSpec) { prog ->
                        checkCancel()
                        val mb = String.format(Locale.US, "%.1f", prog.downloadedBytes / (1024.0 * 1024.0))
                        val totalMb = String.format(Locale.US, "%.1f", (prog.totalBytes ?: ncnnSpec.totalSizeBytes) / (1024.0 * 1024.0))
                        val frac = (prog.totalBytes ?: ncnnSpec.totalSizeBytes).takeIf { it > 0L }?.let {
                            (prog.downloadedBytes.toFloat() / it.toFloat()).coerceIn(0f, 1f)
                        } ?: 0.5f
                        onProgress("初回モデルを取得中 ($mb / $totalMb MB)...", 0.04f + frac * 0.16f)
                    }
                    val modelMs = System.currentTimeMillis() - modelStart
                    checkCancel()
                    ncnnSubStage = "ncnn_infer"
                    currentStage = "ncnn_infer"
                    val ncnnOut = ncnnRunner.runUpscale(
                        op = op,
                        spec = ncnnSpec,
                        paramFile = paramFile,
                        binFile = binFile,
                        w = w,
                        h = h,
                        hasAlpha = hasAlpha,
                        argbPixels = fullOrigPixels!!,
                        memory = memory,
                        checkCancel = checkCancel,
                        onProgress = onProgress,
                    )
                    val totalMs = System.currentTimeMillis() - startMs
                    logWaifu2xDone(
                        op = op, spec = spec, backend = "ncnn_vulkan_fp16",
                        w = w, h = h, outW = w * spec.scale, outH = h * spec.scale,
                        inputBytes = imageBytes.size, outputBytes = ncnnOut.pngBytes.size,
                        hasAlpha = hasAlpha, regionDecode = false,
                        tileSize = ncnnOut.tileSize, tiles = ncnnOut.totalTiles, batch = 1,
                        parallelGpu = ncnnOut.parallelGpu, fp16Arith = ncnnOut.fp16Arith,
                        cacheHit = ncnnCached, optCacheHit = ncnnOut.optCacheHit, vulkanHeapMb = vulkanHeapMb,
                        decodeMs = decodeMs, modelMs = modelMs, fp16ConvertMs = 0L,
                        initMs = ncnnOut.initMs, inferMs = ncnnOut.inferMs, encodeMs = ncnnOut.encodeMs, totalMs = totalMs,
                        sysAvailMb = memory.systemAvailMb, javaAvailMb = javaAvailMb, javaMaxMb = javaMaxMb,
                        maxStorageBufMb = maxStorageBufMb, gpuVendor = gpuVendor,
                    )
                    return Waifu2xResult(
                        pngBytes = ncnnOut.pngBytes,
                        inputWidth = w,
                        inputHeight = h,
                        width = w * spec.scale,
                        height = h * spec.scale,
                        elapsedMs = totalMs,
                        spec = spec,
                        backendLabel = Waifu2xNcnnRunner.BACKEND_LABEL,
                    )
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    Log.w(TAG, "ncnn Vulkan path failed for ${spec.key}; falling back to ONNX Runtime", t)
                    logWaifu2xFallback(op, "ncnn_vulkan_fp16", 0, 1, ncnnSubStage, t)
                    ncnnRunner.close()
                    if (isUpconv7Fast) {
                        throw Waifu2xException(
                            "UpConv7（高速）の処理に失敗しました（$ncnnSubStage）。CUnet または SwinUNet を選んでください。",
                            t,
                        )
                    }
                }
            }

            if (isUpconv7Fast) {
                throw Waifu2xException(
                    "UpConv7（高速）の処理を開始できませんでした。CUnet または SwinUNet を選んでください。",
                )
            }

            // Release any cached ncnn Vulkan session so ONNX Runtime gets the full GPU memory budget.
            ncnnRunner.close()
            currentStage = "model"
            val onnxCached = modelStore.isCached(spec)
            val modelStart = System.currentTimeMillis()
            onProgress("モデルを確認中...", 0.03f)
            val modelFile = modelStore.ensureModel(spec) { prog ->
                checkCancel()
                val mb = String.format(Locale.US, "%.1f", prog.downloadedBytes / (1024.0 * 1024.0))
                val totalMb = String.format(Locale.US, "%.1f", (prog.totalBytes ?: spec.sizeBytes) / (1024.0 * 1024.0))
                val frac = (prog.totalBytes ?: spec.sizeBytes).takeIf { it > 0L }?.let {
                    (prog.downloadedBytes.toFloat() / it.toFloat()).coerceIn(0f, 1f)
                } ?: 0.5f
                onProgress("初回モデルを取得中 ($mb / $totalMb MB)...", 0.04f + frac * 0.18f)
            }
            val modelMs = System.currentTimeMillis() - modelStart
            checkCancel()
            val symDims = readOnnxPrimaryInputSymbolicDims(modelFile, primaryInputFallback = "x")
            val preferNchw = spec.arch == "swin_unet"
            val enableGeluApprox = spec.arch == "swin_unet"
            val dawnCacheAddr = if (gpuMax) {
                runCatching {
                    modelStore.dawnCacheDir.mkdirs()
                    Waifu2xNcnnNative.initDawnCache(modelStore.dawnCacheDir.absolutePath)
                }.getOrDefault(0L)
            } else {
                0L
            }

            val tierPlans: List<OnnxProviderTier> = if (gpuMax) {
                listOf(
                    OnnxProviderTier.WEBGPU_VULKAN_FP16,
                    OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT,
                    OnnxProviderTier.WEBGPU_VULKAN_MAX,
                    OnnxProviderTier.WEBGPU_VULKAN_COMPAT,
                    OnnxProviderTier.NNAPI_GPU_STRICT,
                    OnnxProviderTier.NNAPI_COMPAT,
                    OnnxProviderTier.CPU_MAX,
                )
            } else {
                listOf(OnnxProviderTier.CPU_STANDARD)
            }

            var cachedFp16Model: File? = null
            var fp16ConvertMs = 0L
            var fp16ConversionFailed = false
            var lastFailure: Throwable? = null
            for (tier in tierPlans) {
                checkCancel()
                val isFp16Tier = tier == OnnxProviderTier.WEBGPU_VULKAN_FP16 ||
                    tier == OnnxProviderTier.WEBGPU_VULKAN_FP16_COMPAT
                val isVulkan = isFp16Tier ||
                    tier == OnnxProviderTier.WEBGPU_VULKAN_MAX ||
                    tier == OnnxProviderTier.WEBGPU_VULKAN_COMPAT
                val tierModelFile = if (isFp16Tier) {
                    if (fp16ConversionFailed) continue
                    cachedFp16Model ?: try {
                        currentStage = "fp16_convert"
                        val convStart = System.currentTimeMillis()
                        onProgress("FP16 高速化モデルを準備中...", 0.22f)
                        OnnxFp16Converter.ensureFp16Model(
                            srcFile = modelFile,
                            cacheDir = modelStore.optimizedCacheDir,
                            cacheKey = spec.key,
                        ).also {
                            fp16ConvertMs = System.currentTimeMillis() - convStart
                            cachedFp16Model = it
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        Log.w(TAG, "FP16 ONNX conversion failed for ${spec.key}; skipping FP16 tiers", t)
                        logWaifu2xFallback(op, tier.toWaifu2xLogBackend(), 0, 1, "fp16_convert", t)
                        fp16ConversionFailed = true
                        lastFailure = t
                        continue
                    }
                } else {
                    modelFile
                }
                val maxSafeTile = Waifu2xTilePlanner.maxSafeOnnxTileSize(spec, tier, memory)
                val candidates = Waifu2xTilePlanner.buildOnnxTileBatchCandidates(spec, w, h, tier, memory)
                val safeInitFloor = if (spec.arch == "swin_unet") 400 else 256
                // WebGPU Graph Capture requires IOBinding (static GPU input/output buffers) for ReplayGraph;
                // Java OrtSession.run() passes fresh CPU tensors per tile and fails on tile 2 with OrtException.
                val wantGraphCapture = false
                var nonOomInferFailures = 0

                for ((tileSize, requestedBatch) in candidates) {
                    checkCancel()
                    val initLabel = when {
                        isFp16Tier -> "GPU最大 (Vulkan FP16) 推論エンジンを初期化中..."
                        isVulkan -> "GPU (Vulkan) 推論エンジンを初期化中..."
                        tier.isGpu -> "GPU (NNAPI) 推論エンジンを初期化中..."
                        tier == OnnxProviderTier.CPU_MAX -> "CPU最大 (XNNPACK) 推論エンジンを初期化中..."
                        else -> "Waifu2x 推論エンジンを初期化中..."
                    }
                    onProgress(initLabel, 0.24f)

                    val optCacheFile = if (isVulkan) {
                        val safeKey = spec.key.replace('/', '_').replace('-', 'm')
                        File(modelStore.optimizedCacheDir, "v3_${safeKey}_${tier.name}_t${tileSize}_b${requestedBatch}.opt.onnx")
                    } else {
                        null
                    }
                    val optCacheHit = optCacheFile != null && optCacheFile.isFile && optCacheFile.length() > 0L
                    val dawnHitsBefore = Waifu2xNcnnNative.dawnCacheHits()
                    val dawnMissesBefore = Waifu2xNcnnNative.dawnCacheMisses()
                    activeBackendForLog = tier.toWaifu2xLogBackend()
                    activeTileForLog = tileSize
                    activeMaxSafeTileForLog = maxSafeTile
                    activeOptCacheHitForLog = optCacheHit
                    activeDawnHitsStartForLog = dawnHitsBefore
                    activeDawnMissesStartForLog = dawnMissesBefore

                    currentStage = "session_init"
                    val initStart = System.currentTimeMillis()
                    val active = try {
                        ensureSession(
                            spec = spec,
                            modelFile = tierModelFile,
                            tiers = listOf(tier),
                            fixedBatchSize = requestedBatch,
                            fixedTileSize = tileSize,
                            symDims = symDims,
                            preferNchw = preferNchw,
                            optimizedModelFile = optCacheFile,
                            enableGraphCapture = wantGraphCapture,
                            dawnCacheInterfaceAddress = if (isVulkan) dawnCacheAddr else 0L,
                            enableGeluApproximation = enableGeluApprox,
                        )
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        val initMsFail = System.currentTimeMillis() - initStart
                        Log.w(TAG, "ONNX session init failed: tier=${tier.name} tile=$tileSize batch=$requestedBatch gc=$wantGraphCapture", t)
                        logWaifu2xFallback(
                            op = op,
                            backend = tier.toWaifu2xLogBackend(),
                            tileSize = tileSize,
                            batch = requestedBatch,
                            stage = "session_init",
                            error = t,
                            graphCapture = wantGraphCapture,
                            initMs = initMsFail,
                            elapsedMs = System.currentTimeMillis() - startMs,
                        )
                        closeOnnxSession()
                        lastFailure = t
                        // Step down to a smaller tile if a large tile or OOM triggered session_init failure;
                        // only abandon the tier once a baseline safe tile also fails to initialize.
                        if (tileSize > safeInitFloor || t is OutOfMemoryError) {
                            continue
                        }
                        break
                    }
                    val initMs = System.currentTimeMillis() - initStart
                    if (optCacheFile != null && !optCacheHit) {
                        runCatching { modelStore.pruneOptimizedCaches(keepFile = optCacheFile) }
                    }

                    val effectiveBatch = if (active.dynamicBatch && active.tier.isGpu) requestedBatch else 1
                    currentStage = "infer"
                    val stripProgress = StripRunProgress()
                    activeBackendForLog = active.tier.toWaifu2xLogBackend()
                    activeAppliedTileForLog = active.fixedTileSize ?: 0
                    activeGraphCaptureForLog = active.graphCaptureEnabled
                    activeGraphStatsForLog = active.graphStats
                    activeOptBytesForLog = active.optFileBytes
                    activeInitMsForLog = initMs
                    activeProgressForLog = stripProgress
                    try {
                        Log.i(
                            TAG,
                            "Starting ONNX Waifu2x: key=${spec.key} tier=${active.tier.name} tile=$tileSize batch=$effectiveBatch nchw=$preferNchw gc=${active.graphCaptureEnabled} nodes=${active.graphStats?.totalNodes ?: -1} memcpy=${active.graphStats?.cpuMemcpyNodes ?: -1} gelu=${active.graphStats?.fusedGeluNodes ?: -1} scatter=${active.graphStats?.scatterNodes ?: -1} heapMb=$vulkanHeapMb availMb=${memory.systemAvailMb} javaBudgetMb=${memory.safeOnnxJavaBytes / (1024L * 1024L)}",
                        )
                        val stripOut = runStripInference(
                            active = active,
                            spec = spec,
                            w = w,
                            h = h,
                            hasAlpha = hasAlpha,
                            fullOrigPixels = fullOrigPixels,
                            regionDecoder = regionDecoder,
                            tileSize = tileSize,
                            maxBatch = effectiveBatch,
                            progress = stripProgress,
                            checkCancel = checkCancel,
                            onProgress = onProgress,
                        )
                        val elapsed = System.currentTimeMillis() - startMs
                        val dawnHitsDelta = (Waifu2xNcnnNative.dawnCacheHits() - dawnHitsBefore).coerceAtLeast(0L)
                        val dawnMissesDelta = (Waifu2xNcnnNative.dawnCacheMisses() - dawnMissesBefore).coerceAtLeast(0L)
                        Log.i(
                            TAG,
                            "Finished ONNX Waifu2x: key=${spec.key} tier=${active.tier.name} tile=$tileSize tiles=${stripOut.totalTiles} inferMs=${stripOut.inferMs} runMs=${stripOut.runMs} firstTileMs=${stripOut.firstTileMs} packMs=${stripOut.packMs} readbackMs=${stripOut.readbackMs} blendMs=${stripOut.blendMs} encodeMs=${stripOut.encodeMs} dawnHits=$dawnHitsDelta dawnMisses=$dawnMissesDelta elapsedMs=$elapsed",
                        )
                        logWaifu2xDone(
                            op = op, spec = spec, backend = active.tier.toWaifu2xLogBackend(),
                            w = w, h = h, outW = w * spec.scale, outH = h * spec.scale,
                            inputBytes = imageBytes.size, outputBytes = stripOut.pngBytes.size,
                            hasAlpha = hasAlpha, regionDecode = regionDecoder != null,
                            tileSize = tileSize, tiles = stripOut.totalTiles, batch = effectiveBatch,
                            parallelGpu = false, fp16Arith = isFp16Tier,
                            cacheHit = onnxCached, optCacheHit = optCacheHit, vulkanHeapMb = vulkanHeapMb,
                            decodeMs = decodeMs, modelMs = modelMs, fp16ConvertMs = if (isFp16Tier) fp16ConvertMs else 0L,
                            initMs = initMs, inferMs = stripOut.inferMs, encodeMs = stripOut.encodeMs, totalMs = elapsed,
                            sysAvailMb = memory.systemAvailMb, javaAvailMb = javaAvailMb, javaMaxMb = javaMaxMb,
                            maxSafeTile = maxSafeTile, appliedTile = active.fixedTileSize ?: 0,
                            graphCapture = active.graphCaptureEnabled, graphStats = active.graphStats,
                            dawnCacheHits = dawnHitsDelta, dawnCacheMisses = dawnMissesDelta,
                            firstTileMs = stripOut.firstTileMs, runMs = stripOut.runMs,
                            packMs = stripOut.packMs, readbackMs = stripOut.readbackMs, blendMs = stripOut.blendMs,
                            storedBytes = active.optFileBytes,
                            maxStorageBufMb = maxStorageBufMb, gpuVendor = gpuVendor,
                        )
                        return Waifu2xResult(
                            pngBytes = stripOut.pngBytes,
                            inputWidth = w,
                            inputHeight = h,
                            width = w * spec.scale,
                            height = h * spec.scale,
                            elapsedMs = elapsed,
                            spec = spec,
                            backendLabel = active.tier.label,
                        )
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        Log.w(
                            TAG,
                            "ONNX inference failed: tier=${active.tier.name} tile=$tileSize batch=$effectiveBatch doneTiles=${stripProgress.completedTiles} ortCode=${waifu2xOrtErrorCode(t)}",
                            t,
                        )
                        logWaifu2xFallback(
                            op = op,
                            backend = active.tier.toWaifu2xLogBackend(),
                            tileSize = tileSize,
                            batch = effectiveBatch,
                            stage = "infer",
                            error = t,
                            completedTiles = stripProgress.completedTiles,
                            graphCapture = active.graphCaptureEnabled,
                            graphStats = active.graphStats,
                            initMs = initMs,
                            firstTileMs = stripProgress.firstTileMs,
                            elapsedMs = System.currentTimeMillis() - startMs,
                        )
                        closeOnnxSession()
                        lastFailure = t
                        // Avoid re-initializing every smaller tile on the same tier when a runtime error
                        // occurs after tile 1 already succeeded (proving memory fit) or repeats across tiles.
                        if (t !is OutOfMemoryError) {
                            nonOomInferFailures += 1
                            if (stripProgress.completedTiles > 0 || tileSize <= safeInitFloor || nonOomInferFailures >= 2) {
                                break
                            }
                        }
                    }
                }
            }
            if (lastFailure is OutOfMemoryError) throw lastFailure
            throw Waifu2xException(
                lastFailure?.message ?: "Waifu2x 推論に失敗しました。",
                lastFailure,
            )
        } catch (e: CancellationException) {
            val dawnHitsDelta = (Waifu2xNcnnNative.dawnCacheHits() - activeDawnHitsStartForLog).coerceAtLeast(0L)
            val dawnMissesDelta = (Waifu2xNcnnNative.dawnCacheMisses() - activeDawnMissesStartForLog).coerceAtLeast(0L)
            logWaifu2xCancelled(
                op = op,
                stage = currentStage,
                totalMs = System.currentTimeMillis() - startMs,
                backend = activeBackendForLog,
                tileSize = activeTileForLog,
                appliedTile = activeAppliedTileForLog,
                maxSafeTile = activeMaxSafeTileForLog,
                completedTiles = activeProgressForLog?.completedTiles ?: 0,
                optCacheHit = activeOptCacheHitForLog,
                graphCapture = activeGraphCaptureForLog,
                graphStats = activeGraphStatsForLog,
                storedBytes = activeOptBytesForLog,
                dawnCacheHits = dawnHitsDelta,
                dawnCacheMisses = dawnMissesDelta,
                initMs = activeInitMsForLog,
                firstTileMs = activeProgressForLog?.firstTileMs ?: 0L,
                runMs = activeProgressForLog?.runMs ?: 0L,
                packMs = activeProgressForLog?.packMs ?: 0L,
                readbackMs = activeProgressForLog?.readbackMs ?: 0L,
                blendMs = activeProgressForLog?.blendMs ?: 0L,
                gpuVendor = gpuVendor,
            )
            throw e
        } catch (t: Throwable) {
            logWaifu2xError(op, currentStage, t, System.currentTimeMillis() - startMs)
            throw t
        } finally {
            runCatching { regionDecoder?.recycle() }
        }
    }

    private suspend fun runStripInference(
        active: LocalOnnxSession,
        spec: Waifu2xModelSpec,
        w: Int,
        h: Int,
        hasAlpha: Boolean,
        fullOrigPixels: IntArray?,
        regionDecoder: BitmapRegionDecoder?,
        tileSize: Int,
        maxBatch: Int,
        progress: StripRunProgress,
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): Waifu2xStripRunOutput = coroutineScope {
        val inferStartMs = System.currentTimeMillis()
        val ortSession = active.session
        val inputName = ortSession.inputNames.firstOrNull() ?: "x"
        val env = OrtEnvironment.getEnvironment()

        val cfg = createSeamConfig(w, h, spec.scale, spec.offset, tileSize, spec.blendSize)
        val blendFilter = createBlendFilter(cfg.outTileSize, spec.blendSize)

        val tileCoords = ArrayList<Pair<Int, Int>>(cfg.hBlocks * cfg.wBlocks)
        for (hi in 0 until cfg.hBlocks) {
            if (hi * cfg.outputTileStep >= cfg.yH) break
            for (wi in 0 until cfg.wBlocks) {
                if (wi * cfg.outputTileStep >= cfg.yW) break
                tileCoords += hi to wi
            }
        }
        val totalTiles = tileCoords.size
        val lastValidHi = tileCoords.lastOrNull()?.first ?: 0
        val backendTag = active.tier.label

        val stripH = cfg.outTileSize
        val overlapH = max(0, cfg.outTileSize - cfg.outputTileStep)
        val stripPixels = FloatArray(stripH * cfg.yW * 3)
        val stripWeights = if (blendFilter != null) FloatArray(stripH * cfg.yW) else null
        val tilePlane = tileSize * tileSize
        val tileFloats = tilePlane * 3

        val fixedBatch = active.fixedBatchSize?.takeIf { it > 0 }
        val runBatchMax = fixedBatch ?: maxBatch
        val ioSlots = if (totalTiles > runBatchMax) 2 else 1
        val inBufs = Array(ioSlots) {
            ByteBuffer.allocateDirect(tileFloats * runBatchMax * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
        }
        val rowR = Array(ioSlots) { FloatArray(tileSize) }
        val rowG = Array(ioSlots) { FloatArray(tileSize) }
        val rowB = Array(ioSlots) { FloatArray(tileSize) }
        val zeroRow = FloatArray(tileSize)
        var outArr = FloatArray(0)

        val bpp = if (hasAlpha) 4 else 3
        val alphaX = if (hasAlpha && spec.scale > 1) buildAlphaBilinearX(w, cfg.yW, spec.scale) else null

        val fullBand = fullOrigPixels?.let { DecodedBand(it, 0, h) }
        val bandCache = HashMap<Int, DecodedBand>()
        fun getBandForRow(hi: Int): DecodedBand {
            if (fullBand != null) return fullBand
            bandCache[hi]?.let { return it }
            val inTop = hi * cfg.inputTileStep
            val outTop = hi * cfg.outputTileStep
            val isLast = (hi == cfg.hBlocks - 1) || ((hi + 1) * cfg.outputTileStep >= cfg.yH)
            val flushRows = if (isLast) (cfg.yH - outTop) else min(cfg.outputTileStep, cfg.yH - outTop)
            val bleedMargin = if (hasAlpha) 4 else 0
            val tileMinY = (inTop - cfg.padTop).coerceIn(0, h - 1)
            val tileMaxY = (inTop + tileSize - 1 - cfg.padTop).coerceIn(0, h - 1)
            val alphaMinY = if (hasAlpha) max(0, (outTop / spec.scale) - 1) else tileMinY
            val alphaMaxY = if (hasAlpha) min(h - 1, ((outTop + flushRows) / spec.scale) + 1) else tileMaxY
            val bandTop = max(0, min(tileMinY, alphaMinY) - bleedMargin)
            val bandBottom = min(h, max(tileMaxY, alphaMaxY) + 1 + bleedMargin)
            val bandH = max(1, bandBottom - bandTop)
            val bandPixels = decodeLocalRegionArgb(regionDecoder!!, w, bandTop, bandBottom)
            if (hasAlpha) {
                bleedTransparentRgbInPlace(bandPixels, w, bandH)
            }
            val decoded = DecodedBand(bandPixels, bandTop, bandH)
            bandCache[hi] = decoded
            return decoded
        }

        fun packBatch(tiles: List<TileWork>, slot: Int, batchCount: Int): FloatBuffer {
            val buf = inBufs[slot]
            val rRow = rowR[slot]
            val gRow = rowG[slot]
            val bRow = rowB[slot]
            val lut = LOCAL_BYTE_TO_FLOAT
            buf.clear()
            for (bi in 0 until tiles.size) {
                val tile = tiles[bi]
                val inTop = tile.hi * cfg.inputTileStep
                val inLeft = tile.wi * cfg.inputTileStep
                val band = tile.band
                val bandPixels = band.pixels
                val bandTop = band.bandTop
                val bandH = band.bandH
                val batchBase = bi * tileFloats
                val rBase = batchBase
                val gBase = batchBase + tilePlane
                val bBase = batchBase + 2 * tilePlane
                val interiorX = (inLeft >= cfg.padLeft) && (inLeft + tileSize - cfg.padLeft <= w)
                val xStart = inLeft - cfg.padLeft
                for (ty in 0 until tileSize) {
                    var sy = inTop + ty - cfg.padTop
                    if (sy < 0) sy = 0 else if (sy >= h) sy = h - 1
                    var localY = sy - bandTop
                    if (localY < 0) localY = 0 else if (localY >= bandH) localY = bandH - 1
                    val srcRow = localY * w
                    if (interiorX) {
                        var srcIdx = srcRow + xStart
                        var tx = 0
                        while (tx < tileSize) {
                            val argb = bandPixels[srcIdx++]
                            rRow[tx] = lut[(argb ushr 16) and 0xFF]
                            gRow[tx] = lut[(argb ushr 8) and 0xFF]
                            bRow[tx] = lut[argb and 0xFF]
                            tx++
                        }
                    } else {
                        for (tx in 0 until tileSize) {
                            var sx = xStart + tx
                            if (sx < 0) sx = 0 else if (sx >= w) sx = w - 1
                            val argb = bandPixels[srcRow + sx]
                            rRow[tx] = lut[(argb ushr 16) and 0xFF]
                            gRow[tx] = lut[(argb ushr 8) and 0xFF]
                            bRow[tx] = lut[argb and 0xFF]
                        }
                    }
                    val rowOff = ty * tileSize
                    buf.position(rBase + rowOff)
                    buf.put(rRow, 0, tileSize)
                    buf.position(gBase + rowOff)
                    buf.put(gRow, 0, tileSize)
                    buf.position(bBase + rowOff)
                    buf.put(bRow, 0, tileSize)
                }
            }
            val usedFloats = tiles.size * tileFloats
            val totalFloats = batchCount * tileFloats
            if (totalFloats > usedFloats) {
                buf.position(usedFloats)
                var rem = totalFloats - usedFloats
                while (rem > 0) {
                    val chunk = min(rem, tileSize)
                    buf.put(zeroRow, 0, chunk)
                    rem -= chunk
                }
            }
            buf.position(0)
            buf.limit(totalFloats)
            return buf
        }

        val prevPriority = if (!active.tier.isGpu) {
            runCatching { Process.getThreadPriority(Process.myTid()) }.getOrNull().also {
                runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) }
            }
        } else {
            null
        }

        try {
            StreamingPngEncoder(cfg.yW, cfg.yH, hasAlpha, compressionLevel = Deflater.BEST_SPEED).use { pngEncoder ->
                val pngChannel = Channel<ByteArray>(capacity = 32)
                val pngJob = launch(Dispatchers.Default) {
                    for (row in pngChannel) {
                        pngEncoder.writeRow(row)
                    }
                }

                var currentStripHi = 0
                var currentStripBand: DecodedBand? = null

                suspend fun flushStrip(hi: Int, band: DecodedBand) {
                    val outTop = hi * cfg.outputTileStep
                    if (outTop >= cfg.yH) return
                    val isLastBlock = (hi == lastValidHi) || ((hi + 1) * cfg.outputTileStep >= cfg.yH)
                    val flushRows = if (isLastBlock) (cfg.yH - outTop) else min(cfg.outputTileStep, cfg.yH - outTop)
                    for (sy in 0 until flushRows) {
                        checkCancel()
                        val rawRow = ByteArray(cfg.yW * bpp)
                        fillStripRowBytes(
                            stripPixels = stripPixels,
                            rowInStrip = sy,
                            yW = cfg.yW,
                            dstY = outTop + sy,
                            rawRow = rawRow,
                            hasAlpha = hasAlpha,
                            origPixels = band.pixels,
                            inW = w,
                            inH = h,
                            scale = spec.scale,
                            alphaX = alphaX,
                            bandTop = band.bandTop,
                            bandH = band.bandH,
                        )
                        pngChannel.send(rawRow)
                    }
                    if (!isLastBlock) {
                        val shiftStartPx = cfg.outputTileStep * cfg.yW
                        val overlapPx = overlapH * cfg.yW
                        if (overlapH > 0) {
                            System.arraycopy(stripPixels, shiftStartPx * 3, stripPixels, 0, overlapPx * 3)
                            stripPixels.fill(0f, overlapPx * 3, stripPixels.size)
                            if (stripWeights != null) {
                                System.arraycopy(stripWeights, shiftStartPx, stripWeights, 0, overlapPx)
                                stripWeights.fill(0f, overlapPx, stripWeights.size)
                            }
                        } else {
                            stripPixels.fill(0f)
                            stripWeights?.fill(0f)
                        }
                    }
                }

                suspend fun blendCompletedBatch(
                    outData: FloatArray,
                    oh: Int,
                    ow: Int,
                    tiles: List<TileWork>,
                ) {
                    val outPlane = oh * ow
                    val outStride = outPlane * 3
                    for (bi in 0 until tiles.size) {
                        val tile = tiles[bi]
                        if (currentStripBand == null) {
                            currentStripHi = tile.hi
                            currentStripBand = tile.band
                        }
                        while (currentStripHi < tile.hi) {
                            val bnd = currentStripBand ?: tile.band
                            flushStrip(currentStripHi, bnd)
                            currentStripHi += 1
                            currentStripBand = if (currentStripHi == tile.hi) tile.band else null
                        }
                        if (currentStripBand == null) currentStripBand = tile.band

                        val outTop = tile.hi * cfg.outputTileStep
                        val outLeft = tile.wi * cfg.outputTileStep
                        val yMax = min(min(oh, stripH), cfg.yH - outTop)
                        val xMax = min(ow, cfg.yW - outLeft)
                        val bOff = bi * outStride
                        val gOff = bOff + outPlane
                        val blOff = bOff + 2 * outPlane
                        if (blendFilter != null && stripWeights != null) {
                            val outTileW = cfg.outTileSize
                            for (oy in 0 until yMax) {
                                val dstRow = oy * cfg.yW + outLeft
                                val srcRow = oy * ow
                                val fRow = oy * outTileW
                                for (ox in 0 until xMax) {
                                    val dstIdx = dstRow + ox
                                    val dst3 = dstIdx * 3
                                    val sIdx = srcRow + ox
                                    var r = outData[bOff + sIdx]
                                    var g = outData[gOff + sIdx]
                                    var b = outData[blOff + sIdx]
                                    if (r < 0f) r = 0f else if (r > 1f) r = 1f
                                    if (g < 0f) g = 0f else if (g > 1f) g = 1f
                                    if (b < 0f) b = 0f else if (b > 1f) b = 1f

                                    val fw = blendFilter[fRow + ox]
                                    val oldW = stripWeights[dstIdx]
                                    if (oldW == 0f) {
                                        stripPixels[dst3] = r
                                        stripPixels[dst3 + 1] = g
                                        stripPixels[dst3 + 2] = b
                                        stripWeights[dstIdx] = fw
                                    } else {
                                        val nextW = oldW + fw
                                        val prevRatio = oldW / nextW
                                        val curRatio = 1f - prevRatio
                                        stripPixels[dst3] = stripPixels[dst3] * prevRatio + r * curRatio
                                        stripPixels[dst3 + 1] = stripPixels[dst3 + 1] * prevRatio + g * curRatio
                                        stripPixels[dst3 + 2] = stripPixels[dst3 + 2] * prevRatio + b * curRatio
                                        stripWeights[dstIdx] = nextW
                                    }
                                }
                            }
                        } else {
                            for (oy in 0 until yMax) {
                                val dstRow = oy * cfg.yW + outLeft
                                val srcRow = oy * ow
                                for (ox in 0 until xMax) {
                                    val dst3 = (dstRow + ox) * 3
                                    val sIdx = srcRow + ox
                                    var r = outData[bOff + sIdx]
                                    var g = outData[gOff + sIdx]
                                    var b = outData[blOff + sIdx]
                                    if (r < 0f) r = 0f else if (r > 1f) r = 1f
                                    if (g < 0f) g = 0f else if (g > 1f) g = 1f
                                    if (b < 0f) b = 0f else if (b > 1f) b = 1f
                                    stripPixels[dst3] = r
                                    stripPixels[dst3 + 1] = g
                                    stripPixels[dst3 + 2] = b
                                }
                            }
                        }
                    }
                }

                fun buildBatchWorks(startIdx: Int): List<TileWork> {
                    val count = min(maxBatch, totalTiles - startIdx)
                    val list = ArrayList<TileWork>(count)
                    for (k in 0 until count) {
                        val (hi, wi) = tileCoords[startIdx + k]
                        list += TileWork(hi, wi, getBandForRow(hi))
                    }
                    return list
                }

                var prevBlendJob: Deferred<Unit>? = null
                var nextPackJob: Deferred<FloatBuffer>? = null
                var nextBatchTiles: List<TileWork>? = null
                var packWaitNs = 0L
                var runTotalNs = 0L
                var firstTileRunNs = 0L
                var readbackTotalNs = 0L
                var blendWaitNs = 0L

                try {
                    var idx = 0
                    var batchIndex = 0
                    if (totalTiles > 0) {
                        val firstTiles = buildBatchWorks(0)
                        val firstRunBatch = fixedBatch ?: firstTiles.size
                        nextBatchTiles = firstTiles
                        nextPackJob = async(Dispatchers.Default) { packBatch(firstTiles, 0, firstRunBatch) }
                    }

                    while (idx < totalTiles) {
                        checkCancel()
                        val slot = if (ioSlots == 1) 0 else (batchIndex and 1)
                        val curTiles = nextBatchTiles!!
                        val curRunBatch = fixedBatch ?: curTiles.size
                        val packWaitStart = System.nanoTime()
                        val inputBuf = nextPackJob!!.await()
                        packWaitNs += System.nanoTime() - packWaitStart
                        progress.packMs = packWaitNs / 1_000_000L

                        val nextIdx = idx + curTiles.size
                        if (nextIdx < totalTiles) {
                            val upcomingTiles = buildBatchWorks(nextIdx)
                            val upcomingRunBatch = fixedBatch ?: upcomingTiles.size
                            val nextSlot = if (ioSlots == 1) 0 else (slot xor 1)
                            nextBatchTiles = upcomingTiles
                            nextPackJob = async(Dispatchers.Default) {
                                packBatch(upcomingTiles, nextSlot, upcomingRunBatch)
                            }
                        } else {
                            nextBatchTiles = null
                            nextPackJob = null
                        }

                        onProgress(
                            "$backendTag Waifu2x 処理中 (${idx + 1}/$totalTiles タイル)...",
                            0.26f + (idx.toFloat() / totalTiles.toFloat()) * 0.68f,
                        )

                        val shape = longArrayOf(curRunBatch.toLong(), 3L, tileSize.toLong(), tileSize.toLong())
                        var outH = 0
                        var outW = 0
                        OnnxTensor.createTensor(env, inputBuf, shape).use { inputTensor ->
                            val runStart = System.nanoTime()
                            ortSession.run(mapOf(inputName to inputTensor)).use { result ->
                                val runDur = System.nanoTime() - runStart
                                runTotalNs += runDur
                                progress.runMs = runTotalNs / 1_000_000L
                                if (batchIndex == 0) {
                                    firstTileRunNs = runDur
                                    progress.firstTileMs = runDur / 1_000_000L
                                }
                                progress.completedTiles = idx + curTiles.size
                                val outTensor = result[0] as OnnxTensor
                                val dims = outTensor.info.shape
                                outH = dims[dims.size - 2].toInt()
                                outW = dims[dims.size - 1].toInt()
                                val outStride = outH * outW * 3
                                val neededOut = outStride * curTiles.size
                                val blendWaitStart = System.nanoTime()
                                prevBlendJob?.await()
                                blendWaitNs += System.nanoTime() - blendWaitStart
                                progress.blendMs = blendWaitNs / 1_000_000L
                                prevBlendJob = null
                                val readStart = System.nanoTime()
                                if (outArr.size < neededOut) {
                                    outArr = FloatArray(neededOut)
                                }
                                val outBuf = outTensor.floatBuffer
                                outBuf.rewind()
                                outBuf.get(outArr, 0, neededOut)
                                readbackTotalNs += System.nanoTime() - readStart
                                progress.readbackMs = readbackTotalNs / 1_000_000L
                            }
                        }

                        val ohSnap = outH
                        val owSnap = outW
                        val arrSnap = outArr
                        prevBlendJob = async(Dispatchers.Default) {
                            blendCompletedBatch(arrSnap, ohSnap, owSnap, curTiles)
                        }

                        // Evict old decoded bands once no longer referenced by queued batches
                        if (fullBand == null && bandCache.size > 3) {
                            val minKeepHi = curTiles.first().hi - 1
                            val iter = bandCache.keys.iterator()
                            while (iter.hasNext()) {
                                if (iter.next() < minKeepHi) iter.remove()
                            }
                        }

                        idx = nextIdx
                        batchIndex += 1
                    }

                    val tailBlendStart = System.nanoTime()
                    prevBlendJob?.await()
                    prevBlendJob = null
                    currentStripBand?.let { bnd ->
                        flushStrip(currentStripHi, bnd)
                    }
                    pngChannel.close()
                    pngJob.join()
                    blendWaitNs += System.nanoTime() - tailBlendStart
                } catch (t: Throwable) {
                    nextPackJob?.cancel()
                    prevBlendJob?.cancel()
                    pngChannel.close(t)
                    pngJob.cancel()
                    throw t
                }

                val inferMs = System.currentTimeMillis() - inferStartMs
                checkCancel()
                onProgress("PNG画像を生成中...", 0.96f)
                val encodeStartMs = System.currentTimeMillis()
                val pngBytes = pngEncoder.finish()
                Waifu2xStripRunOutput(
                    pngBytes = pngBytes,
                    totalTiles = totalTiles,
                    inferMs = inferMs,
                    encodeMs = System.currentTimeMillis() - encodeStartMs,
                    firstTileMs = firstTileRunNs / 1_000_000L,
                    runMs = runTotalNs / 1_000_000L,
                    packMs = packWaitNs / 1_000_000L,
                    readbackMs = readbackTotalNs / 1_000_000L,
                    blendMs = blendWaitNs / 1_000_000L,
                )
            }
        } finally {
            if (prevPriority != null) {
                runCatching { Process.setThreadPriority(prevPriority) }
            }
        }
    }

    companion object {
        private const val TAG = "Waifu2xEngine"

        fun chooseTileSize(arch: String, gpuMax: Boolean = false): Int = when {
            arch == "cunet" -> if (gpuMax) 256 else 128
            gpuMax -> 208
            else -> 112
        }

        fun chooseOptimalTileSize(
            spec: Waifu2xModelSpec,
            w: Int,
            h: Int,
            gpuMax: Boolean = true,
            isVulkanGpu: Boolean = true,
            isFp16: Boolean = isVulkanGpu,
        ): Int {
            val tier = when {
                isVulkanGpu && isFp16 -> OnnxProviderTier.WEBGPU_VULKAN_FP16
                isVulkanGpu -> OnnxProviderTier.WEBGPU_VULKAN_MAX
                gpuMax -> OnnxProviderTier.NNAPI_GPU_STRICT
                else -> OnnxProviderTier.CPU_STANDARD
            }
            return Waifu2xTilePlanner.chooseOptimalOnnxTileSize(spec, w, h, tier, memory = null)
        }

        fun validateDimensions(w: Int, h: Int, scale: Int) {
            if (w <= 0 || h <= 0 || scale <= 0) {
                throw Waifu2xException("画像サイズが不正です（入力 ${w}×${h}）。")
            }
            val outW = w.toLong() * scale.toLong()
            val outH = h.toLong() * scale.toLong()
            if (outW <= 0L || outH <= 0L || outW > Int.MAX_VALUE.toLong() || outH > Int.MAX_VALUE.toLong()) {
                throw Waifu2xException("出力サイズが有効範囲を超えています（入力 ${w}×${h} → 出力 ${outW}×${outH}）。")
            }
        }

        fun probeImageHasAlpha(bytes: ByteArray): Boolean = probeLocalImageHasAlpha(bytes)

        fun buildAlphaBilinearX(inW: Int, outW: Int, scale: Int): Waifu2xAlphaBilinearX =
            buildLocalAlphaBilinearX(inW, outW)

        fun fillStripRowBytes(
            stripPixels: FloatArray,
            rowInStrip: Int,
            yW: Int,
            dstY: Int,
            rawRow: ByteArray,
            hasAlpha: Boolean,
            origPixels: IntArray,
            inW: Int,
            inH: Int,
            scale: Int,
            alphaX: Waifu2xAlphaBilinearX?,
            bandTop: Int = 0,
            bandH: Int = inH,
        ) {
            fillLocalStripRowBytes(
                rgbBuf = stripPixels,
                srcBase = rowInStrip * yW * 3,
                outW = yW,
                dstY = dstY,
                outH = inH * scale,
                rawRow = rawRow,
                hasAlpha = hasAlpha,
                origPixels = origPixels,
                inW = inW,
                inH = inH,
                alphaX = if (scale == 1) null else alphaX,
                bandTop = bandTop,
                bandH = bandH,
            )
        }

        fun createSeamConfig(
            w: Int,
            h: Int,
            scale: Int,
            offset: Int,
            tileSize: Int,
            blendSize: Int,
        ): Waifu2xSeamConfig {
            val inputOffset = ceil(offset.toDouble() / scale.toDouble()).toInt()
            val inputBlendSize = ceil(blendSize.toDouble() / scale.toDouble()).toInt()
            val inputTileStep = tileSize - (inputOffset * 2 + inputBlendSize)
            require(inputTileStep > 0) { "Invalid tile size: tile=$tileSize, step=$inputTileStep" }
            var hBlocks = 0
            var inputH = 0
            while (inputH < h + inputOffset * 2) {
                inputH = hBlocks * inputTileStep + tileSize
                hBlocks += 1
            }
            var wBlocks = 0
            var inputW = 0
            while (inputW < w + inputOffset * 2) {
                inputW = wBlocks * inputTileStep + tileSize
                wBlocks += 1
            }
            return Waifu2xSeamConfig(
                yW = w * scale,
                yH = h * scale,
                hBlocks = hBlocks,
                wBlocks = wBlocks,
                padLeft = inputOffset,
                padTop = inputOffset,
                inputTileStep = inputTileStep,
                outputTileStep = inputTileStep * scale,
                outTileSize = tileSize * scale - offset * 2,
            )
        }

        fun createBlendFilter(outTileSize: Int, blendSize: Int): FloatArray? =
            createLocalBlendFilter(outTileSize, blendSize)

        fun bleedTransparentRgbInPlace(pixels: IntArray, w: Int, h: Int): Boolean =
            bleedLocalTransparentRgbInPlace(pixels, w, h)

        fun bleedTransparentRgb(pixels: IntArray, w: Int, h: Int): Pair<IntArray, Boolean> {
            val out = pixels.copyOf()
            val hasAlpha = bleedTransparentRgbInPlace(out, w, h)
            return (if (hasAlpha) out else pixels) to hasAlpha
        }
    }
}

internal fun saveWaifu2xPngToDevice(context: Context, fileName: String, pngBytes: ByteArray, tree: Uri? = null) {
    saveLocalPngToDevice(context, fileName, pngBytes, tree)
}
