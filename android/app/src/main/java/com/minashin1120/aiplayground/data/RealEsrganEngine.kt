// Local Real-ESRGAN Super-Resolution Engine (Android — ONNX Runtime + SeamBlending)
// Real-ESRGAN: BSD-3-Clause License, Copyright (c) 2021, Xintao Wang.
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
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

class RealEsrganException(message: String, cause: Throwable? = null) : IOException(message, cause)

data class RealEsrganTileConfig(
    val yW: Int,
    val yH: Int,
    val hBlocks: Int,
    val wBlocks: Int,
    val padLeft: Int,
    val padTop: Int,
    val inputCrop: Int,
    val outputCrop: Int,
    val blendSize: Int,
    val inputTileStep: Int,
    val outputTileStep: Int,
    val outTileSize: Int,
)

data class RealEsrganResult(
    val pngBytes: ByteArray,
    val inputWidth: Int,
    val inputHeight: Int,
    val width: Int,
    val height: Int,
    val elapsedMs: Long,
    val spec: RealEsrganModelSpec,
    val backendLabel: String = "CPU (XNNPACK)",
)

class RealEsrganEngine(
    private val modelStore: RealEsrganModelStore,
) {
    private var session: OrtSession? = null
    private var sessionKey: String? = null
    private var sessionTier: OnnxProviderTier = OnnxProviderTier.CPU_STANDARD
    private var sessionDynamicBatch: Boolean = false

    @Synchronized
    private fun ensureSession(
        spec: RealEsrganModelSpec,
        modelFile: File,
        tiers: List<OnnxProviderTier>,
    ): LocalOnnxSession {
        val wantKey = "${spec.key}|${tiers.first().name}"
        val current = session
        if (current != null && sessionKey == wantKey && sessionTier in tiers) {
            return LocalOnnxSession(current, sessionTier, sessionDynamicBatch)
        }
        close()
        var lastErr: Throwable? = null
        for (tier in tiers) {
            try {
                val active = createLocalOnnxSession(modelFile, tier, primaryInputFallback = "input")
                session = active.session
                sessionKey = wantKey
                sessionTier = active.tier
                sessionDynamicBatch = active.dynamicBatch
                return active
            } catch (t: Throwable) {
                lastErr = t
            }
        }
        throw RealEsrganException("Real-ESRGAN 推論セッションを初期化できませんでした。", lastErr)
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        sessionKey = null
        sessionTier = OnnxProviderTier.CPU_STANDARD
        sessionDynamicBatch = false
    }

    suspend fun upscale(
        imageBytes: ByteArray,
        options: RealEsrganOptions = RealEsrganOptions(),
        checkCancel: () -> Unit = {},
        onProgress: suspend (label: String, progress: Float) -> Unit = { _, _ -> },
    ): RealEsrganResult {
        val startMs = System.currentTimeMillis()
        checkCancel()
        val norm = RealEsrganCatalog.normalizeOptions(options)
        val spec = RealEsrganCatalog.resolve(norm)
        val outScale = RealEsrganCatalog.effectiveScale(norm)
        val gpuMax = norm.computeMode == RealEsrganCatalog.COMPUTE_GPU_MAX

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, bounds)
        var w = bounds.outWidth
        var h = bounds.outHeight
        if (w <= 0 || h <= 0) {
            val probeBmp = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                ?: throw RealEsrganException("画像をデコードできませんでした。")
            w = probeBmp.width
            h = probeBmp.height
            probeBmp.recycle()
        }
        validateDimensions(w, h, max(spec.netScale, outScale))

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
        checkCancel()

        val useRegion = w.toLong() * h.toLong() > LOCAL_REGION_DECODE_THRESHOLD_PIXELS
        val regionDecoder: BitmapRegionDecoder? = if (useRegion) createLocalRegionDecoder(imageBytes) else null
        var fullOrigPixels: IntArray? = null
        val hasAlpha: Boolean

        try {
            if (regionDecoder != null) {
                hasAlpha = probeLocalImageHasAlpha(imageBytes)
            } else {
                val decoded = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                    ?: throw RealEsrganException("画像をデコードできませんでした。")
                val source = if (decoded.config == Bitmap.Config.ARGB_8888) {
                    decoded
                } else {
                    val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
                    decoded.recycle()
                    converted ?: throw RealEsrganException("画像の形式変換に失敗しました。")
                }
                val pixels = IntArray(w * h)
                try {
                    source.getPixels(pixels, 0, w, 0, 0, w, h)
                } finally {
                    if (!source.isRecycled) source.recycle()
                }
                hasAlpha = bleedLocalTransparentRgbInPlace(pixels, w, h)
                fullOrigPixels = pixels
            }

            val tierPlans: List<List<OnnxProviderTier>> = if (gpuMax) {
                listOf(
                    listOf(OnnxProviderTier.WEBGPU_VULKAN_MAX, OnnxProviderTier.WEBGPU_VULKAN_COMPAT, OnnxProviderTier.NNAPI_GPU_STRICT, OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.WEBGPU_VULKAN_COMPAT, OnnxProviderTier.NNAPI_GPU_STRICT, OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.NNAPI_GPU_STRICT, OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.CPU_MAX),
                )
            } else {
                listOf(listOf(OnnxProviderTier.CPU_STANDARD))
            }

            val tileCandidates: List<Pair<Int, Int>> = if (gpuMax) {
                val bigTile = chooseTileSize(spec.archTier, gpuMax = true)
                val midTile = when (spec.archTier) {
                    "compact" -> 192
                    else -> 160
                }
                val stdTile = chooseTileSize(spec.archTier, gpuMax = false)
                val maxBatch = if (spec.archTier == "compact") 4 else 2
                listOf(bigTile to maxBatch, bigTile to 1, midTile to 1, 128 to 1, stdTile to 1).distinct()
            } else {
                listOf(chooseTileSize(spec.archTier, gpuMax = false) to 1)
            }

            var lastFailure: Throwable? = null
            val triedTiers = mutableSetOf<OnnxProviderTier>()
            for (tierIdx in tierPlans.indices) {
                checkCancel()
                val tiers = tierPlans[tierIdx].filter { it !in triedTiers }
                if (tiers.isEmpty()) continue
                onProgress(
                    if (gpuMax && tierIdx == 0) "GPU (NNAPI) 推論エンジンを初期化中..." else "Real-ESRGAN 推論エンジンを初期化中...",
                    0.24f,
                )
                val active = ensureSession(spec, modelFile, tiers)
                triedTiers += active.tier
                val effectiveTiles = if (active.tier.isGpu) {
                    tileCandidates
                } else {
                    listOf(chooseTileSize(spec.archTier, gpuMax = false) to 1)
                }

                for ((tileSize, requestedBatch) in effectiveTiles) {
                    checkCancel()
                    val batchLimit = if (active.dynamicBatch && active.tier.isGpu) requestedBatch else 1
                    try {
                        val pngBytes = runStripInference(
                            active = active,
                            spec = spec,
                            outScale = outScale,
                            denoiseStrength = norm.denoise,
                            w = w,
                            h = h,
                            hasAlpha = hasAlpha,
                            fullOrigPixels = fullOrigPixels,
                            regionDecoder = regionDecoder,
                            tileSize = tileSize,
                            maxBatch = batchLimit,
                            checkCancel = checkCancel,
                            onProgress = onProgress,
                        )
                        return RealEsrganResult(
                            pngBytes = pngBytes,
                            inputWidth = w,
                            inputHeight = h,
                            width = w * outScale,
                            height = h * outScale,
                            elapsedMs = System.currentTimeMillis() - startMs,
                            spec = spec,
                            backendLabel = active.tier.label,
                        )
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        lastFailure = t
                    }
                }
                if (active.tier == OnnxProviderTier.CPU_STANDARD || active.tier == OnnxProviderTier.CPU_MAX) {
                    break
                }
            }
            if (lastFailure is OutOfMemoryError) throw lastFailure
            throw RealEsrganException(
                lastFailure?.message ?: "Real-ESRGAN 推論に失敗しました。",
                lastFailure,
            )
        } finally {
            runCatching { regionDecoder?.recycle() }
        }
    }

    private suspend fun runStripInference(
        active: LocalOnnxSession,
        spec: RealEsrganModelSpec,
        outScale: Int,
        denoiseStrength: Float,
        w: Int,
        h: Int,
        hasAlpha: Boolean,
        fullOrigPixels: IntArray?,
        regionDecoder: BitmapRegionDecoder?,
        tileSize: Int,
        maxBatch: Int,
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): ByteArray {
        val ortSession = active.session
        val inputNames = ortSession.inputNames.toList()
        val inputName = inputNames.firstOrNull { !it.contains("denoise", ignoreCase = true) }
            ?: inputNames.firstOrNull()
            ?: "input"
        val denoiseInputName = if (spec.supportsDenoise) {
            inputNames.firstOrNull { it.contains("denoise", ignoreCase = true) }
        } else {
            null
        }
        val env = OrtEnvironment.getEnvironment()

        val cfg = createTileConfig(w, h, spec.netScale, tileSize, INPUT_CROP, INPUT_BLEND)
        val blendFilter = createLocalBlendFilter(cfg.outTileSize, cfg.blendSize)

        val outW = w * outScale
        val outH = h * outScale
        val needsResample = outW != cfg.yW || outH != cfg.yH
        val resampler = if (needsResample) StreamingRowResampler(cfg.yW, cfg.yH, outW, outH) else null

        val stripH = cfg.outTileSize
        val overlapH = max(0, cfg.outTileSize - cfg.outputTileStep)
        val stripPixels = FloatArray(stripH * cfg.yW * 3)
        val stripWeights = if (blendFilter != null) FloatArray(stripH * cfg.yW) else null
        val tilePlane = tileSize * tileSize
        val tileFloats = tilePlane * 3
        var tensorInput = FloatArray(tileFloats * maxBatch)
        var outData = FloatArray(0)

        val bpp = if (hasAlpha) 4 else 3
        val rawRow = ByteArray(outW * bpp)
        val alphaX = if (hasAlpha && (outW != w || outH != h)) buildLocalAlphaBilinearX(w, outW) else null

        val totalTiles = cfg.hBlocks * cfg.wBlocks
        var doneTiles = 0
        val backendTag = active.tier.label

        return StreamingPngEncoder(outW, outH, hasAlpha).use { pngEncoder ->
            for (hi in 0 until cfg.hBlocks) {
                val inTop = hi * cfg.inputTileStep
                val outTop = hi * cfg.outputTileStep
                if (outTop >= cfg.yH) break

                val isLastBlock = (hi == cfg.hBlocks - 1) || ((hi + 1) * cfg.outputTileStep >= cfg.yH)
                val flushRows = if (isLastBlock) (cfg.yH - outTop) else min(cfg.outputTileStep, cfg.yH - outTop)

                val bandPixels: IntArray
                val bandTop: Int
                val bandH: Int
                if (fullOrigPixels != null) {
                    bandPixels = fullOrigPixels
                    bandTop = 0
                    bandH = h
                } else {
                    val bleedMargin = if (hasAlpha) 4 else 0
                    val tileMinY = (inTop - cfg.padTop).coerceIn(0, h - 1)
                    val tileMaxY = (inTop + tileSize - 1 - cfg.padTop).coerceIn(0, h - 1)
                    val alphaMargin = if (needsResample) 16 else 2
                    val alphaMinY = if (hasAlpha) max(0, (outTop / spec.netScale) - alphaMargin) else tileMinY
                    val alphaMaxY = if (hasAlpha) min(h - 1, ((outTop + flushRows) / spec.netScale) + alphaMargin) else tileMaxY
                    bandTop = max(0, min(tileMinY, alphaMinY) - bleedMargin)
                    val bandBottom = min(h, max(tileMaxY, alphaMaxY) + 1 + bleedMargin)
                    bandH = max(1, bandBottom - bandTop)
                    bandPixels = decodeLocalRegionArgb(regionDecoder!!, w, bandTop, bandBottom)
                    if (hasAlpha) {
                        bleedLocalTransparentRgbInPlace(bandPixels, w, bandH)
                    }
                }

                var wi = 0
                while (wi < cfg.wBlocks) {
                    checkCancel()
                    val curBatch = min(maxBatch, cfg.wBlocks - wi)
                    val neededIn = curBatch * tileFloats
                    if (tensorInput.size != neededIn) tensorInput = FloatArray(neededIn)

                    onProgress(
                        "$backendTag Real-ESRGAN 処理中 (${doneTiles + 1}/$totalTiles タイル)...",
                        0.26f + (doneTiles.toFloat() / totalTiles.toFloat()) * 0.68f,
                    )

                    for (bi in 0 until curBatch) {
                        val inLeft = (wi + bi) * cfg.inputTileStep
                        val batchBase = bi * tileFloats
                        for (ty in 0 until tileSize) {
                            val sy = (inTop + ty - cfg.padTop).coerceIn(0, h - 1)
                            val localY = (sy - bandTop).coerceIn(0, bandH - 1)
                            val srcRow = localY * w
                            val dstRow = ty * tileSize
                            for (tx in 0 until tileSize) {
                                val sx = (inLeft + tx - cfg.padLeft).coerceIn(0, w - 1)
                                val argb = bandPixels[srcRow + sx]
                                val tIdx = dstRow + tx
                                tensorInput[batchBase + tIdx] = ((argb ushr 16) and 0xFF) / 255f
                                tensorInput[batchBase + tilePlane + tIdx] = ((argb ushr 8) and 0xFF) / 255f
                                tensorInput[batchBase + 2 * tilePlane + tIdx] = (argb and 0xFF) / 255f
                            }
                        }
                    }

                    val shape = longArrayOf(curBatch.toLong(), 3L, tileSize.toLong(), tileSize.toLong())
                    val dnBuf = if (denoiseInputName != null) FloatArray(curBatch) { denoiseStrength } else null
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorInput), shape).use { inputTensor ->
                        val denoiseTensor = if (denoiseInputName != null && dnBuf != null) {
                            OnnxTensor.createTensor(env, FloatBuffer.wrap(dnBuf), longArrayOf(curBatch.toLong()))
                        } else {
                            null
                        }
                        try {
                            val feeds = if (denoiseInputName != null && denoiseTensor != null) {
                                mapOf(inputName to inputTensor, denoiseInputName to denoiseTensor)
                            } else {
                                mapOf(inputName to inputTensor)
                            }
                            ortSession.run(feeds).use { result ->
                                val outTensor = result[0] as OnnxTensor
                                val dims = outTensor.info.shape
                                val rawH = dims[dims.size - 2].toInt()
                                val rawW = dims[dims.size - 1].toInt()
                                val outPlane = rawH * rawW
                                val outStride = outPlane * 3
                                val neededOut = outStride * curBatch
                                if (outData.size != neededOut) outData = FloatArray(neededOut)
                                val outBuf = outTensor.floatBuffer
                                outBuf.rewind()
                                outBuf.get(outData)

                                val cropY = min(cfg.outputCrop, max(0, rawH - 1))
                                val cropX = min(cfg.outputCrop, max(0, rawW - 1))
                                val usableH = max(0, rawH - cropY * 2)
                                val usableW = max(0, rawW - cropX * 2)
                                val yMax = min(min(usableH, stripH), cfg.yH - outTop)
                                for (bi in 0 until curBatch) {
                                    val outLeft = (wi + bi) * cfg.outputTileStep
                                    val xMax = min(usableW, cfg.yW - outLeft)
                                    val bOff = bi * outStride
                                    for (oy in 0 until yMax) {
                                        val dstRow = oy * cfg.yW
                                        val srcRow = (oy + cropY) * rawW + cropX
                                        for (ox in 0 until xMax) {
                                            val dstX = outLeft + ox
                                            val dstIdx = dstRow + dstX
                                            val dst3 = dstIdx * 3
                                            val sIdx = srcRow + ox
                                            val r = outData[bOff + sIdx].coerceIn(0f, 1f)
                                            val g = outData[bOff + outPlane + sIdx].coerceIn(0f, 1f)
                                            val b = outData[bOff + 2 * outPlane + sIdx].coerceIn(0f, 1f)

                                            if (blendFilter != null && stripWeights != null) {
                                                val fw = blendFilter[oy * cfg.outTileSize + ox]
                                                val oldW = stripWeights[dstIdx]
                                                val nextW = oldW + fw
                                                val prevRatio = oldW / nextW
                                                val curRatio = 1f - prevRatio
                                                stripPixels[dst3] = stripPixels[dst3] * prevRatio + r * curRatio
                                                stripPixels[dst3 + 1] = stripPixels[dst3 + 1] * prevRatio + g * curRatio
                                                stripPixels[dst3 + 2] = stripPixels[dst3 + 2] * prevRatio + b * curRatio
                                                stripWeights[dstIdx] = nextW
                                            } else {
                                                stripPixels[dst3] = r
                                                stripPixels[dst3 + 1] = g
                                                stripPixels[dst3 + 2] = b
                                            }
                                        }
                                    }
                                }
                            }
                        } finally {
                            runCatching { denoiseTensor?.close() }
                        }
                    }

                    doneTiles += curBatch
                    wi += curBatch
                }

                for (sy in 0 until flushRows) {
                    checkCancel()
                    val netY = outTop + sy
                    val rowOff = sy * cfg.yW * 3
                    if (resampler != null) {
                        resampler.pushRow(netY, stripPixels, rowOff) { dstY, resampledRgb ->
                            fillLocalStripRowBytes(
                                rgbBuf = resampledRgb,
                                srcBase = 0,
                                outW = outW,
                                dstY = dstY,
                                outH = outH,
                                rawRow = rawRow,
                                hasAlpha = hasAlpha,
                                origPixels = bandPixels,
                                inW = w,
                                inH = h,
                                alphaX = alphaX,
                                bandTop = bandTop,
                                bandH = bandH,
                            )
                            pngEncoder.writeRow(rawRow)
                        }
                    } else {
                        fillLocalStripRowBytes(
                            rgbBuf = stripPixels,
                            srcBase = rowOff,
                            outW = outW,
                            dstY = netY,
                            outH = outH,
                            rawRow = rawRow,
                            hasAlpha = hasAlpha,
                            origPixels = bandPixels,
                            inW = w,
                            inH = h,
                            alphaX = alphaX,
                            bandTop = bandTop,
                            bandH = bandH,
                        )
                        pngEncoder.writeRow(rawRow)
                    }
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

            checkCancel()
            onProgress("PNG画像を生成中...", 0.96f)
            pngEncoder.finish()
        }
    }

    companion object {
        const val INPUT_CROP = 12
        const val INPUT_BLEND = 4

        fun chooseTileSize(archTier: String, gpuMax: Boolean = false): Int = when (archTier) {
            "compact" -> if (gpuMax) 256 else 128
            "medium" -> if (gpuMax) 192 else 128
            else -> if (gpuMax) 192 else 96
        }

        fun validateDimensions(w: Int, h: Int, scale: Int) {
            if (w <= 0 || h <= 0 || scale <= 0) {
                throw RealEsrganException("画像サイズが不正です（入力 ${w}×${h}）。")
            }
            val outW = w.toLong() * scale.toLong()
            val outH = h.toLong() * scale.toLong()
            if (outW <= 0L || outH <= 0L || outW > Int.MAX_VALUE.toLong() || outH > Int.MAX_VALUE.toLong()) {
                throw RealEsrganException("出力サイズが有効範囲を超えています（入力 ${w}×${h} → 出力 ${outW}×${outH}）。")
            }
        }

        fun createTileConfig(
            w: Int,
            h: Int,
            netScale: Int,
            tileSize: Int,
            inputCrop: Int = INPUT_CROP,
            inputBlend: Int = INPUT_BLEND,
        ): RealEsrganTileConfig {
            val inputTileStep = tileSize - (inputCrop * 2 + inputBlend)
            require(inputTileStep > 0) { "Invalid tile size: tile=$tileSize, step=$inputTileStep" }
            var hBlocks = 0
            var coveredH = 0
            while (coveredH < h + inputCrop * 2) {
                coveredH = hBlocks * inputTileStep + tileSize
                hBlocks += 1
            }
            var wBlocks = 0
            var coveredW = 0
            while (coveredW < w + inputCrop * 2) {
                coveredW = wBlocks * inputTileStep + tileSize
                wBlocks += 1
            }
            return RealEsrganTileConfig(
                yW = w * netScale,
                yH = h * netScale,
                hBlocks = hBlocks,
                wBlocks = wBlocks,
                padLeft = inputCrop,
                padTop = inputCrop,
                inputCrop = inputCrop,
                outputCrop = inputCrop * netScale,
                blendSize = inputBlend * netScale,
                inputTileStep = inputTileStep,
                outputTileStep = inputTileStep * netScale,
                outTileSize = (tileSize - inputCrop * 2) * netScale,
            )
        }
    }
}

internal fun saveRealEsrganPngToDevice(context: Context, fileName: String, pngBytes: ByteArray, tree: Uri? = null) {
    saveLocalPngToDevice(context, fileName, pngBytes, tree)
}
