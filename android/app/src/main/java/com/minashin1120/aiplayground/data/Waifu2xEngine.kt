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
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.util.Locale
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
    val backendLabel: String = "CPU (XNNPACK)",
)

class Waifu2xEngine(
    private val modelStore: Waifu2xModelStore,
) {
    private var session: OrtSession? = null
    private var sessionKey: String? = null
    private var sessionTier: OnnxProviderTier = OnnxProviderTier.CPU_STANDARD
    private var sessionDynamicBatch: Boolean = false

    @Synchronized
    private fun ensureSession(spec: Waifu2xModelSpec, modelFile: File, tiers: List<OnnxProviderTier>): LocalOnnxSession {
        val wantKey = "${spec.key}|${tiers.first().name}"
        val current = session
        if (current != null && sessionKey == wantKey && sessionTier in tiers) {
            return LocalOnnxSession(current, sessionTier, sessionDynamicBatch)
        }
        close()
        var lastErr: Throwable? = null
        for (tier in tiers) {
            try {
                val active = createLocalOnnxSession(modelFile, tier, primaryInputFallback = "x")
                session = active.session
                sessionKey = wantKey
                sessionTier = active.tier
                sessionDynamicBatch = active.dynamicBatch
                return active
            } catch (t: Throwable) {
                lastErr = t
            }
        }
        throw Waifu2xException("Waifu2x 推論セッションを初期化できませんでした。", lastErr)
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
        options: Waifu2xOptions = Waifu2xOptions(),
        checkCancel: () -> Unit = {},
        onProgress: suspend (label: String, progress: Float) -> Unit = { _, _ -> },
    ): Waifu2xResult {
        val startMs = System.currentTimeMillis()
        checkCancel()
        val norm = Waifu2xCatalog.normalizeOptions(options)
        val spec = Waifu2xCatalog.resolve(norm)
        val gpuMax = norm.computeMode == Waifu2xCatalog.COMPUTE_GPU_MAX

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

            val tierPlans: List<List<OnnxProviderTier>> = if (gpuMax) {
                listOf(
                    listOf(OnnxProviderTier.NNAPI_GPU_STRICT, OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.NNAPI_COMPAT, OnnxProviderTier.CPU_MAX),
                    listOf(OnnxProviderTier.CPU_MAX),
                )
            } else {
                listOf(listOf(OnnxProviderTier.CPU_STANDARD))
            }

            val tileCandidates: List<Pair<Int, Int>> = if (gpuMax) {
                val bigTile = chooseTileSize(spec.arch, gpuMax = true)
                val midTile = if (spec.arch == "cunet") 192 else 160
                val stdTile = chooseTileSize(spec.arch, gpuMax = false)
                val maxBatch = if (spec.arch == "cunet") 4 else 2
                listOf(bigTile to maxBatch, bigTile to 1, midTile to 1, stdTile to 1).distinct()
            } else {
                listOf(chooseTileSize(spec.arch, gpuMax = false) to 1)
            }

            var lastFailure: Throwable? = null
            val triedTiers = mutableSetOf<OnnxProviderTier>()
            for (tierIdx in tierPlans.indices) {
                checkCancel()
                val tiers = tierPlans[tierIdx].filter { it !in triedTiers }
                if (tiers.isEmpty()) continue
                onProgress(
                    if (gpuMax && tierIdx == 0) "GPU (NNAPI) 推論エンジンを初期化中..." else "Waifu2x 推論エンジンを初期化中...",
                    0.24f,
                )
                val active = ensureSession(spec, modelFile, tiers)
                triedTiers += active.tier
                val effectiveTiles = if (active.tier.isGpu) tileCandidates else listOf(chooseTileSize(spec.arch, gpuMax = false) to 1)

                for ((tileSize, requestedBatch) in effectiveTiles) {
                    checkCancel()
                    val batchLimit = if (active.dynamicBatch && active.tier.isGpu) requestedBatch else 1
                    try {
                        val pngBytes = runStripInference(
                            active = active,
                            spec = spec,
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
                        return Waifu2xResult(
                            pngBytes = pngBytes,
                            inputWidth = w,
                            inputHeight = h,
                            width = w * spec.scale,
                            height = h * spec.scale,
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
            throw Waifu2xException(
                lastFailure?.message ?: "Waifu2x 推論に失敗しました。",
                lastFailure,
            )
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
        checkCancel: () -> Unit,
        onProgress: suspend (label: String, progress: Float) -> Unit,
    ): ByteArray {
        val ortSession = active.session
        val inputName = ortSession.inputNames.firstOrNull() ?: "x"
        val env = OrtEnvironment.getEnvironment()

        val cfg = createSeamConfig(w, h, spec.scale, spec.offset, tileSize, spec.blendSize)
        val blendFilter = createBlendFilter(cfg.outTileSize, spec.blendSize)

        val stripH = cfg.outTileSize
        val overlapH = max(0, cfg.outTileSize - cfg.outputTileStep)
        val stripPixels = FloatArray(stripH * cfg.yW * 3)
        val stripWeights = if (blendFilter != null) FloatArray(stripH * cfg.yW) else null
        val tilePlane = tileSize * tileSize
        val tileFloats = tilePlane * 3
        var tensorInput = FloatArray(tileFloats * maxBatch)
        var outData = FloatArray(0)

        val bpp = if (hasAlpha) 4 else 3
        val rawRow = ByteArray(cfg.yW * bpp)
        val alphaX = if (hasAlpha && spec.scale > 1) buildAlphaBilinearX(w, cfg.yW, spec.scale) else null

        val totalTiles = cfg.hBlocks * cfg.wBlocks
        var doneTiles = 0
        val backendTag = active.tier.label

        return StreamingPngEncoder(cfg.yW, cfg.yH, hasAlpha).use { pngEncoder ->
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
                    val alphaMinY = if (hasAlpha) max(0, (outTop / spec.scale) - 1) else tileMinY
                    val alphaMaxY = if (hasAlpha) min(h - 1, ((outTop + flushRows) / spec.scale) + 1) else tileMaxY
                    bandTop = max(0, min(tileMinY, alphaMinY) - bleedMargin)
                    val bandBottom = min(h, max(tileMaxY, alphaMaxY) + 1 + bleedMargin)
                    bandH = max(1, bandBottom - bandTop)
                    bandPixels = decodeLocalRegionArgb(regionDecoder!!, w, bandTop, bandBottom)
                    if (hasAlpha) {
                        bleedTransparentRgbInPlace(bandPixels, w, bandH)
                    }
                }

                var wi = 0
                while (wi < cfg.wBlocks) {
                    checkCancel()
                    val curBatch = min(maxBatch, cfg.wBlocks - wi)
                    val neededIn = curBatch * tileFloats
                    if (tensorInput.size != neededIn) tensorInput = FloatArray(neededIn)

                    onProgress(
                        "$backendTag Waifu2x 処理中 (${doneTiles + 1}/$totalTiles タイル)...",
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
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorInput), shape).use { inputTensor ->
                        ortSession.run(mapOf(inputName to inputTensor)).use { result ->
                            val outTensor = result[0] as OnnxTensor
                            val dims = outTensor.info.shape
                            val oh = dims[dims.size - 2].toInt()
                            val ow = dims[dims.size - 1].toInt()
                            val outPlane = oh * ow
                            val outStride = outPlane * 3
                            val neededOut = outStride * curBatch
                            if (outData.size != neededOut) outData = FloatArray(neededOut)
                            val outBuf = outTensor.floatBuffer
                            outBuf.rewind()
                            outBuf.get(outData)

                            val yMax = min(min(oh, stripH), cfg.yH - outTop)
                            for (bi in 0 until curBatch) {
                                val outLeft = (wi + bi) * cfg.outputTileStep
                                val xMax = min(ow, cfg.yW - outLeft)
                                val bOff = bi * outStride
                                for (oy in 0 until yMax) {
                                    val dstRow = oy * cfg.yW
                                    val srcRow = oy * ow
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
                    }

                    doneTiles += curBatch
                    wi += curBatch
                }

                for (sy in 0 until flushRows) {
                    checkCancel()
                    fillStripRowBytes(
                        stripPixels = stripPixels,
                        rowInStrip = sy,
                        yW = cfg.yW,
                        dstY = outTop + sy,
                        rawRow = rawRow,
                        hasAlpha = hasAlpha,
                        origPixels = bandPixels,
                        inW = w,
                        inH = h,
                        scale = spec.scale,
                        alphaX = alphaX,
                        bandTop = bandTop,
                        bandH = bandH,
                    )
                    pngEncoder.writeRow(rawRow)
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
        fun chooseTileSize(arch: String, gpuMax: Boolean = false): Int = when {
            arch == "cunet" -> if (gpuMax) 256 else 128
            gpuMax -> 208
            else -> 112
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
