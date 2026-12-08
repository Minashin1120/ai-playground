// Local Waifu2x Super-Resolution & Denoising Engine (Android — ONNX Runtime + SeamBlending)
// Ported from nagadomi/nunif (MIT License, Copyright (C) 2019-2023 nagadomi).
// Inference runtime: ONNX Runtime Android (MIT License, Copyright (c) Microsoft Corporation).
package com.minashin1120.aiplayground.data

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.MediaStore
import kotlinx.coroutines.CancellationException
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.util.EnumSet
import java.util.Locale
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class Waifu2xException(message: String, cause: Throwable? = null) : IOException(message, cause)

class Waifu2xAlphaBilinearX(
    val x0: IntArray,
    val x1: IntArray,
    val fx: FloatArray,
)

/**
 * Low-memory row-streaming PNG encoder (RGB or RGBA, 8-bit, Sub filter + zlib deflate).
 * Avoids allocating a full-resolution Bitmap or ARGB pixel buffer for large upscaled images.
 */
class StreamingPngEncoder(
    private val width: Int,
    private val height: Int,
    private val hasAlpha: Boolean,
    compressionLevel: Int = 4,
) : Closeable {
    private val bpp = if (hasAlpha) 4 else 3
    private val rowBytes = width * bpp
    private val scanline = ByteArray(1 + rowBytes)
    private val out = ByteArrayOutputStream(
        max(4096L, min(width.toLong() * height.toLong() / 4L, 16L * 1024L * 1024L)).toInt(),
    )
    private val deflater = Deflater(compressionLevel)
    private val deflateBuf = ByteArray(65536)
    private val idatStage = ByteArrayOutputStream(IDAT_CHUNK_TARGET)
    private var finished = false
    private var closed = false

    init {
        out.write(PNG_SIGNATURE)
        val ihdr = ByteArray(13)
        putIntBE(ihdr, 0, width)
        putIntBE(ihdr, 4, height)
        ihdr[8] = 8
        ihdr[9] = if (hasAlpha) 6 else 2
        ihdr[10] = 0
        ihdr[11] = 0
        ihdr[12] = 0
        writeChunk(CHUNK_IHDR, ihdr, 0, ihdr.size)
    }

    fun writeRow(rawRow: ByteArray) {
        check(!finished && !closed) { "PNG encoder is already closed" }
        scanline[0] = 1 // Sub filter
        for (i in 0 until bpp) {
            scanline[1 + i] = rawRow[i]
        }
        for (i in bpp until rowBytes) {
            val cur = rawRow[i].toInt() and 0xFF
            val left = rawRow[i - bpp].toInt() and 0xFF
            scanline[1 + i] = (cur - left).toByte()
        }
        deflater.setInput(scanline, 0, scanline.size)
        while (!deflater.needsInput()) {
            val n = deflater.deflate(deflateBuf, 0, deflateBuf.size)
            if (n <= 0) break
            appendIdatBytes(deflateBuf, n)
        }
    }

    fun finish(): ByteArray {
        check(!finished && !closed) { "PNG encoder is already closed" }
        finished = true
        deflater.finish()
        while (!deflater.finished()) {
            val n = deflater.deflate(deflateBuf, 0, deflateBuf.size)
            if (n > 0) {
                appendIdatBytes(deflateBuf, n)
            } else if (deflater.finished()) {
                break
            }
        }
        flushIdatChunk()
        writeChunk(CHUNK_IEND, EMPTY_BYTES, 0, 0)
        close()
        return out.toByteArray()
    }

    override fun close() {
        if (!closed) {
            closed = true
            deflater.end()
        }
    }

    private fun appendIdatBytes(buf: ByteArray, len: Int) {
        idatStage.write(buf, 0, len)
        if (idatStage.size() >= IDAT_CHUNK_TARGET) {
            flushIdatChunk()
        }
    }

    private fun flushIdatChunk() {
        if (idatStage.size() == 0) return
        val bytes = idatStage.toByteArray()
        idatStage.reset()
        writeChunk(CHUNK_IDAT, bytes, 0, bytes.size)
    }

    private fun writeChunk(type: ByteArray, data: ByteArray, offset: Int, length: Int) {
        writeIntBE(out, length)
        out.write(type)
        if (length > 0) out.write(data, offset, length)
        val crc = CRC32()
        crc.update(type)
        if (length > 0) crc.update(data, offset, length)
        writeIntBE(out, crc.value.toInt())
    }

    private companion object {
        private const val IDAT_CHUNK_TARGET = 131072
        private val PNG_SIGNATURE = byteArrayOf(
            0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        )
        private val CHUNK_IHDR = byteArrayOf('I'.code.toByte(), 'H'.code.toByte(), 'D'.code.toByte(), 'R'.code.toByte())
        private val CHUNK_IDAT = byteArrayOf('I'.code.toByte(), 'D'.code.toByte(), 'A'.code.toByte(), 'T'.code.toByte())
        private val CHUNK_IEND = byteArrayOf('I'.code.toByte(), 'E'.code.toByte(), 'N'.code.toByte(), 'D'.code.toByte())
        private val EMPTY_BYTES = ByteArray(0)

        private fun putIntBE(dst: ByteArray, pos: Int, v: Int) {
            dst[pos] = ((v ushr 24) and 0xFF).toByte()
            dst[pos + 1] = ((v ushr 16) and 0xFF).toByte()
            dst[pos + 2] = ((v ushr 8) and 0xFF).toByte()
            dst[pos + 3] = (v and 0xFF).toByte()
        }

        private fun writeIntBE(stream: ByteArrayOutputStream, v: Int) {
            stream.write((v ushr 24) and 0xFF)
            stream.write((v ushr 16) and 0xFF)
            stream.write((v ushr 8) and 0xFF)
            stream.write(v and 0xFF)
        }
    }
}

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
    private enum class ProviderTier(val label: String, val isGpu: Boolean) {
        NNAPI_GPU_STRICT("GPU (NNAPI)", true),
        NNAPI_COMPAT("GPU/NPU (NNAPI)", true),
        CPU_MAX("CPU最大 (XNNPACK)", false),
        CPU_STANDARD("CPU (XNNPACK)", false),
    }

    private data class ActiveSession(
        val session: OrtSession,
        val tier: ProviderTier,
        val dynamicBatch: Boolean,
    )

    private var session: OrtSession? = null
    private var sessionKey: String? = null
    private var sessionTier: ProviderTier = ProviderTier.CPU_STANDARD
    private var sessionDynamicBatch: Boolean = false

    private fun createSessionForTier(modelFile: File, tier: ProviderTier): ActiveSession {
        val env = OrtEnvironment.getEnvironment()
        val allCores = max(1, Runtime.getRuntime().availableProcessors())
        val stdThreads = min(4, max(1, allCores / 2))
        val options = OrtSession.SessionOptions()
        try {
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            when (tier) {
                ProviderTier.NNAPI_GPU_STRICT -> {
                    options.setIntraOpNumThreads(allCores)
                    options.setInterOpNumThreads(max(2, allCores / 2))
                    options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL)
                    val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED)
                    } else {
                        EnumSet.of(NNAPIFlags.USE_FP16)
                    }
                    options.addNnapi(flags)
                    runCatching {
                        options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                    }
                }
                ProviderTier.NNAPI_COMPAT -> {
                    options.setIntraOpNumThreads(allCores)
                    options.setInterOpNumThreads(max(2, allCores / 2))
                    options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL)
                    options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                    runCatching {
                        options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                    }
                }
                ProviderTier.CPU_MAX -> {
                    options.setIntraOpNumThreads(allCores)
                    options.setInterOpNumThreads(max(2, allCores / 2))
                    options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL)
                    runCatching {
                        options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                    }
                }
                ProviderTier.CPU_STANDARD -> {
                    options.setIntraOpNumThreads(stdThreads)
                    runCatching {
                        options.addXnnpack(mapOf("intra_op_num_threads" to stdThreads.toString()))
                    }
                }
            }
            val created = env.createSession(modelFile.absolutePath, options)
            val inputName = created.inputNames.firstOrNull() ?: "x"
            val info = runCatching { created.inputInfo[inputName]?.info as? TensorInfo }.getOrNull()
            val dynamicBatch = info != null && info.shape.size == 4 && info.shape[0] <= 0L
            return ActiveSession(created, tier, dynamicBatch)
        } finally {
            runCatching { options.close() }
        }
    }

    @Synchronized
    private fun ensureSession(spec: Waifu2xModelSpec, modelFile: File, tiers: List<ProviderTier>): ActiveSession {
        val wantKey = "${spec.key}|${tiers.first().name}"
        val current = session
        if (current != null && sessionKey == wantKey && sessionTier in tiers) {
            return ActiveSession(current, sessionTier, sessionDynamicBatch)
        }
        close()
        var lastErr: Throwable? = null
        for (tier in tiers) {
            try {
                val active = createSessionForTier(modelFile, tier)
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
        sessionTier = ProviderTier.CPU_STANDARD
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

        // For very large inputs (> 16M px), decode per tile-row band via BitmapRegionDecoder to avoid full-image RAM spikes.
        val useRegion = w.toLong() * h.toLong() > REGION_DECODE_THRESHOLD_PIXELS
        val regionDecoder: BitmapRegionDecoder? = if (useRegion) createRegionDecoder(imageBytes) else null
        var fullOrigPixels: IntArray? = null
        var hasAlpha: Boolean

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

            // Build prioritized execution plans: GPU max mode tries NNAPI + large tiles + batching, then gracefully degrades.
            val tierPlans: List<List<ProviderTier>> = if (gpuMax) {
                listOf(
                    listOf(ProviderTier.NNAPI_GPU_STRICT, ProviderTier.NNAPI_COMPAT, ProviderTier.CPU_MAX),
                    listOf(ProviderTier.NNAPI_COMPAT, ProviderTier.CPU_MAX),
                    listOf(ProviderTier.CPU_MAX),
                )
            } else {
                listOf(listOf(ProviderTier.CPU_STANDARD))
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
            val triedTiers = mutableSetOf<ProviderTier>()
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
                        // Continue to smaller tile / batch=1 / next fallback tier.
                    }
                }
                if (active.tier == ProviderTier.CPU_STANDARD || active.tier == ProviderTier.CPU_MAX) {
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
        active: ActiveSession,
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

                // Obtain pixel array covering this tile row (and alpha lookup rows if region-decoded).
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
                    bandPixels = decodeRegionArgb(regionDecoder!!, w, bandTop, bandBottom)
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

                // Flush finalized rows of this tile strip directly to the streaming PNG encoder.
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

                // Shift overlap rows to the top of the strip for the next tile row.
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

    private fun createRegionDecoder(imageBytes: ByteArray): BitmapRegionDecoder? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            BitmapRegionDecoder.newInstance(imageBytes, 0, imageBytes.size)
        } else {
            @Suppress("DEPRECATION")
            BitmapRegionDecoder.newInstance(imageBytes, 0, imageBytes.size, false)
        }
    }.getOrNull()

    private fun decodeRegionArgb(decoder: BitmapRegionDecoder, width: Int, top: Int, bottom: Int): IntArray {
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val decoded = decoder.decodeRegion(Rect(0, top, width, bottom), opts)
            ?: throw Waifu2xException("画像の領域デコードに失敗しました。")
        val argbBmp = if (decoded.config == Bitmap.Config.ARGB_8888) {
            decoded
        } else {
            val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
            decoded.recycle()
            converted ?: throw Waifu2xException("画像の形式変換に失敗しました。")
        }
        val bandH = argbBmp.height
        val pixels = IntArray(width * bandH)
        try {
            argbBmp.getPixels(pixels, 0, width, 0, 0, width, bandH)
        } finally {
            if (!argbBmp.isRecycled) argbBmp.recycle()
        }
        return pixels
    }

    companion object {
        private const val REGION_DECODE_THRESHOLD_PIXELS = 16_777_216L

        fun chooseTileSize(arch: String, gpuMax: Boolean = false): Int = when {
            arch == "cunet" -> if (gpuMax) 256 else 128
            gpuMax -> 208 // (208 - 16) % 48 == 0 for SwinUNet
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

        /**
         * Fast header inspection to detect whether an encoded image may carry an alpha channel.
         * Used before region-band decoding so StreamingPngEncoder can pick RGB vs RGBA upfront.
         */
        fun probeImageHasAlpha(bytes: ByteArray): Boolean {
            if (bytes.size >= 2 && (bytes[0].toInt() and 0xFF) == 0xFF && (bytes[1].toInt() and 0xFF) == 0xD8) {
                return false // JPEG never has alpha
            }
            if (bytes.size >= 26 &&
                (bytes[0].toInt() and 0xFF) == 0x89 && bytes[1] == 0x50.toByte() &&
                bytes[2] == 0x4E.toByte() && bytes[3] == 0x47.toByte()
            ) {
                // PNG IHDR colorType is at byte offset 25 (4=gray+alpha, 6=RGBA)
                val colorType = bytes[25].toInt() and 0xFF
                if (colorType == 4 || colorType == 6) return true
                // Scan top-level chunks before IDAT for tRNS transparency chunk
                var pos = 8
                while (pos + 12 <= bytes.size) {
                    val len = ((bytes[pos].toInt() and 0xFF) shl 24) or
                        ((bytes[pos + 1].toInt() and 0xFF) shl 16) or
                        ((bytes[pos + 2].toInt() and 0xFF) shl 8) or
                        (bytes[pos + 3].toInt() and 0xFF)
                    if (len < 0) break
                    val t0 = bytes[pos + 4].toInt() and 0xFF
                    val t1 = bytes[pos + 5].toInt() and 0xFF
                    val t2 = bytes[pos + 6].toInt() and 0xFF
                    val t3 = bytes[pos + 7].toInt() and 0xFF
                    if (t0 == 't'.code && t1 == 'R'.code && t2 == 'N'.code && t3 == 'S'.code) return true
                    if (t0 == 'I'.code && t1 == 'D'.code && t2 == 'A'.code && t3 == 'T'.code) return false
                    val next = pos.toLong() + 12L + len.toLong()
                    if (next > bytes.size.toLong()) break
                    pos = next.toInt()
                }
                return false
            }
            if (bytes.size >= 21 &&
                bytes[0] == 'R'.code.toByte() && bytes[1] == 'I'.code.toByte() &&
                bytes[2] == 'F'.code.toByte() && bytes[3] == 'F'.code.toByte() &&
                bytes[8] == 'W'.code.toByte() && bytes[9] == 'E'.code.toByte() &&
                bytes[10] == 'B'.code.toByte() && bytes[11] == 'P'.code.toByte()
            ) {
                // WebP VP8X chunk carries alpha flag in bit 4 (0x10) of byte 20
                if (bytes[12] == 'V'.code.toByte() && bytes[13] == 'P'.code.toByte() &&
                    bytes[14] == '8'.code.toByte() && bytes[15] == 'X'.code.toByte()
                ) {
                    return (bytes[20].toInt() and 0x10) != 0
                }
                // VP8L (lossless) can carry alpha; VP8 (lossy) cannot
                return bytes[12] == 'V'.code.toByte() && bytes[13] == 'P'.code.toByte() &&
                    bytes[14] == '8'.code.toByte() && bytes[15] == 'L'.code.toByte()
            }
            return true
        }

        fun buildAlphaBilinearX(inW: Int, outW: Int, scale: Int): Waifu2xAlphaBilinearX {
            val x0 = IntArray(outW)
            val x1 = IntArray(outW)
            val fx = FloatArray(outW)
            val maxX = inW - 1
            val scaleF = scale.toFloat()
            for (x in 0 until outW) {
                val sx = ((x + 0.5f) / scaleF - 0.5f).coerceIn(0f, maxX.toFloat())
                val i0 = floor(sx).toInt()
                val i1 = if (i0 + 1 < inW) i0 + 1 else maxX
                x0[x] = i0
                x1[x] = i1
                fx[x] = sx - i0
            }
            return Waifu2xAlphaBilinearX(x0, x1, fx)
        }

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
            val srcBase = rowInStrip * yW * 3
            if (!hasAlpha) {
                for (x in 0 until yW) {
                    val s3 = srcBase + x * 3
                    val d3 = x * 3
                    rawRow[d3] = (stripPixels[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                    rawRow[d3 + 1] = (stripPixels[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                    rawRow[d3 + 2] = (stripPixels[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                }
                return
            }
            if (scale == 1 || alphaX == null) {
                val localY = (dstY - bandTop).coerceIn(0, bandH - 1)
                val aRow = localY * inW
                for (x in 0 until yW) {
                    val s3 = srcBase + x * 3
                    val d4 = x * 4
                    rawRow[d4] = (stripPixels[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                    rawRow[d4 + 1] = (stripPixels[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                    rawRow[d4 + 2] = (stripPixels[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                    rawRow[d4 + 3] = ((origPixels[aRow + x] ushr 24) and 0xFF).toByte()
                }
                return
            }
            val maxY = inH - 1
            val sy = ((dstY + 0.5f) / scale.toFloat() - 0.5f).coerceIn(0f, maxY.toFloat())
            val y0 = floor(sy).toInt()
            val y1 = if (y0 + 1 < inH) y0 + 1 else maxY
            val fy = sy - y0
            val localY0 = (y0 - bandTop).coerceIn(0, bandH - 1)
            val localY1 = (y1 - bandTop).coerceIn(0, bandH - 1)
            val row0 = localY0 * inW
            val row1 = localY1 * inW
            val ax0 = alphaX.x0
            val ax1 = alphaX.x1
            val afx = alphaX.fx
            for (x in 0 until yW) {
                val s3 = srcBase + x * 3
                val d4 = x * 4
                rawRow[d4] = (stripPixels[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                rawRow[d4 + 1] = (stripPixels[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                rawRow[d4 + 2] = (stripPixels[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                val ix0 = ax0[x]
                val ix1 = ax1[x]
                val f = afx[x]
                val a00 = (origPixels[row0 + ix0] ushr 24) and 0xFF
                val a10 = (origPixels[row0 + ix1] ushr 24) and 0xFF
                val a01 = (origPixels[row1 + ix0] ushr 24) and 0xFF
                val a11 = (origPixels[row1 + ix1] ushr 24) and 0xFF
                val top = a00 + (a10 - a00) * f
                val bot = a01 + (a11 - a01) * f
                rawRow[d4 + 3] = (top + (bot - top) * fy).roundToInt().coerceIn(0, 255).toByte()
            }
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

        fun createBlendFilter(outTileSize: Int, blendSize: Int): FloatArray? {
            if (blendSize <= 0) return null
            val filter = FloatArray(outTileSize * outTileSize)
            val denom = (blendSize + 1).toFloat()
            for (y in 0 until outTileSize) {
                val dy = min(y, outTileSize - 1 - y)
                val row = y * outTileSize
                for (x in 0 until outTileSize) {
                    val dx = min(x, outTileSize - 1 - x)
                    val d = min(dy, dx)
                    filter[row + x] = if (d < blendSize) (d + 1).toFloat() / denom else 1f
                }
            }
            return filter
        }

        fun bleedTransparentRgbInPlace(pixels: IntArray, w: Int, h: Int): Boolean {
            var hasAlpha = false
            for (argb in pixels) {
                if (((argb ushr 24) and 0xFF) < 255) {
                    hasAlpha = true
                    break
                }
            }
            if (!hasAlpha) return false
            var mask = BooleanArray(w * h) { ((pixels[it] ushr 24) and 0xFF) > 0 }
            repeat(4) {
                val next = mask.copyOf()
                var changed = false
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val idx = row + x
                        if (mask[idx]) continue
                        var r = 0
                        var g = 0
                        var b = 0
                        var cnt = 0
                        if (x > 0 && mask[idx - 1]) {
                            val p = pixels[idx - 1]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (x + 1 < w && mask[idx + 1]) {
                            val p = pixels[idx + 1]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (y > 0 && mask[idx - w]) {
                            val p = pixels[idx - w]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (y + 1 < h && mask[idx + w]) {
                            val p = pixels[idx + w]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (cnt > 0) {
                            val a = pixels[idx] and (0xFF shl 24)
                            pixels[idx] = a or ((r / cnt) shl 16) or ((g / cnt) shl 8) or (b / cnt)
                            next[idx] = true
                            changed = true
                        }
                    }
                }
                mask = next
                if (!changed) return true
            }
            return true
        }

        fun bleedTransparentRgb(pixels: IntArray, w: Int, h: Int): Pair<IntArray, Boolean> {
            val out = pixels.copyOf()
            val hasAlpha = bleedTransparentRgbInPlace(out, w, h)
            return (if (hasAlpha) out else pixels) to hasAlpha
        }
    }
}

internal fun saveWaifu2xPngToDevice(context: Context, fileName: String, pngBytes: ByteArray, tree: Uri? = null) {
    val resolver = context.contentResolver
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/$IMAGE_SPLIT_SAVE_FOLDER")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val target = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("端末に保存できません。")
        try {
            resolver.openOutputStream(target)?.use { it.write(pngBytes) }
                ?: throw IOException("保存先を開けません。")
            resolver.update(target, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            runCatching { resolver.delete(target, null, null) }
            throw e
        }
    } else {
        val folder = tree ?: throw IOException("保存先のフォルダーが選択されていません。")
        val parent = DocumentsContract.buildDocumentUriUsingTree(folder, DocumentsContract.getTreeDocumentId(folder))
        val target = DocumentsContract.createDocument(resolver, parent, "image/png", fileName)
            ?: throw IOException("端末に保存できません。")
        resolver.openOutputStream(target)?.use { it.write(pngBytes) }
            ?: throw IOException("保存先を開けません。")
    }
}
