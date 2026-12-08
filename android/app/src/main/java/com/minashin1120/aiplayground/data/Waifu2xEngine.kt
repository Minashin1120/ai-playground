// Local Waifu2x Super-Resolution & Denoising Engine (Android — ONNX Runtime + SeamBlending)
// Ported from nagadomi/nunif (MIT License, Copyright (C) 2019-2023 nagadomi).
// Inference runtime: ONNX Runtime Android (MIT License, Copyright (c) Microsoft Corporation).
package com.minashin1120.aiplayground.data

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.MediaStore
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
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
)

class Waifu2xEngine(
    private val modelStore: Waifu2xModelStore,
) {
    private var session: OrtSession? = null
    private var sessionKey: String? = null

    @Synchronized
    private fun ensureSession(spec: Waifu2xModelSpec, modelFile: File): OrtSession {
        val current = session
        if (current != null && sessionKey == spec.key) return current
        close()
        val env = OrtEnvironment.getEnvironment()
        val threads = min(4, max(1, Runtime.getRuntime().availableProcessors() / 2))
        val options = OrtSession.SessionOptions()
        try {
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setIntraOpNumThreads(threads)
            runCatching {
                options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
            }
            val created = env.createSession(modelFile.absolutePath, options)
            session = created
            sessionKey = spec.key
            return created
        } finally {
            runCatching { options.close() }
        }
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        sessionKey = null
    }

    suspend fun upscale(
        imageBytes: ByteArray,
        options: Waifu2xOptions = Waifu2xOptions(),
        checkCancel: () -> Unit = {},
        onProgress: suspend (label: String, progress: Float) -> Unit = { _, _ -> },
    ): Waifu2xResult {
        val startMs = System.currentTimeMillis()
        checkCancel()
        val spec = Waifu2xCatalog.resolve(options)

        val decoded = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            ?: throw Waifu2xException("画像をデコードできませんでした。")
        val source = if (decoded.config == Bitmap.Config.ARGB_8888) {
            decoded
        } else {
            val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
            decoded.recycle()
            converted ?: throw Waifu2xException("画像の形式変換に失敗しました。")
        }

        val w = source.width
        val h = source.height
        val origPixels: IntArray
        try {
            validateDimensions(w, h, spec.scale)
            origPixels = IntArray(w * h)
            source.getPixels(origPixels, 0, w, 0, 0, w, h)
        } finally {
            if (!source.isRecycled) source.recycle()
        }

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
        onProgress("Waifu2x 推論エンジンを初期化中...", 0.24f)
        val ortSession = ensureSession(spec, modelFile)
        val inputName = ortSession.inputNames.firstOrNull() ?: "x"
        val env = OrtEnvironment.getEnvironment()

        // Bleed RGB into transparent pixels in-place; alpha channel bytes in origPixels remain untouched.
        val hasAlpha = bleedTransparentRgbInPlace(origPixels, w, h)

        val tileSize = chooseTileSize(spec.arch)
        val cfg = createSeamConfig(w, h, spec.scale, spec.offset, tileSize, spec.blendSize)
        val blendFilter = createBlendFilter(cfg.outTileSize, spec.blendSize)

        val stripH = cfg.outTileSize
        val overlapH = max(0, cfg.outTileSize - cfg.outputTileStep)
        val stripPixels = FloatArray(stripH * cfg.yW * 3)
        val stripWeights = if (blendFilter != null) FloatArray(stripH * cfg.yW) else null
        val tilePlane = tileSize * tileSize
        val tensorInput = FloatArray(tilePlane * 3)
        val shape = longArrayOf(1L, 3L, tileSize.toLong(), tileSize.toLong())
        var outData = FloatArray(0)

        val bpp = if (hasAlpha) 4 else 3
        val rawRow = ByteArray(cfg.yW * bpp)
        val alphaX = if (hasAlpha && spec.scale > 1) buildAlphaBilinearX(w, cfg.yW, spec.scale) else null

        val totalTiles = cfg.hBlocks * cfg.wBlocks
        var doneTiles = 0

        val pngBytes = StreamingPngEncoder(cfg.yW, cfg.yH, hasAlpha).use { pngEncoder ->
            for (hi in 0 until cfg.hBlocks) {
                val inTop = hi * cfg.inputTileStep
                val outTop = hi * cfg.outputTileStep
                if (outTop >= cfg.yH) break

                for (wi in 0 until cfg.wBlocks) {
                    checkCancel()
                    doneTiles += 1
                    onProgress(
                        "Waifu2x 処理中 ($doneTiles/$totalTiles タイル)...",
                        0.26f + ((doneTiles - 1).toFloat() / totalTiles.toFloat()) * 0.68f,
                    )
                    val inLeft = wi * cfg.inputTileStep
                    val outLeft = wi * cfg.outputTileStep

                    for (ty in 0 until tileSize) {
                        val sy = (inTop + ty - cfg.padTop).coerceIn(0, h - 1)
                        val srcRow = sy * w
                        val dstRow = ty * tileSize
                        for (tx in 0 until tileSize) {
                            val sx = (inLeft + tx - cfg.padLeft).coerceIn(0, w - 1)
                            val argb = origPixels[srcRow + sx]
                            val tIdx = dstRow + tx
                            tensorInput[tIdx] = ((argb ushr 16) and 0xFF) / 255f
                            tensorInput[tilePlane + tIdx] = ((argb ushr 8) and 0xFF) / 255f
                            tensorInput[2 * tilePlane + tIdx] = (argb and 0xFF) / 255f
                        }
                    }

                    OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorInput), shape).use { inputTensor ->
                        ortSession.run(mapOf(inputName to inputTensor)).use { result ->
                            val outTensor = result[0] as OnnxTensor
                            val dims = outTensor.info.shape
                            val oh = dims[dims.size - 2].toInt()
                            val ow = dims[dims.size - 1].toInt()
                            val outPlane = oh * ow
                            val needed = outPlane * 3
                            if (outData.size != needed) outData = FloatArray(needed)
                            val outBuf = outTensor.floatBuffer
                            outBuf.rewind()
                            outBuf.get(outData)

                            val yMax = min(min(oh, stripH), cfg.yH - outTop)
                            val xMax = min(ow, cfg.yW - outLeft)
                            for (oy in 0 until yMax) {
                                val dstRow = oy * cfg.yW
                                val srcRow = oy * ow
                                for (ox in 0 until xMax) {
                                    val dstX = outLeft + ox
                                    val dstIdx = dstRow + dstX
                                    val dst3 = dstIdx * 3
                                    val sIdx = srcRow + ox
                                    val r = outData[sIdx].coerceIn(0f, 1f)
                                    val g = outData[outPlane + sIdx].coerceIn(0f, 1f)
                                    val b = outData[2 * outPlane + sIdx].coerceIn(0f, 1f)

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

                // Flush finalized rows of this tile strip directly to the streaming PNG encoder.
                val isLastBlock = (hi == cfg.hBlocks - 1) || ((hi + 1) * cfg.outputTileStep >= cfg.yH)
                val flushRows = if (isLastBlock) (cfg.yH - outTop) else min(cfg.outputTileStep, cfg.yH - outTop)
                for (sy in 0 until flushRows) {
                    checkCancel()
                    fillStripRowBytes(
                        stripPixels = stripPixels,
                        rowInStrip = sy,
                        yW = cfg.yW,
                        dstY = outTop + sy,
                        rawRow = rawRow,
                        hasAlpha = hasAlpha,
                        origPixels = origPixels,
                        inW = w,
                        inH = h,
                        scale = spec.scale,
                        alphaX = alphaX,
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

        return Waifu2xResult(
            pngBytes = pngBytes,
            inputWidth = w,
            inputHeight = h,
            width = cfg.yW,
            height = cfg.yH,
            elapsedMs = System.currentTimeMillis() - startMs,
            spec = spec,
        )
    }

    companion object {
        private const val MIN_SIDE = 16

        fun chooseTileSize(arch: String): Int = if (arch == "cunet") 128 else 112

        fun validateDimensions(w: Int, h: Int, scale: Int) {
            if (w <= 0 || h <= 0 || scale <= 0) {
                throw Waifu2xException("画像サイズが不正です（入力 ${w}×${h}）。")
            }
            if (min(w, h) < MIN_SIDE) {
                throw Waifu2xException(
                    "画像サイズが小さすぎます（入力 ${w}×${h}。最小 ${MIN_SIDE}×${MIN_SIDE}px 以上にしてください）。",
                )
            }
            val outW = w.toLong() * scale.toLong()
            val outH = h.toLong() * scale.toLong()
            if (outW <= 0L || outH <= 0L || outW > Int.MAX_VALUE.toLong() || outH > Int.MAX_VALUE.toLong()) {
                throw Waifu2xException("出力サイズが有効範囲を超えています（入力 ${w}×${h} → 出力 ${outW}×${outH}）。")
            }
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
                val aRow = dstY * inW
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
            val row0 = y0 * inW
            val row1 = y1 * inW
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
