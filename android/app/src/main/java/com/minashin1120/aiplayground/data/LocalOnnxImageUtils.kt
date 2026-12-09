// Shared On-Device ONNX Image Processing Primitives (Android)
// Used by Waifu2xEngine, RealEsrganEngine, and AnimeDenoiser.
package com.minashin1120.aiplayground.data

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
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.util.EnumSet
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

class Waifu2xAlphaBilinearX(
    val x0: IntArray,
    val x1: IntArray,
    val fx: FloatArray,
)

internal enum class OnnxProviderTier(val label: String, val isGpu: Boolean) {
    NNAPI_GPU_STRICT("GPU (NNAPI)", true),
    NNAPI_COMPAT("GPU/NPU (NNAPI)", true),
    CPU_MAX("CPU最大 (XNNPACK)", false),
    CPU_STANDARD("CPU (XNNPACK)", false),
}

internal data class LocalOnnxSession(
    val session: OrtSession,
    val tier: OnnxProviderTier,
    val dynamicBatch: Boolean,
)

internal const val LOCAL_REGION_DECODE_THRESHOLD_PIXELS = 16_777_216L

internal fun createLocalOnnxSession(
    modelFile: File,
    tier: OnnxProviderTier,
    primaryInputFallback: String = "input",
): LocalOnnxSession {
    val env = OrtEnvironment.getEnvironment()
    val allCores = max(1, Runtime.getRuntime().availableProcessors())
    val stdThreads = min(4, max(1, allCores / 2))
    val options = OrtSession.SessionOptions()
    try {
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        when (tier) {
            OnnxProviderTier.NNAPI_GPU_STRICT -> {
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
            OnnxProviderTier.NNAPI_COMPAT -> {
                options.setIntraOpNumThreads(allCores)
                options.setInterOpNumThreads(max(2, allCores / 2))
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL)
                options.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                }
            }
            OnnxProviderTier.CPU_MAX -> {
                options.setIntraOpNumThreads(allCores)
                options.setInterOpNumThreads(max(2, allCores / 2))
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL)
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to allCores.toString()))
                }
            }
            OnnxProviderTier.CPU_STANDARD -> {
                options.setIntraOpNumThreads(stdThreads)
                runCatching {
                    options.addXnnpack(mapOf("intra_op_num_threads" to stdThreads.toString()))
                }
            }
        }
        val created = env.createSession(modelFile.absolutePath, options)
        val inputName = created.inputNames.firstOrNull { !it.contains("denoise", ignoreCase = true) }
            ?: created.inputNames.firstOrNull()
            ?: primaryInputFallback
        val info = runCatching { created.inputInfo[inputName]?.info as? TensorInfo }.getOrNull()
        val dynamicBatch = info != null && info.shape.size == 4 && info.shape[0] <= 0L
        return LocalOnnxSession(created, tier, dynamicBatch)
    } finally {
        runCatching { options.close() }
    }
}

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

/**
 * Separable streaming Lanczos-3 row resampler (RGB Float32 [0,1]).
 * Buffers only the vertical filter support window of horizontally resized rows (O(dstW) RAM).
 */
class StreamingRowResampler(
    private val srcW: Int,
    private val srcH: Int,
    private val dstW: Int,
    private val dstH: Int,
) {
    private class FilterTable(
        val starts: IntArray,
        val counts: IntArray,
        val weights: Array<FloatArray>,
    )

    private val hTable = buildLanczosTable(srcW, dstW)
    private val vTable = buildLanczosTable(srcH, dstH)
    private val bufferedRows = HashMap<Int, FloatArray>()
    private val outRowBuf = FloatArray(dstW * 3)
    var emittedCount: Int = 0
        private set

    fun pushRow(
        srcY: Int,
        srcFloatRgb: FloatArray,
        srcRowOffset: Int,
        onOutRow: (dstY: Int, rgbRow: FloatArray) -> Unit,
    ) {
        bufferedRows[srcY] = resampleHorizontal(srcFloatRgb, srcRowOffset)
        while (emittedCount < dstH) {
            val top = vTable.starts[emittedCount]
            val count = vTable.counts[emittedCount]
            val bottom = top + count - 1
            if (bottom > srcY) break
            val weights = vTable.weights[emittedCount]
            outRowBuf.fill(0f)
            for (i in 0 until count) {
                val w = weights[i]
                val rRow = bufferedRows[top + i] ?: continue
                for (j in outRowBuf.indices) {
                    outRowBuf[j] += rRow[j] * w
                }
            }
            for (j in outRowBuf.indices) {
                outRowBuf[j] = outRowBuf[j].coerceIn(0f, 1f)
            }
            onOutRow(emittedCount, outRowBuf)
            emittedCount += 1
        }
        val keepFrom = if (emittedCount < dstH) vTable.starts[emittedCount] else srcH
        val iter = bufferedRows.keys.iterator()
        while (iter.hasNext()) {
            if (iter.next() < keepFrom) iter.remove()
        }
    }

    private fun resampleHorizontal(srcFloatRgb: FloatArray, srcRowOffset: Int): FloatArray {
        val row = FloatArray(dstW * 3)
        for (dx in 0 until dstW) {
            val left = hTable.starts[dx]
            val count = hTable.counts[dx]
            val weights = hTable.weights[dx]
            var r = 0f
            var g = 0f
            var b = 0f
            for (i in 0 until count) {
                val w = weights[i]
                val s3 = srcRowOffset + (left + i) * 3
                r += srcFloatRgb[s3] * w
                g += srcFloatRgb[s3 + 1] * w
                b += srcFloatRgb[s3 + 2] * w
            }
            val d3 = dx * 3
            row[d3] = r
            row[d3 + 1] = g
            row[d3 + 2] = b
        }
        return row
    }

    private companion object {
        private fun lanczos3(x: Double): Double {
            val ax = abs(x)
            if (ax < 1e-7) return 1.0
            if (ax >= 3.0) return 0.0
            val pix = PI * ax
            val pix3 = pix / 3.0
            return (sin(pix) / pix) * (sin(pix3) / pix3)
        }

        private fun buildLanczosTable(srcLen: Int, dstLen: Int): FilterTable {
            val ratio = srcLen.toDouble() / dstLen.toDouble()
            val filterScale = if (ratio > 1.0) ratio else 1.0
            val support = 3.0 * filterScale
            val starts = IntArray(dstLen)
            val counts = IntArray(dstLen)
            val weights = Array(dstLen) { FloatArray(0) }
            for (d in 0 until dstLen) {
                val center = (d + 0.5) * ratio - 0.5
                var left = floor(center - support).toInt()
                var right = ceil(center + support).toInt()
                if (left < 0) left = 0
                if (right >= srcLen) right = srcLen - 1
                if (right < left) right = left
                val count = right - left + 1
                val w = FloatArray(count)
                var sum = 0.0
                for (i in 0 until count) {
                    val v = lanczos3(((left + i) - center) / filterScale)
                    w[i] = v.toFloat()
                    sum += v
                }
                if (abs(sum) > 1e-8) {
                    val inv = (1.0 / sum).toFloat()
                    for (i in 0 until count) w[i] *= inv
                } else {
                    w[0] = 1f
                }
                starts[d] = left
                counts[d] = count
                weights[d] = w
            }
            return FilterTable(starts, counts, weights)
        }
    }
}

internal fun createLocalRegionDecoder(imageBytes: ByteArray): BitmapRegionDecoder? = runCatching {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        BitmapRegionDecoder.newInstance(imageBytes, 0, imageBytes.size)
    } else {
        @Suppress("DEPRECATION")
        BitmapRegionDecoder.newInstance(imageBytes, 0, imageBytes.size, false)
    }
}.getOrNull()

internal fun decodeLocalRegionArgb(decoder: BitmapRegionDecoder, width: Int, top: Int, bottom: Int): IntArray {
    val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
    val decoded = decoder.decodeRegion(Rect(0, top, width, bottom), opts)
        ?: throw IOException("画像の領域デコードに失敗しました。")
    val argbBmp = if (decoded.config == Bitmap.Config.ARGB_8888) {
        decoded
    } else {
        val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
        decoded.recycle()
        converted ?: throw IOException("画像の形式変換に失敗しました。")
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

internal fun probeLocalImageHasAlpha(bytes: ByteArray): Boolean {
    if (bytes.size >= 2 && (bytes[0].toInt() and 0xFF) == 0xFF && (bytes[1].toInt() and 0xFF) == 0xD8) {
        return false
    }
    if (bytes.size >= 26 &&
        (bytes[0].toInt() and 0xFF) == 0x89 && bytes[1] == 0x50.toByte() &&
        bytes[2] == 0x4E.toByte() && bytes[3] == 0x47.toByte()
    ) {
        val colorType = bytes[25].toInt() and 0xFF
        if (colorType == 4 || colorType == 6) return true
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
        if (bytes[12] == 'V'.code.toByte() && bytes[13] == 'P'.code.toByte() &&
            bytes[14] == '8'.code.toByte() && bytes[15] == 'X'.code.toByte()
        ) {
            return (bytes[20].toInt() and 0x10) != 0
        }
        return bytes[12] == 'V'.code.toByte() && bytes[13] == 'P'.code.toByte() &&
            bytes[14] == '8'.code.toByte() && bytes[15] == 'L'.code.toByte()
    }
    return true
}

internal fun buildLocalAlphaBilinearX(inW: Int, outW: Int): Waifu2xAlphaBilinearX {
    val x0 = IntArray(outW)
    val x1 = IntArray(outW)
    val fx = FloatArray(outW)
    val maxX = inW - 1
    val ratio = inW.toFloat() / outW.toFloat()
    for (x in 0 until outW) {
        val sx = ((x + 0.5f) * ratio - 0.5f).coerceIn(0f, maxX.toFloat())
        val i0 = floor(sx).toInt()
        val i1 = if (i0 + 1 < inW) i0 + 1 else maxX
        x0[x] = i0
        x1[x] = i1
        fx[x] = sx - i0
    }
    return Waifu2xAlphaBilinearX(x0, x1, fx)
}

internal fun fillLocalStripRowBytes(
    rgbBuf: FloatArray,
    srcBase: Int,
    outW: Int,
    dstY: Int,
    outH: Int,
    rawRow: ByteArray,
    hasAlpha: Boolean,
    origPixels: IntArray,
    inW: Int,
    inH: Int,
    alphaX: Waifu2xAlphaBilinearX?,
    bandTop: Int = 0,
    bandH: Int = inH,
) {
    if (!hasAlpha) {
        for (x in 0 until outW) {
            val s3 = srcBase + x * 3
            val d3 = x * 3
            rawRow[d3] = (rgbBuf[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            rawRow[d3 + 1] = (rgbBuf[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            rawRow[d3 + 2] = (rgbBuf[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
        }
        return
    }
    if ((outW == inW && outH == inH) || alphaX == null) {
        val localY = (dstY - bandTop).coerceIn(0, bandH - 1)
        val aRow = localY * inW
        for (x in 0 until outW) {
            val s3 = srcBase + x * 3
            val d4 = x * 4
            rawRow[d4] = (rgbBuf[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            rawRow[d4 + 1] = (rgbBuf[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            rawRow[d4 + 2] = (rgbBuf[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            rawRow[d4 + 3] = ((origPixels[aRow + x] ushr 24) and 0xFF).toByte()
        }
        return
    }
    val maxY = inH - 1
    val sy = ((dstY + 0.5f) * (inH.toFloat() / outH.toFloat()) - 0.5f).coerceIn(0f, maxY.toFloat())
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
    for (x in 0 until outW) {
        val s3 = srcBase + x * 3
        val d4 = x * 4
        rawRow[d4] = (rgbBuf[s3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
        rawRow[d4 + 1] = (rgbBuf[s3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
        rawRow[d4 + 2] = (rgbBuf[s3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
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

internal fun createLocalBlendFilter(outTileSize: Int, blendSize: Int): FloatArray? {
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

internal fun bleedLocalTransparentRgbInPlace(pixels: IntArray, w: Int, h: Int): Boolean {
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

internal fun saveLocalPngToDevice(context: Context, fileName: String, pngBytes: ByteArray, tree: Uri? = null) {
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
