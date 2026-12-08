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
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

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
            ?: throw IOException("画像をデコードできませんでした。")
        val source = if (decoded.config == Bitmap.Config.ARGB_8888) {
            decoded
        } else {
            val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
            decoded.recycle()
            converted ?: throw IOException("画像の形式変換に失敗しました。")
        }

        val w = source.width
        val h = source.height
        try {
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
            onProgress("Waifu2x 推論エンジンを初期化中...", 0.24f)
            val ortSession = ensureSession(spec, modelFile)
            val inputName = ortSession.inputNames.firstOrNull() ?: "x"
            val env = OrtEnvironment.getEnvironment()

            val origPixels = IntArray(w * h)
            source.getPixels(origPixels, 0, w, 0, 0, w, h)
            val (srcPixels, hasAlpha) = bleedTransparentRgb(origPixels, w, h)

            val tileSize = chooseTileSize(spec.arch)
            val cfg = createSeamConfig(w, h, spec.scale, spec.offset, tileSize, spec.blendSize)
            val blendFilter = createBlendFilter(cfg.outTileSize, spec.blendSize)

            val outPixels = FloatArray(cfg.yW * cfg.yH * 3)
            val outWeights = if (blendFilter != null) FloatArray(cfg.yW * cfg.yH) else null
            val tilePlane = tileSize * tileSize
            val tensorInput = FloatArray(tilePlane * 3)
            val shape = longArrayOf(1L, 3L, tileSize.toLong(), tileSize.toLong())

            val totalTiles = cfg.hBlocks * cfg.wBlocks
            var doneTiles = 0

            for (hi in 0 until cfg.hBlocks) {
                val inTop = hi * cfg.inputTileStep
                val outTop = hi * cfg.outputTileStep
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
                            val argb = srcPixels[srcRow + sx]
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
                            val outData = FloatArray(outPlane * 3)
                            val outBuf = outTensor.floatBuffer
                            outBuf.rewind()
                            outBuf.get(outData)

                            val yMax = min(oh, cfg.yH - outTop)
                            val xMax = min(ow, cfg.yW - outLeft)
                            for (oy in 0 until yMax) {
                                val dstY = outTop + oy
                                val dstRow = dstY * cfg.yW
                                val srcRow = oy * ow
                                for (ox in 0 until xMax) {
                                    val dstX = outLeft + ox
                                    val dstIdx = dstRow + dstX
                                    val dst3 = dstIdx * 3
                                    val sIdx = srcRow + ox
                                    val r = outData[sIdx].coerceIn(0f, 1f)
                                    val g = outData[outPlane + sIdx].coerceIn(0f, 1f)
                                    val b = outData[2 * outPlane + sIdx].coerceIn(0f, 1f)

                                    if (blendFilter != null && outWeights != null) {
                                        val fw = blendFilter[oy * cfg.outTileSize + ox]
                                        val oldW = outWeights[dstIdx]
                                        val nextW = oldW + fw
                                        val prevRatio = oldW / nextW
                                        val curRatio = 1f - prevRatio
                                        outPixels[dst3] = outPixels[dst3] * prevRatio + r * curRatio
                                        outPixels[dst3 + 1] = outPixels[dst3 + 1] * prevRatio + g * curRatio
                                        outPixels[dst3 + 2] = outPixels[dst3 + 2] * prevRatio + b * curRatio
                                        outWeights[dstIdx] = nextW
                                    } else {
                                        outPixels[dst3] = r
                                        outPixels[dst3 + 1] = g
                                        outPixels[dst3 + 2] = b
                                    }
                                }
                            }
                        }
                    }
                }
            }

            checkCancel()
            onProgress("PNG画像を生成中...", 0.96f)
            val scaledAlpha: IntArray? = if (hasAlpha && spec.scale > 1) {
                val scaledSrc = Bitmap.createScaledBitmap(source, cfg.yW, cfg.yH, true)
                val arr = IntArray(cfg.yW * cfg.yH)
                try {
                    scaledSrc.getPixels(arr, 0, cfg.yW, 0, 0, cfg.yW, cfg.yH)
                } finally {
                    if (scaledSrc !== source) scaledSrc.recycle()
                }
                arr
            } else {
                null
            }

            val finalArgb = IntArray(cfg.yW * cfg.yH)
            for (i in finalArgb.indices) {
                val a = when {
                    !hasAlpha -> (0xFF shl 24)
                    spec.scale == 1 -> (origPixels[i] and (0xFF shl 24))
                    else -> ((scaledAlpha?.get(i) ?: -1) and (0xFF shl 24))
                }
                val p3 = i * 3
                val r = (outPixels[p3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                val g = (outPixels[p3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                val b = (outPixels[p3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255)
                finalArgb[i] = a or (r shl 16) or (g shl 8) or b
            }

            val outBitmap = Bitmap.createBitmap(cfg.yW, cfg.yH, Bitmap.Config.ARGB_8888)
            val pngBytes = try {
                outBitmap.setPixels(finalArgb, 0, cfg.yW, 0, 0, cfg.yW, cfg.yH)
                ByteArrayOutputStream().use { out ->
                    outBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                    out.toByteArray()
                }
            } finally {
                outBitmap.recycle()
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
        } finally {
            source.recycle()
        }
    }

    companion object {
        private const val MIN_SIDE = 16
        private const val MAX_OUTPUT_SIDE = 16384
        private const val MAX_OUTPUT_PIXELS = 33_554_432L

        fun chooseTileSize(arch: String): Int = if (arch == "cunet") 128 else 112

        fun validateDimensions(w: Int, h: Int, scale: Int) {
            val outW = w.toLong() * scale.toLong()
            val outH = h.toLong() * scale.toLong()
            if (min(w, h) < MIN_SIDE || max(outW, outH) > MAX_OUTPUT_SIDE || outW * outH > MAX_OUTPUT_PIXELS) {
                throw IOException(
                    "出力サイズが上限を超えます（入力 ${w}×${h} → 出力 ${outW}×${outH}。単辺16384px・合計3355万画素以内にしてください）。",
                )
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

        fun bleedTransparentRgb(pixels: IntArray, w: Int, h: Int): Pair<IntArray, Boolean> {
            var hasAlpha = false
            for (argb in pixels) {
                if (((argb ushr 24) and 0xFF) < 255) {
                    hasAlpha = true
                    break
                }
            }
            if (!hasAlpha) return pixels to false
            val out = pixels.copyOf()
            var mask = BooleanArray(w * h) { ((out[it] ushr 24) and 0xFF) > 0 }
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
                            val p = out[idx - 1]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (x + 1 < w && mask[idx + 1]) {
                            val p = out[idx + 1]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (y > 0 && mask[idx - w]) {
                            val p = out[idx - w]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (y + 1 < h && mask[idx + w]) {
                            val p = out[idx + w]; r += (p ushr 16) and 0xFF; g += (p ushr 8) and 0xFF; b += p and 0xFF; cnt++
                        }
                        if (cnt > 0) {
                            val a = out[idx] and (0xFF shl 24)
                            out[idx] = a or ((r / cnt) shl 16) or ((g / cnt) shl 8) or (b / cnt)
                            next[idx] = true
                            changed = true
                        }
                    }
                }
                mask = next
                if (!changed) return out to true
            }
            return out to true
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
