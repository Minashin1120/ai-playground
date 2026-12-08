/*
 * Local Anime Image Denoiser (Android — ONNX Runtime + L0 Smoothing)
 *
 * Pipeline adapted from:
 * - gpt-anime-denoise (https://github.com/CXP-2024/gpt-anime-denoise) — MIT License, Copyright (c) 2026 CXP-2024
 * - GPT-anime-denoise-web (https://github.com/hhxki/GPT-anime-denoise-web) — MIT License, Copyright (c) 2026 CXP-2024
 *
 * Super-resolution model:
 * - Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License, Copyright (c) 2021, Xintao Wang
 *
 * Inference runtime:
 * - ONNX Runtime Android — MIT License, Copyright (c) Microsoft Corporation
 */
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
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal data class AnimeDenoiseResult(
    val pngBytes: ByteArray,
    val width: Int,
    val height: Int,
    val elapsedMs: Long,
    val usedCachedSr: Boolean,
)

internal class AnimeDenoiser(
    private val modelStore: AnimeDenoiseModelStore,
) {
    private var session: OrtSession? = null
    private var sessionPath: String? = null
    private var srCacheKey: String? = null
    private var srCacheRgb: FloatArray? = null

    @Synchronized
    private fun ensureSession(modelFile: File): OrtSession {
        val current = session
        if (current != null && sessionPath == modelFile.absolutePath) return current
        closeSessionOnly()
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
            sessionPath = modelFile.absolutePath
            return created
        } finally {
            runCatching { options.close() }
        }
    }

    @Synchronized
    private fun closeSessionOnly() {
        runCatching { session?.close() }
        session = null
        sessionPath = null
    }

    @Synchronized
    fun clearIntermediateCache() {
        srCacheKey = null
        srCacheRgb = null
    }

    @Synchronized
    fun close() {
        clearIntermediateCache()
        closeSessionOnly()
    }

    suspend fun denoise(
        imageBytes: ByteArray,
        serverBaseUrl: String?,
        downscale: Float = DEFAULT_DOWNSCALE,
        l0Lambda: Float = DEFAULT_L0_LAMBDA,
        checkCancel: () -> Unit = {},
        onProgress: suspend (label: String, progress: Float) -> Unit = { _, _ -> },
    ): AnimeDenoiseResult {
        val startMs = System.currentTimeMillis()
        checkCancel()
        val down = downscale.coerceIn(0.4f, 1.0f)
        val lam = l0Lambda.coerceIn(0f, 0.01f)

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
            validateDimensions(w, h)
            val cacheKey = "${sha256Bytes(imageBytes)}:${(down * 1000).roundToInt()}"
            val cachedRgb = synchronized(this) {
                if (srCacheKey == cacheKey) srCacheRgb?.copyOf() else null
            }

            var rgb: FloatArray
            val usedCachedSr: Boolean
            if (cachedRgb != null) {
                rgb = cachedRgb
                usedCachedSr = true
                onProgress("超解像キャッシュを使用中...", 0.78f)
            } else {
                usedCachedSr = false
                onProgress("モデルを確認中...", 0.03f)
                val modelFile = modelStore.ensureModel(serverBaseUrl) { prog ->
                    checkCancel()
                    val mb = String.format(Locale.US, "%.1f", prog.downloadedBytes / (1024.0 * 1024.0))
                    val totalMb = prog.totalBytes?.let { String.format(Locale.US, "%.1f", it / (1024.0 * 1024.0)) } ?: "17.1"
                    val frac = prog.totalBytes?.takeIf { it > 0L }?.let {
                        (prog.downloadedBytes.toFloat() / it.toFloat()).coerceIn(0f, 1f)
                    } ?: 0.5f
                    onProgress("初回モデルを取得中 ($mb / $totalMb MB)...", 0.04f + frac * 0.16f)
                }
                checkCancel()
                onProgress("推論エンジンを初期化中...", 0.22f)
                val ortSession = ensureSession(modelFile)
                val inputName = ortSession.inputNames.firstOrNull() ?: "input"
                val env = OrtEnvironment.getEnvironment()

                clearIntermediateCache()
                val sw = max(1, (w * down).roundToInt())
                val sh = max(1, (h * down).roundToInt())
                val small = Bitmap.createScaledBitmap(source, sw, sh, true)
                val smallPixels = IntArray(sw * sh)
                try {
                    small.getPixels(smallPixels, 0, sw, 0, 0, sw, sh)
                } finally {
                    if (small !== source) small.recycle()
                }

                rgb = FloatArray(w * h * 3)
                val tile = TILE_SIZE
                val halo = TILE_HALO
                val totalTiles = ((sw + tile - 1) / tile) * ((sh + tile - 1) / tile)
                var doneTiles = 0

                var y = 0
                while (y < sh) {
                    var x = 0
                    while (x < sw) {
                        checkCancel()
                        doneTiles += 1
                        onProgress(
                            "超解像中 ($doneTiles/$totalTiles)...",
                            0.24f + ((doneTiles - 1).toFloat() / totalTiles.toFloat()) * 0.54f,
                        )
                        val x0 = max(0, x - halo)
                        val y0 = max(0, y - halo)
                        val x1 = min(sw, x + tile + halo)
                        val y1 = min(sh, y + tile + halo)
                        val tw = x1 - x0
                        val th = y1 - y0
                        val plane = tw * th
                        val tensorInput = FloatArray(plane * 3)
                        for (j in 0 until th) {
                            val srcRow = (j + y0) * sw + x0
                            val dstRow = j * tw
                            for (i in 0 until tw) {
                                val argb = smallPixels[srcRow + i]
                                val idx = dstRow + i
                                tensorInput[idx] = ((argb ushr 16) and 0xFF) / 255f
                                tensorInput[plane + idx] = ((argb ushr 8) and 0xFF) / 255f
                                tensorInput[2 * plane + idx] = (argb and 0xFF) / 255f
                            }
                        }

                        val shape = longArrayOf(1L, 3L, th.toLong(), tw.toLong())
                        OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorInput), shape).use { inputTensor ->
                            ortSession.run(mapOf(inputName to inputTensor)).use { result ->
                                val outTensor = result[0] as OnnxTensor
                                val outBuf = outTensor.floatBuffer
                                val ow = tw * 4
                                val oh = th * 4
                                val outPlane = ow * oh
                                val outData = FloatArray(outPlane * 3)
                                outBuf.rewind()
                                outBuf.get(outData)

                                val left = ((x.toDouble() * w) / sw).roundToInt().coerceIn(0, w)
                                val right = ((min(sw, x + tile).toDouble() * w) / sw).roundToInt().coerceIn(0, w)
                                val top = ((y.toDouble() * h) / sh).roundToInt().coerceIn(0, h)
                                val bottom = ((min(sh, y + tile).toDouble() * h) / sh).roundToInt().coerceIn(0, h)
                                val scaleX = (sw * 4.0) / w
                                val scaleY = (sh * 4.0) / h
                                val offX = x0 * 4.0
                                val offY = y0 * 4.0

                                for (j in top until bottom) {
                                    val sy = ((j + 0.5) * scaleY - 0.5 - offY).coerceIn(0.0, (oh - 1).toDouble())
                                    val iy = floor(sy).toInt()
                                    val iy1 = min(iy + 1, oh - 1)
                                    val fy = (sy - iy).toFloat()
                                    val fy0 = 1f - fy
                                    val row0 = iy * ow
                                    val row1 = iy1 * ow
                                    val dstRow = j * w

                                    for (i in left until right) {
                                        val sx = ((i + 0.5) * scaleX - 0.5 - offX).coerceIn(0.0, (ow - 1).toDouble())
                                        val ix = floor(sx).toInt()
                                        val ix1 = min(ix + 1, ow - 1)
                                        val fx = (sx - ix).toFloat()
                                        val fx0 = 1f - fx
                                        val dst = (dstRow + i) * 3
                                        for (c in 0 until 3) {
                                            val base = c * outPlane
                                            val v00 = outData[base + row0 + ix].coerceIn(0f, 1f)
                                            val v10 = outData[base + row0 + ix1].coerceIn(0f, 1f)
                                            val v01 = outData[base + row1 + ix].coerceIn(0f, 1f)
                                            val v11 = outData[base + row1 + ix1].coerceIn(0f, 1f)
                                            rgb[dst + c] = (v00 * fx0 + v10 * fx) * fy0 + (v01 * fx0 + v11 * fx) * fy
                                        }
                                    }
                                }
                            }
                        }
                        x += tile
                    }
                    y += tile
                }

                if (rgb.size.toLong() * 4L <= SR_CACHE_MAX_BYTES) {
                    synchronized(this) {
                        srCacheKey = cacheKey
                        srCacheRgb = rgb.copyOf()
                    }
                }
            }

            if (lam > 0f) {
                checkCancel()
                onProgress("L0スムージング中...", 0.80f)
                rgb = L0Smoothing.smoothLarge(
                    rgb = rgb,
                    width = w,
                    height = h,
                    lambda = lam,
                    checkCancel = checkCancel,
                ) { frac, cur, tot ->
                    // Progress callback is synchronous; caller polls via volatile if needed, or final stage updates.
                    val ignored = frac + cur + tot
                    if (ignored < -1f) Unit
                }
                onProgress("L0スムージング完了", 0.94f)
            }

            checkCancel()
            onProgress("PNG画像を生成中...", 0.96f)
            val hasAlpha = source.hasAlpha()
            val bpp = if (hasAlpha) 4 else 3
            val rowPixels = if (hasAlpha) IntArray(w) else null
            val rawRow = ByteArray(w * bpp)
            val pngBytes = StreamingPngEncoder(w, h, hasAlpha).use { encoder ->
                for (rowY in 0 until h) {
                    checkCancel()
                    val rowBase = rowY * w * 3
                    if (hasAlpha && rowPixels != null) {
                        source.getPixels(rowPixels, 0, w, 0, rowY, w, 1)
                        for (x in 0 until w) {
                            val p3 = rowBase + x * 3
                            val d4 = x * 4
                            rawRow[d4] = (rgb[p3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                            rawRow[d4 + 1] = (rgb[p3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                            rawRow[d4 + 2] = (rgb[p3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                            rawRow[d4 + 3] = ((rowPixels[x] ushr 24) and 0xFF).toByte()
                        }
                    } else {
                        for (x in 0 until w) {
                            val p3 = rowBase + x * 3
                            val d3 = x * 3
                            rawRow[d3] = (rgb[p3].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                            rawRow[d3 + 1] = (rgb[p3 + 1].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                            rawRow[d3 + 2] = (rgb[p3 + 2].coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                        }
                    }
                    encoder.writeRow(rawRow)
                }
                encoder.finish()
            }

            return AnimeDenoiseResult(
                pngBytes = pngBytes,
                width = w,
                height = h,
                elapsedMs = System.currentTimeMillis() - startMs,
                usedCachedSr = usedCachedSr,
            )
        } finally {
            source.recycle()
        }
    }

    companion object {
        const val DEFAULT_DOWNSCALE = 0.6f
        const val DEFAULT_L0_LAMBDA = 0.001f
        private const val TILE_SIZE = 128
        private const val TILE_HALO = 64
        private const val SR_CACHE_MAX_BYTES = 48L * 1024L * 1024L

        fun validateDimensions(w: Int, h: Int) {
            if (w <= 0 || h <= 0) {
                throw IOException("画像サイズが不正です（入力 ${w}×${h}）。")
            }
        }

        private fun sha256Bytes(bytes: ByteArray): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
            return digest.joinToString("") { b -> "%02x".format(Locale.US, b) }
        }
    }
}

internal fun isDenoisableStaticImageReference(reference: String, fileName: String = ""): Boolean {
    val raw = reference.trim()
    if (raw.isEmpty() || raw.startsWith("sandbox:", ignoreCase = true)) return false
    val check = (fileName.ifBlank { raw }).substringBefore('?').substringBefore('#').lowercase()
    if (check.endsWith(".gif") || check.endsWith(".svg")) return false
    return isImageReference(reference) || check.endsWith(".png") || check.endsWith(".jpg") || check.endsWith(".jpeg") || check.endsWith(".webp")
}

internal fun isGptGeneratedImageMessage(model: String, reference: String = ""): Boolean {
    if (isGptImageModel(model)) return true
    val base = reference.substringBefore('?').substringAfterLast('/').lowercase()
    return base.startsWith("gen_gpt_")
}

internal fun buildDenoisedFileName(name: String): String {
    val cleanBase = name.substringAfterLast('/').substringAfterLast('\\')
        .substringBeforeLast('.', name.substringAfterLast('/').ifBlank { "image" })
        .removeSuffix("_denoised")
        .ifBlank { "image" }
    return "${cleanBase}_denoised.png"
}

internal fun saveDenoisedPngToDevice(context: Context, fileName: String, pngBytes: ByteArray, tree: Uri? = null) {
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

internal const val ANIME_DENOISE_LICENSE_TEXT: String =
    "gpt-anime-denoise / GPT-anime-denoise-web — MIT License\n" +
    "Copyright (c) 2026 CXP-2024\n" +
    "https://github.com/CXP-2024/gpt-anime-denoise\n" +
    "https://github.com/hhxki/GPT-anime-denoise-web\n\n" +
    "Permission is hereby granted, free of charge, to any person obtaining a copy " +
    "of this software and associated documentation files (the \"Software\"), to deal " +
    "in the Software without restriction, including without limitation the rights " +
    "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell " +
    "copies of the Software, and to permit persons to whom the Software is " +
    "furnished to do so, subject to the following conditions:\n" +
    "The above copyright notice and this permission notice shall be included in all " +
    "copies or substantial portions of the Software.\n\n" +
    "Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License\n" +
    "Copyright (c) 2021, Xintao Wang\n" +
    "https://github.com/xinntao/Real-ESRGAN\n\n" +
    "ONNX Runtime Android — MIT License\n" +
    "Copyright (c) Microsoft Corporation\n" +
    "https://github.com/microsoft/onnxruntime"
