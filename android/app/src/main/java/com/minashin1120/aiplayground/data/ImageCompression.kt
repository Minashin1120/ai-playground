package com.minashin1120.aiplayground.data

import android.content.Context
import android.content.SharedPreferences
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import kotlin.math.floor
import kotlin.math.sqrt

/** Mirrors the Web image-compression modal defaults (1 MiB / 1920 px). */
data class CompressionSettings(
    val enabled: Boolean = true,
    val maxSizeMB: Float = 1.0f,
    val maxDimension: Int = 1920,
    val outputType: String = "original",
    val formatOnly: Boolean = false,
) {
    val maxSizeBytes: Long get() = (maxSizeMB * 1024f * 1024f).toLong().coerceAtLeast(64L * 1024L)
}

data class CompressedImage(val file: File, val name: String, val mime: String)

fun compressionSettingsFrom(prefs: SharedPreferences): CompressionSettings = CompressionSettings(
    enabled = prefs.getBoolean("compression_enabled", true),
    maxSizeMB = prefs.getFloat("compression_max_size_mb", 1.0f).coerceIn(0.05f, 50f),
    maxDimension = prefs.getInt("compression_max_dim", 1920).coerceIn(256, 8192),
    outputType = prefs.getString("compression_output_type", "original") ?: "original",
    formatOnly = prefs.getBoolean("compression_format_only", false),
)

/**
 * Persists [settings] under the keys [compressionSettingsFrom] reads. The prompt bar keeps them in its own
 * preferences and 「AIで翻訳」 in its own (`TranslationSetting.kt`).
 */
fun saveCompressionSettings(prefs: SharedPreferences, settings: CompressionSettings) {
    prefs.edit()
        .putBoolean("compression_enabled", settings.enabled)
        .putFloat("compression_max_size_mb", settings.maxSizeMB)
        .putInt("compression_max_dim", settings.maxDimension)
        .putString("compression_output_type", settings.outputType)
        .putBoolean("compression_format_only", settings.formatOnly)
        .apply()
}

/**
 * Resizes and re-encodes a picked image so its dimensions and byte size fit the
 * user's settings. Returns null for non-images, animated GIFs, or files that
 * need no work, so the original upload path is used unchanged.
 */
@Suppress("DEPRECATION")
fun compressImage(context: Context, uri: Uri, name: String, mime: String, settings: CompressionSettings): CompressedImage? {
    if (!settings.enabled || !mime.startsWith("image/") || mime == "image/gif") return null
    return try {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val sourceWidth = bounds.outWidth
        val sourceHeight = bounds.outHeight
        if (sourceWidth <= 0 || sourceHeight <= 0) return null
        // Format-only with "original" means the Web keeps the file untouched.
        if (settings.formatOnly && settings.outputType == "original") return null

        val (format, extension) = resolveOutputType(settings.outputType, mime)
        val sample = if (settings.formatOnly) 1 else sampleSize(sourceWidth, sourceHeight, settings.maxDimension)
        val bitmap = resolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: return null

        val directory = File(context.cacheDir, "compressed").apply { mkdirs() }
        val stem = name.substringBeforeLast('.').ifBlank { "image" }
            .filter { it.isLetterOrDigit() || it == '-' || it == '_' }.take(32).ifBlank { "image" }
        val target = File(directory, "$stem.$extension")

        writeCompressedBitmap(bitmap, target, format, settings)
        if (target.length() <= 0) null else CompressedImage(target, "$stem.$extension", mimeForExtension(extension))
    } catch (e: Exception) {
        null
    }
}

/** Encodes an already decoded image directly to its destination; always consumes [bitmap]. */
internal fun writeCompressedBitmap(bitmap: Bitmap, target: File, format: Bitmap.CompressFormat,
    settings: CompressionSettings) {
    var current = bitmap
    try {
        if (!settings.formatOnly && maxOf(current.width, current.height) > settings.maxDimension) {
            val scale = settings.maxDimension.toFloat() / maxOf(current.width, current.height)
            current = scaleBitmap(current, (current.width * scale).toInt(), (current.height * scale).toInt())
        }
        var quality = if (settings.formatOnly) 100 else 90
        var shrinkAttempts = 0
        while (true) {
            FileOutputStream(target).use { output ->
                if (!current.compress(format, quality, output)) throw java.io.IOException("画像を圧縮できません。")
            }
            if (settings.formatOnly || target.length() <= settings.maxSizeBytes) break
            // PNG is lossless: Android ignores quality, so retrying it only repeats the same work.
            if (format != Bitmap.CompressFormat.PNG && quality > 35) { quality -= 15; continue }
            if (shrinkAttempts >= 4) break
            shrinkAttempts++
            current = scaleBitmap(current, (current.width * 0.8).toInt(), (current.height * 0.8).toInt())
            quality = 80
        }
    } finally {
        current.recycle()
    }
}

private fun sampleSize(width: Int, height: Int, maxDimension: Int): Int {
    if (maxDimension <= 0) return 1
    var sample = 1
    while (width / (sample * 2) >= maxDimension || height / (sample * 2) >= maxDimension) sample *= 2
    return sample
}

private fun scaleBitmap(source: Bitmap, width: Int, height: Int): Bitmap {
    val safeWidth = width.coerceAtLeast(1)
    val safeHeight = height.coerceAtLeast(1)
    if (safeWidth == source.width && safeHeight == source.height) return source
    val scaled = Bitmap.createScaledBitmap(source, safeWidth, safeHeight, true)
    if (scaled !== source) source.recycle()
    return scaled
}

internal fun resolveOutputType(outputType: String, sourceMime: String): Pair<Bitmap.CompressFormat, String> = when {
    outputType.contains("png", ignoreCase = true) -> Bitmap.CompressFormat.PNG to "png"
    outputType.contains("webp", ignoreCase = true) -> Bitmap.CompressFormat.WEBP to "webp"
    outputType.contains("jpeg", ignoreCase = true) || outputType.contains("jpg", ignoreCase = true) ->
        Bitmap.CompressFormat.JPEG to "jpg"
    sourceMime.contains("png", ignoreCase = true) -> Bitmap.CompressFormat.PNG to "png"
    sourceMime.contains("webp", ignoreCase = true) -> Bitmap.CompressFormat.WEBP to "webp"
    else -> Bitmap.CompressFormat.JPEG to "jpg"
}

internal fun mimeForExtension(extension: String): String = when (extension.lowercase()) {
    "png" -> "image/png"
    "webp" -> "image/webp"
    else -> "image/jpeg"
}

/** Keep native vision request sizes bounded without altering the saved original. */
internal fun compactVisionImage(bytes: ByteArray): ByteArray {
    if (bytes.size <= 256 * 1024) return bytes
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return bytes
    val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size,
        BitmapFactory.Options().apply { inSampleSize = sampleSize(bounds.outWidth, bounds.outHeight, 1536) }) ?: return bytes
    var scaled = bitmap
    try {
        val ratio = minOf(1f, 1536f / maxOf(bitmap.width, bitmap.height))
        if (ratio < 1f) scaled = scaleBitmap(bitmap, (bitmap.width * ratio).toInt(), (bitmap.height * ratio).toInt())
        val out = java.io.ByteArrayOutputStream()
        if (!scaled.compress(Bitmap.CompressFormat.WEBP, 85, out)) return bytes
        val result = out.toByteArray()
        return if (result.size < bytes.size) result else bytes
    } finally { if (!scaled.isRecycled) scaled.recycle() }
}

private const val SARASHINA_VISION_MIN_PIXELS = 50_176L
private const val SARASHINA_VISION_MAX_PIXELS = 2_304_000L
private const val SARASHINA_VISION_MAX_ASPECT = 200.0

private fun isPngBytes(bytes: ByteArray): Boolean =
    bytes.size >= 8 &&
        bytes[0] == 0x89.toByte() &&
        bytes[1] == 0x50.toByte() &&
        bytes[2] == 0x4E.toByte() &&
        bytes[3] == 0x47.toByte() &&
        bytes[4] == 0x0D.toByte() &&
        bytes[5] == 0x0A.toByte() &&
        bytes[6] == 0x1A.toByte() &&
        bytes[7] == 0x0A.toByte()

private fun isJpegBytes(bytes: ByteArray): Boolean =
    bytes.size >= 2 &&
        bytes[0] == 0xFF.toByte() &&
        bytes[1] == 0xD8.toByte()

/**
 * Validates and normalizes an image for sarashina3.2v-nano-thinking, which only accepts
 * base64 data URLs of `image/png` or `image/jpeg` within 50,176..2,304,000 total pixels
 * and aspect ratio up to 200:1 (mirrors server `_sarashina_prepare_vision_image`).
 */
internal fun prepareSarashinaVisionImage(bytes: ByteArray): Pair<ByteArray, String> {
    val isPng = isPngBytes(bytes)
    val isJpeg = isJpegBytes(bytes)
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    val width = bounds.outWidth
    val height = bounds.outHeight
    if (width <= 0 || height <= 0) {
        throw IllegalArgumentException("画像を認識できませんでした（PNG または JPEG を指定してください）。")
    }
    val ratio = maxOf(width.toDouble() / height.toDouble(), height.toDouble() / width.toDouble())
    if (ratio > SARASHINA_VISION_MAX_ASPECT) {
        throw IllegalArgumentException("画像のアスペクト比が制約（1:200〜200:1）を超えています。")
    }
    val pixels = width.toLong() * height.toLong()
    if (pixels < SARASHINA_VISION_MIN_PIXELS) {
        throw IllegalArgumentException(
            "sarashina3.2v-nano-thinking の画像サイズ制約（総ピクセル数 50,176〜2,304,000）を満たしていません（現在 ${width}x${height} = $pixels px）。"
        )
    }
    if ((isPng || isJpeg) && pixels <= SARASHINA_VISION_MAX_PIXELS) {
        return bytes to (if (isJpeg) "image/jpeg" else "image/png")
    }
    var targetWidth = width
    var targetHeight = height
    var sample = 1
    if (pixels > SARASHINA_VISION_MAX_PIXELS) {
        val scale = sqrt(SARASHINA_VISION_MAX_PIXELS.toDouble() / pixels.toDouble())
        targetWidth = floor(width * scale).toInt().coerceAtLeast(1)
        targetHeight = floor(height * scale).toInt().coerceAtLeast(1)
        while (targetWidth.toLong() * targetHeight.toLong() > SARASHINA_VISION_MAX_PIXELS) {
            if (targetWidth >= targetHeight && targetWidth > 1) targetWidth--
            else if (targetHeight > 1) targetHeight--
            else break
        }
        sample = sampleSize(width, height, maxOf(targetWidth, targetHeight))
    }
    val decoded = BitmapFactory.decodeByteArray(
        bytes,
        0,
        bytes.size,
        BitmapFactory.Options().apply { inSampleSize = sample },
    ) ?: throw IllegalArgumentException("画像を認識できませんでした（PNG または JPEG を指定してください）。")
    var current = decoded
    try {
        if (current.width != targetWidth || current.height != targetHeight) {
            current = scaleBitmap(current, targetWidth, targetHeight)
        }
        val format = if (isJpeg) Bitmap.CompressFormat.JPEG else Bitmap.CompressFormat.PNG
        val quality = if (isJpeg) 90 else 100
        val outMime = if (isJpeg) "image/jpeg" else "image/png"
        val out = java.io.ByteArrayOutputStream()
        if (!current.compress(format, quality, out)) {
            throw IllegalArgumentException("画像を PNG / JPEG 形式に変換できませんでした。")
        }
        return out.toByteArray() to outMime
    } finally {
        if (!current.isRecycled) current.recycle()
    }
}
