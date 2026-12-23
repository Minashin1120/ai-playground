/*
 * Client-side Anime Image Denoise Model Store (Android)
 *
 * Super-resolution model:
 * - Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License, Copyright (c) 2021, Xintao Wang
 * - ONNX distribution: https://github.com/hhxki/GPT-anime-denoise-web/releases/tag/models-v1
 */
package com.minashin1120.aiplayground.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.CookieJar
import okhttp3.OkHttpClient
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit

data class AnimeDenoiseModelProgress(
    val downloadedBytes: Long,
    val totalBytes: Long?,
)

/**
 * Downloads, SHA-256 verifies, and caches `esrgan.onnx` in app-private storage so
 * anime denoising works offline after the first use without inflating APK size.
 */
internal class AnimeDenoiseModelStore(
    private val modelsDir: File,
    private val expectedSha256: String = MODEL_SHA256,
    private val fallbackUrl: String = FALLBACK_MODEL_URL,
    private val client: OkHttpClient = OkHttpClient.Builder()
        .dns(NetworkDns)
        .eventListenerFactory { NetworkTrace(context = 3) }
        .cookieJar(CookieJar.NO_COOKIES)
        .followRedirects(true)
        .followSslRedirects(true)
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.MINUTES)
        .build(),
) {
    fun modelFile(): File = File(modelsDir, MODEL_FILENAME)

    fun isReady(): Boolean {
        val file = modelFile()
        return file.isFile && file.length() > 0L
    }

    fun cachedBytes(): Long {
        val file = modelFile()
        return if (file.isFile) file.length() else 0L
    }

    fun clear(): Boolean {
        val file = modelFile()
        val part = File(modelsDir, "$MODEL_FILENAME.part")
        part.delete()
        return !file.exists() || file.delete()
    }

    suspend fun ensureModel(
        serverBaseUrl: String?,
        onProgress: suspend (AnimeDenoiseModelProgress) -> Unit = {},
    ): File = withContext(Dispatchers.IO) {
        val target = modelFile()
        if (target.isFile && sha256(target) == expectedSha256) {
            return@withContext target
        }
        if (target.exists()) target.delete()

        val candidates = buildList {
            val base = serverBaseUrl?.trim()?.trimEnd('/')
            if (!base.isNullOrEmpty() && (base.startsWith("https://") || base.startsWith("http://"))) {
                add("$base$SERVER_MODEL_PATH")
            }
            if (fallbackUrl.isNotBlank()) {
                add(fallbackUrl)
            }
        }
        if (candidates.isEmpty()) {
            throw IOException("ノイズ除去モデルの取得先が設定されていません。")
        }

        modelsDir.mkdirs()
        var lastError: Throwable? = null
        for (url in candidates) {
            try {
                downloadAndVerify(url, target, onProgress)
                return@withContext target
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                lastError = e
            }
        }
        throw lastError ?: IOException("ノイズ除去モデルを取得できませんでした。")
    }

    private suspend fun downloadAndVerify(
        url: String,
        target: File,
        onProgress: suspend (AnimeDenoiseModelProgress) -> Unit,
    ) {
        downloadVerifiedModelFile(
            client = client,
            url = url,
            target = target,
            expectedSha256 = expectedSha256,
            maxBytes = MAX_MODEL_BYTES,
            userAgent = "AIPlayground-Android/anime-denoise",
            httpErrorPrefix = "モデルのダウンロードに失敗しました",
            hashErrorMessage = "モデルのSHA-256検証に失敗しました。",
            onProgress = { downloaded, total -> onProgress(AnimeDenoiseModelProgress(downloaded, total)) },
        )
    }

    companion object {
        const val MODEL_FILENAME = "esrgan.onnx"
        const val MODEL_SHA256 = "80b3a3b92d69ab457220925f5deb5b9c8b113cb41b075603139a4234c912344d"
        const val SERVER_MODEL_PATH = "/models/anime-denoise/esrgan.onnx"
        const val FALLBACK_MODEL_URL = "https://github.com/hhxki/GPT-anime-denoise-web/releases/download/models-v1/esrgan.onnx"
        private const val MAX_MODEL_BYTES = 64L * 1024L * 1024L

        fun sha256(file: File): String = sha256File(file)
    }
}
