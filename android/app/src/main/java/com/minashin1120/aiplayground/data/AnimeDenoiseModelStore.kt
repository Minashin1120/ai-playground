/*
 * Client-side Anime Image Denoise Model Store (Android)
 *
 * Super-resolution model:
 * - Real-ESRGAN (RealESRGAN_x4plus_anime_6B) — BSD 3-Clause License, Copyright (c) 2021, Xintao Wang
 * - ONNX distribution: https://github.com/hhxki/GPT-anime-denoise-web/releases/tag/models-v1
 */
package com.minashin1120.aiplayground.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.CookieJar
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume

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
        val part = File(modelsDir, "$MODEL_FILENAME.part")
        part.delete()
        try {
            // Never attach Authorization or cookies: the model is a public open-source asset.
            val request = Request.Builder()
                .url(url)
                .header("Accept", "application/octet-stream")
                .header("User-Agent", "AIPlayground-Android/anime-denoise")
                .get()
                .build()
            val digest = MessageDigest.getInstance("SHA-256")
            var downloaded = 0L
            execute(request) { response ->
                if (!response.isSuccessful) {
                    throw IOException("モデルのダウンロードに失敗しました（HTTP ${response.code}）。")
                }
                val body = response.body ?: throw IOException("モデル応答が空です。")
                val total = body.contentLength().takeIf { it > 0L }
                if (total != null && total > MAX_MODEL_BYTES) {
                    throw IOException("モデルサイズが上限を超えています。")
                }
                body.byteStream().use { input ->
                    part.outputStream().buffered().use { output ->
                        val buffer = ByteArray(BUFFER_SIZE)
                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break
                            downloaded += count
                            if (downloaded > MAX_MODEL_BYTES) {
                                throw IOException("モデルサイズが上限を超えています。")
                            }
                            output.write(buffer, 0, count)
                            digest.update(buffer, 0, count)
                            onProgress(AnimeDenoiseModelProgress(downloaded, total))
                        }
                    }
                }
            }
            val actualHash = digest.digest().joinToString("") { b -> "%02x".format(Locale.US, b) }
            if (actualHash != expectedSha256.lowercase()) {
                throw IOException("モデルのSHA-256検証に失敗しました。")
            }
            target.delete()
            if (!part.renameTo(target)) {
                throw IOException("モデルファイルを保存できませんでした。")
            }
        } catch (e: Throwable) {
            part.delete()
            if (e is CancellationException) throw e
            throw dnsFailureMessage(e)?.let { IOException(it, e) } ?: e
        }
    }

    private suspend fun <T> execute(request: Request, consume: suspend (Response) -> T): T = coroutineScope {
        val call = client.newCall(request)
        val finished = AtomicBoolean(false)
        val cancellation = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
            try { awaitCancellation() }
            finally { if (!finished.get()) call.cancel() }
        }
        try {
            awaitResponse(call).use { consume(it) }
        } finally {
            finished.set(true)
            cancellation.cancel()
        }
    }

    private suspend fun awaitResponse(call: Call): Response = suspendCancellableCoroutine { continuation ->
        continuation.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                if (continuation.isActive) continuation.resumeWith(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                if (continuation.isActive) {
                    continuation.resume(response)
                } else {
                    response.close()
                }
            }
        })
    }

    companion object {
        const val MODEL_FILENAME = "esrgan.onnx"
        const val MODEL_SHA256 = "80b3a3b92d69ab457220925f5deb5b9c8b113cb41b075603139a4234c912344d"
        const val SERVER_MODEL_PATH = "/models/anime-denoise/esrgan.onnx"
        const val FALLBACK_MODEL_URL = "https://github.com/hhxki/GPT-anime-denoise-web/releases/download/models-v1/esrgan.onnx"
        private const val BUFFER_SIZE = 64 * 1024
        private const val MAX_MODEL_BYTES = 64L * 1024L * 1024L

        fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().buffered().use { input ->
                val buffer = ByteArray(BUFFER_SIZE)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    digest.update(buffer, 0, count)
                }
            }
            return digest.digest().joinToString("") { b -> "%02x".format(Locale.US, b) }
        }
    }
}
