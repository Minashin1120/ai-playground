// Client-side Real-ESRGAN ONNX Model Store (Android)
// Downloads pinned Real-ESRGAN ONNX models on-demand from Hugging Face,
// verifies SHA-256 hashes, and caches them in app-private storage for offline reuse.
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

data class RealEsrganModelProgress(
    val downloadedBytes: Long,
    val totalBytes: Long?,
)

class RealEsrganModelStore(
    private val modelsDir: File,
    private val urlOverride: ((RealEsrganModelSpec) -> String)? = null,
    private val client: OkHttpClient = OkHttpClient.Builder()
        .eventListenerFactory { NetworkTrace(context = 3) }
        .cookieJar(CookieJar.NO_COOKIES)
        .followRedirects(true)
        .followSslRedirects(true)
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.MINUTES)
        .build(),
) {
    fun modelFile(spec: RealEsrganModelSpec): File = File(modelsDir, spec.localFileName)

    fun isCached(spec: RealEsrganModelSpec): Boolean {
        val f = modelFile(spec)
        return f.isFile && f.length() > 0L
    }

    fun cachedBytes(): Long {
        if (!modelsDir.isDirectory) return 0L
        return modelsDir.listFiles()?.filter { it.isFile && it.name.endsWith(".onnx") }?.sumOf { it.length() } ?: 0L
    }

    fun cachedCount(): Int {
        if (!modelsDir.isDirectory) return 0
        return modelsDir.listFiles()?.count { it.isFile && it.name.endsWith(".onnx") } ?: 0
    }

    fun clearAll(): Boolean {
        if (!modelsDir.exists()) return true
        var ok = true
        modelsDir.listFiles()?.forEach { f ->
            if (f.isFile && (f.name.endsWith(".onnx") || f.name.endsWith(".onnx.part"))) {
                if (!f.delete()) ok = false
            }
        }
        return ok
    }

    suspend fun ensureModel(
        spec: RealEsrganModelSpec,
        onProgress: suspend (RealEsrganModelProgress) -> Unit = {},
    ): File = withContext(Dispatchers.IO) {
        val target = modelFile(spec)
        if (target.isFile && sha256(target) == spec.sha256.lowercase(Locale.US)) {
            return@withContext target
        }
        if (target.exists()) target.delete()
        modelsDir.mkdirs()

        val url = urlOverride?.invoke(spec) ?: spec.url
        val part = File(modelsDir, "${spec.localFileName}.part")
        part.delete()
        try {
            val request = Request.Builder()
                .url(url)
                .header("Accept", "application/octet-stream")
                .header("User-Agent", "AIPlayground-Android/realesrgan")
                .get()
                .build()
            val digest = MessageDigest.getInstance("SHA-256")
            var downloaded = 0L
            execute(request) { response ->
                if (!response.isSuccessful) {
                    throw IOException("Real-ESRGAN モデルのダウンロードに失敗しました（HTTP ${response.code}）。")
                }
                val body = response.body ?: throw IOException("モデル応答が空です。")
                val total = body.contentLength().takeIf { it > 0L } ?: spec.sizeBytes
                if (total > MAX_MODEL_BYTES) {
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
                            onProgress(RealEsrganModelProgress(downloaded, total))
                        }
                    }
                }
            }
            val actualHash = digest.digest().joinToString("") { b -> "%02x".format(Locale.US, b) }
            if (actualHash != spec.sha256.lowercase(Locale.US)) {
                throw IOException("Real-ESRGAN モデルのSHA-256検証に失敗しました。")
            }
            target.delete()
            if (!part.renameTo(target)) {
                throw IOException("モデルファイルを保存できませんでした。")
            }
            target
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
        private const val BUFFER_SIZE = 64 * 1024
        private const val MAX_MODEL_BYTES = 128L * 1024L * 1024L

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
