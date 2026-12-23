// Client-side Real-ESRGAN ONNX Model Store (Android)
// Downloads pinned Real-ESRGAN ONNX models on-demand from Hugging Face,
// verifies SHA-256 hashes, and caches them in app-private storage for offline reuse.
package com.minashin1120.aiplayground.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.CookieJar
import okhttp3.OkHttpClient
import java.io.File
import java.util.Locale
import java.util.concurrent.TimeUnit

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
        downloadVerifiedModelFile(
            client = client,
            url = url,
            target = target,
            expectedSha256 = spec.sha256,
            maxBytes = MAX_MODEL_BYTES,
            userAgent = "AIPlayground-Android/realesrgan",
            httpErrorPrefix = "Real-ESRGAN モデルのダウンロードに失敗しました",
            hashErrorMessage = "Real-ESRGAN モデルのSHA-256検証に失敗しました。",
            fallbackTotalBytes = spec.sizeBytes,
            onProgress = { downloaded, total -> onProgress(RealEsrganModelProgress(downloaded, total)) },
        )
        target
    }

    companion object {
        private const val MAX_MODEL_BYTES = 128L * 1024L * 1024L

        fun sha256(file: File): String = sha256File(file)
    }
}
