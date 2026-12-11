// Client-side Waifu2x ONNX Model Store (Android)
// Downloads selected official nagadomi/nunif ONNX models on-demand from Hugging Face mirror,
// verifies pinned SHA-256 hashes, and caches them in app-private storage for offline reuse.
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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume

data class Waifu2xModelProgress(
    val downloadedBytes: Long,
    val totalBytes: Long?,
)

class Waifu2xModelStore(
    private val modelsDir: File,
    private val urlOverride: ((Waifu2xModelSpec) -> String)? = null,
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
    private val verifiedFiles = ConcurrentHashMap<String, Pair<Long, Long>>()
    private val ncnnDir: File get() = File(modelsDir, "ncnn")
    val optimizedCacheDir: File get() = File(modelsDir, "opt")
    val dawnCacheDir: File get() = File(modelsDir, "dawn_cache")

    fun modelFile(spec: Waifu2xModelSpec): File = File(modelsDir, spec.localFileName)

    fun ncnnParamFile(spec: Waifu2xNcnnModelSpec): File = File(ncnnDir, spec.localParamName)

    fun ncnnBinFile(spec: Waifu2xNcnnModelSpec): File = File(ncnnDir, spec.localBinName)

    fun isCached(spec: Waifu2xModelSpec): Boolean {
        val f = modelFile(spec)
        return f.isFile && f.length() > 0L
    }

    fun cachedBytes(): Long {
        var total = 0L
        if (modelsDir.isDirectory) {
            total += modelsDir.listFiles()?.filter { it.isFile && it.name.endsWith(".onnx") }?.sumOf { it.length() } ?: 0L
        }
        if (ncnnDir.isDirectory) {
            total += ncnnDir.listFiles()?.filter { it.isFile && (it.name.endsWith(".param") || it.name.endsWith(".bin")) }?.sumOf { it.length() } ?: 0L
        }
        if (optimizedCacheDir.isDirectory) {
            total += optimizedCacheDir.listFiles()?.filter { it.isFile && it.name.endsWith(".onnx") }?.sumOf { it.length() } ?: 0L
        }
        if (dawnCacheDir.isDirectory) {
            total += dawnCacheDir.listFiles()?.filter { it.isFile && it.name.endsWith(".bin") }?.sumOf { it.length() } ?: 0L
        }
        return total
    }

    fun cachedCount(): Int {
        var count = 0
        if (modelsDir.isDirectory) {
            count += modelsDir.listFiles()?.count { it.isFile && it.name.endsWith(".onnx") } ?: 0
        }
        if (ncnnDir.isDirectory) {
            count += ncnnDir.listFiles()?.count { it.isFile && it.name.endsWith(".bin") } ?: 0
        }
        return count
    }

    fun clearAll(): Boolean {
        verifiedFiles.clear()
        var ok = true
        if (modelsDir.exists()) {
            modelsDir.listFiles()?.forEach { f ->
                if (f.isFile && (f.name.endsWith(".onnx") || f.name.endsWith(".onnx.part"))) {
                    if (!f.delete()) ok = false
                }
            }
        }
        if (ncnnDir.isDirectory) {
            ncnnDir.listFiles()?.forEach { f ->
                if (f.isFile && !f.delete()) ok = false
            }
        }
        if (optimizedCacheDir.isDirectory) {
            optimizedCacheDir.listFiles()?.forEach { f ->
                if (f.isFile && !f.delete()) ok = false
            }
        }
        if (dawnCacheDir.isDirectory) {
            dawnCacheDir.listFiles()?.forEach { f ->
                if (f.isFile && !f.delete()) ok = false
            }
        }
        return ok
    }

    fun pruneOptimizedCaches(keepFile: File? = null, maxOptFiles: Int = 4, maxOptBytes: Long = 256L * 1024L * 1024L) {
        if (optimizedCacheDir.isDirectory) {
            val optFiles = optimizedCacheDir.listFiles()
                ?.filter { it.isFile && it.name.endsWith(".opt.onnx") }
                ?.sortedByDescending { it.lastModified() }
                ?: emptyList()
            var keptCount = 0
            var keptBytes = 0L
            for (f in optFiles) {
                val isKeep = keepFile != null && f.name == keepFile.name
                val isLegacy = f.name.startsWith("v1_") || f.name.startsWith("v2_")
                if (isLegacy && !isKeep) {
                    runCatching { f.delete() }
                    continue
                }
                if (isKeep) {
                    keptCount += 1
                    keptBytes += f.length()
                    continue
                }
                if (keptCount < maxOptFiles && keptBytes + f.length() <= maxOptBytes) {
                    keptCount += 1
                    keptBytes += f.length()
                } else {
                    runCatching { f.delete() }
                }
            }
        }
        if (dawnCacheDir.isDirectory) {
            val bins = dawnCacheDir.listFiles()
                ?.filter { it.isFile && it.name.endsWith(".bin") }
                ?.sortedByDescending { it.lastModified() }
                ?: emptyList()
            if (bins.size > 512) {
                for (i in 512 until bins.size) {
                    runCatching { bins[i].delete() }
                }
            }
        }
    }

    suspend fun ensureNcnnModel(
        spec: Waifu2xNcnnModelSpec,
        onProgress: suspend (Waifu2xModelProgress) -> Unit = {},
    ): Pair<File, File> = withContext(Dispatchers.IO) {
        val paramFile = ensureVerifiedFile(
            dir = ncnnDir,
            target = ncnnParamFile(spec),
            url = spec.paramUrl,
            expectedHash = spec.paramSha256.lowercase(Locale.US),
            expectedSize = spec.paramSizeBytes,
            onProgress = { dl, _ -> onProgress(Waifu2xModelProgress(dl, spec.totalSizeBytes)) },
        )
        val binFile = ensureVerifiedFile(
            dir = ncnnDir,
            target = ncnnBinFile(spec),
            url = spec.binUrl,
            expectedHash = spec.binSha256.lowercase(Locale.US),
            expectedSize = spec.binSizeBytes,
            onProgress = { dl, _ -> onProgress(Waifu2xModelProgress(spec.paramSizeBytes + dl, spec.totalSizeBytes)) },
        )
        paramFile to binFile
    }

    private suspend fun ensureVerifiedFile(
        dir: File,
        target: File,
        url: String,
        expectedHash: String,
        expectedSize: Long,
        onProgress: suspend (downloaded: Long, total: Long) -> Unit,
    ): File {
        if (target.isFile) {
            val stamp = target.length() to target.lastModified()
            if (verifiedFiles[target.absolutePath] == stamp && stamp.first > 0L) {
                return target
            }
            if (sha256(target) == expectedHash) {
                verifiedFiles[target.absolutePath] = target.length() to target.lastModified()
                return target
            }
        }
        verifiedFiles.remove(target.absolutePath)
        if (target.exists()) target.delete()
        dir.mkdirs()

        val part = File(dir, "${target.name}.part")
        part.delete()
        try {
            val request = Request.Builder()
                .url(url)
                .header("Accept", "application/octet-stream")
                .header("User-Agent", "AIPlayground-Android/waifu2x")
                .get()
                .build()
            val digest = MessageDigest.getInstance("SHA-256")
            var downloaded = 0L
            execute(request) { response ->
                if (!response.isSuccessful) {
                    throw IOException("Waifu2x モデルのダウンロードに失敗しました（HTTP ${response.code}）。")
                }
                val body = response.body ?: throw IOException("モデル応答が空です。")
                val total = body.contentLength().takeIf { it > 0L } ?: expectedSize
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
                            onProgress(downloaded, total)
                        }
                    }
                }
            }
            val actualHash = digest.digest().joinToString("") { b -> "%02x".format(Locale.US, b) }
            if (actualHash != expectedHash) {
                throw IOException("Waifu2x モデルのSHA-256検証に失敗しました。")
            }
            target.delete()
            if (!part.renameTo(target)) {
                throw IOException("モデルファイルを保存できませんでした。")
            }
            verifiedFiles[target.absolutePath] = target.length() to target.lastModified()
            return target
        } catch (e: Throwable) {
            part.delete()
            if (e is CancellationException) throw e
            throw dnsFailureMessage(e)?.let { IOException(it, e) } ?: e
        }
    }

    suspend fun ensureModel(
        spec: Waifu2xModelSpec,
        onProgress: suspend (Waifu2xModelProgress) -> Unit = {},
    ): File = withContext(Dispatchers.IO) {
        val target = modelFile(spec)
        val expectedHash = spec.sha256.lowercase(Locale.US)
        if (target.isFile) {
            val stamp = target.length() to target.lastModified()
            if (verifiedFiles[target.absolutePath] == stamp && stamp.first > 0L) {
                return@withContext target
            }
            if (sha256(target) == expectedHash) {
                verifiedFiles[target.absolutePath] = target.length() to target.lastModified()
                return@withContext target
            }
        }
        verifiedFiles.remove(target.absolutePath)
        if (target.exists()) target.delete()
        modelsDir.mkdirs()

        val url = urlOverride?.invoke(spec) ?: spec.url
        val part = File(modelsDir, "${spec.localFileName}.part")
        part.delete()
        try {
            val request = Request.Builder()
                .url(url)
                .header("Accept", "application/octet-stream")
                .header("User-Agent", "AIPlayground-Android/waifu2x")
                .get()
                .build()
            val digest = MessageDigest.getInstance("SHA-256")
            var downloaded = 0L
            execute(request) { response ->
                if (!response.isSuccessful) {
                    throw IOException("Waifu2x モデルのダウンロードに失敗しました（HTTP ${response.code}）。")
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
                            onProgress(Waifu2xModelProgress(downloaded, total))
                        }
                    }
                }
            }
            val actualHash = digest.digest().joinToString("") { b -> "%02x".format(Locale.US, b) }
            if (actualHash != spec.sha256.lowercase(Locale.US)) {
                throw IOException("Waifu2x モデルのSHA-256検証に失敗しました。")
            }
            target.delete()
            if (!part.renameTo(target)) {
                throw IOException("モデルファイルを保存できませんでした。")
            }
            verifiedFiles[target.absolutePath] = target.length() to target.lastModified()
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
