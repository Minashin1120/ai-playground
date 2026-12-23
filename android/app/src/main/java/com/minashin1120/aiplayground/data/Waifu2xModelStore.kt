// Client-side Waifu2x ONNX Model Store (Android)
// Downloads selected official nagadomi/nunif ONNX models on-demand from Hugging Face mirror,
// verifies pinned SHA-256 hashes, and caches them in app-private storage for offline reuse.
package com.minashin1120.aiplayground.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.CookieJar
import okhttp3.OkHttpClient
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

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

        downloadVerifiedModelFile(
            client = client,
            url = url,
            target = target,
            expectedSha256 = expectedHash,
            maxBytes = MAX_MODEL_BYTES,
            userAgent = "AIPlayground-Android/waifu2x",
            httpErrorPrefix = "Waifu2x モデルのダウンロードに失敗しました",
            hashErrorMessage = "Waifu2x モデルのSHA-256検証に失敗しました。",
            fallbackTotalBytes = expectedSize,
            onProgress = { downloaded, total -> onProgress(downloaded, total ?: expectedSize) },
        )
        verifiedFiles[target.absolutePath] = target.length() to target.lastModified()
        return target
    }

    suspend fun ensureModel(
        spec: Waifu2xModelSpec,
        onProgress: suspend (Waifu2xModelProgress) -> Unit = {},
    ): File = withContext(Dispatchers.IO) {
        ensureVerifiedFile(
            dir = modelsDir,
            target = modelFile(spec),
            url = urlOverride?.invoke(spec) ?: spec.url,
            expectedHash = spec.sha256.lowercase(Locale.US),
            expectedSize = spec.sizeBytes,
            onProgress = { downloaded, total -> onProgress(Waifu2xModelProgress(downloaded, total)) },
        )
    }

    companion object {
        private const val MAX_MODEL_BYTES = 64L * 1024L * 1024L

        fun sha256(file: File): String = sha256File(file)
    }
}
