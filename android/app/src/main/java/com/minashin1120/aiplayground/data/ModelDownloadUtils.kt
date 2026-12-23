// Shared cancellable OkHttp streaming and SHA-256 verification helpers for model and APK downloads.
package com.minashin1120.aiplayground.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.Call
import okhttp3.Callback
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

internal const val DOWNLOAD_BUFFER_SIZE = 64 * 1024

/** Keep cancellation attached until the body is consumed, not just until headers arrive. */
internal suspend fun <T> executeCancellableCall(
    client: OkHttpClient,
    request: Request,
    consume: suspend (Response) -> T,
): T = coroutineScope {
    val call = client.newCall(request)
    val finished = AtomicBoolean(false)
    val cancellation = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
        try { awaitCancellation() }
        finally { if (!finished.get()) call.cancel() }
    }
    try {
        awaitOkHttpResponse(call).use { consume(it) }
    } finally {
        finished.set(true)
        cancellation.cancel()
    }
}

internal suspend fun awaitOkHttpResponse(call: Call): Response = suspendCancellableCoroutine { continuation ->
    continuation.invokeOnCancellation { call.cancel() }
    call.enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            if (continuation.isActive) continuation.resumeWith(Result.failure(e))
        }

        override fun onResponse(call: Call, response: Response) {
            if (continuation.isActive) {
                continuation.resume(response) { response.close() }
            } else {
                response.close()
            }
        }
    })
}

internal fun ByteArray.toHexSha256(): String =
    joinToString("") { byte -> "%02x".format(Locale.US, byte) }

internal fun sha256File(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().buffered(DOWNLOAD_BUFFER_SIZE).use { input ->
        val buffer = ByteArray(DOWNLOAD_BUFFER_SIZE)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            digest.update(buffer, 0, count)
        }
    }
    return digest.digest().toHexSha256()
}

/**
 * Downloads a public model asset into a `.part` sibling, validates its size and SHA-256 hash,
 * atomically renames it to [target], and cleans up the partial file on error or cancellation.
 */
internal suspend fun downloadVerifiedModelFile(
    client: OkHttpClient,
    url: String,
    target: File,
    expectedSha256: String,
    maxBytes: Long,
    userAgent: String,
    httpErrorPrefix: String,
    hashErrorMessage: String,
    fallbackTotalBytes: Long? = null,
    onProgress: suspend (downloadedBytes: Long, totalBytes: Long?) -> Unit,
) {
    val part = File(target.parentFile ?: File("."), "${target.name}.part")
    part.delete()
    try {
        // Never attach Authorization or cookies: the model is a public open-source asset.
        val request = Request.Builder()
            .url(url)
            .header("Accept", "application/octet-stream")
            .header("User-Agent", userAgent)
            .get()
            .build()
        val digest = MessageDigest.getInstance("SHA-256")
        var downloaded = 0L
        executeCancellableCall(client, request) { response ->
            if (!response.isSuccessful) {
                throw IOException("$httpErrorPrefix（HTTP ${response.code}）。")
            }
            val body = response.body ?: throw IOException("モデル応答が空です。")
            val total = body.contentLength().takeIf { it > 0L } ?: fallbackTotalBytes
            if (total != null && total > maxBytes) {
                throw IOException("モデルサイズが上限を超えています。")
            }
            body.byteStream().use { input ->
                part.outputStream().buffered().use { output ->
                    val buffer = ByteArray(DOWNLOAD_BUFFER_SIZE)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        downloaded += count
                        if (downloaded > maxBytes) {
                            throw IOException("モデルサイズが上限を超えています。")
                        }
                        output.write(buffer, 0, count)
                        digest.update(buffer, 0, count)
                        onProgress(downloaded, total)
                    }
                }
            }
        }
        val actualHash = digest.digest().toHexSha256()
        if (actualHash != expectedSha256.lowercase(Locale.US)) {
            throw IOException(hashErrorMessage)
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
