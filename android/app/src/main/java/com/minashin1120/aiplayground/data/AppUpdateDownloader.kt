package com.minashin1120.aiplayground.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import okhttp3.Call
import okhttp3.Callback
import okhttp3.CookieJar
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

data class AppUpdateDownloadProgress(
    val downloadedBytes: Long,
    val totalBytes: Long?,
)

private data class ContentRange(
    val start: Long,
    val end: Long,
    val total: Long,
)

class AppUpdateDownloader internal constructor(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .dns(NetworkDns)
        .eventListenerFactory { NetworkTrace(context = 3) }
        .cookieJar(CookieJar.NO_COOKIES)
        .followRedirects(true)
        .followSslRedirects(true)
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.MINUTES)
        .build(),
    private val isAllowedUrl: (String) -> Boolean = { url ->
        url.toHttpUrl().let { it.scheme == "https" && it.host == "github.com" }
    },
    private val minParallelBytes: Long = MIN_PARALLEL_BYTES,
    private val parallelConnections: Int = PARALLEL_CONNECTIONS,
    private val chunkSizeBytes: Long = CHUNK_SIZE_BYTES,
) {
    // HTTP/2 multiplexes concurrent requests onto one TCP socket, so parallel Range workers
    // use HTTP/1.1 to open independent connections while inheriting DNS, trace, and timeouts.
    private val rangeClient: OkHttpClient by lazy {
        client.newBuilder()
            .protocols(listOf(Protocol.HTTP_1_1))
            .build()
    }

    suspend fun download(
        update: AppUpdate,
        directory: File,
        onProgress: suspend (AppUpdateDownloadProgress) -> Unit,
    ): File {
        require(isAllowedUrl(update.apkUrl)) { "更新元がGitHubではありません。" }
        require(isAllowedUrl(update.checksumUrl)) { "検証元がGitHubではありません。" }
        if (update.apkSizeBytes != null && update.apkSizeBytes > MAX_APK_BYTES) {
            throw IOException("更新APKのサイズが上限を超えています。")
        }

        directory.mkdirs()
        val target = File(directory, "app-release-${update.versionName}.apk")
        val partial = File(directory, "${target.name}.part")
        partial.delete()
        val op = java.util.UUID.randomUUID().toString()
        var stage = 200
        fun trace(phase: String, error: Throwable? = null, vararg extra: Pair<String, Any?>) {
            ActivityLog.log(
                "app_update.state",
                "op" to op,
                "reason_code" to stage,
                "phase" to phase,
                "error_code" to error?.let(NetworkTrace::failureCode),
                *extra,
            )
        }
        trace("start")
        try {
            val expectedHash = fetchExpectedHash(update.checksumUrl, op)
            trace("done"); stage = 201; trace("start")
            val expectedSize = update.apkSizeBytes
            var downloadedBytes = 0L
            var chunkCount = 1
            var inlineSha256: String? = null

            if (expectedSize != null &&
                parallelConnections > 1 &&
                chunkSizeBytes > 0L &&
                expectedSize >= minParallelBytes &&
                expectedSize > chunkSizeBytes
            ) {
                val firstChunkEnd = minOf(expectedSize - 1L, chunkSizeBytes - 1L)
                val firstRequest = apkRequest(update.apkUrl, update.versionName, op, rangeStart = 0L, rangeEnd = firstChunkEnd)
                execute(rangeClient, firstRequest) { response ->
                    if (!response.isSuccessful) {
                        throw IOException("GitHubからAPKを取得できませんでした（HTTP ${response.code}）。")
                    }
                    when (response.code) {
                        200 -> {
                            val result = streamSingleResponse(response, partial, expectedSize, onProgress)
                            downloadedBytes = result.first
                            inlineSha256 = result.second
                        }
                        206 -> {
                            val result = downloadRemainingChunksInParallel(
                                firstResponse = response,
                                update = update,
                                partial = partial,
                                expectedTotal = expectedSize,
                                firstChunkEnd = firstChunkEnd,
                                op = op,
                                onProgress = onProgress,
                            )
                            downloadedBytes = result.first
                            chunkCount = result.second
                        }
                        else -> throw IOException("GitHubからAPKを取得できませんでした（HTTP ${response.code}）。")
                    }
                }
            } else {
                val request = apkRequest(update.apkUrl, update.versionName, op)
                execute(client, request) { response ->
                    if (!response.isSuccessful) {
                        throw IOException("GitHubからAPKを取得できませんでした（HTTP ${response.code}）。")
                    }
                    val result = streamSingleResponse(response, partial, expectedSize, onProgress)
                    downloadedBytes = result.first
                    inlineSha256 = result.second
                }
            }

            trace("done", null, "bytes" to downloadedBytes, "chunks" to chunkCount)
            stage = 202; trace("start")
            val actualHash = inlineSha256 ?: sha256(partial)
            if (actualHash != expectedHash) {
                throw IOException("更新APKの検証に失敗しました。")
            }
            trace("done"); stage = 203; trace("start")
            target.delete()
            if (!partial.renameTo(target)) throw IOException("更新APKを保存できませんでした。")
            trace("done")
            return target
        } catch (error: Throwable) {
            trace(if (error is CancellationException) "cancelled" else "error", error)
            partial.delete()
            target.delete()
            if (error is CancellationException) throw error
            throw dnsFailureMessage(error)?.let { IOException(it, error) } ?: error
        }
    }

    private suspend fun downloadRemainingChunksInParallel(
        firstResponse: Response,
        update: AppUpdate,
        partial: File,
        expectedTotal: Long,
        firstChunkEnd: Long,
        op: String,
        onProgress: suspend (AppUpdateDownloadProgress) -> Unit,
    ): Pair<Long, Int> {
        val contentRange = parseContentRange(firstResponse.header("Content-Range"))
            ?: throw IOException("更新APKの範囲応答を解釈できませんでした。")
        if (contentRange.start != 0L || contentRange.end != firstChunkEnd) {
            throw IOException("更新APKの範囲応答を解釈できませんでした。")
        }
        if (contentRange.total != expectedTotal) {
            throw IOException("更新APKのサイズが一致しません。")
        }
        val initialScheme = update.apkUrl.toHttpUrl().scheme
        val resolvedUrl = firstResponse.request.url
        val sharedUrl = AtomicReference(
            if (resolvedUrl.scheme == initialScheme) resolvedUrl.toString() else update.apkUrl,
        )
        val expectedEtag = firstResponse.header("ETag")?.trim()?.takeIf { it.isNotEmpty() }
        val totalChunks = ((expectedTotal + chunkSizeBytes - 1L) / chunkSizeBytes).toInt()
        val nextChunkStart = AtomicLong(firstChunkEnd + 1L)
        val downloadedCounter = AtomicLong(0L)
        val progress = ProgressThrottle(expectedTotal, onProgress)

        RandomAccessFile(partial, "rw").use { raf ->
            raf.setLength(expectedTotal)
            val channel = raf.channel
            coroutineScope {
                val extraWorkers = minOf(parallelConnections - 1, totalChunks - 1)
                repeat(extraWorkers) {
                    launch(Dispatchers.IO) {
                        drainRemainingChunks(
                            update = update,
                            sharedUrl = sharedUrl,
                            expectedTotal = expectedTotal,
                            expectedEtag = expectedEtag,
                            op = op,
                            nextChunkStart = nextChunkStart,
                            channel = channel,
                            downloadedCounter = downloadedCounter,
                            progress = progress,
                        )
                    }
                }
                var chunk0Pos = 0L
                try {
                    val chunk0Written = writeChunkBody(
                        response = firstResponse,
                        channel = channel,
                        startPos = 0L,
                        expectedLength = firstChunkEnd + 1L,
                        downloadedCounter = downloadedCounter,
                        progress = progress,
                        onPosition = { chunk0Pos = it },
                    )
                    firstResponse.close()
                    if (chunk0Written < firstChunkEnd + 1L) {
                        downloadRangeChunk(
                            update = update,
                            sharedUrl = sharedUrl,
                            expectedTotal = expectedTotal,
                            expectedEtag = expectedEtag,
                            op = op,
                            chunkStart = chunk0Pos,
                            chunkEnd = firstChunkEnd,
                            channel = channel,
                            downloadedCounter = downloadedCounter,
                            progress = progress,
                        )
                    }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (ioe: IOException) {
                    firstResponse.close()
                    currentCoroutineContext().ensureActive()
                    if (chunk0Pos <= firstChunkEnd) {
                        downloadRangeChunk(
                            update = update,
                            sharedUrl = sharedUrl,
                            expectedTotal = expectedTotal,
                            expectedEtag = expectedEtag,
                            op = op,
                            chunkStart = chunk0Pos,
                            chunkEnd = firstChunkEnd,
                            channel = channel,
                            downloadedCounter = downloadedCounter,
                            progress = progress,
                        )
                    } else {
                        throw ioe
                    }
                }
                drainRemainingChunks(
                    update = update,
                    sharedUrl = sharedUrl,
                    expectedTotal = expectedTotal,
                    expectedEtag = expectedEtag,
                    op = op,
                    nextChunkStart = nextChunkStart,
                    channel = channel,
                    downloadedCounter = downloadedCounter,
                    progress = progress,
                )
            }
        }

        val downloaded = downloadedCounter.get()
        if (downloaded != expectedTotal) {
            throw IOException("更新APKのサイズが一致しません。")
        }
        progress.report(downloaded, force = true)
        return downloaded to totalChunks
    }

    private suspend fun drainRemainingChunks(
        update: AppUpdate,
        sharedUrl: AtomicReference<String>,
        expectedTotal: Long,
        expectedEtag: String?,
        op: String,
        nextChunkStart: AtomicLong,
        channel: FileChannel,
        downloadedCounter: AtomicLong,
        progress: ProgressThrottle,
    ) {
        while (true) {
            currentCoroutineContext().ensureActive()
            val start = nextChunkStart.getAndAdd(chunkSizeBytes)
            if (start >= expectedTotal) break
            val end = minOf(expectedTotal - 1L, start + chunkSizeBytes - 1L)
            downloadRangeChunk(
                update = update,
                sharedUrl = sharedUrl,
                expectedTotal = expectedTotal,
                expectedEtag = expectedEtag,
                op = op,
                chunkStart = start,
                chunkEnd = end,
                channel = channel,
                downloadedCounter = downloadedCounter,
                progress = progress,
            )
        }
    }

    private suspend fun downloadRangeChunk(
        update: AppUpdate,
        sharedUrl: AtomicReference<String>,
        expectedTotal: Long,
        expectedEtag: String?,
        op: String,
        chunkStart: Long,
        chunkEnd: Long,
        channel: FileChannel,
        downloadedCounter: AtomicLong,
        progress: ProgressThrottle,
    ) {
        var cursor = chunkStart
        var attempt = 0
        val initialScheme = update.apkUrl.toHttpUrl().scheme
        while (cursor <= chunkEnd) {
            currentCoroutineContext().ensureActive()
            val url = sharedUrl.get()
            try {
                var refreshUrl = false
                execute(rangeClient, apkRequest(url, update.versionName, op, rangeStart = cursor, rangeEnd = chunkEnd)) { response ->
                    if ((response.code == 401 || response.code == 403) && url != update.apkUrl) {
                        // Signed CDN redirect expired; fall back to the original GitHub URL to refresh it.
                        sharedUrl.compareAndSet(url, update.apkUrl)
                        refreshUrl = true
                        return@execute
                    }
                    if (response.code != 206) {
                        throw IOException("GitHubからAPKを取得できませんでした（HTTP ${response.code}）。")
                    }
                    val contentRange = parseContentRange(response.header("Content-Range"))
                        ?: throw IOException("更新APKの範囲応答を解釈できませんでした。")
                    if (contentRange.start != cursor || contentRange.end != chunkEnd || contentRange.total != expectedTotal) {
                        throw IOException("更新APKのサイズが一致しません。")
                    }
                    val chunkEtag = response.header("ETag")?.trim()?.takeIf { it.isNotEmpty() }
                    if (expectedEtag != null && chunkEtag != null && chunkEtag != expectedEtag) {
                        throw IOException("更新APKの内容が途中で変更されました。")
                    }
                    val resolved = response.request.url
                    if (url == update.apkUrl && resolved.scheme == initialScheme) {
                        sharedUrl.set(resolved.toString())
                    }
                    val expectedLen = chunkEnd - cursor + 1L
                    val written = writeChunkBody(
                        response = response,
                        channel = channel,
                        startPos = cursor,
                        expectedLength = expectedLen,
                        downloadedCounter = downloadedCounter,
                        progress = progress,
                        onPosition = { cursor = it },
                    )
                    if (written < expectedLen) {
                        throw IOException("更新APKの受信が途中で中断しました。")
                    }
                }
                if (refreshUrl) {
                    attempt++
                    if (attempt > MAX_CHUNK_RETRIES) {
                        throw IOException("GitHubからAPKを取得できませんでした。")
                    }
                    continue
                }
                return
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: IOException) {
                attempt++
                if (attempt > MAX_CHUNK_RETRIES) throw error
                delay(CHUNK_RETRY_DELAY_MS * attempt)
            }
        }
    }

    private suspend fun writeChunkBody(
        response: Response,
        channel: FileChannel,
        startPos: Long,
        expectedLength: Long,
        downloadedCounter: AtomicLong,
        progress: ProgressThrottle,
        onPosition: (Long) -> Unit,
    ): Long {
        val body = response.body
        var position = startPos
        var writtenInChunk = 0L
        body.byteStream().use { input ->
            val buffer = ByteArray(BUFFER_SIZE)
            while (true) {
                currentCoroutineContext().ensureActive()
                val count = input.read(buffer)
                if (count < 0) break
                if (writtenInChunk + count > expectedLength) {
                    throw IOException("更新APKのサイズが一致しません。")
                }
                val byteBuffer = ByteBuffer.wrap(buffer, 0, count)
                while (byteBuffer.hasRemaining()) {
                    val written = channel.write(byteBuffer, position)
                    position += written
                }
                writtenInChunk += count
                onPosition(position)
                val totalDownloaded = downloadedCounter.addAndGet(count.toLong())
                if (totalDownloaded > MAX_APK_BYTES) {
                    throw IOException("更新APKのサイズが上限を超えています。")
                }
                progress.report(totalDownloaded)
            }
        }
        return writtenInChunk
    }

    private suspend fun streamSingleResponse(
        response: Response,
        partial: File,
        expectedSize: Long?,
        onProgress: suspend (AppUpdateDownloadProgress) -> Unit,
    ): Pair<Long, String> {
        val body = response.body
        // The GitHub API asset size remains stable across the release-asset redirect,
        // while the CDN response may omit or alter Content-Length.
        val total = expectedSize ?: body.contentLength().takeIf { length -> length > 0L }
        if (total != null && total > MAX_APK_BYTES) {
            throw IOException("更新APKのサイズが上限を超えています。")
        }
        val digest = MessageDigest.getInstance("SHA-256")
        val progress = ProgressThrottle(total, onProgress)
        var downloaded = 0L
        body.byteStream().use { input ->
            partial.outputStream().buffered(BUFFER_SIZE).use { output ->
                val buffer = ByteArray(BUFFER_SIZE)
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val count = input.read(buffer)
                    if (count < 0) break
                    downloaded += count
                    if (downloaded > MAX_APK_BYTES) {
                        throw IOException("更新APKのサイズが上限を超えています。")
                    }
                    digest.update(buffer, 0, count)
                    output.write(buffer, 0, count)
                    progress.report(downloaded)
                }
            }
        }
        if (expectedSize != null && downloaded != expectedSize) {
            throw IOException("更新APKのサイズが一致しません。")
        }
        progress.report(downloaded, force = true)
        return downloaded to digest.digest().toHexSha256()
    }

    private fun apkRequest(
        url: String,
        versionName: String,
        op: String,
        rangeStart: Long? = null,
        rangeEnd: Long? = null,
    ): Request = Request.Builder()
        .url(url)
        .tag(NetworkTraceParent::class.java, NetworkTraceParent(op))
        .header("Accept", "application/octet-stream")
        .header("User-Agent", "AIPlayground-Android/$versionName")
        .apply {
            if (rangeStart != null && rangeEnd != null) {
                header("Range", "bytes=$rangeStart-$rangeEnd")
            }
        }
        .get()
        .build()

    private suspend fun fetchExpectedHash(url: String, op: String): String {
        return execute(
            client,
            Request.Builder()
                .url(url)
                .tag(NetworkTraceParent::class.java, NetworkTraceParent(op))
                .header("Accept", "text/plain")
                .header("User-Agent", "AIPlayground-Android/update")
                .get()
                .build(),
        ) {
            if (!it.isSuccessful) throw IOException("更新の検証情報を取得できませんでした（HTTP ${it.code}）。")
            val text = readBoundedUtf8(it.body.byteStream(), CHECKSUM_LIMIT)
            CHECKSUM_PATTERN.find(text)?.groupValues?.get(1)?.lowercase()
                ?: throw IOException("更新の検証情報を解釈できませんでした。")
        }
    }

    /** Keep cancellation attached until the body is consumed, not just until headers arrive. */
    private suspend fun <T> execute(
        httpClient: OkHttpClient,
        request: Request,
        consume: suspend (Response) -> T,
    ): T = coroutineScope {
        val call = httpClient.newCall(request)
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
                continuation.resume(response) { response.close() }
            }
        })
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered(BUFFER_SIZE).use { input ->
            val buffer = ByteArray(BUFFER_SIZE)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().toHexSha256()
    }

    private class ProgressThrottle(
        private val total: Long?,
        private val onProgress: suspend (AppUpdateDownloadProgress) -> Unit,
    ) {
        private val mutex = Mutex()
        private val lastReportedBytes = AtomicLong(-1L)
        private val lastReportedNanos = AtomicLong(0L)

        suspend fun report(downloaded: Long, force: Boolean = false) {
            val now = System.nanoTime()
            if (!force) {
                val prevBytes = lastReportedBytes.get()
                val prevNanos = lastReportedNanos.get()
                if (prevBytes >= 0L &&
                    downloaded - prevBytes < PROGRESS_STEP_BYTES &&
                    now - prevNanos < PROGRESS_INTERVAL_NANOS
                ) {
                    return
                }
                if (!mutex.tryLock()) return
            } else {
                mutex.lock()
            }
            try {
                if (downloaded > lastReportedBytes.get() || (force && lastReportedBytes.get() < 0L)) {
                    lastReportedBytes.set(downloaded)
                    lastReportedNanos.set(System.nanoTime())
                    onProgress(AppUpdateDownloadProgress(downloaded, total))
                }
            } finally {
                mutex.unlock()
            }
        }
    }

    companion object {
        private const val BUFFER_SIZE = 64 * 1024
        private const val CHECKSUM_LIMIT = 4096
        private const val MAX_APK_BYTES = 512L * 1024L * 1024L
        private const val MIN_PARALLEL_BYTES = 2L * 1024L * 1024L
        private const val CHUNK_SIZE_BYTES = 2L * 1024L * 1024L
        private const val PARALLEL_CONNECTIONS = 4
        private const val MAX_CHUNK_RETRIES = 2
        private const val CHUNK_RETRY_DELAY_MS = 500L
        private const val PROGRESS_STEP_BYTES = 256L * 1024L
        private const val PROGRESS_INTERVAL_NANOS = 100_000_000L
        private val CHECKSUM_PATTERN = Regex("(?i)\\b([0-9a-f]{64})\\b")
        private val CONTENT_RANGE_PATTERN = Regex("^bytes\\s+(\\d+)-(\\d+)/(\\d+)$", RegexOption.IGNORE_CASE)

        private fun parseContentRange(header: String?): ContentRange? {
            val match = CONTENT_RANGE_PATTERN.matchEntire(header?.trim().orEmpty()) ?: return null
            val start = match.groupValues[1].toLongOrNull() ?: return null
            val end = match.groupValues[2].toLongOrNull() ?: return null
            val total = match.groupValues[3].toLongOrNull() ?: return null
            if (start < 0L || end < start || total <= end) return null
            return ContentRange(start, end, total)
        }

        private fun ByteArray.toHexSha256(): String =
            joinToString("") { byte -> "%02x".format(byte) }
    }
}
