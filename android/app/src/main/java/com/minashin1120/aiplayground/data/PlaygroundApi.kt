package com.minashin1120.aiplayground.data

import com.minashin1120.aiplayground.BuildConfig
import com.minashin1120.aiplayground.data.direct.readSse
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.delay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.CookieJar
import okhttp3.EventListener
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Protocol
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.EOFException
import java.net.SocketException
import java.net.SocketTimeoutException
import java.util.concurrent.TimeUnit
import javax.net.SocketFactory

/**
 * Cookie-less HTTP client for the Playground server. With no [fixedOrigin] it follows the active server
 * ([ServerOrigin.current]) so switching servers on the login screen does not need a new instance.
 */
class PlaygroundApi internal constructor(
    private val fixedOrigin: HttpUrl?,
    socketFactory: SocketFactory = SocketFactory.getDefault(),
) {
    constructor() : this(null)
    private val origin: HttpUrl get() = fixedOrigin ?: ServerOrigin.current
    private val jsonType = "application/json; charset=utf-8".toMediaType()
    // Keep uploads, short requests and streams on separate HTTP/1.1 connections.
    // A stalled multiplexed connection must not hold settings, heartbeat and release notes together.
    private val normal = OkHttpClient.Builder()
        .dns(NetworkDns).protocols(listOf(Protocol.HTTP_1_1)).cookieJar(CookieJar.NO_COOKIES)
        .socketFactory(socketFactory)
        .followRedirects(false).followSslRedirects(false).retryOnConnectionFailure(false)
        .eventListenerFactory { NetworkTrace(serverCallListener(), 1, { call -> call.request().tag(HttpTrace::class.java)?.op }) }
        .connectTimeout(15, TimeUnit.SECONDS).readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(120, TimeUnit.SECONDS).callTimeout(180, TimeUnit.SECONDS).build()
    // Read-only calls may recover a stale pooled socket. Mutations are never automatically replayed.
    private val reads = normal.newBuilder().retryOnConnectionFailure(true).build()
    // Probes must not queue behind settings or file transfers.
    private val heartbeat = reads.newBuilder().dispatcher(okhttp3.Dispatcher())
        .connectionPool(okhttp3.ConnectionPool()).build()
    // Mobile sends can finish locally before the proxy has delivered the entire body.
    // Keep slow uploads away from ordinary reads and allow the server's final response to arrive.
    // Mutations still have a total deadline and must never be replayed automatically.
    private val uploads = normal.newBuilder().dispatcher(okhttp3.Dispatcher())
        .connectionPool(okhttp3.ConnectionPool()).readTimeout(120, TimeUnit.SECONDS).build()
    private val streaming = normal.newBuilder().dispatcher(okhttp3.Dispatcher())
        .connectionPool(okhttp3.ConnectionPool()).readTimeout(660, TimeUnit.SECONDS)
        .callTimeout(0, TimeUnit.SECONDS).build()
    /**
     * Images from other sites inside answers (Web renders them with `<img>`). A separate client that never
     * carries the token or cookies; only https, and redirects may not leave https.
     */
    private val external = OkHttpClient.Builder().cookieJar(CookieJar.NO_COOKIES)
        .followRedirects(true).followSslRedirects(false).retryOnConnectionFailure(true)
        .connectTimeout(15, TimeUnit.SECONDS).readTimeout(20, TimeUnit.SECONDS).callTimeout(40, TimeUnit.SECONDS).build()

    internal fun url(path: String): HttpUrl {
        require(path.startsWith('/') && !path.startsWith("//")) { "Invalid API path" }
        val base = origin
        val result = requireNotNull(base.resolve(path))
        require(result.scheme == base.scheme && result.host == base.host && result.port == base.port)
        return result
    }
    private fun request(path: String, token: String?): Request.Builder = Request.Builder().url(url(path))
        .header("User-Agent", "AIPlayground-Android/${BuildConfig.VERSION_NAME}")
        .apply { if (token != null) header("Authorization", "Bearer $token") }

    /** Web `ProgressSpinner`: requests the user waits for, shown by the global spinner. */
    val progress = ProgressTracker()

    /** A successful application response is stronger evidence than a concurrent failed probe. */
    @Volatile var onSuccessfulServerResponse: ((HttpUrl) -> Unit)? = null

    /** TLS socket closure can perform network I/O, including when called from Activity.onStart. */
    suspend fun discardIdleConnections() = withContext(Dispatchers.IO) {
        setOf(normal.connectionPool, streaming.connectionPool, uploads.connectionPool, heartbeat.connectionPool, external.connectionPool).forEach { pool ->
            try {
                pool.evictAll()
            } catch (e: Exception) {
                // Cleanup is best effort; a failed close must not crash a lifecycle callback.
                Diagnostics.failure("error", e)
            }
        }
    }

    private class HttpTrace(val op: String = java.util.UUID.randomUUID().toString())

    private fun serverCallListener(): EventListener = object : EventListener() {
        private val started = System.currentTimeMillis()
        override fun requestHeadersStart(call: Call) {
            ActivityLog.log("http", "phase" to "start", "method" to call.request().method,
                "parent_op" to call.request().tag(HttpTrace::class.java)?.op,
                "path" to call.request().url.encodedPath, "ms" to System.currentTimeMillis() - started)
        }
        override fun requestBodyStart(call: Call) {
            ActivityLog.log("http", "type" to "start", "phase" to "start", "parent_op" to call.request().tag(HttpTrace::class.java)?.op,
                "method" to call.request().method, "path" to call.request().url.encodedPath, "ms" to System.currentTimeMillis() - started)
        }
        override fun requestBodyEnd(call: Call, byteCount: Long) {
            ActivityLog.log("http", "type" to "start", "phase" to "done", "parent_op" to call.request().tag(HttpTrace::class.java)?.op,
                "method" to call.request().method, "path" to call.request().url.encodedPath,
                "bytes" to byteCount, "ms" to System.currentTimeMillis() - started)
        }
        private fun record(call: Call, failure: IOException) {
            ActivityLog.log("http.read_error", "parent_op" to call.request().tag(HttpTrace::class.java)?.op, "method" to call.request().method,
                "path" to call.request().url.encodedPath, "error" to failure.javaClass.simpleName,
                "ms" to System.currentTimeMillis() - started)
        }
        override fun requestFailed(call: Call, ioe: IOException) { record(call, ioe) }
        override fun responseFailed(call: Call, ioe: IOException) { record(call, ioe) }
    }

    /**
     * Runs [req]; unless [track] is false (streams with their own flow, file bytes the Web loads through
     * `<img>`/links) or the request is passive, it is shown by [progress] like the Web `fetch` hook.
     */
    private suspend fun <T> execute(req: Request, client: OkHttpClient = normal, track: Boolean = true, consume: (Response) -> T): T {
        val path = req.url.encodedPath
        val operation = if (track && !ProgressText.isPassive(path)) progress.start(ProgressText.forRequest(req.method, path)) else null
        try { return executeUntracked(req, client, consume) } finally { operation?.finish() }
    }

    private suspend fun <T> executeUntracked(req: Request, client: OkHttpClient, consume: (Response) -> T): T =
        suspendCancellableCoroutine { continuation ->
            val trace = HttpTrace()
            val call = client.newCall(req.newBuilder().tag(HttpTrace::class.java, trace).build())
            val started = System.currentTimeMillis()
            // ログの収集を強化: method, path (no query), status and time; never the body.
            val host = if (client === external) req.url.host else null
            continuation.invokeOnCancellation {
                call.cancel()
                ActivityLog.log("http.cancel", "parent_op" to trace.op, "method" to req.method, "host" to host, "path" to req.url.encodedPath,
                    "ms" to System.currentTimeMillis() - started)
            }
            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    ActivityLog.log("http.error", "parent_op" to trace.op, "method" to req.method, "host" to host, "path" to req.url.encodedPath,
                        "ms" to System.currentTimeMillis() - started, "error" to e.javaClass.simpleName, "message" to e.message)
                    if (continuation.isActive) continuation.resumeWith(Result.failure(e))
                }
                override fun onResponse(call: Call, response: Response) {
                    ActivityLog.log("http", "phase" to "done", "parent_op" to trace.op, "method" to req.method, "host" to host, "path" to req.url.encodedPath,
                        "op" to response.header("X-Diagnostic-ID"), "status" to response.code, "ms" to System.currentTimeMillis() - started,
                        "type" to response.header("Content-Type")?.substringBefore(';'))
                    val result = runCatching { response.use { consume(it) } }
                    if (result.isSuccess && response.isSuccessful && client !== external) {
                        runCatching { onSuccessfulServerResponse?.invoke(req.url) }
                    }
                    if (result.isFailure) ActivityLog.log("http.read_error", "parent_op" to trace.op, "path" to req.url.encodedPath,
                        "ms" to System.currentTimeMillis() - started, "error" to result.exceptionOrNull()?.javaClass?.simpleName)
                    else ActivityLog.log("http", "type" to "done", "phase" to "done", "parent_op" to trace.op,
                        "method" to req.method, "path" to req.url.encodedPath, "ms" to System.currentTimeMillis() - started)
                    if (continuation.isActive) continuation.resumeWith(result)
                }
            })
        }

    /**
     * Called for every `account_locked` response (message, remaining seconds), like the Web `apiFetch`
     * that opens the lock overlay whichever request hit the lock.
     */
    @Volatile var onAccountLocked: ((String, Long) -> Unit)? = null

    private fun error(response: Response): ApiException {
        val payload = runCatching {
            JSONObject(readBoundedUtf8(response.body.byteStream(), 1024 * 1024))
        }.getOrElse { JSONObject().put("error", "サーバーとの通信に失敗しました（HTTP ${response.code}）。") }
        val exception = ApiException(response.code, payload, response.header("Retry-After")?.toLongOrNull() ?: 5)
        if (exception.code == "account_locked") {
            onAccountLocked?.invoke(payload.optString("message").ifBlank { "アカウントが一時的にロックされています。" },
                payload.optLong("remaining_seconds", 600))
        }
        return exception
    }
    private fun jsonResponse(response: Response): JSONObject {
        if (!response.isSuccessful) throw error(response)
        if (response.body.contentType()?.subtype != "json") throw IOException("JSON以外の応答です。Webで接続状態を確認してください。")
        return JSONObject(readBoundedUtf8(response.body.byteStream(), 8 * 1024 * 1024))
    }
    suspend fun get(path: String, token: String? = null): JSONObject = execute(
        request(path, token).header("Accept", "application/json").build(),
        client = if (path.startsWith("/api/version?heartbeat=")) heartbeat else reads, consume = ::jsonResponse)
    suspend fun getText(path: String, limit: Int = 1024 * 1024): String = execute(
        request(path, null).header("Accept", "text/markdown").get().build(), client = reads
    ) { response ->
        if (!response.isSuccessful) throw error(response)
        if (response.body.contentType()?.type != "text") throw IOException("テキスト以外の更新履歴です。")
        readBoundedUtf8(response.body.byteStream(), limit)
    }
    /** Some existing endpoints (for example `/api/skills`) return a top-level JSON array. */
    suspend fun getArray(path: String, token: String? = null): JSONArray = execute(
        request(path, token).header("Accept", "application/json").build(), client = reads
    ) { response ->
        if (!response.isSuccessful) throw error(response)
        if (response.body.contentType()?.subtype != "json") throw IOException("JSON以外の応答です。Webで接続状態を確認してください。")
        JSONArray(readBoundedUtf8(response.body.byteStream(), 8 * 1024 * 1024))
    }
    suspend fun post(path: String, payload: JSONObject, token: String? = null): JSONObject = execute(
        request(path, token).header("Accept", "application/json")
            .post(payload.toString().toRequestBody(jsonType)).build(), consume = ::jsonResponse)
    /** POST that may run for minutes on the server (account import). */
    suspend fun postLong(path: String, payload: JSONObject, token: String): JSONObject = execute(
        request(path, token).header("Accept", "application/json")
            .post(payload.toString().toRequestBody(jsonType)).build(), client = streaming, consume = ::jsonResponse)
    suspend fun put(path: String, payload: JSONObject, token: String): JSONObject = execute(
        request(path, token).header("Accept", "application/json")
            .put(payload.toString().toRequestBody(jsonType)).build(), consume = ::jsonResponse)
    suspend fun delete(path: String, token: String): JSONObject = execute(
        request(path, token).delete().build(), consume = ::jsonResponse)

    /** Sends a bounded binary chunk to an authenticated streaming endpoint. */
    suspend fun postBytes(path: String, bytes: ByteArray, contentType: String, token: String): JSONObject = execute(
        request(path, token).header("Accept", "application/json")
            .post(bytes.toRequestBody(contentType.toMediaType())).build(), track = false, consume = ::jsonResponse)

    /** Reads an authenticated Server-Sent Events response without retaining it. */
    suspend fun streamSse(path: String, token: String, onEvent: (JSONObject) -> Unit) {
        execute(request(path, token).header("Accept", "text/event-stream").get().build(), streaming, track = false) { response ->
            if (!response.isSuccessful) throw error(response)
            readSse(response.body.source(), maxLine = 2L * 1024 * 1024) { event ->
                runCatching { onEvent(JSONObject(event.data)) }
                true
            }
        }
    }

    /** Downloads a bounded binary response (used by the rich-paste PDF action). */
    suspend fun postBytesResponse(path: String, payload: JSONObject, token: String, limit: Long = 32L * 1024 * 1024): Pair<ByteArray, String> = execute(
        request(path, token).header("Accept", "application/pdf")
            .post(payload.toString().toRequestBody(jsonType)).build()
    ) { response ->
        if (!response.isSuccessful) throw error(response)
        readBoundedBytes(response.body.byteStream(), limit) to (response.header("X-Rich-Paste-Filename") ?: "clipboard.pdf")
    }

    /** Web `chat_copy`: an attachment kept only on this device, added to the chat copy of feedback [feedbackId]. */
    suspend fun uploadFeedbackChatFile(feedbackId: String, reference: String, name: String, file: File, mime: String, token: String, replyId: Int? = null): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("ref", reference)
            .apply { if (replyId != null) addFormDataPart("reply_id", replyId.toString()) }
            .addFormDataPart("file", name, file.asRequestBody(mime.ifBlank { "application/octet-stream" }.toMediaType())).build()
        return execute(request("/api/feedback/$feedbackId/chat_files", token).post(multipart).build(), client = streaming, consume = ::jsonResponse)
    }

    /**
     * Web `/api/feedback/<id>/images`: the images attached to feedback [feedbackId], sent after the feedback itself;
     * with [replyId], Web `/api/feedback/<id>/replies/<reply id>/images` for that reply.
     */
    suspend fun uploadFeedbackImages(feedbackId: String, images: List<FeedbackImage>, token: String, replyId: Int? = null): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM).apply {
            images.forEach { addFormDataPart("images", it.name, it.bytes.toRequestBody(it.mime.toMediaType())) }
        }.build()
        val path = if (replyId == null) "/api/feedback/$feedbackId/images" else "/api/feedback/$feedbackId/replies/$replyId/images"
        return execute(request(path, token).post(multipart).build(), client = streaming, consume = ::jsonResponse)
    }

    /**
     * CDN-safe chunked upload for administrator feedback/reply attachments of any size.
     * Streams chunks from [file] directly so large files never load wholly into memory.
     */
    suspend fun uploadFeedbackFileChunked(
        feedbackId: String,
        name: String,
        mime: String,
        file: File,
        token: String,
        replyId: Int? = null,
    ): JSONObject {
        val totalSize = file.length()
        val initBody = JSONObject()
            .put("filename", name)
            .put("size", totalSize)
            .apply { if (replyId != null) put("reply_id", replyId) }
        val initReply = postLong("/api/feedback/$feedbackId/images/chunk/init", initBody, token)
        val uploadId = initReply.optString("upload_id")
        if (uploadId.isBlank()) throw IOException("分割アップロードの初期化に失敗しました")
        val chunkSize = initReply.optInt("chunk_size", FEEDBACK_CHUNK_BYTES).coerceAtLeast(1)
        val totalChunks = initReply.optInt("total_chunks", 0)
        val safeMime = runCatching { mime.toMediaType() }.getOrElse { "application/octet-stream".toMediaType() }
        java.io.FileInputStream(file).use { input ->
            val buffer = ByteArray(chunkSize)
            for (index in 0 until totalChunks) {
                var offset = 0
                val expected = minOf(chunkSize.toLong(), totalSize - index.toLong() * chunkSize.toLong()).toInt()
                while (offset < expected) {
                    val read = input.read(buffer, offset, expected - offset)
                    if (read <= 0) throw IOException("ファイルの読み取りに失敗しました")
                    offset += read
                }
                val chunkBody = buffer.toRequestBody(safeMime, 0, offset)
                val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
                    .addFormDataPart("upload_id", uploadId)
                    .addFormDataPart("index", index.toString())
                    .apply { if (replyId != null) addFormDataPart("reply_id", replyId.toString()) }
                    .addFormDataPart("chunk", name, chunkBody)
                    .build()
                execute(request("/api/feedback/$feedbackId/images/chunk", token).post(multipart).build(), client = uploads, consume = ::jsonResponse)
            }
        }
        val completeBody = JSONObject()
            .put("upload_id", uploadId)
            .apply { if (replyId != null) put("reply_id", replyId) }
        return postLong("/api/feedback/$feedbackId/images/chunk/complete", completeBody, token)
    }

    suspend fun upload(name: String, body: RequestBody, token: String): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", name, body).build()
        return execute(request("/upload", token).post(multipart).build(), client = uploads, consume = ::jsonResponse)
    }

    /**
     * Web one-shot speech-to-speech (`POST /sts`): the recorded clip plus the dock settings. Each response
     * line (NDJSON, or the single JSON object of the synchronous path) is passed to [onLine].
     */
    suspend fun sts(file: File, fields: Map<String, String>, token: String, onLine: (JSONObject) -> Unit) {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", file.name, file.asRequestBody("audio/mp4".toMediaType()))
            .apply { fields.forEach { (key, value) -> addFormDataPart(key, value) } }
            .build()
        execute(request("/sts", token).post(multipart).build(), streaming, track = false) { response ->
            if (!response.isSuccessful) throw error(response)
            val source = response.body.source()
            while (!source.exhausted()) {
                // The synchronous path answers with one JSON object that may lack the final newline.
                val line = source.readUtf8Line() ?: break
                if (line.isBlank()) continue
                onLine(JSONObject(line))
            }
        }
    }

    /** Web `/transcribe`: a recorded clip for the STT API or the current LLM ([llmModel]). */
    suspend fun transcribe(file: File, llmModel: String, token: String): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("file", file.name, file.asRequestBody("audio/mp4".toMediaType()))
            .addFormDataPart("llm_model", llmModel)
            .build()
        return execute(request("/transcribe", token).post(multipart).build(), client = streaming) { response ->
            val payload = runCatching { JSONObject(readBoundedUtf8(response.body.byteStream(), 1024 * 1024)) }.getOrElse { JSONObject() }
            if (!response.isSuccessful && payload.length() == 0) throw error(response)
            payload
        }
    }

    /** Starts a resumable chunk session; the server returns its fixed chunk size. */
    suspend fun uploadInit(filename: String, size: Long, token: String): JSONObject =
        post("/upload/init", JSONObject().put("filename", filename).put("size", size), token)

    suspend fun uploadChunk(uploadId: String, index: Int, total: Int, chunk: ByteArray, token: String, onProgress: (Long) -> Unit = {}): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("upload_id", uploadId)
            .addFormDataPart("index", index.toString())
            .addFormDataPart("total", total.toString())
            .addFormDataPart("chunk", "chunk", uploadBytesBody(chunk, "application/octet-stream", onProgress))
            .build()
        return execute(request("/upload/chunk", token).post(multipart).build(), client = uploads, consume = ::jsonResponse)
    }

    suspend fun uploadComplete(uploadId: String, token: String): JSONObject =
        execute(request("/upload/complete", token).post(JSONObject().put("upload_id", uploadId).toString().toRequestBody(jsonType)).build(),
            client = uploads, consume = ::jsonResponse)

    /** Account ZIP import reuses the Web chunked-upload routes with the bearer token. */
    suspend fun accountImportStart(size: Long, token: String): JSONObject =
        post("/api/account/import/upload/start", JSONObject().put("size", size), token)

    suspend fun accountImportChunk(uploadId: String, index: Int, chunk: ByteArray, token: String): JSONObject {
        val multipart = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("index", index.toString())
            .addFormDataPart("chunk", "chunk", chunk.toRequestBody("application/octet-stream".toMediaType()))
            .build()
        return execute(request("/api/account/import/upload/$uploadId/chunk", token).post(multipart).build(), consume = ::jsonResponse)
    }

    suspend fun accountImportComplete(uploadId: String, token: String): JSONObject =
        post("/api/account/import/upload/$uploadId/complete", JSONObject(), token)

    suspend fun accountImportCancel(uploadId: String, token: String): JSONObject =
        delete("/api/account/import/upload/$uploadId", token)

    suspend fun accountImport(
        uploadId: String,
        categories: String,
        token: String,
        confirmSettings: Boolean = false,
    ): JSONObject =
        post("/api/account/import", JSONObject()
            .put("upload_id", uploadId)
            .put("categories", categories)
            .put("confirm_settings", confirmSettings), token)

    /**
     * NDJSON chat stream. It is not tracked automatically: the caller drives a `chat` flow with
     * [onAccepted] (headers received) and each event, like the Web manual spinner flow.
     */
    suspend fun stream(path: String, payload: JSONObject, token: String, onAccepted: () -> Unit = {}, onEvent: (JSONObject) -> Unit) {
        val req = request(path, token).header("Accept", "application/x-ndjson")
            .post(payload.toString().toRequestBody(jsonType)).build()
        execute(req, streaming, track = false) { response ->
            if (!response.isSuccessful) throw error(response)
            if (response.body.contentType()?.subtype != "x-ndjson") throw IOException("チャットの応答形式が正しくありません。")
            onAccepted()
            val source = response.body.source()
            var terminal = false
            while (!source.exhausted()) {
                val line = source.readUtf8LineStrict(8L * 1024 * 1024)
                if (line.isBlank()) continue
                val event = JSONObject(line)
                onEvent(event)
                if (event.optString("type") in setOf("done", "error")) { terminal = true; break }
            }
            if (!terminal) throw IOException("通信が中断されました。再接続して保存済みの履歴を確認してください。")
        }
    }

    private fun filePath(ref: String, thumbnail: Boolean): String =
        origin.newBuilder().addPathSegment("files").apply {
            if (thumbnail) addPathSegment("thumb")
            ref.split('/').forEach { addPathSegment(it) }
        }.build().encodedPath

    suspend fun download(reference: String, destination: File, token: String): String {
        // Never attach credentials to a provider URL or another origin.
        val ref = fileReferencePath(reference) ?: throw IOException("添付の参照が不正です。")
        val path = filePath(ref, thumbnail = false)
        return execute(request(path, token).build(), client = reads, track = false) { response ->
            if (!response.isSuccessful) throw error(response)
            val mime = response.body.contentType()?.let { "${it.type}/${it.subtype}" } ?: "application/octet-stream"
            var count = 0L
            try {
                response.body.byteStream().use { input -> destination.outputStream().use { output ->
                    val buffer = ByteArray(8192)
                    while (true) {
                        val size = input.read(buffer)
                        if (size < 0) break
                        count += size
                        if (count > 100L * 1024 * 1024) throw IOException("添付が100MiBを超えています。Webから取得してください。")
                        output.write(buffer, 0, size)
                    }
                } }
            } catch (e: Exception) { destination.delete(); throw e }
            mime
        }
    }

    /** Streams an authenticated same-origin download (account export ZIP) into [output]. */
    suspend fun downloadTo(path: String, token: String, output: java.io.OutputStream, onProgress: (Long) -> Unit) {
        execute(request(path, token).build(), client = streaming, track = false) { response ->
            if (!response.isSuccessful) throw error(response)
            var count = 0L
            response.body.byteStream().use { input ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val size = input.read(buffer)
                    if (size < 0) break
                    output.write(buffer, 0, size)
                    count += size
                    onProgress(count)
                }
            }
            output.flush()
        }
    }

    /** Loads a same-origin attachment or its WebP thumbnail within a byte budget. */
    suspend fun loadExternalImage(url: String, limit: Long): ByteArray {
        val target = url.toHttpUrlOrNull()?.takeIf { it.scheme == "https" && it.host.isNotBlank() } ?: throw IOException("画像のURLが不正です。")
        val req = Request.Builder().url(target).header("User-Agent", "AIPlayground-Android/${BuildConfig.VERSION_NAME}").build()
        return execute(req, external, track = false) { response ->
            if (!response.isSuccessful || response.request.url.scheme != "https") throw IOException("画像を取得できませんでした。")
            readBoundedBytes(response.body.byteStream(), limit)
        }
    }

    suspend fun loadFileBytes(reference: String, token: String, thumbnail: Boolean, limit: Long): ByteArray {
        val ref = fileReferencePath(reference) ?: throw IOException("添付の参照が不正です。")
        val req = request(filePath(ref, thumbnail), token).build()
        return retryAttachmentRead {
            execute(req, client = reads, track = false) { response ->
                if (!response.isSuccessful) throw error(response)
                readBoundedBytes(response.body.byteStream(), limit)
            }
        }
    }
}

/** Retry only interrupted attachment GETs; keep HTTP, TLS and byte-budget failures terminal. */
internal suspend fun <T> retryAttachmentRead(read: suspend () -> T): T {
    var retries = 0
    while (true) {
        try { return read() }
        catch (e: IOException) {
            if (retries >= 2 || (e !is SocketException && e !is SocketTimeoutException && e !is EOFException)) throw e
            // Each attempt retains the normal HTTP start/result/failure logging. Cancellation stops the delay.
            delay(500L * ++retries)
        }
    }
}

/** An image attached to a feedback: [mime] is one of image/png, image/jpeg, image/webp, image/gif. */
class FeedbackImage(val name: String, val mime: String, val bytes: ByteArray)

internal const val FEEDBACK_CHUNK_BYTES = 10 * 1024 * 1024

/** Reports actual file bytes written, excluding multipart framing. */
internal fun uploadBytesBody(bytes: ByteArray, mime: String, onProgress: (Long) -> Unit = {}): RequestBody =
    object : RequestBody() {
        override fun contentType() = mime.toMediaType()
        override fun contentLength() = bytes.size.toLong()
        override fun writeTo(sink: okio.BufferedSink) {
            var offset = 0
            while (offset < bytes.size) {
                val count = minOf(64 * 1024, bytes.size - offset)
                sink.write(bytes, offset, count)
                offset += count
                onProgress(offset.toLong())
            }
        }
    }
