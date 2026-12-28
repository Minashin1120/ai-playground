package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.isGeminiFlexModel
import java.util.Base64
import java.util.IdentityHashMap
import kotlinx.coroutines.delay
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.URLEncoder
import kotlin.math.abs

/**
 * Gemini `streamGenerateContent` (SSE) from the device, as the Web browser fast mode and the server's
 * Gemini branch do: history with inline images/PDF (videos and large files through the Files API),
 * `thinkingConfig`, Google Search / URL context / Maps / code execution tools, thought signatures, and
 * generated images.
 */
class GeminiDirect(
    private val http: DirectHttp,
    private val baseUrl: String = "https://generativelanguage.googleapis.com",
    /** Vertex AI instead of the Gemini API key (server `gemini_backend = vertex_ai`). */
    private val vertex: VertexTarget? = null,
) : DirectEngine {
    override suspend fun run(request: DirectRequest, emit: (JSONObject) -> Unit, onProgress: (String, String) -> Unit): DirectResult =
        generate(imageRequest(request), emit, onProgress)

    private suspend fun generate(request: DirectRequest, emit: (JSONObject) -> Unit, onProgress: (String, String) -> Unit): DirectResult {
        if (request.model.equals(NANO_BANANA_21, ignoreCase = true) || request.model.equals(NANO_BANANA_3, ignoreCase = true)) {
            return runNanoBanana21(request, emit, onProgress)
        }
        val model = request.model
        val content = StringBuilder()
        val thought = StringBuilder()
        val signatures = mutableListOf<String>()
        val files = mutableListOf<DirectOutputFile>()
        var streamedImages = 0
        var usage: JSONObject? = null
        var finishReason: String? = null
        var blockReason: String? = null
        var searching = false
        val grounding = GeminiGrounding()
        val modelText = StringBuilder()
        var pythonId: String? = null
        var pythonCode = ""
        val started = System.currentTimeMillis()
        val uploads = if (vertex == null) uploadLargeFiles(request, emit) else emptyMap()
        val payload = buildPayload(request, uploads)
        Diagnostics.log("gemini.payload", "uploaded" to uploads.size, "vertex" to (vertex != null),
            "inline_bytes" to request.turns.sumOf { turn -> turn.attachments.filter { it !in uploads.keys }.sumOf { it.bytes?.size?.toLong() ?: 0L } },
            "ms" to System.currentTimeMillis() - started, "memory" to Diagnostics.memory())
        emit(event("status", "Geminiへ直接送信中..."))
        var chunks = 0
        val url = vertex?.modelUrl(URLEncoder.encode(model, "UTF-8"), "streamGenerateContent?alt=sse")
            ?: "$baseUrl/v1beta/models/${URLEncoder.encode(model, "UTF-8")}:streamGenerateContent?alt=sse"
        val headers = if (vertex != null) mapOf("Authorization" to "Bearer ${vertex.token()}") else mapOf("x-goog-api-key" to request.apiKey)
        val requestStarted = System.currentTimeMillis()
        val flexActive = request.options.flag("gemini_flex") && isGeminiFlexModel(model)
        val skills = request.options.optJSONArray("skills")
        val contents = payload.optJSONArray("contents") ?: JSONArray()
        var activePayload = payload
        var round = 0
        while (true) {
            val skillCalls = mutableListOf<JSONObject>()
            var flexAttempts = 0
            while (true) {
                var receivedPayload = false
                try {
                    // Code execution can return a base64 image larger than an ordinary text delta.
                    http.postSse(url, headers, activePayload, maxLine = 32L * 1024 * 1024) { sse ->
                        if (chunks++ == 0) Diagnostics.log("gemini.first_chunk", "ms" to System.currentTimeMillis() - requestStarted)
                        if (sse.data.isBlank() || sse.data == "[DONE]") return@postSse true
                        val chunk = runCatching { JSONObject(sse.data) }.getOrNull() ?: return@postSse true
                        chunk.optJSONObject("error")?.let { throw DirectApiException(it.optInt("code"), it.optString("message").ifBlank { "Gemini API error" }) }
                        receivedPayload = true
                        chunk.optJSONObject("usageMetadata")?.let { usage = it }
                        chunk.optJSONObject("promptFeedback")?.optString("blockReason")
                            ?.takeIf { it.isNotBlank() }?.let { blockReason = it }
                        val candidates = chunk.optJSONArray("candidates") ?: JSONArray()
                        for (c in 0 until candidates.length()) {
                            val candidate = candidates.optJSONObject(c) ?: continue
                            candidate.optString("finishReason").takeIf { it.isNotBlank() }?.let { finishReason = it }
                            if (candidate.has("groundingMetadata") && !searching) {
                                searching = true
                                emit(event("search_status", "searching"))
                            }
                            grounding.collect(candidate)
                            val parts = candidate.optJSONObject("content")?.optJSONArray("parts") ?: continue
                            for (p in 0 until parts.length()) {
                                val part = parts.optJSONObject(p) ?: continue
                                part.optString("thoughtSignature").takeIf { it.isNotBlank() && it !in signatures }?.let { signatures += it }
                                part.optJSONObject("functionCall")?.let { call ->
                                    val name = call.optString("name")
                                    if ((name == SkillTool.NAME && skills != null && skills.length() > 0) ||
                                        (name == ProjectFileTool.NAME && request.readProjectFile != null)
                                    ) {
                                        skillCalls += JSONObject().put("name", name)
                                            .put("args", call.optJSONObject("args") ?: JSONObject())
                                    }
                                }
                                part.optJSONObject("executableCode")?.let { code ->
                                    pythonId = "py_${System.nanoTime()}"
                                    pythonCode = code.optString("code")
                                    content.append("\n```python\n").append(pythonCode).append("\n```\n")
                                    emit(event("python", JSONObject().put("id", pythonId).put("code", pythonCode)))
                                }
                                part.optJSONObject("codeExecutionResult")?.let { result ->
                                    val output = result.optString("output")
                                    content.append("\n**Output:**\n```\n").append(output).append("\n```\n")
                                    content.append(com.minashin1120.aiplayground.data.pythonExecutionMarkdown(
                                        com.minashin1120.aiplayground.data.PythonExecution(pythonCode, output)))
                                    emit(event("python", JSONObject().put("id", pythonId ?: "py_${System.nanoTime()}").put("code", pythonCode).put("output", output)))
                                }
                                part.optJSONObject("inlineData")?.let { data ->
                                    val mime = data.optString("mimeType").ifBlank { "image/png" }
                                    val bytes = runCatching { Base64.getDecoder().decode(data.optString("data")) }.getOrNull()
                                    if (bytes != null && bytes.isNotEmpty() && (!part.optBoolean("thought") || pythonId != null)) {
                                        val file = DirectOutputFile("gemini_${System.nanoTime()}.${extensionFor(mime)}", mime, bytes)
                                        streamedImages++
                                        val saved = request.saveOutput?.invoke(file)
                                        if (saved == null) files += file
                                        else {
                                            val markdown = "\n![Agentic View]($saved)\n"
                                            content.append(markdown)
                                            emit(event("content", markdown))
                                        }
                                    }
                                }
                                val text = part.optString("text")
                                if (text.isNotEmpty()) {
                                    if (part.optBoolean("thought")) { thought.append(text); emit(event("thought", text)) }
                                    else { content.append(text); modelText.append(text); emit(event("content", text)) }
                                }
                            }
                        }
                        onProgress(content.toString(), thought.toString())
                        true
                    }
                    break
                } catch (e: DirectApiException) {
                    val isFlex503 = flexActive && (e.status == 503 || e.message.contains("UNAVAILABLE", ignoreCase = true))
                    if (!isFlex503 || receivedPayload) throw e
                    flexAttempts++
                    val delayMs = minOf(30_000L, 5_000L * (1L shl minOf(flexAttempts - 1, 3)))
                    Diagnostics.log("gemini.flex_retry", "count" to flexAttempts, "ms" to delayMs, "status" to e.status)
                    emit(event("status", "Gemini Flexが混雑しています (503)。${delayMs / 1000}秒後に自動再試行します（${flexAttempts}回目）..."))
                    delay(delayMs)
                }
            }
            if (skillCalls.isEmpty() || round >= 3) break
            round++
            val modelParts = JSONArray()
            skillCalls.forEach { call ->
                modelParts.put(JSONObject().put("functionCall", JSONObject()
                    .put("name", call.optString("name")).put("args", call.optJSONObject("args") ?: JSONObject())))
            }
            contents.put(JSONObject().put("role", "model").put("parts", modelParts))
            val responseParts = JSONArray()
            skillCalls.forEach { call ->
                val fnName = call.optString("name")
                val args = call.optJSONObject("args") ?: JSONObject()
                val fnResult = when (fnName) {
                    SkillTool.NAME -> SkillTool.execute(skills, args.optString("name"))
                    ProjectFileTool.NAME -> request.readProjectFile?.invoke(
                        args.optString("name"),
                        args.optInt("offset", 0),
                        args.optInt("limit", ProjectFileTool.DEFAULT_LIMIT),
                    ) ?: "Error: project file reader unavailable"
                    else -> "Error: unsupported tool $fnName"
                }
                responseParts.put(JSONObject().put("functionResponse", JSONObject()
                    .put("name", fnName)
                    .put("response", JSONObject().put("response", fnResult))))
            }
            contents.put(JSONObject().put("role", "user").put("parts", responseParts))
            activePayload = JSONObject(payload.toString()).put("contents", contents)
        }
        val hasAudio = request.turns.any { turn -> turn.attachments.any { it.mime.startsWith("audio/") } }
        val emptyAnswer = content.isBlank() && files.isEmpty() && streamedImages == 0
        Diagnostics.log("gemini.stream_end", "chunks" to chunks, "content_chars" to content.length,
            "failed" to emptyAnswer, "ms" to System.currentTimeMillis() - requestStarted)
        if (emptyAnswer) throw DirectApiException(0, emptyAnswerMessage(finishReason ?: blockReason, hasAudio))
        val localPythonExecutor = if (!isImageModel(request.model) && request.options.flag("enable_python") && hasNonImageAttachment(request)) {
            request.pythonExecutor?.takeIf { it.isAvailable }
        } else null
        if (localPythonExecutor != null) {
            val branchImages = BranchImageSession(request)
            PythonTool.runGeminiLocalBlocks(
                answerText = content.toString(),
                executor = localPythonExecutor,
                branchImages = branchImages,
                request = request,
                content = content,
                files = files,
                emit = emit,
            )
            onProgress(content.toString(), thought.toString())
        }
        val answer = grounding.finish(content.toString(), request.options, modelText.toString()) { emit(event("content", it)) }
        if (searching) emit(event("search_status", "done"))
        if (isImageModel(request.model)) {
            kotlin.coroutines.coroutineContext[UsageContext]?.ledger?.lastCall(request.model)?.let { call ->
                val imgRes = request.options.optString("gemini_image_size").lowercase().takeIf { it in setOf("1k", "2k", "4k", "8k") } ?: "1k"
                call.row.put("images", files.size + streamedImages).put("resolution", imgRes)
            }
        }
        val meta = usage
        return DirectResult(
            content = answer, thought = thought.toString(),
            tokensIn = meta?.optInt("promptTokenCount")?.takeIf { it > 0 },
            tokensOut = meta?.let { it.optInt("candidatesTokenCount") + it.optInt("thoughtsTokenCount") }?.takeIf { it > 0 },
            tokensThought = meta?.optInt("thoughtsTokenCount")?.takeIf { it > 0 },
            files = files, thoughtSignatures = signatures,
        )
    }

    /** A provider-side stop gets its own explanation; an unexplained empty stream keeps the retry advice. */
    private fun emptyAnswerMessage(reason: String?, hasAudio: Boolean): String = when (reason) {
        "RECITATION", "IMAGE_RECITATION" -> if (hasAudio) {
            "Geminiが回答の出力を著作権（引用）上の理由で中止しました。" +
                "音声の書き起こしでは引用と判定されることがあります。範囲を分けるか、音声の文字起こし向けのモデル（Gemini 3.5 Transcribeなど）でお試しください。"
        } else {
            "Geminiが回答の出力を著作権（引用）上の理由で中止しました。入力や質問の範囲を変えてお試しください。"
        }
        "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "LANGUAGE",
        "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT" ->
            "Geminiが回答の出力を安全上の理由で中止しました。入力内容や質問を変えてお試しください。"
        "MAX_TOKENS" ->
            "回答が出力の上限に達したため、本文が返されませんでした。質問や添付を分けてお試しください。"
        "STOP", null, "" -> "モデルから回答本文が返されませんでした。時間をおいて再試行してください。"
        else -> "モデルから回答本文が返されませんでした（理由: $reason）。時間をおいて再試行してください。"
    }

    /** Gemini's latest Nano Banana model uses unary generateContent with its own image/thinking controls. */
    private suspend fun runNanoBanana21(
        request: DirectRequest,
        emit: (JSONObject) -> Unit,
        onProgress: (String, String) -> Unit,
    ): DirectResult {
        val model = request.model
        val isNb3 = model.equals(NANO_BANANA_3, ignoreCase = true)
        val nb3Task = if (isNb3) nb3TaskName(request.options) else null
        val nb3Preset = isNb3 && request.options.optString("gemini_image_task").lowercase() in
            setOf("segmentation", "layer_decomposition", "instance_segmentation", "depth_map", "normal_map")
        val started = System.currentTimeMillis()
        if (nb3Task == "UPSCALE") {
            val hasImage = request.turns.any { turn -> (turn.attachments + turn.generated).any { it.bytes != null && it.mime.startsWith("image/") } }
            if (!hasImage) throw IOException("Direct Upsampling には入力画像が必要です（1〜14枚）。")
        }
        if (vertex != null) {
            val attachments = request.turns.flatMap { it.attachments }
            if (attachments.any { it.mime.startsWith("video/") }) {
                throw IOException("動画を使った${if (isNb3) "Nano Banana 3" else "Nano Banana 2.1"}生成にはGemini APIバックエンドが必要です。")
            }
            if (attachments.any { it.mime == "application/pdf" && (it.bytes?.size ?: 0) > INLINE_LIMIT_BYTES }) {
                throw IOException("大容量PDFを使うにはGemini APIバックエンドが必要です。")
            }
        }
        val uploads = if (vertex == null) uploadLargeFiles(request, emit) else emptyMap()
        val payload = buildPayload(request, uploads)
        val url = vertex?.modelUrl(URLEncoder.encode(model, "UTF-8"), "generateContent")
            ?: "$baseUrl/v1beta/models/${URLEncoder.encode(model, "UTF-8")}:generateContent"
        val headers = if (vertex != null) mapOf("Authorization" to "Bearer ${vertex.token()}") else mapOf("x-goog-api-key" to request.apiKey)
        val searchEnabled = request.options.flag("enable_search") && nb3Task !in setOf("UPSCALE", "SVG_LAYERING") && !nb3Preset
        emit(event("status", "Geminiへ直接送信中..."))
        if (searchEnabled) emit(event("search_status", "searching"))
        val response = http.postJson(url, headers, payload)
        response.optJSONObject("error")?.let {
            throw DirectApiException(it.optInt("code"), it.optString("message").ifBlank { "Gemini API error" })
        }
        val content = StringBuilder()
        val thought = StringBuilder()
        val files = mutableListOf<DirectOutputFile>()
        var usage: JSONObject? = null

        fun collect(result: JSONObject, intoContent: StringBuilder, intoFiles: MutableList<DirectOutputFile>) {
            result.optJSONObject("usageMetadata")?.let { usage = it }
            val candidates = result.optJSONArray("candidates") ?: JSONArray()
            for (c in 0 until candidates.length()) {
                val candidate = candidates.optJSONObject(c) ?: continue
                val parts = candidate.optJSONObject("content")?.optJSONArray("parts") ?: continue
                for (p in 0 until parts.length()) {
                    val part = parts.optJSONObject(p) ?: continue
                    if (part.optBoolean("thought")) continue
                    part.optJSONObject("inlineData")?.let { data ->
                        val mime = data.optString("mimeType").ifBlank { "image/png" }
                        val bytes = runCatching { Base64.getDecoder().decode(data.optString("data")) }.getOrNull()
                        if (bytes != null && bytes.isNotEmpty()) {
                            intoFiles += DirectOutputFile("gemini_${intoFiles.size + 1}.${extensionFor(mime)}", mime, bytes)
                        }
                    }
                    part.optString("text").takeIf { it.isNotEmpty() }?.let { intoContent.append(it) }
                }
            }
        }

        collect(response, content, files)
        if (files.isEmpty() && nb3Task != "UPSCALE") {
            val retry = JSONObject(payload.toString())
            val turns = retry.optJSONArray("contents")
            val lastTurn = turns?.optJSONObject(turns.length() - 1)
            val parts = lastTurn?.optJSONArray("parts")
            parts?.put(JSONObject().put("text", "Return an image for this request. Do not answer with text only."))
            val generation = retry.optJSONObject("generationConfig") ?: JSONObject().also { retry.put("generationConfig", it) }
            generation.put("responseModalities", JSONArray().put("IMAGE"))
            retry.remove("tools")
            val retryResponse = http.postJson(url, headers, retry)
            val retryContent = StringBuilder()
            val retryFiles = mutableListOf<DirectOutputFile>()
            collect(retryResponse, retryContent, retryFiles)
            if (retryFiles.isNotEmpty()) {
                content.clear().append(retryContent)
                files += retryFiles
            }
        }
        if (searchEnabled) emit(event("search_status", "done"))
        onProgress(content.toString(), thought.toString())
        content.toString().takeIf { it.isNotEmpty() }?.let { emit(event("content", it)) }
        kotlin.coroutines.coroutineContext[UsageContext]?.ledger?.lastCall(model)?.let { call ->
            val rawRes = request.options.optString("gemini_image_size").lowercase()
            val imgRes = if (nb3Task == "UPSCALE") {
                rawRes.takeIf { it in setOf("2k", "4k", "8k") } ?: "2k"
            } else {
                rawRes.takeIf { it in (if (isNb3) setOf("1k", "2k", "4k", "8k") else setOf("1k", "2k", "4k")) } ?: "1k"
            }
            call.row.put("images", files.size).put("resolution", imgRes)
        }
        Diagnostics.log("gemini.image_end", "files" to files.size, "content_chars" to content.length,
            "ms" to System.currentTimeMillis() - started)
        val meta = usage
        return DirectResult(
            content = content.toString(), thought = thought.toString(),
            tokensIn = meta?.optInt("promptTokenCount")?.takeIf { it > 0 },
            tokensOut = meta?.let { it.optInt("candidatesTokenCount") + it.optInt("thoughtsTokenCount") }?.takeIf { it > 0 },
            tokensThought = meta?.optInt("thoughtsTokenCount")?.takeIf { it > 0 },
            files = files,
        )
    }

    /**
     * Videos, and files over [FILE_REUSE_THRESHOLD_BYTES], go through the Files API
     * (upload, then wait until processed) instead of inline base64, which a large video makes too big to
     * send. Vertex AI has no Files API, so its requests stay inline. Returns the `fileData` of each upload.
     */
    private suspend fun uploadLargeFiles(request: DirectRequest, emit: (JSONObject) -> Unit): Map<DirectAttachment, JSONObject> {
        val uploads = IdentityHashMap<DirectAttachment, JSONObject>()
        request.turns.flatMap { it.attachments }.forEach { attachment ->
            val bytes = attachment.bytes ?: return@forEach
            val video = attachment.mime.lowercase().startsWith("video/")
            if (!video && bytes.size <= FILE_REUSE_THRESHOLD_BYTES) return@forEach
            val label = if (video) "動画" else "ファイル"
            emit(event("status", "${label}をGeminiへアップロード中..."))
            val started = System.currentTimeMillis()
            Diagnostics.log("gemini.upload_start", "mime" to attachment.mime, "bytes" to bytes.size)
            val file = try {
                val digest = java.security.MessageDigest.getInstance("SHA-256")
                for (field in listOf(baseUrl.toByteArray(), request.apiKey.toByteArray(), attachment.mime.toByteArray(), bytes)) {
                    digest.update(java.nio.ByteBuffer.allocate(4).putInt(field.size).array())
                    digest.update(field)
                }
                val cacheKey = digest.digest().joinToString("") { "%02x".format(it) }
                val cached = synchronized(uploadCache) {
                    uploadCache[cacheKey]?.takeIf { System.nanoTime() - it.createdAt < FILE_CACHE_TTL_NS }
                }
                val reusable = if (cached == null) null else try {
                    emit(event("status", "Geminiの添付ファイルを確認中..."))
                    val state = http.getJson("$baseUrl/v1beta/${cached.name}", mapOf("x-goog-api-key" to request.apiKey)).optString("state")
                    Diagnostics.log("gemini.file_state", "state" to state)
                    cached.takeIf { state == "ACTIVE" }
                } catch (e: DirectApiException) {
                    if (e.status != 404) throw e
                    null
                }
                val uploaded = reusable ?: uploadFile(attachment, bytes, request.apiKey, label, emit).also {
                    synchronized(uploadCache) {
                        if (uploadCache.size >= 32) uploadCache.remove(uploadCache.keys.first())
                        uploadCache[cacheKey] = it
                    }
                }
                uploaded.data
            } catch (e: kotlinx.coroutines.CancellationException) {
                Diagnostics.log("gemini.upload_cancelled", "ms" to System.currentTimeMillis() - started)
                throw e
            } catch (e: Exception) {
                Diagnostics.failure("gemini.upload_error", e, "ms" to System.currentTimeMillis() - started)
                throw DirectApiException((e as? DirectApiException)?.status ?: 0,
                    "${label}(${attachment.name})のアップロードに失敗しました: ${e.message ?: e.javaClass.simpleName}")
            }
            Diagnostics.log("gemini.upload_done", "ms" to System.currentTimeMillis() - started)
            uploads[attachment] = file
        }
        return uploads
    }

    /** Files API resumable upload, then `files.get` every 2 seconds for up to 120 seconds until ACTIVE (server `_wait_gemini_file_active`). */
    private suspend fun uploadFile(attachment: DirectAttachment, bytes: ByteArray, apiKey: String, label: String, emit: (JSONObject) -> Unit): UploadedFile {
        val key = mapOf("x-goog-api-key" to apiKey)
        val uploadUrl = http.postJsonForHeader("$baseUrl/upload/v1beta/files", key + mapOf(
            "X-Goog-Upload-Protocol" to "resumable", "X-Goog-Upload-Command" to "start",
            "X-Goog-Upload-Header-Content-Length" to bytes.size.toString(), "X-Goog-Upload-Header-Content-Type" to attachment.mime,
        ), JSONObject().put("file", JSONObject().put("display_name", attachment.name)), "X-Goog-Upload-URL")
        Diagnostics.log("gemini.upload_session")
        val (reply, _) = http.postBytes(uploadUrl, key + mapOf("X-Goog-Upload-Offset" to "0", "X-Goog-Upload-Command" to "upload, finalize"),
            bytes.toRequestBody(attachment.mime.toMediaTypeOrNull()), 1024 * 1024)
        var file = runCatching { JSONObject(String(reply, Charsets.UTF_8)).getJSONObject("file") }
            .getOrElse { throw IOException("アップロード結果を読み取れませんでした。") }
        var state = file.optString("state")
        Diagnostics.log("gemini.upload_sent", "state" to state)
        if (state == "PROCESSING") emit(event("status", "Geminiで${label}を処理中..."))
        val deadline = System.currentTimeMillis() + FILE_PROCESSING_TIMEOUT_MS
        while (state == "PROCESSING" && System.currentTimeMillis() < deadline) {
            delay(FILE_POLL_INTERVAL_MS)
            file = http.getJson("$baseUrl/v1beta/${file.optString("name")}", key)
            state = file.optString("state")
            Diagnostics.log("gemini.file_state", "state" to state)
        }
        if (state.isNotEmpty() && state != "ACTIVE") throw IOException(if (state == "PROCESSING") "処理が時間内に終わりませんでした。" else "state:$state")
        val uri = file.optString("uri").ifBlank { throw IOException("ファイルのURIを取得できませんでした。") }
        return UploadedFile(JSONObject().put("mimeType", file.optString("mimeType").ifBlank { attachment.mime }).put("fileUri", uri),
            file.getString("name"), System.nanoTime())
    }

    internal fun buildPayload(request: DirectRequest, uploads: Map<DirectAttachment, JSONObject> = emptyMap()): JSONObject {
        val options = request.options
        val model = request.model.lowercase()
        val isNb3 = model == NANO_BANANA_3
        val nb3TaskRaw = if (isNb3) options.optString("gemini_image_task").lowercase() else ""
        val nb3Preset = nb3TaskRaw in setOf("segmentation", "layer_decomposition", "instance_segmentation", "depth_map", "normal_map")
        val nb3Task = if (isNb3) nb3TaskName(options) else null
        val nb3Bg = if (isNb3 && nb3Task == null) when {
            nb3TaskRaw == "segmentation" -> "TRANSPARENT"
            nb3TaskRaw == "layer_decomposition" -> "AUTO"
            nb3Preset -> null
            else -> when (options.optString("gemini_image_background").lowercase()) {
                "transparent" -> "TRANSPARENT"
                "opaque" -> "OPAQUE"
                "auto" -> "AUTO"
                else -> null
            }
        } else null
        val nb3FmtRaw = if (isNb3 && nb3Task != "SVG_LAYERING") when (options.optString("gemini_image_format").lowercase()) {
            "image/png", "png" -> "IMAGE_PNG"
            "image/jpeg", "jpeg", "jpg" -> "IMAGE_JPEG"
            else -> null
        } else null
        val nb3Fmt = when {
            nb3Preset -> "IMAGE_PNG"
            nb3Bg == "TRANSPARENT" && nb3FmtRaw == "IMAGE_JPEG" -> "IMAGE_PNG"
            else -> nb3FmtRaw
        }
        val nb3MaskBytes = if (isNb3 && nb3Task == null && !nb3Preset) request.maskImage?.bytes else null
        val contents = JSONArray()
        request.turns.forEachIndexed { turnIndex, turn ->
            val parts = JSONArray()
            val isLastTurn = turnIndex == request.turns.lastIndex
            var baseTagged = false
            (turn.attachments + turn.generated).forEach { attachment ->
                if (nb3Task == "UPSCALE" && !attachment.mime.startsWith("image/")) return@forEach
                val bytes = attachment.bytes
                val uploaded = uploads[attachment]
                val partObj = when {
                    uploaded != null -> JSONObject().put("fileData", uploaded)
                    bytes != null -> JSONObject().put("inlineData", JSONObject()
                        .put("mimeType", attachment.mime).put("data", Base64.getEncoder().encodeToString(bytes)))
                    attachment.text != null && nb3Task != "UPSCALE" -> JSONObject().put("text", attachmentText(attachment))
                    else -> null
                }
                if (partObj != null) {
                    if (isLastTurn && nb3MaskBytes != null && !baseTagged && attachment.mime.startsWith("image/") && bytes != null) {
                        partObj.put("imageMetadata", JSONObject().put("referenceType", "BASE_IMAGE"))
                        parts.put(partObj)
                        parts.put(JSONObject()
                            .put("inlineData", JSONObject().put("mimeType", "image/png").put("data", Base64.getEncoder().encodeToString(nb3MaskBytes)))
                            .put("imageMetadata", JSONObject().put("referenceType", "MASK")))
                        baseTagged = true
                    } else {
                        parts.put(partObj)
                    }
                }
            }
            if (nb3Task != "UPSCALE" && (turn.text.isNotEmpty() || parts.length() == 0)) {
                val text = JSONObject().put("text", turn.text)
                if (turn.role == "assistant") turn.thoughtSignatures.firstOrNull()?.let { text.put("thoughtSignature", it) }
                parts.put(text)
            }
            contents.put(JSONObject().put("role", if (turn.role == "assistant") "model" else "user").put("parts", parts))
        }
        val payload = JSONObject().put("contents", contents)
        if (request.system.isNotBlank() && nb3Task != "UPSCALE") payload.put("systemInstruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", request.system))))
        // Gemini Flex (50% price, best-effort) is a request-level service tier.
        if (options.flag("gemini_flex") && isGeminiFlexModel(model)) {
            payload.put("serviceTier", "flex")
        }
        val generation = JSONObject()
        if (nb3Task != "UPSCALE") thinkingConfig(model, options)?.let { generation.put("thinkingConfig", it) }
        if (isImageModel(model)) {
            generation.put("responseModalities", JSONArray().put("TEXT").put("IMAGE"))
            val imageConfig = JSONObject()
            val customSize = if (isNb3 && nb3Task == null && options.optString("gemini_image_size").equals("custom", true)) nb3CustomSize(options) else null
            val aspect = if (nb3Task == "UPSCALE" || customSize != null) null else options.optString("gemini_image_aspect").takeIf { it in GEMINI_IMAGE_ASPECTS && it != "auto" }
            val lite = model.contains("gemini-3.1-flash-lite-image")
            val rawSize = if (lite) "1K" else options.optString("gemini_image_size").uppercase()
            val size = if (nb3Task == "UPSCALE") {
                rawSize.takeIf { it in setOf("2K", "4K", "8K") } ?: "2K"
            } else rawSize
            val supportsSize = isNb3 || model == NANO_BANANA_21 || model == "gemini-3.1-flash-image" || model.contains("gemini-3-pro-image")
            val allowedSizes = if (isNb3) setOf("1K", "2K", "4K", "8K") else setOf("1K", "2K", "4K")
            aspect?.let { imageConfig.put("aspectRatio", it) }
            if (customSize != null) imageConfig.put("imageSize", customSize)
            else if (supportsSize) size.takeIf { it in allowedSizes }?.let { imageConfig.put("imageSize", it) }
            nb3Bg?.let { imageConfig.put("background", it) }
            nb3Task?.let { imageConfig.put("task", it) }
            if (isNb3 && vertex != null) {
                when (options.optString("gemini_person_generation").lowercase()) {
                    "allow_all" -> imageConfig.put("personGeneration", "ALLOW_ALL")
                    "allow_adult" -> imageConfig.put("personGeneration", "ALLOW_ADULT")
                    "allow_none" -> imageConfig.put("personGeneration", "ALLOW_NONE")
                }
            }
            if (imageConfig.length() > 0) generation.put("imageConfig", imageConfig)
            nb3Fmt?.let { generation.put("responseFormat", JSONObject().put("image", JSONObject().put("mimeType", it))) }
        }
        if (generation.length() > 0) payload.put("generationConfig", generation)
        val tools = JSONArray()
        val searchableImageModel = isNb3 || model == NANO_BANANA_21 ||
            (model.contains("gemini-3.1-flash-image") && !model.contains("flash-lite-image"))
        val webSearch = options.flag("enable_search")
        val imageSearch = options.flag("gemini_image_search") &&
            (isNb3 || model == NANO_BANANA_21 || (model.contains("gemini-3.1-flash-image") && !model.contains("flash-lite-image")))
        if (searchableImageModel && (webSearch || imageSearch) && nb3Task !in setOf("UPSCALE", "SVG_LAYERING") && !nb3Preset) {
            val searchTypes = JSONObject()
            if (webSearch) searchTypes.put("webSearch", JSONObject())
            if (imageSearch) searchTypes.put("imageSearch", JSONObject())
            tools.put(JSONObject().put("google_search", JSONObject().put("searchTypes", searchTypes)))
        } else if (!isImageModel(model)) {
            if (options.flag("enable_search")) tools.put(JSONObject().put("google_search", JSONObject()))
            if (options.flag("enable_url_context")) tools.put(JSONObject().put("url_context", JSONObject()))
            if (options.flag("enable_maps")) tools.put(JSONObject().put("google_maps", JSONObject()))
            val hasNonImage = hasNonImageAttachment(request)
            if (options.flag("enable_python") && !hasNonImage) tools.put(JSONObject().put("codeExecution", JSONObject()))
        }
        val skills = options.optJSONArray("skills")
        val fnDecls = JSONArray()
        if (!isImageModel(model) && skills != null && skills.length() > 0) {
            fnDecls.put(SkillTool.geminiDeclaration())
        }
        if (!isImageModel(model) && request.readProjectFile != null) {
            fnDecls.put(ProjectFileTool.geminiDeclaration())
        }
        if (fnDecls.length() > 0) {
            tools.put(JSONObject().put("functionDeclarations", fnDecls))
        }
        if (tools.length() > 0) payload.put("tools", tools)
        safetySettings(options.optString("safety_setting"))?.let { payload.put("safetySettings", it) }
        return payload
    }

    private fun hasNonImageAttachment(request: DirectRequest): Boolean =
        request.turns.lastOrNull()?.attachments?.any { !it.mime.startsWith("image/") && it.bytes != null } == true

    private fun isImageModel(model: String) = model.contains("image") || model == NANO_BANANA_21 || model == NANO_BANANA_3

    private fun nb3TaskName(options: JSONObject): String? = when (options.optString("gemini_image_task").lowercase()) {
        "upscale" -> "UPSCALE"
        "svg_layering" -> "SVG_LAYERING"
        else -> null
    }

    /** Nano Banana 3 custom WIDTHxHEIGHT (512-2048 px per side, aspect 1:8-8:1). */
    private fun nb3CustomSize(options: JSONObject): String? {
        val match = Regex("""^\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*$""")
            .find(options.optString("gemini_image_custom_size")) ?: return null
        val width = match.groupValues[1].toIntOrNull() ?: return null
        val height = match.groupValues[2].toIntOrNull() ?: return null
        if (width !in 16..2048 || height !in 16..2048) return null
        if (width * height < 512 * 512 || width * height > 2048 * 2048) return null
        if (maxOf(width.toDouble() / height, height.toDouble() / width) > 8.0) return null
        return "${width}x${height}"
    }

    /**
     * Server Gemini image branch: one turn with the attachments, the chat's earlier images (attached or
     * generated, so a follow-up edits the previous image) and the conversation as text. Nano Banana 3,
     * 2.1, and 2 Lite take at most 14 images; NB3 SVG layering is single-turn only.
     */
    internal fun imageRequest(request: DirectRequest): DirectRequest {
        val model = request.model.lowercase()
        if (!isImageModel(model)) return request
        if (model == NANO_BANANA_3 && nb3TaskName(request.options) == "SVG_LAYERING") {
            val lastUser = request.turns.lastOrNull { it.role == "user" } ?: return request
            return request.copy(turns = listOf(DirectTurn("user", lastUser.text, lastUser.attachments.take(14))))
        }
        val limited = model == NANO_BANANA_3 || model == NANO_BANANA_21 || model.contains("gemini-3.1-flash-lite-image")
        return request.asImageFollowUp(if (limited) 14 else Int.MAX_VALUE)
    }

    /** Web `browserFastThinkingConfig`: 2.5 uses a budget, newer models a level. */
    private fun thinkingConfig(model: String, options: JSONObject): JSONObject? {
        if (model == NANO_BANANA_21 || model == NANO_BANANA_3) {
            val level = options.optString("thinking_level").lowercase().takeIf { it in setOf("minimal", "medium", "high") } ?: "medium"
            return JSONObject().put("includeThoughts", options.flag("enable_thinking")).put("thinkingLevel", level.uppercase())
        }
        if (!options.flag("enable_thinking") || isImageModel(model)) return null
        if (model.contains("2.5")) {
            val budget = options.optString("thinking_budget").toIntOrNull()?.coerceIn(0, 32768) ?: 4096
            return JSONObject().put("includeThoughts", true).put("thinkingBudget", budget)
        }
        var level = options.optString("thinking_level").ifBlank { "high" }.uppercase()
        if (model.contains("3.6") && level !in setOf("MEDIUM", "HIGH")) level = "MEDIUM"
        if (model.contains("3.5") && level !in setOf("MINIMAL", "MEDIUM", "HIGH")) level = "MINIMAL"
        return JSONObject().put("includeThoughts", true).put("thinkingLevel", level)
    }

    private fun safetySettings(value: String): JSONArray? {
        // Composer safety select: "default" keeps the API defaults, "none" disables blocking (server Gemini branch).
        val threshold = when (value) { "none", "block_none" -> "BLOCK_NONE"; "off" -> "OFF"; else -> return null }
        return JSONArray().apply {
            listOf("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
                .forEach { put(JSONObject().put("category", it).put("threshold", threshold)) }
        }
    }

    private data class UploadedFile(val data: JSONObject, val name: String, val createdAt: Long)

    private companion object {
        const val FILE_REUSE_THRESHOLD_BYTES = 1024 * 1024
        const val FILE_CACHE_TTL_NS = 60L * 60 * 1_000_000_000
        val uploadCache = LinkedHashMap<String, UploadedFile>()
        const val NANO_BANANA_3 = "gemini-nano-banana-3"
        const val NANO_BANANA_21 = "gemini-nano-banana-2.1"
        val GEMINI_IMAGE_ASPECTS = setOf("1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9")
        /** Server `media_inline_limit`: larger files (and every video) go through the Files API. */
        const val INLINE_LIMIT_BYTES = 20 * 1024 * 1024
        const val FILE_POLL_INTERVAL_MS = 2_000L
        const val FILE_PROCESSING_TIMEOUT_MS = 120_000L
    }
}

/**
 * Server Gemini branch (`_collect_grounding` / `_add_gemini_citations`): inline `[n](uri)` citations and the
 * **Sources:** list for Google Search / Maps, and the **URL Context:** list, kept in the saved answer.
 */
internal class GeminiGrounding {
    private var chunks: JSONArray? = null
    private var supports: JSONArray? = null
    private var urlMetadata: JSONArray? = null

    /** The first non-empty metadata of the stream wins, as on the server. */
    fun collect(candidate: JSONObject) {
        candidate.optJSONObject("groundingMetadata")?.let { gm ->
            if (chunks == null) chunks = gm.optJSONArray("groundingChunks")?.takeIf { it.length() > 0 }
            if (supports == null) supports = gm.optJSONArray("groundingSupports")?.takeIf { it.length() > 0 }
        }
        if (urlMetadata == null) {
            urlMetadata = candidate.optJSONObject("urlContextMetadata")?.optJSONArray("urlMetadata")?.takeIf { it.length() > 0 }
        }
    }

    /**
     * The answer with citations and lists added; [emitAppended] gets each appended list, as the server streams it.
     * [modelText] is the model's text parts only (the answer also holds code blocks), which `endIndex` counts in.
     */
    fun finish(text: String, options: JSONObject, modelText: String = text, emitAppended: (String) -> Unit): String {
        var result = text
        val chunks = chunks
        if (chunks != null && (options.flag("enable_search") || options.flag("enable_maps"))) {
            supports?.let { result = addCitations(result, it, chunks, modelText) }
            var hasSources = false
            val lines = (0 until chunks.length()).map { i ->
                val (title, uri) = chunkInfo(chunks.optJSONObject(i))
                if (title != null || uri != null) hasSources = true
                when {
                    uri != null -> "- [${i + 1}] [${title ?: uri}]($uri)"
                    title != null -> "- [${i + 1}] $title"
                    else -> "- [${i + 1}] (source unavailable)"
                }
            }
            if (hasSources) {
                val sources = "\n\n**Sources:**\n" + lines.joinToString("\n") + "\n"
                result += sources
                emitAppended(sources)
            }
        }
        val urls = urlMetadata
        if (urls != null && options.flag("enable_url_context")) {
            val lines = (0 until urls.length()).mapNotNull { i ->
                val item = urls.optJSONObject(i) ?: return@mapNotNull null
                val uri = item.text("retrievedUrl") ?: return@mapNotNull null
                // Server `_url_retrieval_status_label`: a successful or unknown retrieval shows nothing.
                val status = item.text("urlRetrievalStatus")?.removePrefix("UrlRetrievalStatus.")
                    ?.takeIf { it !in HIDDEN_URL_STATUSES }?.let { " ($it)" }.orEmpty()
                "- [$uri]($uri)$status"
            }
            if (lines.isNotEmpty()) {
                val list = "\n\n**URL Context:**\n" + lines.joinToString("\n") + "\n"
                result += list
                emitAppended(list)
            }
        }
        return result
    }

    /** Server `_add_gemini_citations`: each support goes at [citationPosition]; later positions go in first. */
    private fun addCitations(text: String, supports: JSONArray, chunks: JSONArray, modelText: String): String {
        val insertions = (0 until supports.length()).mapNotNull { order ->
            val support = supports.optJSONObject(order) ?: return@mapNotNull null
            val indices = support.optJSONArray("groundingChunkIndices") ?: return@mapNotNull null
            val links = (0 until indices.length()).mapNotNull { n ->
                val idx = (indices.opt(n) as? Number)?.toInt() ?: return@mapNotNull null
                if (idx < 0 || idx >= chunks.length()) return@mapNotNull null
                chunkInfo(chunks.optJSONObject(idx)).second?.let { "[${idx + 1}]($it)" }
            }
            if (links.isEmpty()) return@mapNotNull null
            val at = citationPosition(text, modelText, support.optJSONObject("segment")) ?: return@mapNotNull null
            Triple(at, order, links.joinToString(""))
        }
        var result = text
        // Same position: the later support goes in first, so the links keep their original order.
        for ((at, _, links) in insertions.sortedWith(compareByDescending<Triple<Int, Int, String>> { it.first }.thenByDescending { it.second })) {
            result = result.substring(0, at) + links + result.substring(at)
        }
        return result
    }

    /**
     * Server `_gemini_citation_position`: `endIndex` is a UTF-8 byte offset into [modelText]. The answer also
     * holds code blocks, so `segment.text` (or the text just before) is looked up in it, nearest the estimate.
     */
    private fun citationPosition(text: String, modelText: String, segment: JSONObject?): Int? {
        val endByte = (segment?.opt("endIndex") as? Number)?.toInt()
        val estimate = endByte?.takeIf { it > 0 }?.let { utf8OffsetToIndex(modelText, it) }?.takeIf { it > 0 }
        val anchors = buildList {
            segment?.text("text")?.let { add(it) }
            if (estimate != null) modelText.substring(maxOf(0, estimate - 40), estimate).takeIf { it.isNotBlank() }?.let { add(it) }
        }
        for (anchor in anchors) {
            var best: Int? = null
            var start = text.indexOf(anchor)
            while (start != -1) {
                val end = start + anchor.length
                if (estimate == null) { best = end; break }
                if (best == null || abs(end - estimate) < abs(best - estimate)) best = end
                start = text.indexOf(anchor, start + 1)
            }
            if (best != null) return best
        }
        return null
    }

    /** The string index at [bytes] UTF-8 bytes into [s] (a split character counts before it); null past the end. */
    private fun utf8OffsetToIndex(s: String, bytes: Int): Int? {
        var used = 0
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            val size = when {
                cp < 0x80 -> 1
                cp < 0x800 -> 2
                cp < 0x10000 -> 3
                else -> 4
            }
            if (used + size > bytes) return i
            used += size
            i += Character.charCount(cp)
        }
        return if (used >= bytes) i else null
    }

    /** Server `_chunk_grounding_info`: the chunk, then its `web` and `maps` entries; a Maps place id as the last title. */
    private fun chunkInfo(chunk: JSONObject?): Pair<String?, String?> {
        if (chunk == null) return null to null
        for (entry in listOfNotNull(chunk, chunk.optJSONObject("web"), chunk.optJSONObject("maps"))) {
            val title = entry.text("title") ?: entry.text("name") ?: entry.text("text")
            val uri = entry.text("uri") ?: entry.text("url")
            if (title != null || uri != null) return title to uri
        }
        return chunk.text("placeId") to null
    }

    private fun JSONObject.text(name: String): String? = (opt(name) as? String)?.takeIf { it.isNotEmpty() }

    private companion object {
        val HIDDEN_URL_STATUSES = setOf("ACTIVE", "URL_RETRIEVAL_STATUS_SUCCESS", "URL_RETRIEVAL_STATUS_UNSPECIFIED")
    }
}

internal fun attachmentText(attachment: DirectAttachment): String =
    "[添付ファイル: ${attachment.name}]\n${attachment.text.orEmpty()}"

internal fun extensionFor(mime: String): String = when (mime.lowercase()) {
    "image/png" -> "png"; "image/jpeg" -> "jpg"; "image/webp" -> "webp"; "image/gif" -> "gif"; "image/svg+xml" -> "svg"
    "audio/wav", "audio/x-wav" -> "wav"; "audio/mpeg" -> "mp3"; "video/mp4" -> "mp4"
    else -> mime.substringAfter('/', "bin").filter { it.isLetterOrDigit() }.take(8).ifBlank { "bin" }
}
