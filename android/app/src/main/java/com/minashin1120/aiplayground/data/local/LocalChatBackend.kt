package com.minashin1120.aiplayground.data.local

import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.RealEsrganException
import com.minashin1120.aiplayground.data.Waifu2xException
import com.minashin1120.aiplayground.data.apiKeyInfoFor
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.backend.ChatBackend
import com.minashin1120.aiplayground.data.direct.AttachmentExtractor
import com.minashin1120.aiplayground.data.direct.ChatCompletionsDirect
import com.minashin1120.aiplayground.data.direct.DirectAttachment
import com.minashin1120.aiplayground.data.direct.DirectApiException
import com.minashin1120.aiplayground.data.direct.DirectRequest
import com.minashin1120.aiplayground.data.direct.DirectRouter
import com.minashin1120.aiplayground.data.direct.GeminiDirect
import com.minashin1120.aiplayground.data.direct.OpenAiResponsesDirect
import com.minashin1120.aiplayground.data.direct.DirectTurn
import com.minashin1120.aiplayground.data.direct.ProjectFileTool
import com.minashin1120.aiplayground.data.direct.ServerlessDefaults
import com.minashin1120.aiplayground.data.direct.SystemPromptBuilder
import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import com.minashin1120.aiplayground.data.python.UnavailablePythonExecutor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import com.minashin1120.aiplayground.data.ActivityLog
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.URLDecoder

/**
 * Answers the chat screen's endpoints on the device: answers come from the AI providers ([router])
 * with the profile's own keys ([settings]).
 *
 * - No-account profile ([fallback] null): every chat lives in [store]; endpoints only the server can
 *   answer fail with `local_unavailable`.
 * - Serverless mode of a signed-in account ([remote] set): chats are read from the server ([fallback])
 *   like the normal mode; an answer is generated here on top of the server history, kept in the outbox
 *   of [store] and sent to the server when it is finished. Device chats (created while the server was
 *   out of reach, temporary chats) stay in [store] until they are uploaded. Endpoints of the account
 *   (security, library, MCP, …) go to [fallback].
 */
class LocalChatBackend(
    private val store: LocalChatStore,
    private val settings: LocalSettingsStore,
    private val defaults: ServerlessDefaults,
    private val router: DirectRouter,
    private val accountName: String,
    private val fallback: ChatBackend?,
    /** Model id → catalog mode (`chat`, `image`, …) of the models this profile can pick. */
    private val modeOf: (String) -> String,
    /** Called after every change of the device store. */
    private val onChanged: () -> Unit = {},
    /** Server history and outbox upload of serverless mode; null in the no-account profile. */
    private val remote: ServerHistory? = null,
    /** Keeps the app process alive while an image or video is generated (a foreground service on the device). */
    private val keepAlive: GenerationKeepAlive = GenerationKeepAlive.None,
    /** Uploads a device attachment to the account and returns its server reference (null: the server cannot take it). */
    private val uploadAttachment: suspend (String) -> String? = { null },
    /** Sandboxed on-device Python executor (present in the embedded Python edition). */
    private val pythonExecutor: EmbeddedPythonExecutor = UnavailablePythonExecutor,
) : ChatBackend {

    init {
        store.isFileProtected = { ref -> settings.isFileReferencedByProject(ref) }
    }

    private val projects = LocalChatProjects(store, settings, fallback, router, defaults, ::vertexTarget)
    private val promptEstimator = LocalChatPromptEstimator(store, remote, router, settings, modeOf, ::vertexTarget, ::attachmentRefs)

    companion object {
        const val LOCAL_ACCOUNT_ID = 0
        internal const val MAX_ATTACHMENT_BYTES = 48L * 1024 * 1024
        private const val HISTORY_ATTACHMENT_BYTES = 24L * 1024 * 1024

        /** Catalog mode of the server-mediated realtime voice sessions (Web `STS_MODELS`). */
        private const val REALTIME_AUDIO_MODE = "realtime_audio"

        /** Web one-shot `/sts` models (`RealtimeStudio.ONE_SHOT_STS_MODELS`): recorded here, sent to the account server. */
        private val SERVER_ONE_SHOT_STS_MODELS = setOf(
            "gpt-transcribe", "gpt-live-transcribe", "gpt-realtime-whisper", "grok-voice-transcribe-2.0-file",
        )

        /** Server `_normalize_thread_title`: one line, at most 200 characters. */
        fun normalizeTitle(value: String): String = value.replace(Regex("\\s+"), " ").trim().take(200).ifBlank { "Untitled" }

        /** Server `format_chat_error_content`. */
        fun errorContent(error: String, partial: String): String {
            val body = error.trim().ifBlank { "Unknown error" }.take(50_000).replace("```", "'''")
            val fence = "```chat_error\n$body\n```"
            return if (partial.isBlank()) fence else partial.trimEnd() + "\n\n" + fence
        }

        private fun stripErrorFence(text: String): String = text.replace(Regex("\\n*```chat_error\\n[\\s\\S]*?\\n```"), "").trimEnd()

        /** Rough token count (about 4 characters per token; CJK characters count one each). */
        fun estimateTokens(text: String): Int {
            val cjk = text.count { it.code in 0x3000..0x9FFF || it.code in 0xAC00..0xD7AF || it.code in 0xFF00..0xFFEF }
            return cjk + (text.length - cjk + 3) / 4
        }

        private val IMAGE_EXTENSIONS = setOf("png", "jpg", "jpeg", "webp", "gif", "bmp", "heic", "heif", "avif")

        /** True when the latest chat payload carries any non-image attachment (audio, video, PDF, Office, etc.). */
        internal fun hasNonImagePayloadAttachments(payload: JSONObject): Boolean {
            val items = payload.optJSONArray("image_items")
            if (items != null && items.length() > 0) {
                for (i in 0 until items.length()) {
                    val item = items.optJSONObject(i) ?: continue
                    val mime = item.optString("mime").lowercase()
                    val path = item.optString("path").ifBlank { item.optString("name") }
                    if (mime.isNotBlank()) {
                        if (!mime.startsWith("image/")) return true
                    } else if (path.isNotBlank()) {
                        val ext = path.substringBefore('?').substringAfterLast('.', "").lowercase()
                        if (ext.isNotEmpty() && ext !in IMAGE_EXTENSIONS) return true
                    }
                }
                return false
            }
            val urls = payload.optJSONArray("image_urls") ?: return false
            for (i in 0 until urls.length()) {
                val path = urls.optString(i)
                if (path.isBlank()) continue
                val ext = path.substringBefore('?').substringAfterLast('.', "").lowercase()
                if (ext.isNotEmpty() && ext !in IMAGE_EXTENSIONS) return true
            }
            return false
        }
    }

    private fun split(path: String): Pair<String, Map<String, String>> {
        val route = path.substringBefore('?')
        val query = path.substringAfter('?', "").split('&').filter { it.contains('=') }.associate {
            URLDecoder.decode(it.substringBefore('='), "UTF-8") to URLDecoder.decode(it.substringAfter('='), "UTF-8")
        }
        return route to query
    }

    private fun threadIdOf(route: String, suffix: String): String = route.removePrefix("/api/threads/").removeSuffix(suffix)

    private fun unavailable(): ApiException = ApiException(403, JSONObject().put("code", "local_unavailable")
        .put("error", "この機能はサーバーにログインすると使えます。"))

    // Every call runs on the IO dispatcher: the store reads and writes encrypted files.
    override suspend fun get(path: String, token: String?): JSONObject = withContext(Dispatchers.IO) { getLocal(path, token) }
    override suspend fun getArray(path: String, token: String?): JSONArray = withContext(Dispatchers.IO) { getArrayLocal(path, token) }
    override suspend fun post(path: String, payload: JSONObject, token: String?): JSONObject =
        withContext(Dispatchers.IO) { postLocal(path, payload, token) }
    override suspend fun put(path: String, payload: JSONObject, token: String): JSONObject =
        withContext(Dispatchers.IO) { putLocal(path, payload, token) }
    override suspend fun delete(path: String, token: String): JSONObject = withContext(Dispatchers.IO) { deleteLocal(path, token) }
    override suspend fun stream(path: String, payload: JSONObject, token: String, onAccepted: () -> Unit, onEvent: (JSONObject) -> Unit) =
        withContext(Dispatchers.IO) { streamLocal(path, payload, token, onAccepted, onEvent) }

    /**
     * Screen ids of device messages are local id + this: in serverless mode every device message sits in
     * the pending range, so it can never be mistaken for a server message.
     */
    private val idOffset: Int get() = if (remote != null) LocalChatStore.PENDING_ID_BASE else 0

    /** A chat answered from [store]: every chat of the no-account profile, device chats in serverless mode. */
    private fun onDevice(id: String): Boolean = remote == null || store.isDeviceThread(id)

    /** `/api/threads/<id><suffix>` with a device chat already uploaded replaced by its server id. */
    private fun threadPath(route: String, suffix: String): Pair<String, String> {
        val id = store.resolveAlias(threadIdOf(route, suffix))
        return id to "/api/threads/$id$suffix"
    }

    private fun server(): ChatBackend = fallback ?: throw unavailable()


    private suspend fun getLocal(path: String, token: String?): JSONObject {
        val (route, query) = split(path)
        return when {
            route == "/api/mobile/v1/me" -> fallback?.get(path, token)?.let { accountFrom(it) } ?: localAccount()
            route == "/api/threads" -> if (remote == null) store.listThreads(
                query["page"]?.toIntOrNull() ?: 1,
                query["q"].orEmpty(),
                projectScope = query["project_scope"].orEmpty(),
                projectId = query["project_id"],
                excludeProjectId = query["exclude_project_id"],
                sort = query["sort"].orEmpty(),
                projectNames = projects.names(),
            ) else withDeviceThreads(server().get(path, token), query)
            route.startsWith("/api/threads/") && route.endsWith("/settings") -> {
                val (id, resolved) = threadPath(route, "/settings")
                if (!onDevice(id)) return server().get(resolved, token)
                val row = store.threadRow(id)?.takeIf { !it.optBoolean("deleted") }
                    ?: throw ApiException(403, JSONObject().put("error", "403"))
                val pid = row.textOf("project_id").ifBlank { null }
                val proj = pid?.let { settings.getProject(it) }
                JSONObject()
                    .put("custom_instruction", row.optString("custom_instruction"))
                    .put("include_global_instruction", row.optBoolean("include_global_instruction", true))
                    .put("include_project_instruction", row.optBoolean("include_project_instruction", true))
                    .put("project_id", pid ?: JSONObject.NULL)
                    .put("project_name", proj?.optString("name") ?: JSONObject.NULL)
                    .put("project_instruction", proj?.optString("instruction").orEmpty())
                    .put("is_temporary", row.optBoolean("is_temporary"))
            }
            route.startsWith("/api/threads/") && route.count { it == '/' } == 3 -> {
                val (id, resolved) = threadPath(route, "")
                if (onDevice(id)) {
                    (store.getThread(id, query["limit"]?.toIntOrNull()?.coerceIn(1, 200), query["before_id"]?.toIntOrNull()?.minus(idOffset), idOffset)
                        ?: throw ApiException(403, JSONObject().put("error", "403"))).also { reply ->
                            val pid = reply.textOf("project_id").ifBlank { null }
                            if (pid != null) {
                                val proj = settings.getProject(pid)
                                reply.put("project_name", proj?.optString("name") ?: JSONObject.NULL)
                            }
                            val origin = reply.optJSONObject("branch_origin")
                            if (origin != null && idOffset != 0 && LocalChatStore.isDeviceThreadId(origin.optString("thread_id")) && !origin.isNull("message_id"))
                                origin.put("message_id", origin.getInt("message_id") + idOffset)
                        }
                } else {
                    val reply = server().get(resolved + path.substring(route.length), token)
                    if (query["before_id"] == null) store.overlayPending(id, reply, encrypted = accountEncryption()) else reply
                }
            }
            route.startsWith("/api/projects/") && route.endsWith("/threads") && fallback == null -> {
                val uuid = route.removePrefix("/api/projects/").removeSuffix("/threads")
                store.listThreads(
                    query["page"]?.toIntOrNull() ?: 1,
                    query["q"].orEmpty(),
                    projectId = uuid,
                    projectNames = projects.names(),
                )
            }
            route.startsWith("/api/projects/") && route.count { it == '/' } == 3 && fallback == null -> {
                val uuid = route.removePrefix("/api/projects/")
                val proj = settings.getProject(uuid) ?: throw ApiException(404, JSONObject().put("error", "Project not found"))
                val counts = store.projectThreadCounts()
                proj.put("thread_count", counts[uuid] ?: 0)
                proj.put("file_count", proj.optJSONArray("files")?.length() ?: 0)
                proj
            }
            route == "/api/mobile/v1/preferences" -> preferences(token)
            route.startsWith("/c/") && route.endsWith("/pdf") -> {
                val id = store.resolveAlias(route.removePrefix("/c/").removeSuffix("/pdf"))
                if (store.threadExists(id) && onDevice(id)) threadPdf(id, query["leaf_id"]?.toIntOrNull()?.minus(idOffset))
                else server().get("/c/$id/pdf" + path.substring(route.length), token)
            }
            route == "/api/batch/jobs" && fallback == null -> JSONObject().put("jobs", JSONArray())
            route == "/api/gemini/batch/status" && fallback == null -> JSONObject().put("completed", JSONArray())
            route == "/api/mcp/servers" && fallback == null -> JSONObject().put("servers", JSONArray())
            route == "/api/storage" && fallback == null -> JSONObject().put("used_bytes", store.usageBytes()).put("limit_bytes", JSONObject.NULL)
            route == "/api/files" && fallback == null -> JSONObject().put("files", JSONArray()).put("total", 0).put("has_more", false)
            else -> fallback?.get(path, token) ?: throw unavailable()
        }
    }

    /** The server's chat list with the device chats on top of the first page. */
    private fun withDeviceThreads(reply: JSONObject, query: Map<String, String>): JSONObject {
        if ((query["page"]?.toIntOrNull() ?: 1) != 1) return reply
        val device = store.deviceThreads(
            query["q"].orEmpty(),
            projectScope = query["project_scope"].orEmpty(),
            projectId = query["project_id"],
            excludeProjectId = query["exclude_project_id"],
            projectNames = projects.names(),
        )
        if (device.length() == 0) return reply
        val server = reply.optJSONArray("threads") ?: JSONArray()
        for (i in 0 until server.length()) device.put(server.get(i))
        return reply.put("threads", device)
    }

    private suspend fun getArrayLocal(path: String, token: String?): JSONArray = when (split(path).first) {
        "/api/skills" -> if (fallback != null) fallback.getArray(path, token) else settings.skills()
        "/api/projects" -> if (fallback != null) fallback.getArray(path, token) else projects.enriched()
        else -> fallback?.getArray(path, token) ?: throw unavailable()
    }

    private suspend fun postLocal(path: String, payload: JSONObject, token: String?): JSONObject {
        val route = split(path).first
        return when {
            route == "/api/threads" -> createThread(payload, token)
            route.startsWith("/api/threads/") && route.endsWith("/branch") -> {
                val (id, resolved) = threadPath(route, "/branch")
                if (!onDevice(id) && remote == null) return server().post(resolved, payload, token)
                val external = if (!onDevice(id)) store.overlayPending(id, remote!!.branchSource(id), observedOnServer = false, encrypted = accountEncryption()) else null
                val selected = payload.getInt("message_id") - if (external == null) idOffset else 0
                val includeProject = runCatching { preferences(token).optBoolean("branch_include_project", false) }.getOrDefault(false)
                val reply = store.branchThread(id, selected,
                    payload.getString("request_id"), payload.optBoolean("confirm_persist_temporary"), external,
                    includeProject = includeProject)
                if (idOffset != 0) reply.put("leaf_id", reply.getInt("leaf_id") + idOffset)
                onChanged()
                reply
            }
            route.startsWith("/api/threads/") && route.endsWith("/bookmark") -> {
                val (id, resolved) = threadPath(route, "/bookmark")
                if (!onDevice(id)) return server().post(resolved, payload, token)
                val row = store.updateThread(id) { row ->
                    val next = !row.optBoolean("is_bookmarked")
                    row.put("is_bookmarked", next).put("bookmarked_at", if (next) System.currentTimeMillis() else 0L)
                } ?: throw ApiException(403, JSONObject().put("error", "403"))
                onChanged()
                JSONObject().put("status", "ok").put("is_bookmarked", row.optBoolean("is_bookmarked"))
            }
            route == "/api/temporary_chat/heartbeat" -> JSONObject().put("status", "ok")
            route == "/api/token_estimate" -> promptEstimator.estimatePrompt(payload)
            // A server answer being rejoined (it has a job id) is stopped on the server.
            route == "/api/stop_chat" -> if (fallback != null && payload.has("job_id")) fallback.post(path, payload, token)
                else JSONObject().put("status", "ok")
            route == "/api/skills" && fallback == null -> settings.saveSkill(null, payload)
            route == "/api/projects" && fallback == null -> settings.saveProject(null, payload)
            route.startsWith("/api/projects/") && route.endsWith("/files") && fallback == null -> {
                val uuid = route.removePrefix("/api/projects/").removeSuffix("/files")
                settings.addProjectFiles(uuid, payload) { ref -> store.fileInfo(ref) }
            }
            else -> fallback?.post(path, payload, token) ?: throw unavailable()
        }
    }


    /**
     * A new chat: on the server in serverless mode, on the device in the no-account profile, for
     * temporary chats (the server does not take messages into them) and while the server is out of reach.
     */
    private suspend fun createThread(payload: JSONObject, token: String?): JSONObject {
        val temporary = payload.optBoolean("is_temporary")
        if (remote != null && fallback != null && !temporary && !remote.isOffline()) {
            try {
                val created = fallback.post("/api/threads", payload, token)
                try {
                    remote.rememberNewThread(created)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Diagnostics.failure("thread.open_error", e)
                }
                return created
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (!ServerHistory.unreachable(e)) throw e
            }
        }
        val projectId = payload.optString("project_id").takeIf { !payload.isNull("project_id") && it.isNotBlank() && it != "null" }
        return store.createThread(temporary, projectId = projectId).also { onChanged() }
    }

    private suspend fun putLocal(path: String, payload: JSONObject, token: String): JSONObject {
        val route = split(path).first
        return when {
            route.startsWith("/api/threads/") && route.endsWith("/title") -> {
                val (id, resolved) = threadPath(route, "/title")
                if (!onDevice(id)) return server().put(resolved, payload, token)
                val title = normalizeTitle(payload.optString("title", "Untitled"))
                store.updateThread(id) { it.put("title", title) } ?: throw ApiException(403, JSONObject().put("error", "403"))
                onChanged()
                JSONObject().put("status", "ok").put("title", title)
            }
            route.startsWith("/api/threads/") && route.endsWith("/settings") -> {
                val (id, resolved) = threadPath(route, "/settings")
                if (!onDevice(id)) return server().put(resolved, payload, token)
                val row = store.updateThread(id, touch = true) { row ->
                    if (payload.has("custom_instruction")) row.put("custom_instruction", payload.optString("custom_instruction").take(100_000))
                    if (payload.has("include_global_instruction")) row.put("include_global_instruction", payload.optBoolean("include_global_instruction"))
                    if (payload.has("include_project_instruction")) row.put("include_project_instruction", payload.optBoolean("include_project_instruction"))
                    if (payload.has("project_id")) {
                        val pid = payload.optString("project_id").takeIf { !payload.isNull("project_id") && it.isNotBlank() && it != "null" }
                        row.put("project_id", pid ?: JSONObject.NULL)
                    }
                    if (payload.has("is_temporary")) row.put("is_temporary", payload.optBoolean("is_temporary"))
                    if (payload.has("enable_prompt_caching")) row.put("enable_prompt_caching", payload.optBoolean("enable_prompt_caching"))
                } ?: throw ApiException(403, JSONObject().put("error", "403"))
                onChanged()
                val pid = row.textOf("project_id").ifBlank { null }
                val proj = pid?.let { settings.getProject(it) }
                JSONObject().put("status", "ok").put("is_temporary", row.optBoolean("is_temporary"))
                    .put("include_project_instruction", row.optBoolean("include_project_instruction", true))
                    .put("project_id", pid ?: JSONObject.NULL)
                    .put("project_name", proj?.optString("name") ?: JSONObject.NULL)
                    .put("timeout_seconds", JSONObject.NULL).put("temp_chat_expires_at", JSONObject.NULL)
                    .put("temp_chat_remaining_seconds", JSONObject.NULL)
            }
            route == "/api/mobile/v1/preferences" -> savePreferences(payload, token)
            route.startsWith("/api/skills/") && fallback == null -> settings.saveSkill(route.removePrefix("/api/skills/"), payload)
            route.startsWith("/api/projects/") && route.contains("/files/") && fallback == null -> {
                val parts = route.removePrefix("/api/projects/").split("/files/")
                val uuid = parts.getOrNull(0).orEmpty()
                val fileId = parts.getOrNull(1)?.toIntOrNull() ?: throw ApiException(404, JSONObject().put("error", "not_found"))
                settings.updateProjectFile(uuid, fileId, payload)
            }
            route.startsWith("/api/projects/") && route.count { it == '/' } == 3 && fallback == null -> {
                settings.saveProject(route.removePrefix("/api/projects/"), payload)
            }
            else -> fallback?.put(path, payload, token) ?: throw unavailable()
        }
    }

    private suspend fun deleteLocal(path: String, token: String): JSONObject {
        val (route, query) = split(path)
        return when {
            route.startsWith("/api/threads/") && route.count { it == '/' } == 3 -> {
                val (id, resolved) = threadPath(route, "")
                if (!onDevice(id)) return server().delete(resolved, token).also { store.dropOutbox(id); onChanged() }
                if (!store.deleteThread(id)) throw ApiException(403, JSONObject().put("error", "403"))
                onChanged()
                JSONObject().put("status", "ok")
            }
            route.startsWith("/api/messages/") -> {
                val id = route.removePrefix("/api/messages/").toIntOrNull() ?: throw ApiException(404, JSONObject().put("error", "not_found"))
                val scope = query["scope"]
                val singleOnly = scope == "single"
                val branchOnly = scope == "branch"
                // In serverless mode, ids below the pending range are server messages; unsent ones under
                // them are dropped by the next sync (the server rejects their parent).
                if (remote != null && !LocalChatStore.isPendingId(id)) return server().delete(path, token).also { onChanged() }
                store.deleteMessage(id - idOffset, singleOnly = singleOnly, branchOnly = branchOnly) ?: throw ApiException(404, JSONObject().put("error", "not_found"))
                onChanged()
                JSONObject().put("status", "ok")
            }
            route.startsWith("/api/skills/") && fallback == null -> { settings.deleteSkill(route.removePrefix("/api/skills/")); JSONObject().put("status", "ok") }
            route.startsWith("/api/projects/") && route.contains("/files/") && fallback == null -> {
                val parts = route.removePrefix("/api/projects/").split("/files/")
                val uuid = parts.getOrNull(0).orEmpty()
                val fileId = parts.getOrNull(1)?.toIntOrNull() ?: throw ApiException(404, JSONObject().put("error", "not_found"))
                settings.deleteProjectFile(uuid, fileId)
            }
            route.startsWith("/api/projects/") && route.count { it == '/' } == 3 && fallback == null -> {
                val uuid = route.removePrefix("/api/projects/")
                settings.deleteProject(uuid)
                store.unassignProjectThreads(uuid)
                onChanged()
                JSONObject().put("status", "ok")
            }
            else -> fallback?.delete(path, token) ?: throw unavailable()
        }
    }

    private suspend fun streamLocal(path: String, payload: JSONObject, token: String, onAccepted: () -> Unit, onEvent: (JSONObject) -> Unit) {
        when {
            // Features without a device runtime use the account server, including Coding Mode.
            path == "/chat_stream" && fallback != null && needsServerTools(payload) ->
                fallback.stream(path, withServerAttachments(payload, onEvent), token, onAccepted, onEvent)
            path == "/chat_stream" -> {
                if (payload.optBoolean("coding_mode")) throw ApiException(400, JSONObject()
                    .put("code", "serverless_coding_unavailable")
                    .put("error", "Coding Modeにはサーバーへの接続が必要です。ログインし、チャットを同期してから再試行してください。"))
                if (requiresServerPython(payload)) throw ApiException(400, JSONObject()
                    .put("code", "serverless_python_unavailable")
                    .put("error", "このモデルのPython実行にはサーバーへの接続、または組み込みPython版アプリが必要です。ログインして同期するか、設定から組み込みPython版へ切り替えて再試行してください。"))
                // Image and video answers take minutes; the hold lasts until the answer is saved and uploaded.
                val mode = modeOf(payload.optString("model"))
                val hold = if (needsKeepAlive(mode)) keepAlive.begin(mode) else null
                try { generate(payload, token, onAccepted, onEvent) } finally { hold?.close() }
            }
            path == "/api/math_steps/simplify" && fallback != null ->
                fallback.stream(path, payload, token, onAccepted, onEvent)
            // An answer running on the server (started on the Web) can be rejoined; device answers never outlive the app.
            fallback != null && !onDevice(store.resolveAlias(payload.optString("thread_id"))) ->
                fallback.stream(path, payload, token, onAccepted, onEvent)
            else -> throw ApiException(404, JSONObject().put("error", "not_found"))
        }
    }

    /**
     * Tools without a device runtime use the server, unless the chat only exists on the device
     * or holds answers the server has not received yet.
     */
    internal fun needsServerTools(payload: JSONObject): Boolean {
        if (!payload.optBoolean("coding_mode") && !payload.optBoolean("enable_file_creation") &&
            !payload.optBoolean("enable_mcp") && !requiresServerPython(payload)) return false
        val threadId = store.resolveAlias(payload.optString("thread_id"))
        if (threadId.isBlank()) return true
        return !onDevice(threadId) && store.pendingRows(threadId).isEmpty()
    }

    /**
     * OpenAI Responses and Gemini (without non-image attachments) use provider-hosted Python.
     * All other chat models (and Gemini with non-image attachments) run locally via [pythonExecutor]
     * when bundled in the embedded Python edition, and fall back to the server only in standard builds.
     */
    internal fun requiresServerPython(payload: JSONObject): Boolean {
        if (!payload.optBoolean("enable_python")) return false
        val model = payload.optString("model")
        if (modeOf(model) != "chat") return false
        val route = router.route(model, "chat") ?: return false
        if (route.provider == "openai" && route.engine is OpenAiResponsesDirect) return false
        if (route.engine is GeminiDirect && !hasNonImagePayloadAttachments(payload)) return false
        return !pythonExecutor.isAvailable
    }

    /**
     * Attachments chosen while chats are local exist only on the device (`local/…`). The server reads them by its own
     * file name, so a send that goes to the server uploads them first and carries the server references instead.
     */
    private suspend fun withServerAttachments(payload: JSONObject, onEvent: (JSONObject) -> Unit): JSONObject {
        val refs = LinkedHashSet<String>()
        fun collect(ref: String?) { if (!ref.isNullOrBlank() && LocalChatStore.isLocalReference(ref)) refs += ref }
        payload.optJSONArray("image_urls")?.let { rows -> for (i in 0 until rows.length()) collect(rows.optString(i)) }
        payload.optJSONArray("image_items")?.let { rows -> for (i in 0 until rows.length()) collect(rows.optJSONObject(i)?.optString("path")) }
        payload.optJSONArray("uploaded_image_urls")?.let { rows -> for (i in 0 until rows.length()) collect(rows.optString(i)) }
        collect(payload.optString("image_mask"))
        if (refs.isEmpty()) return payload
        val serverRefs = HashMap<String, String>()
        refs.forEach { ref ->
            onEvent(JSONObject().put("type", "status").put("phase", "uploading")
                .put("content", "添付ファイルをサーバーへ送信中...（${serverRefs.size + 1}/${refs.size}）"))
            serverRefs[ref] = uploadAttachment(ref)
                ?: throw ApiException(400, JSONObject().put("error", "添付ファイルをサーバーへ送信できませんでした。"))
        }
        fun mapped(ref: String) = serverRefs[ref] ?: ref
        val result = JSONObject(payload.toString())
        fun remap(key: String) = result.optJSONArray(key)?.let { rows ->
            result.put(key, JSONArray((0 until rows.length()).map { mapped(rows.optString(it)) }))
        }
        remap("image_urls")
        remap("uploaded_image_urls")
        result.optJSONArray("image_items")?.let { rows ->
            for (i in 0 until rows.length()) rows.optJSONObject(i)?.let { it.put("path", mapped(it.optString("path"))) }
        }
        if (result.has("image_mask") && !result.isNull("image_mask")) result.put("image_mask", mapped(result.optString("image_mask")))
        return result
    }

    /** Server `_build_thread_pdf_payload`: the branch ending at [leafId] (or the newest message). */
    private fun threadPdf(id: String, leafId: Int?): JSONObject {
        val all = store.messages(id).sortedWith(compareBy<JSONObject> { it.optLong("created_ms") }.thenBy { it.optInt("id") })
        val byId = all.associateBy { it.optInt("id") }
        val path = ArrayList<JSONObject>()
        var cursor = leafId?.let { byId[it] } ?: all.lastOrNull()
        val seen = HashSet<Int>()
        while (cursor != null && seen.add(cursor.optInt("id"))) {
            path += cursor
            cursor = if (cursor.isNull("parent_id")) null else byId[cursor.optInt("parent_id")]
        }
        path.reverse()
        val rows = JSONArray()
        path.forEach { row ->
            val thought = row.opt("thought_data")?.takeIf { it != JSONObject.NULL }?.toString()
                ?.let { runCatching { JSONObject(it).optString("text") }.getOrDefault(it) }.orEmpty()
            rows.put(JSONObject().put("role", row.optString("role")).put("content", row.optString("content")).put("thought_text", thought))
        }
        return JSONObject().put("thread", JSONObject().put("id", id).put("title", store.threadRow(id)?.optString("title").orEmpty().ifBlank { "AI Chat" }))
            .put("messages", rows).put("leaf_id", path.lastOrNull()?.optInt("id") ?: JSONObject.NULL)
            .put("generated_at", java.time.Instant.now().toString())
    }

    // --- generation ---

    /**
     * The chat a new answer is added to: [rows] are its messages with screen ids (server messages and
     * unsent ones in the pending range, or a device chat's local ids), [outboxId] the [store] chat that
     * keeps the new messages until the server has them.
     */
    private class Conversation(
        val outboxId: String,
        val serverId: String?,
        val settings: JSONObject,
        val rows: List<JSONObject>,
        val parentId: Int?,
    )

    private suspend fun conversation(threadId: String, body: JSONObject): Conversation {
        val explicit = body.optBoolean("parent_id_explicit")
        val requested: Int? = if (body.has("parent_id") && !body.isNull("parent_id"))
            store.resolveMessageId(threadId, body.optInt("parent_id")) else null
        val history = remote
        if (history == null || store.isDeviceThread(threadId)) {
            val thread = store.threadRow(threadId)?.takeIf { !it.optBoolean("deleted") }
                ?: throw ApiException(403, JSONObject().put("error", "403"))
            val rows = store.messages(threadId)
            val parent = when {
                requested != null -> requested - idOffset
                explicit -> null
                else -> rows.maxByOrNull { it.optLong("created_ms") }?.optInt("id")
            }
            return Conversation(threadId, null, thread, rows, parent)
        }
        // A server chat: the ancestors on the server, then the unsent messages on top.
        val pending = store.pendingRows(threadId)
        val pendingById = pending.associateBy { it.optInt("id") }
        var serverParent = requested
        val seen = HashSet<Int>()
        while (serverParent != null && LocalChatStore.isPendingId(serverParent) && seen.add(serverParent)) {
            val row = pendingById[serverParent] ?: break
            serverParent = if (row.isNull("parent_id")) null else row.optInt("parent_id")
        }
        val snapshot = history.thread(threadId, serverParent?.takeIf { !LocalChatStore.isPendingId(it) })
        store.reconcileServerMessages(threadId, snapshot.messages, snapshot.observedOnServer)
        // Sync can finish while the server history is being fetched. Resolve both ends again.
        val rows = (snapshot.messages + store.pendingRows(threadId)).distinctBy { it.optInt("id") }
        val resolvedParent = requested?.let { store.resolveMessageId(threadId, it) }
        val parent = when {
            resolvedParent != null -> resolvedParent
            explicit -> null
            else -> rows.maxOfOrNull { it.optInt("id") }
        }
        require(parent == null || rows.any { it.optInt("id") == parent }) { "会話の同期中です。チャットを更新してから再試行してください。" }
        return Conversation(store.ensureOutboxThread(threadId), threadId, snapshot.thread, rows, parent)
    }


    private suspend fun generate(body: JSONObject, token: String, onAccepted: () -> Unit, onEvent: (JSONObject) -> Unit) {
        val started = System.currentTimeMillis()
        fun elapsed() = System.currentTimeMillis() - started
        Diagnostics.log("gen.start", "model" to body.optString("model"))
        val threadId = store.resolveAlias(body.optString("thread_id"))
        val model = body.optString("model")
        val message = body.optString("message")
        val found = router.route(model, modeOf(model)) ?: throw ApiException(400, JSONObject().put("code", "serverless_unsupported")
            .put("error", "このモデルはサーバー不使用モードでは使えません。"))
        val vertex = if (found.provider == "gemini" && found.engine is com.minashin1120.aiplayground.data.direct.GeminiDirect) vertexTarget() else null
        val route = if (vertex != null) DirectRouter.Route("gemini", router.vertexGemini(vertex)) else found
        val apiKey = if (vertex != null || route.provider == "local") "" else settings.apiKeyFor(model, body.optBoolean("gemini_free_tier"))
            ?: throw ApiException(400, JSONObject().put("code", "api_key_missing")
                .put("error", missingKeyMessage(model, body.optBoolean("gemini_free_tier"))).put("model", model))
        if (body.optBoolean("batch_mode")) throw ApiException(400, JSONObject().put("code", "serverless_unsupported")
            .put("error", "Batchはサーバー不使用モードでは使えません。"))
        val files = attachmentRefs(body)
        Diagnostics.log("gen.route", "provider" to route.provider, "vertex" to (vertex != null), "files" to files.size, "ms" to elapsed())
        val chat = conversation(threadId, body)
        Diagnostics.log("gen.conversation", "server_chat" to (chat.serverId != null), "rows" to chat.rows.size, "ms" to elapsed())
        onAccepted()
        onEvent(JSONObject().put("type", "thread_id").put("content", body.optString("thread_id")))
        val quote = body.optString("quote_text").takeIf { it.isNotBlank() && it != "null" }.orEmpty()
        val skillUuid = body.optString("skill_uuid").takeIf { it.isNotBlank() && it != "null" }.orEmpty()
        val skillName = if (skillUuid.isEmpty()) "" else (0 until settings.skills().length())
            .mapNotNull { settings.skills().optJSONObject(it) }.firstOrNull { it.optString("uuid") == skillUuid }?.optString("name").orEmpty()
        // In a server chat the parent is a server message or an unsent one (pending range).
        val parent = chat.parentId
        val onServerParent = chat.serverId != null && parent != null && !LocalChatStore.isPendingId(parent)
        val preferences = promptPreferences()
        if (!body.has("skills") && body.optBoolean("enable_skills", true)) body.put("skills", settings.skills())
        val cachedThreadMeta = chat.settings.optJSONObject("thread")
        val projectUuid = chat.settings.optString("project_id").takeIf { !chat.settings.isNull("project_id") && it.isNotBlank() && it != "null" }
            ?: cachedThreadMeta?.optString("project_id")?.takeIf { !cachedThreadMeta.isNull("project_id") && it.isNotBlank() && it != "null" }
            ?: body.optString("project_id").takeIf { !body.isNull("project_id") && it.isNotBlank() && it != "null" }
        val projectJson = projects.resolve(projectUuid, token)
        val projectInstruction = projectJson?.optString("instruction").orEmpty()
        val includeProjectInstruction = chat.settings.optBoolean("include_project_instruction", true)
        val projectFiles = projectJson?.optJSONArray("files")
        if (projectJson != null && projectFiles != null && projectFiles.length() > 0) {
            body.put("project_context", projectJson)
        }
        val readProjectFileCallback: (suspend (String, Int, Int) -> String)? =
            if (projectJson != null && projectFiles != null && projectFiles.length() > 0) {
                { name, offset, limit ->
                    ProjectFileTool.execute(
                        project = projectJson,
                        name = name,
                        offset = offset,
                        limit = limit,
                        loadBytes = { filepath ->
                            val resolved = resolveAttachmentRef(filepath)
                            if (LocalChatStore.isLocalReference(resolved)) store.loadFile(resolved, MAX_ATTACHMENT_BYTES)
                            else remote?.file(resolved, MAX_ATTACHMENT_BYTES)
                        },
                        visionAnalyze = if (projectJson.optBoolean("use_vision_for_images", false)) {
                            { bytes, mime, filename -> projects.analyzeImage(projectJson, preferences, bytes, mime, filename) }
                        } else null,
                    )
                }
            } else null
        val localPythonTool = body.optBoolean("enable_python") && pythonExecutor.isAvailable &&
            (route.engine is ChatCompletionsDirect || (route.provider == "xai" && route.engine is OpenAiResponsesDirect))
        val geminiLocalPython = body.optBoolean("enable_python") && pythonExecutor.isAvailable &&
            route.engine is GeminiDirect && hasNonImagePayloadAttachments(body)
        val system = SystemPromptBuilder.build(body, preferences,
            SystemPromptBuilder.ThreadSettings(
                chat.settings.optString("custom_instruction").takeIf { it != "null" }.orEmpty(),
                chat.settings.optBoolean("include_global_instruction", true),
                projectInstruction = projectInstruction,
                includeProjectInstruction = includeProjectInstruction,
            ),
            defaults, route.provider,
            cacheableConversation = modeOf(model) !in setOf("image", "tts", "transcription", "video", "music"),
            localPythonTool = localPythonTool,
            geminiLocalPython = geminiLocalPython)
        val savedFiles = files.map(::resolveAttachmentRef).distinct()
        val userId = store.appendMessage(chat.outboxId, LocalChatStore.NewMessage("user", message,
            parentId = if (chat.serverId != null && parent != null && !onServerParent) parent - LocalChatStore.PENDING_ID_BASE
                else if (chat.serverId == null) parent else null,
            parentServerId = if (onServerParent) parent else null,
            model = model, files = savedFiles, quote = quote, skillUuid = skillUuid, skillName = skillName,
            promptOptions = com.minashin1120.aiplayground.data.promptOptionsRecord(body)))
        // Server `chat_stream`: the first message names a new chat.
        val title = chat.settings.optString("title").ifBlank { cachedThreadMeta?.optString("title").orEmpty() }
        val newTitle = if (title == "New Chat" && message.isNotBlank()) {
            val snippet = message.take(50).trim().replace('\n', ' ')
            normalizeTitle(snippet + if (message.length > 50) "..." else "")
        } else null
        if (chat.serverId == null) {
            store.updateThread(chat.outboxId) { row ->
                row.put("last_model", model)
                if (skillUuid.isNotEmpty()) row.put("last_skill_uuid", skillUuid)
                newTitle?.let { row.put("title", it) }
            }
        } else newTitle?.let { store.setPendingTitle(chat.serverId, it) }
        onChanged()
        val all: List<JSONObject>
        val userScreenId: Int
        if (chat.serverId == null) {
            all = store.messages(chat.outboxId); userScreenId = userId
        } else {
            all = chat.rows.filterNot { LocalChatStore.isPendingId(it.optInt("id")) } + store.pendingRows(chat.serverId)
            userScreenId = LocalChatStore.PENDING_ID_BASE + userId
        }
        val assistantId = store.appendMessage(chat.outboxId, LocalChatStore.NewMessage("assistant", "", userId, model = model,
            skillUuid = skillUuid, skillName = skillName, generating = true))
        Diagnostics.log("gen.saved_question", "ms" to elapsed())
        var partialContent = ""
        var partialThought = ""
        var searchUsed = false
        var lastSave = 0L
        val generationUsage = com.minashin1120.aiplayground.data.ModelUsageLedger()
        val last: JSONObject = try {
            // Attachments that cannot be read (a server file out of reach) end the answer with an error.
            val currentAttachLimit = if (route.provider == "local") 256L * 1024L * 1024L else MAX_ATTACHMENT_BYTES
            val turns = history(
                all, userScreenId, preferences, quote,
                body.optInt("quote_message_id", -1).takeIf { it > 0 },
                maxCurrentAttachmentBytes = currentAttachLimit,
            )
            turns.lastOrNull()?.takeIf { it.role == "user" }?.let { store.savePromptText(chat.outboxId, userId, it.text) }
            Diagnostics.log("gen.turns", "turns" to turns.size, "attachments" to turns.sumOf { it.attachments.size },
                "attachment_bytes" to turns.sumOf { turn -> turn.attachments.sumOf { it.bytes?.size?.toLong() ?: 0L } },
                "ms" to elapsed(), "memory" to Diagnostics.memory())
            val streamedOutputs = mutableListOf<String>()
            val maskReference = body.optString("image_mask").takeIf { it.isNotBlank() && it != "null" }?.let(::resolveAttachmentRef)
            val maskImage = maskReference?.let { reference ->
                if (!LocalChatStore.isLocalReference(reference)) {
                    remote?.file(reference, 50L * 1024 * 1024)?.let { bytes ->
                        val name = reference.substringAfterLast('/').ifBlank { "mask.png" }
                        DirectAttachment(name, java.net.URLConnection.guessContentTypeFromName(name) ?: "image/png", bytes)
                    }
                } else {
                    val info = store.fileInfo(reference) ?: JSONObject()
                    store.loadFile(reference, 50L * 1024 * 1024)?.let { bytes ->
                        DirectAttachment(info.optString("name").ifBlank { "mask.png" },
                            info.optString("mime").ifBlank { "image/png" }, bytes)
                    }
                }
            }
            if (!body.has("prompt_cache_key") || body.optString("prompt_cache_key").isBlank() || body.optString("prompt_cache_key") == "null") {
                val cacheId = chat.serverId ?: chat.outboxId
                val cacheNonce = chat.settings.optString("prompt_cache_nonce").takeIf { it.isNotBlank() && it != "null" }
                    ?: cachedThreadMeta?.optString("prompt_cache_nonce")?.takeIf { it.isNotBlank() && it != "null" }
                val cacheKey = if (cacheNonce != null) "thread-$cacheId-$cacheNonce" else "thread-$cacheId"
                body.put("prompt_cache_key", cacheKey)
            }
            val result = withContext(com.minashin1120.aiplayground.data.direct.UsageContext(generationUsage, model)) {
            route.engine.run(DirectRequest(model, apiKey, system, turns, body, maskImage = maskImage, saveOutput = { file ->
                val ref = store.saveFile(file.name, file.mime, file.bytes.inputStream(), file.bytes.size.toLong())
                streamedOutputs += ref
                ref
            }, readProjectFile = readProjectFileCallback, pythonExecutor = pythonExecutor), { event ->
                if (event.optString("type") == "search_status") searchUsed = true
                onEvent(event)
            }) { content, thought ->
                partialContent = content; partialThought = thought
                val now = System.currentTimeMillis()
                if (now - lastSave > 3000) { lastSave = now; store.updateMessage(chat.outboxId, assistantId, content, thought,
                    tokensOut = generationUsage.total("output_tokens"), tokensThought = generationUsage.total("thought_tokens"),
                    pricingCalls = generationUsage.records(), searchUsed = searchUsed) }
            }
            }
            val outputs = streamedOutputs + result.files.map { file -> store.saveFile(file.name, file.mime, file.bytes.inputStream(), file.bytes.size.toLong()) }
            val content = withoutInventedAgenticImages(result.content, turns)
            store.updateMessage(chat.outboxId, assistantId, content, result.thought, result.tokensIn, generationUsage.total("output_tokens") ?: result.tokensOut,
                tokensThought = generationUsage.total("thought_tokens") ?: result.tokensThought, pricingCalls = generationUsage.records(),
                files = outputs.takeIf { it.isNotEmpty() }, done = true, searchUsed = searchUsed)
            Diagnostics.log("gen.done", "content_chars" to content.length, "files" to outputs.size, "ms" to elapsed())
            JSONObject().put("type", "done")
        } catch (e: CancellationException) {
            Diagnostics.log("gen.cancelled", "content_chars" to partialContent.length, "ms" to elapsed())
            // Stopped: what arrived so far is kept; the chat screen asks for the upload.
            withContext(NonCancellable) { store.updateMessage(chat.outboxId, assistantId, partialContent, partialThought,
                tokensOut = generationUsage.total("output_tokens"), tokensThought = generationUsage.total("thought_tokens"),
                pricingCalls = generationUsage.records(), done = true, searchUsed = searchUsed) }
            onChanged()
            throw e
        } catch (e: Exception) {
            Diagnostics.failure("gen.error", e, "ms" to elapsed())
            val text = when (e) {
                is DirectApiException -> "API Error${if (e.status > 0) " (${e.status})" else ""}: ${e.message}"
                is ApiException -> e.payload.optString("error").ifBlank { e.message }
                is Waifu2xException -> e.message ?: "Waifu2x 処理に失敗しました。"
                is RealEsrganException -> e.message ?: "Real-ESRGAN 処理に失敗しました。"
                else -> if (route.provider == "local") {
                    e.message ?: e.javaClass.simpleName
                } else {
                    com.minashin1120.aiplayground.data.dnsFailureMessage(e) ?: if (com.minashin1120.aiplayground.data.direct.isSslFailure(e))
                        "安全な通信が中断されました。回答を再生成してください。"
                    else "Connection Error: ${e.message ?: e.javaClass.simpleName}"
                }
            }
            store.updateMessage(chat.outboxId, assistantId, errorContent(text, partialContent), partialThought,
                tokensOut = generationUsage.total("output_tokens"), tokensThought = generationUsage.total("thought_tokens"),
                pricingCalls = generationUsage.records(), done = true, searchUsed = searchUsed)
            JSONObject().put("type", "error").put("content", text)
        }
        onChanged()
        // Schedule the finished question and answer for background sync without delaying completion.
        remote?.let { history ->
            try { history.afterAnswer() } catch (e: CancellationException) { throw e } catch (_: Exception) {}
            Diagnostics.log("gen.after_answer_sync", "ms" to elapsed())
        }
        onEvent(last)
    }

    /**
     * ANDROID_ONLY.md 「AIで翻訳」: one answer to [message] without history, the user's own prompt or
     * chat instructions, saved nowhere. [options] are the request options (Thinking, level, budget, effort);
     * [attachments] are the shared images; [onContent] gets each piece of text as it arrives.
     */
    suspend fun answerOnce(model: String, message: String, options: JSONObject, attachments: List<DirectAttachment>,
                           onContent: (String) -> Unit): String = withContext(Dispatchers.IO) {
        val found = router.route(model, modeOf(model)) ?: throw ApiException(400, JSONObject().put("code", "serverless_unsupported")
            .put("error", "このモデルはサーバー不使用モードでは使えません。"))
        val vertex = if (found.provider == "gemini" && found.engine is com.minashin1120.aiplayground.data.direct.GeminiDirect) vertexTarget() else null
        val route = if (vertex != null) DirectRouter.Route("gemini", router.vertexGemini(vertex)) else found
        val apiKey = if (vertex != null) "" else settings.apiKeyFor(model) ?: throw ApiException(400, JSONObject().put("code", "api_key_missing")
            .put("error", "このモデルのAPIキーが端末に設定されていません。").put("model", model))
        val body = JSONObject(options.toString()).put("model", model).put("message", message).put("enable_system_prompt", false)
        val system = SystemPromptBuilder.build(body, promptPreferences(), SystemPromptBuilder.ThreadSettings("", false), defaults, route.provider)
        val result = route.engine.run(DirectRequest(model, apiKey, system, listOf(DirectTurn("user", message, attachments)), body), { event ->
            if (event.optString("type") == "content") onContent(event.optString("content"))
        }) { _, _ -> }
        result.content
    }

    /** Web/server message for a missing device key; the free-tier switch never falls back to the paid key. */
    private fun missingKeyMessage(model: String, geminiFreeTier: Boolean): String =
        if (geminiFreeTier && apiKeyInfoFor(model)?.provider == "gemini") {
            "Gemini 無料枠のAPIキーが端末に設定されていません。"
        } else {
            "このモデルのAPIキーが端末に設定されていません。"
        }

    private var vertexAuth: com.minashin1120.aiplayground.data.direct.VertexAuth? = null
    private var vertexCredentials: String? = null

    /** Gemini on Vertex AI when the profile (or the account) chose it and a service account JSON is on the device. */
    private fun vertexTarget(): com.minashin1120.aiplayground.data.direct.VertexTarget? {
        val prefs = promptPreferences()
        if (prefs.optString("gemini_backend") != "vertex_ai") return null
        val json = settings.vertexCredentials() ?: throw ApiException(400, JSONObject().put("code", "api_key_missing")
            .put("error", "Vertex AIのサービスアカウントJSONが端末に設定されていません（APIキータブ）。"))
        val auth = vertexAuth?.takeIf { vertexCredentials == json } ?: router.vertexAuth(json).also { vertexAuth = it; vertexCredentials = json }
        val project = prefs.optString("gemini_vertex_project").ifBlank { auth.projectId }
        if (project.isBlank()) throw ApiException(400, JSONObject().put("error", "Vertex AIのプロジェクトIDを設定してください。"))
        val location = prefs.optString("gemini_vertex_location").ifBlank { "global" }
        return com.minashin1120.aiplayground.data.direct.VertexTarget(project, location) { auth.token() }
    }

    /** Ancestors of the new message (server `_iter_chat_history_ancestors`), oldest first, with attachments. */
    private suspend fun history(
        all: List<JSONObject>,
        userId: Int,
        preferences: JSONObject,
        quote: String,
        quoteMessageId: Int? = null,
        maxCurrentAttachmentBytes: Long = MAX_ATTACHMENT_BYTES,
    ): List<DirectTurn> {
        val byId = all.associateBy { it.optInt("id") }
        val chain = ArrayList<JSONObject>()
        var cursor: JSONObject? = byId[userId]
        val seen = HashSet<Int>()
        while (cursor != null && seen.add(cursor.optInt("id"))) {
            chain += cursor
            cursor = if (cursor.isNull("parent_id")) null else byId[cursor.optInt("parent_id")]
        }
        chain.reverse()
        // Server `_resolve_quote_source`: whose message was quoted and its 1-based place on this conversation path.
        val quotedRow = quoteMessageId?.let { byId[it] }
        val quoteSource = quotedRow?.takeIf { it.optString("role") == "assistant" || it.optString("role") == "user" }?.let { row ->
            val position = chain.indexOfFirst { it.optInt("id") == row.optInt("id") }
            SystemPromptBuilder.quoteSourceBlock(row.optString("role"), if (position in 0 until chain.lastIndex) position + 1 else null, preferences, defaults)
        }.orEmpty()
        var budget = HISTORY_ATTACHMENT_BYTES
        return chain.mapIndexed { index, row ->
            val role = if (row.optString("role") == "assistant") "assistant" else "user"
            val current = index == chain.lastIndex
            val missing = row.optJSONArray("missing_files")?.let { a -> (0 until a.length()).map { a.getString(it) }.toSet() }.orEmpty()
            val refs = messageRefs(row).filterNot { it in missing && resolveAttachmentRef(it) == it }
            val attachments = refs.mapNotNull { rawRef ->
                val ref = resolveAttachmentRef(rawRef)
                if (!LocalChatStore.isLocalReference(ref)) {
                    // A server attachment (a server chat, or a file sent again): read from the server or the offline cache.
                    val loadStarted = System.currentTimeMillis()
                    val bytes = remote?.file(ref, if (current) maxCurrentAttachmentBytes else minOf(budget, MAX_ATTACHMENT_BYTES))
                    Diagnostics.log("gen.attachment_loaded", "source" to "server", "bytes" to (bytes?.size ?: -1), "current" to current,
                        "ms" to System.currentTimeMillis() - loadStarted)
                    if (bytes == null) {
                        if (current) throw ApiException(400, JSONObject().put("error", "添付ファイルをサーバーから読み込めませんでした。"))
                        return@mapNotNull null
                    }
                    if (!current) budget -= bytes.size
                    val name = ref.substringAfterLast('/')
                    return@mapNotNull AttachmentExtractor.prepare(name,
                        java.net.URLConnection.guessContentTypeFromName(name) ?: "application/octet-stream", bytes)
                }
                val info = store.fileInfo(ref)
                val size = info?.optLong("size") ?: 0L
                if (!current && info != null && size > budget) return@mapNotNull null
                val loadStarted = System.currentTimeMillis()
                val job = currentCoroutineContext()[Job]
                val bytes = if (info != null) store.loadFile(ref, if (current) maxCurrentAttachmentBytes else MAX_ATTACHMENT_BYTES) { job?.isActive == false } else null
                Diagnostics.log("gen.attachment_loaded", "source" to "device", "mime" to info?.optString("mime").orEmpty(), "bytes" to size,
                    "loaded" to (bytes != null), "current" to current, "ms" to System.currentTimeMillis() - loadStarted,
                    "memory" to Diagnostics.memory())
                if (bytes == null) {
                    val remoteRef = store.serverFileReference(ref)?.takeIf { !LocalChatStore.isLocalReference(it) }
                    if (remoteRef != null) {
                        val remoteStarted = System.currentTimeMillis()
                        val remoteBytes = remote?.file(remoteRef, if (current) maxCurrentAttachmentBytes else minOf(budget, MAX_ATTACHMENT_BYTES))
                        Diagnostics.log("gen.attachment_loaded", "source" to "server_fallback", "bytes" to (remoteBytes?.size ?: -1),
                            "current" to current, "ms" to System.currentTimeMillis() - remoteStarted)
                        if (remoteBytes != null) {
                            if (!current) budget -= remoteBytes.size
                            val name = info?.optString("name")?.takeIf { it.isNotBlank() } ?: remoteRef.substringAfterLast('/')
                            val mime = info?.optString("mime")?.takeIf { it.isNotBlank() }
                                ?: java.net.URLConnection.guessContentTypeFromName(name) ?: "application/octet-stream"
                            return@mapNotNull AttachmentExtractor.prepare(name, mime, remoteBytes)
                        }
                        if (current) throw ApiException(400, JSONObject().put("error", "添付ファイルをサーバーから読み込めませんでした。"))
                    }
                    if (current) throw ApiException(400, JSONObject().put("error", "添付ファイルを読み込めませんでした。"))
                    return@mapNotNull null
                }
                if (!current) budget -= bytes.size
                AttachmentExtractor.prepare(info?.optString("name", ref.substringAfterLast('/')) ?: ref.substringAfterLast('/'),
                    info?.optString("mime").orEmpty(), bytes)
            }
            var text = row.optString("content")
            if (role == "user") {
                val notice = row.optJSONObject("prompt_options")?.optString("turn_time_notice").orEmpty()
                if (notice.startsWith("Current time: ") && notice.length <= 80) text = "$text\n\n[Turn context]\n$notice"
                if (current && quote.isNotEmpty()) {
                    val quoted = if (quoteSource.isEmpty()) quote else "$quoteSource\n\n$quote"
                    text = "Context (User Quote):\n\"\"\"\n$quoted\n\"\"\"\n\nUser Message:\n$text"
                }
                val names = attachments.filter { it.mime.startsWith("image/") }.map { it.name }
                val block = if (current) SystemPromptBuilder.attachmentNamesBlock(names, preferences, defaults) else ""
                if (block.isNotEmpty()) text = "$text\n\n$block"
            } else text = stripErrorFence(text)
            if (role == "user" && !current) {
                com.minashin1120.aiplayground.data.savedPromptText(row)?.let { text = it }
            }
            // An answer's generated images go only to the image models, which edit the previous image (server `_build_non_llm_image_context`).
            if (role == "user") DirectTurn(role, text, attachments)
            else DirectTurn(role, text, generated = attachments.filter { it.bytes != null && it.mime.startsWith("image/") })
        }.filterNot { it.role == "assistant" && it.text.isBlank() }
    }

    private fun messageRefs(row: JSONObject): List<String> {
        val raw = row.opt("image_url")?.takeIf { it != JSONObject.NULL }?.toString().orEmpty()
        if (raw.isBlank()) return emptyList()
        return runCatching { JSONArray(raw).let { a -> (0 until a.length()).map { a.getString(it) } } }.getOrElse { listOf(raw) }
    }

    /** Resolves a device reference whose bytes were already synced and pruned to its server reference. */
    private fun resolveAttachmentRef(ref: String): String {
        if (!LocalChatStore.isLocalReference(ref) || store.fileExists(ref)) return ref
        return store.serverFileReference(ref)?.takeIf { !LocalChatStore.isLocalReference(it) } ?: ref
    }

    private fun attachmentRefs(body: JSONObject): List<String> {
        val refs = LinkedHashSet<String>()
        body.optJSONArray("image_items")?.let { items ->
            for (i in 0 until items.length()) items.optJSONObject(i)?.optString("path")?.takeIf { it.isNotBlank() }?.let(refs::add)
        }
        body.optJSONArray("image_urls")?.let { urls -> for (i in 0 until urls.length()) urls.optString(i).takeIf { it.isNotBlank() }?.let(refs::add) }
        val resolved = refs.map(::resolveAttachmentRef).distinct()
        // Serverless mode can send server files again (edit, regenerate); the no-account profile has none.
        if (remote == null && resolved.any { !LocalChatStore.isLocalReference(it) }) {
            throw ApiException(400, JSONObject().put("error", "サーバー上のファイルはサーバー不使用モードでは添付できません。"))
        }
        return resolved
    }

    // --- settings ---

    private suspend fun preferences(token: String?): JSONObject {
        if (fallback == null) return settings.preferencesPayload(accountName).also { applyLocalDefaults(it) }
        val server = fallback.get("/api/mobile/v1/preferences", token)
        settings.cacheServerPreferences(server)
        return overlayKeys(server)
    }

    private suspend fun savePreferences(payload: JSONObject, token: String): JSONObject {
        if (payload.has("thread_id")) {
            val id = store.resolveAlias(payload.optString("thread_id"))
            payload.put("thread_id", id)
            if (store.threadExists(id) && onDevice(id)) {
                store.updateThread(id) { it.put("last_skill_uuid", payload.opt("last_skill_uuid") ?: JSONObject.NULL) }
                onChanged()
                return JSONObject().put("status", "ok")
            }
        }
        // API keys of serverless mode stay on the device; everything else follows the account (or the profile).
        val keys = JSONObject()
        val rest = JSONObject()
        payload.keys().forEach { key ->
            if (key in com.minashin1120.aiplayground.data.PROVIDER_KEY_FIELDS || key == LocalSettingsStore.MODEL_KEYS || key == LocalSettingsStore.VERTEX_JSON) keys.put(key, payload.opt(key))
            else rest.put(key, payload.opt(key))
        }
        if (keys.length() > 0) settings.savePreferences(keys)
        if (fallback == null) {
            settings.savePreferences(rest)
            return preferences(token)
        }
        // Keys-only saves (the API key dialog) still reply with the full preferences, or the screen would reset the theme.
        return if (rest.length() > 0) fallback.put("/api/mobile/v1/preferences", rest, token) else preferences(token)
    }

    private fun overlayKeys(server: JSONObject): JSONObject {
        val local = settings.preferencesPayload(server.optString("username"))
        (com.minashin1120.aiplayground.data.PROVIDER_KEY_FIELDS + LocalSettingsStore.VERTEX_JSON + LocalSettingsStore.MODEL_KEYS).forEach { key ->
            server.put(key, local.opt(key))
        }
        return server
    }

    /** Settings the system prompt needs: the account's (cached) or this profile's. */
    private fun promptPreferences(): JSONObject {
        if (fallback != null) return settings.cachedServerPreferences() ?: JSONObject()
        return settings.preferencesPayload(accountName).also { applyLocalDefaults(it) }
    }

    /** The account's encryption setting (cached with its preferences); null until known. */
    private fun accountEncryption(): Boolean? =
        settings.cachedServerPreferences()?.takeIf { it.has("enable_e2ee") }?.optBoolean("enable_e2ee")

    private fun applyLocalDefaults(prefs: JSONObject) {
        if (!prefs.has("auto_system_prompt_notices_config")) prefs.put("auto_system_prompt_notices_config", defaults.noticesConfig)
        if (!prefs.has("global_system_prompt_uses_time_fallback")) prefs.put("global_system_prompt_uses_time_fallback", true)
        if (!prefs.has("default_model")) prefs.put("default_model", defaults.json.optString("default_model", "gemini-3.6-flash"))
    }

    private fun localAccount(): JSONObject = JSONObject().put("id", LOCAL_ACCOUNT_ID).put("username", accountName)
        .put("e2ee_enabled", false).put("encryption_mode", "device")
        .put("default_model", settings.preferences().optString("default_model").ifBlank { defaults.json.optString("default_model", "gemini-3.6-flash") })
        .put("models", runnable(defaults.json.optJSONArray("models") ?: JSONArray()))

    /** The server account, with only the models this device can run selectable. */
    private fun accountFrom(server: JSONObject): JSONObject = server.put("models", runnable(server.optJSONArray("models") ?: JSONArray()))

    /**
     * Marks models the device cannot generate with (not yet supported in serverless mode) as not selectable.
     * Realtime voice and one-shot `/sts` models are the exception for a signed-in account: the app starts
     * them through the account server (`/api/realtime/` endpoints, `/sts`), so the server catalog decides instead of
     * the device router. The no-account profile has no server to fall back to, so those models stay
     * unselectable there.
     */
    private fun runnable(models: JSONArray): JSONArray {
        val out = JSONArray()
        var serverRealtimeModels = 0
        for (i in 0 until models.length()) {
            val item = models.optJSONObject(i) ?: continue
            val row = JSONObject(item.toString())
            val mode = row.optString("mode", "chat")
            val servedByServer = fallback != null &&
                (mode == REALTIME_AUDIO_MODE || row.optString("id") in SERVER_ONE_SHOT_STS_MODELS)
            if (servedByServer) serverRealtimeModels++
            if (!servedByServer && router.route(row.optString("id"), mode) == null) row.put("selectable", false)
            out.put(row)
        }
        if (serverRealtimeModels > 0) {
            ActivityLog.log("state", "route" to "/api/mobile/v1/me", "phase" to "done", "count" to serverRealtimeModels)
        }
        return out
    }
}

private val AGENTIC_IMAGE = Regex("""!\[[^\]\n]*]\((/files/\d+/agentic_\d+_[0-9a-f]+\.[A-Za-z0-9]+)\)""")

/**
 * The server writes `![Agentic View](/files/…/agentic_…)` for images its code execution saved; the device
 * saves them as the answer's files instead. A model that imitates those links from the history invents
 * files that do not exist, so a link no earlier turn contains is removed before the answer is saved.
 */
internal fun withoutInventedAgenticImages(content: String, turns: List<DirectTurn>): String =
    if ("agentic_" !in content) content
    else AGENTIC_IMAGE.replace(content) { match -> if (turns.any { match.groupValues[1] in it.text }) match.value else "" }
