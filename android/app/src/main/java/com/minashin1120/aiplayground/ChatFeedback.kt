package com.minashin1120.aiplayground

import android.app.Application
import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.minashin1120.aiplayground.data.*
import com.minashin1120.aiplayground.data.backend.ChatBackend
import com.minashin1120.aiplayground.data.local.LocalChatStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.URLEncoder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Feedback (Web `#feedback-modal` and `#fb-admin-list`): list, status change, reply, delete, the
 * submit box with its offline outbox, and the retry of persisted records. State lives in the view
 * model; this class only reads it and reports through `mutable`.
 */
internal class ChatFeedback(
    private val app: Application,
    private val state: StateFlow<ChatState>,
    private val mutable: MutableStateFlow<ChatState>,
    private val scope: CoroutineScope,
    private val api: PlaygroundApi,
    private val backend: () -> ChatBackend,
    private val token: () -> String,
    private val sessionToken: () -> String?,
    private val localChats: () -> LocalChatStore?,
    private val offlineCache: OfflineCacheStore,
    private val serverIdOf: suspend (String) -> String,
    private val notify: (String) -> Unit,
    private val notifyOffline: (String) -> Boolean,
    private val report: suspend (Throwable, String?) -> Unit,
    private val observeResponses: (PlaygroundApi) -> Unit,
    private val uploadPrepared: suspend (List<LocalUpload>) -> Int,
    private val insertDraftText: (String) -> Unit,
) {
    private var apiOrigin: HttpUrl? = null
    private var feedbackApi: PlaygroundApi? = null
    private val pendingFeedback by lazy { PendingFeedbackStore(File(app.noBackupFilesDir, "pending_feedback")) }
    private val sendMutex = Mutex()
    private var retryJob: Job? = null

    /** Web `showTopProgress`: the top bar text and fraction while a feedback is being sent. */
    private fun setFeedbackProgress(value: Float, text: String) {
        mutable.update { it.copy(feedbackProgress = value.coerceIn(0f, 1f), feedbackProgressText = text) }
    }

    private fun clearFeedbackProgress() {
        mutable.update { if (it.feedbackProgress == null) it else it.copy(feedbackProgress = null, feedbackProgressText = "") }
    }

    /** Web toast tap: the sent notice carries the new feedback's id so it can open that row. */
    private fun notifyFeedbackSent(message: String, feedbackId: String) {
        mutable.update {
            it.copy(
                notice = message,
                noticeActionKind = if (feedbackId.isBlank()) null else "feedback",
                noticeActionValue = feedbackId.ifBlank { null },
            )
        }
    }

    private fun client(origin: HttpUrl): PlaygroundApi {
        if (apiOrigin != origin || feedbackApi == null) {
            apiOrigin = origin
            feedbackApi = PlaygroundApi(origin).also(observeResponses)
        }
        return feedbackApi!!
    }

    /** Drops idle connections of the feedback client (Web `discardIdleServerConnections`). */
    suspend fun discardIdleConnections() {
        feedbackApi?.discardIdleConnections()
    }

    private fun feedbackAttachmentName(uri: Uri, index: Int): String = runCatching {
        app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }
    }.getOrNull()?.takeIf { it.isNotBlank() } ?: "image-${index + 1}"

    private fun feedbackImageMime(name: String): String = when (name.substringAfterLast('.', "").lowercase(Locale.ROOT)) {
        "png" -> "image/png"
        "jpg", "jpeg" -> "image/jpeg"
        "webp" -> "image/webp"
        "gif" -> "image/gif"
        else -> "application/octet-stream"
    }

    private fun buildFeedbackSummaryMarkdown(items: List<FeedbackItem>, isAdmin: Boolean): String {
        val lines = mutableListOf("# フィードバック一覧（${items.size}件）", "")
        items.forEachIndexed { idx, item ->
            val fid = item.publicId.ifBlank { item.id.toString() }
            val statusText = if (item.status == "resolved_unreleased") "resolved（non-released）" else item.status.ifBlank { "new" }
            lines += "## ${idx + 1}. ${item.title.ifBlank { "No Title" }}"
            lines += "- ID: $fid"
            lines += "- ステータス: $statusText"
            if (item.createdAt.isNotBlank()) lines += "- 作成日時: ${item.createdAt}"
            if (item.images.isNotEmpty()) {
                lines += "- 添付画像: ${item.images.joinToString(", ") { "feedback_${fid}_$it" }}"
            }
            lines += ""
            lines += "### 本文"
            lines += item.message
            lines += ""
            if (item.replies.isNotEmpty()) {
                lines += "### 返信"
                lines += ""
                item.replies.forEachIndexed { rIdx, r ->
                    val who = when {
                        r.role == "admin" -> if (isAdmin && r.author.isNotBlank()) "管理者 (${r.author})" else "管理者"
                        isAdmin -> "送信者"
                        else -> "あなた"
                    }
                    val ts = if (r.createdAt.isNotBlank()) " / ${r.createdAt}" else ""
                    lines += "#### 返信 ${rIdx + 1}（$who$ts）"
                    if (r.images.isNotEmpty()) {
                        lines += "- 添付画像: ${r.images.joinToString(", ") { "feedback_${fid}_reply_${r.id}_$it" }}"
                    }
                    lines += ""
                    lines += r.message
                    lines += ""
                }
            }
        }
        return lines.joinToString("\n")
    }

    /** Web `prepareFeedbackSummaryInChat`: attaches feedback markdown and images (excluding logs) and fills the prompt bar without auto-sending. */
    fun prepareSummaryInChat(items: List<FeedbackItem>, isAdmin: Boolean, onPrepared: () -> Unit) {
        if (items.isEmpty()) {
            notify("要約対象のフィードバックがありません")
            return
        }
        scope.launch {
            if (notifyOffline("オフライン中はフィードバックの要約を準備できません。")) return@launch
            mutable.update { it.copy(feedbackBusy = true) }
            try {
                val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val docBytes = buildFeedbackSummaryMarkdown(items, isAdmin).toByteArray(Charsets.UTF_8)
                val docUpload = LocalUpload("feedback_summary_$stamp.md", docBytes.size.toLong(), "text/markdown") {
                    ByteArrayInputStream(docBytes)
                }

                val imageUploads = mutableListOf<LocalUpload>()
                var failedImages = 0
                val authToken = token()
                for (item in items) {
                    val fid = item.publicId.ifBlank { item.id.toString() }
                    val encodedFid = URLEncoder.encode(fid, "UTF-8")
                    for (name in item.images) {
                        val encodedName = URLEncoder.encode(name, "UTF-8")
                        val bytes = withContext(Dispatchers.IO) {
                            runCatching {
                                val out = ByteArrayOutputStream()
                                api.downloadTo("/api/feedback/$encodedFid/images/$encodedName", authToken, out) {}
                                out.toByteArray()
                            }.getOrNull()
                        }
                        if (bytes == null || bytes.isEmpty()) {
                            failedImages++
                        } else {
                            val fileName = "feedback_${fid}_$name"
                            imageUploads += LocalUpload(fileName, bytes.size.toLong(), feedbackImageMime(name)) {
                                ByteArrayInputStream(bytes)
                            }
                        }
                    }
                    for (reply in item.replies) {
                        if (reply.id <= 0) continue
                        for (name in reply.images) {
                            val encodedName = URLEncoder.encode(name, "UTF-8")
                            val bytes = withContext(Dispatchers.IO) {
                                runCatching {
                                    val out = ByteArrayOutputStream()
                                    api.downloadTo("/api/feedback/$encodedFid/replies/${reply.id}/images/$encodedName", authToken, out) {}
                                    out.toByteArray()
                                }.getOrNull()
                            }
                            if (bytes == null || bytes.isEmpty()) {
                                failedImages++
                            } else {
                                val fileName = "feedback_${fid}_reply_${reply.id}_$name"
                                imageUploads += LocalUpload(fileName, bytes.size.toLong(), feedbackImageMime(name)) {
                                    ByteArrayInputStream(bytes)
                                }
                            }
                        }
                    }
                }

                val promptText = if (imageUploads.isNotEmpty()) {
                    "添付したフィードバック一覧と関連画像の内容を確認し、全体の概要、主な要望・不具合の傾向、優先度や対応状況が分かるように要約してください。"
                } else {
                    "添付したフィードバック一覧の内容を確認し、全体の概要、主な要望・不具合の傾向、優先度や対応状況が分かるように要約してください。"
                }
                insertDraftText(promptText)
                onPrepared()
                uploadPrepared(listOf(docUpload) + imageUploads)
                val summaryLabel = if (imageUploads.isNotEmpty()) {
                    "フィードバック（${items.size}件・画像${imageUploads.size}枚）"
                } else {
                    "フィードバック（${items.size}件）"
                }
                if (failedImages > 0) {
                    notify("${summaryLabel}をチャットに添付しました（画像${failedImages}枚の取得に失敗）。内容を確認して送信してください。")
                } else {
                    notify("${summaryLabel}をチャットに添付しました。内容を確認して送信してください。")
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                report(e, "フィードバックの要約準備に失敗しました")
            } finally {
                mutable.update { it.copy(feedbackBusy = false) }
            }
        }
    }

    /** Web `loadFeedback`: `all=1` returns every feedback to an administrator, otherwise the user's own. */
    private suspend fun refreshFeedback(showLoading: Boolean = true) {
        if (showLoading) mutable.update { it.copy(feedbackLoading = true, feedbackLoadFailed = false) }
        try {
            val list = parseFeedbackList(backend().get("/api/feedback?all=1", token()))
            mutable.update {
                it.copy(
                    feedbackItems = list.items,
                    feedbackAdmin = list.isAdmin,
                    feedbackLoaded = true,
                    feedbackLoadFailed = false,
                )
            }
        } catch (e: Exception) {
            mutable.update { it.copy(feedbackLoadFailed = true) }
            report(e, null)
        } finally {
            if (showLoading) mutable.update { it.copy(feedbackLoading = false) }
        }
    }

    /** Web `loadFeedback`: `all=1` returns every feedback to an administrator, otherwise the user's own. */
    fun loadFeedback() {
        scope.launch {
            if (notifyOffline("オフライン中はフィードバックを読み込めません。")) return@launch
            mutable.update { it.copy(feedbackBusy = true) }
            try {
                refreshFeedback(showLoading = true)
            } finally {
                mutable.update { it.copy(feedbackBusy = false) }
            }
        }
    }

    /** Web `.fb-save` in `#fb-admin-list`: an administrator sets the status, then the list is read again. */
    fun updateFeedback(item: FeedbackItem, status: String) {
        scope.launch {
            if (notifyOffline("オフライン中はフィードバックを更新できません。")) return@launch
            mutable.update { it.copy(feedbackBusy = true) }
            try {
                backend().post("/api/feedback/${item.publicId.ifBlank { item.id.toString() }}/update",
                    JSONObject().put("status", status), token())
            } catch (e: Exception) {
                report(e, null)
            } finally { mutable.update { it.copy(feedbackBusy = false) } }
            loadFeedback()
        }
    }

    /**
     * Web `.fb-reply-send`: the sender (on their own feedback) or an administrator adds a reply. [withLogs] is the
     * ticked box: the last hour of the activity log goes with the reply (only while ログの収集を強化 is on);
     * [images] follow the reply once it was accepted.
     */
    fun replyFeedback(item: FeedbackItem, message: String, withLogs: Boolean, images: List<Uri> = emptyList(), withChat: Boolean = false) {
        val chatId = if (withChat) state.value.selected?.id else null
        if (withChat && chatId == null) { notify("コピーを送信するチャットが開かれていません"); return }
        if (message.isBlank()) return
        scope.launch {
            if (notifyOffline("オフライン中はフィードバックに返信できません。")) return@launch
            mutable.update { it.copy(feedbackBusy = true) }
            try {
                val payload = JSONObject().put("message", message.trim()).put("client", "android").put("version", BuildConfig.VERSION_NAME)
                val logs = if (!withLogs) null else if (ActivityLog.enabled) withContext(Dispatchers.IO) { ActivityLog.recent() } else if (state.value.preferences?.enableServerDiagnosticLog == true) JSONArray() else null
                if (logs != null) payload.put("client_logs", JSONObject().put("client", "android")
                    .put("version", BuildConfig.VERSION_NAME).put("window_seconds", ActivityLog.WINDOW_MS / 1000).put("entries", logs))
                val chatCopy = chatId?.let { feedbackChatCopy(it) }
                if (chatCopy != null) payload.put("chat_copy", chatCopy.payload)
                val feedbackId = item.publicId.ifBlank { item.id.toString() }
                // Replies carrying a chat copy or activity log can exceed the default 30s read timeout
                // on the server (decryption/copy/file replication), causing a false failure on Android
                // even when the server actually saved the reply and attachments.
                val reply = client(ServerOrigin.current).postLong("/api/feedback/$feedbackId/replies", payload, token())
                val replyId = reply.optInt("reply_id", 0)
                val imagesSaved = images.isEmpty() || (replyId > 0 && uploadFeedbackImages(feedbackId, images, replyId))
                var chatSaved = reply.optBoolean("chat_copy_saved", false)
                if (chatSaved && chatCopy != null) {
                    for (reference in chatCopy.deviceFiles) {
                        val temporary = File(app.cacheDir, "feedback-" + java.util.UUID.randomUUID())
                        try {
                            val store = localChats() ?: throw IOException("添付ファイルを読み込めません")
                            val info = withContext(Dispatchers.IO) { store.fileInfo(reference) }
                            val mime = withContext(Dispatchers.IO) { store.materializeFile(reference, temporary) }
                                ?: throw IOException("添付ファイルを読み込めません")
                            val saved = api.uploadFeedbackChatFile(feedbackId, reference,
                                info?.optString("name").orEmpty().ifBlank { reference.substringAfterLast('/') },
                                temporary, mime, token(), replyId)
                            if (!saved.optBoolean("saved")) chatSaved = false
                        } catch (e: CancellationException) { throw e }
                        catch (e: Exception) { Diagnostics.failure("error", e, "tab" to "feedback"); chatSaved = false }
                        finally { temporary.delete() }
                    }
                }
                refreshFeedback(showLoading = false)
                notify(feedbackReplySentText(logs?.let { reply.optInt("logs_count", it.length()) }, reply.optBoolean("logs_saved", true), images.size, imagesSaved, chatCopy != null, chatSaved))
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { report(e, "返信を送信できませんでした") }
            finally { mutable.update { it.copy(feedbackBusy = false) } }
        }
    }

    /** Deletes a feedback (the user's own, or any for an administrator); the server also removes its activity log and chat copy. */
    fun deleteFeedback(item: FeedbackItem) {
        scope.launch {
            if (notifyOffline("オフライン中はフィードバックを削除できません。")) return@launch
            mutable.update { it.copy(feedbackBusy = true) }
            try {
                backend().delete("/api/feedback/${item.publicId.ifBlank { item.id.toString() }}", token())
                mutable.update { it.copy(feedbackItems = it.feedbackItems.filterNot { row -> row.id == item.id }) }
                notify("フィードバックを削除しました")
            } catch (e: Exception) {
                report(e, "フィードバックを削除できませんでした")
            } finally { mutable.update { it.copy(feedbackBusy = false) } }
        }
    }

    /** [chatId] is the open chat whose copy goes with the feedback (null when the box is not ticked); [images] are the attached images. */
    fun submitFeedback(title: String, message: String, chatId: String? = null, images: List<Uri> = emptyList(), attachLogs: Boolean = false, onStored: () -> Unit = {}) {
        if (message.isBlank() || state.value.feedbackBusy) return
        scope.launch {
            if (state.value.localProfile || state.value.account == null) { notify("フィードバックの送信にはログインが必要です。"); return@launch }
            mutable.update { it.copy(feedbackBusy = true) }
            setFeedbackProgress(0.05f, "送信内容を準備しています")
            val origin = ServerOrigin.current
            val account = state.value.account!!.id
            val auth = sessionToken()
            try {
                val payload = JSONObject().put("title", title.trim()).put("message", message.trim())
                val logs = if (!attachLogs) null else if (ActivityLog.enabled) withContext(Dispatchers.IO) { ActivityLog.recent() } else if (state.value.preferences?.enableServerDiagnosticLog == true) JSONArray() else null
                if (logs != null) payload.put("client_logs", JSONObject().put("client", "android")
                    .put("version", BuildConfig.VERSION_NAME).put("window_seconds", ActivityLog.WINDOW_MS / 1000).put("entries", logs))
                val chatCopy = chatId?.let { feedbackChatCopy(it) }
                if (chatCopy != null) payload.put("chat_copy", chatCopy.payload)
                val record = withContext(Dispatchers.IO) {
                    val resolver = app.contentResolver
                    val attachments = images.mapIndexed { index, uri ->
                        PendingFeedbackStore.Attachment(resolver.getType(uri) ?: "application/octet-stream", feedbackAttachmentName(uri, index)) {
                            resolver.openInputStream(uri) ?: throw IOException("ファイルを読み込めません")
                        }
                    } + chatCopy?.deviceFiles.orEmpty().map { reference ->
                        val store = localChats() ?: throw IOException("添付ファイルを読み込めません")
                        val info = store.fileInfo(reference)
                        PendingFeedbackStore.Attachment(info?.optString("mime") ?: "application/octet-stream",
                            info?.optString("name").orEmpty().ifBlank { reference.substringAfterLast('/') }, reference) {
                            // Snapshot encrypted local files now, so deletion of the chat cannot break retry.
                            val temporary = File(app.cacheDir, "feedback-" + java.util.UUID.randomUUID())
                            try {
                                if (store.materializeFile(reference, temporary) == null) throw IOException("添付ファイルを読み込めません")
                                temporary.inputStream().also { temporary.delete() }
                            } catch (e: Exception) { temporary.delete(); throw e }
                        }
                    }
                    pendingFeedback.enqueue(origin.toString(), account, payload, attachments)
                }
                onStored()
                ActivityLog.log("change", "tab" to "feedback", "state" to "pending", "persisted" to true)
                setFeedbackProgress(0.3f, "フィードバックを送信しています")
                if (auth == null) {
                    notify("フィードバックを端末に保存しました。サーバーに接続できると自動送信します。")
                } else {
                    try {
                        setFeedbackProgress(0.45f, "フィードバックを送信しています")
                        val sent = sendMutex.withLock { PendingFeedbackSender(pendingFeedback, app.cacheDir, client(origin), auth).send(record) }
                        setFeedbackProgress(0.9f, "送信結果を確認しています")
                        loadFeedback()
                        notifyFeedbackSent(sent, record.data.optString("feedback_id"))
                    } catch (e: CancellationException) { throw e }
                    catch (e: Exception) {
                        Diagnostics.failure("error", e, "tab" to "feedback", "state" to "pending", "retry" to true)
                        if (record.data.optBoolean("retry_paused"))
                            notify("フィードバックの送信が拒否されたため、自動再送を停止しました。送信待ちの内容は端末に保存されています。")
                        else notify("フィードバックを端末に保存しました。時間を空けて再送します。")
                    }
                }
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { report(e, "フィードバックを端末に保存できませんでした") }
            finally {
                clearFeedbackProgress()
                mutable.update { it.copy(feedbackBusy = false) }
            }
        }
    }

    /** Every successful foreground probe also retries persisted records after process restart. */
    fun retryPending() {
        val account = state.value.account?.id ?: return
        if (state.value.localProfile || state.value.feedbackBusy || retryJob?.isActive == true) return
        val origin = ServerOrigin.current
        val auth = sessionToken() ?: return
        retryJob = scope.launch {
            try {
                val records = withContext(Dispatchers.IO) { pendingFeedback.records(origin.toString(), account) }
                var sentAny = false
                for (record in records) {
                    if (state.value.account?.id != account || ServerOrigin.current != origin || sessionToken() != auth) break
                    try {
                        val sent = sendMutex.withLock {
                            if (!PendingFeedbackSender.canRetry(record)) null
                            else PendingFeedbackSender(pendingFeedback, app.cacheDir, client(origin), auth).send(record)
                        }
                        if (sent != null) { sentAny = true; notifyFeedbackSent(sent, record.data.optString("feedback_id")) }
                    } catch (e: CancellationException) { throw e }
                    catch (e: Exception) {
                        Diagnostics.failure("error", e, "tab" to "feedback", "state" to "pending", "retry" to !record.data.optBoolean("retry_paused"))
                        if (record.data.optBoolean("retry_paused"))
                            notify("フィードバックの送信が拒否されたため、自動再送を停止しました。送信待ちの内容は端末に保存されています。")
                    }
                }
                if (sentAny) loadFeedback()
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) { Diagnostics.failure("error", e, "tab" to "feedback", "state" to "pending", "retry" to true) }
        }
    }

    /** Web `uploadFbImages`: sends the attached files to feedback [feedbackId] (or its reply [replyId]); streams large files in CDN-safe chunks. */
    private suspend fun uploadFeedbackImages(feedbackId: String, uris: List<Uri>, replyId: Int? = null): Boolean = try {
        val resolver = app.contentResolver
        val smallFiles = mutableListOf<FeedbackImage>()
        val largeFiles = mutableListOf<Triple<String, String, File>>()
        try {
            withContext(Dispatchers.IO) {
                uris.forEachIndexed { index, uri ->
                    val name = feedbackAttachmentName(uri, index)
                    val mime = resolver.getType(uri) ?: "application/octet-stream"
                    val temp = File(app.cacheDir, "fb-attach-" + java.util.UUID.randomUUID())
                    val written = resolver.openInputStream(uri)?.use { input ->
                        temp.outputStream().use { output -> input.copyTo(output) }
                    } ?: run {
                        temp.delete()
                        throw IOException("ファイルを読み込めません")
                    }
                    if (written > FEEDBACK_CHUNK_BYTES.toLong()) {
                        largeFiles += Triple(name, mime, temp)
                    } else {
                        val bytes = temp.readBytes()
                        temp.delete()
                        smallFiles += FeedbackImage(name, mime, bytes)
                    }
                }
            }
            if (smallFiles.isNotEmpty()) {
                api.uploadFeedbackImages(feedbackId, smallFiles, token(), replyId)
            }
            for ((name, mime, temp) in largeFiles) {
                api.uploadFeedbackFileChunked(feedbackId, name, mime, temp, token(), replyId)
            }
        } finally {
            largeFiles.forEach { it.third.delete() }
        }
        true
    } catch (e: Exception) {
        Diagnostics.failure("feedback.images", e)
        false
    }

    private class FeedbackChatCopy(val payload: JSONObject, val deviceFiles: List<String>)

    /**
     * Web `chat_copy`: the server copies everything it has on the chat, decrypted. The device adds what only
     * it holds: the chat as it shows it while chats are on the device (a device chat, or unsent messages over
     * a server chat), its offline cache of the chat, preferences keyed by the chat, diagnostics entries not yet
     * sent, and the attachments kept only here (the encrypted outbox uploads these after the feedback is accepted).
     */
    private suspend fun feedbackChatCopy(id: String): FeedbackChatCopy {
        val resolved = serverIdOf(id)
        val ids = setOf(id, resolved)
        val copy = JSONObject().put("client", "android").put("version", BuildConfig.VERSION_NAME).put("thread_id", resolved)
        val view = if (localChats() != null) runCatching { backend().get("/api/threads/$resolved", token()) }.getOrNull() else null
        if (view != null) copy.put("thread", view)
        val accountId = state.value.account?.id
        withContext(Dispatchers.IO) {
            accountId?.let { account -> ids.firstNotNullOfOrNull { offlineCache.loadThread(account, it) } }
                ?.let { copy.put("offline_cache", it) }
            val stored = JSONObject()
            listOf("navigation", "branches", "settings_local").forEach { name ->
                val found = JSONObject()
                app.getSharedPreferences(name, Context.MODE_PRIVATE).all.forEach { (key, value) ->
                    if (ids.any { key.contains(it) }) found.put(key, value?.toString() ?: JSONObject.NULL)
                }
                if (found.length() > 0) stored.put(name, found)
            }
            copy.put("client_state", JSONObject().put("preferences", stored))
            copy.put("diagnostics", JSONArray(Diagnostics.pendingMentioning(ids)))
        }
        val messages = view?.optJSONArray("messages")
        val files = (0 until (messages?.length() ?: 0)).flatMap { index ->
            val raw = messages?.optJSONObject(index)?.opt("image_url")?.takeIf { it != JSONObject.NULL }?.toString().orEmpty()
            if (raw.isBlank()) emptyList()
            else runCatching { JSONArray(raw).let { refs -> (0 until refs.length()).map { refs.optString(it) } } }.getOrElse { listOf(raw) }
        }.filter { LocalChatStore.isLocalReference(it) }.distinct()
        copy.put("device_files", files.size)
        return FeedbackChatCopy(copy, files)
    }
}
