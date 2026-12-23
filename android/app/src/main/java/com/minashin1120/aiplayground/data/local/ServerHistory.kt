package com.minashin1120.aiplayground.data.local

import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.backend.ChatBackend
import kotlinx.coroutines.CancellationException
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException

/**
 * What serverless mode of a signed-in account reads from the server to answer on the device: the
 * messages a new answer builds on and their attachments. When the server is out of reach, the offline
 * cache of the chat screen stands in ([cachedThread], [cachedFile]).
 */
class ServerHistory(
    private val server: ChatBackend,
    private val token: () -> String,
    private val serverFile: suspend (String, Long) -> ByteArray,
    private val cachedThread: suspend (String) -> JSONObject?,
    private val cachedFile: suspend (String, Long) -> ByteArray?,
    /** True while the app already knows the server is out of reach (no request is tried then). */
    val isOffline: () -> Boolean,
    /** Schedules the outbox after an answer without waiting; failures stay in the outbox and are retried later. */
    val afterAnswer: suspend () -> Unit,
    /** Caches a freshly created empty server thread so an immediate outage does not block sending. */
    private val cacheNewThread: suspend (JSONObject) -> Unit = {},
) {
    /** A server chat: its `GET /api/threads/<id>` settings and the messages loaded (enough for the parent's ancestors). */
    class Snapshot(val thread: JSONObject, val messages: List<JSONObject>, val observedOnServer: Boolean = true)

    /** Records a newly created empty server thread in the offline cache before its first history fetch. */
    suspend fun rememberNewThread(created: JSONObject) {
        cacheNewThread(created)
    }

    /**
     * Reads server chat [id] from the newest message back until every ancestor of [parentId] is loaded
     * (the whole chat is not read). An explicit parent's complete cached ancestry can be reused
     * immediately. Without an explicit parent, ask the server for the latest branch first.
     */
    suspend fun thread(id: String, parentId: Int?): Snapshot {
        val cached = cachedThread(id)
        val rows = messageRows(cached?.optJSONArray("messages"))
        if (cached != null && parentId != null && complete(rows, parentId)) {
            return Snapshot(cached, rows, observedOnServer = false)
        }
        if (!isOffline()) {
            try {
                return fromServer(id, parentId)
            } catch (e: Exception) {
                if (!unreachable(e)) throw e
                Diagnostics.log("gen.conversation", "cache_hit" to (cached != null), "offline" to false)
            }
        }
        if (cached == null || !complete(rows, parentId ?: rows.maxOfOrNull { it.optInt("id") })) throw ApiException(400, JSONObject().put("code", "serverless_history_unavailable")
            .put("error", "サーバーに接続できないため、このチャットの履歴を読み込めません。"))
        if (isOffline()) Diagnostics.log("gen.conversation", "cache_hit" to true, "offline" to true)
        return Snapshot(cached, rows, observedOnServer = false)
    }

    /** Branching needs every route, rather than only the active parent's ancestors. */
    suspend fun branchSource(id: String): JSONObject {
        if (!isOffline()) {
            try {
                val first = server.get("/api/threads/$id?limit=$PAGE", token())
                val rows = messageRows(first.optJSONArray("messages")).toMutableList()
                var page = first
                val cursors = HashSet<String>()
                while (page.optBoolean("has_older_messages")) {
                    val oldest = page.get("oldest_loaded_id").toString()
                    check(cursors.add(oldest)) { "履歴を読み込めません" }
                    page = server.get("/api/threads/$id?limit=$PAGE&before_id=$oldest&include_meta=0", token())
                    rows += messageRows(page.optJSONArray("messages"))
                }
                return JSONObject(first.toString()).put("messages", JSONArray(rows)).put("has_older_messages", false)
            } catch (e: Exception) {
                if (!unreachable(e)) throw e
            }
        }
        val cached = cachedThread(id)
        if (cached == null || !cached.has("has_older_messages") || cached.optBoolean("has_older_messages"))
            throw ApiException(400, JSONObject().put("error", "すべての分岐を読み込めないため、接続が戻ってから分岐してください。"))
        return JSONObject(cached.toString())
    }

    private suspend fun fromServer(id: String, parentId: Int?): Snapshot {
        val first = server.get("/api/threads/$id?limit=$PAGE", token())
        val rows = ArrayList<JSONObject>()
        var reply = first
        while (true) {
            rows += messageRows(reply.optJSONArray("messages"))
            val oldest = reply.opt("oldest_loaded_id")?.takeIf { it != JSONObject.NULL }?.toString()
            val activeParent = parentId ?: rows.maxOfOrNull { it.optInt("id") }
            if (complete(rows, activeParent) || !reply.optBoolean("has_older_messages") || oldest == null) break
            reply = server.get("/api/threads/$id?limit=$PAGE&include_meta=0&before_id=$oldest", token())
        }
        return Snapshot(first, rows)
    }

    /** Attachment bytes of a server reference, or null when neither the server nor the offline cache has them. */
    suspend fun file(reference: String, limit: Long): ByteArray? {
        // Attachment references are immutable. Reuse the encrypted full-resolution cache first.
        cachedFile(reference, limit)?.let { return it }
        if (!isOffline()) {
            try {
                return serverFile(reference, limit)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (!unreachable(e)) return null
            }
        }
        return cachedFile(reference, limit)
    }

    companion object {
        private const val PAGE = 200

        /** The server did not answer (no connection or a server error), as opposed to a refusal. */
        fun unreachable(e: Exception): Boolean = if (e is ApiException) e.status >= 500 else e is IOException

        /** Whether every ancestor of [parentId] is among [rows]. */
        fun complete(rows: List<JSONObject>, parentId: Int?): Boolean {
            if (parentId == null) return true
            val byId = rows.associateBy { it.optInt("id") }
            var cursor: Int? = parentId
            val seen = HashSet<Int>()
            while (cursor != null) {
                if (!seen.add(cursor)) return false
                val row = byId[cursor] ?: return false
                cursor = if (row.isNull("parent_id")) null else row.optInt("parent_id")
            }
            return true
        }

        fun messageRows(array: JSONArray?): List<JSONObject> = array?.let { a -> (0 until a.length()).mapNotNull { a.optJSONObject(it) } }.orEmpty()
    }
}
