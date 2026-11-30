package com.minashin1120.aiplayground.data.local

import android.graphics.Bitmap
import com.minashin1120.aiplayground.data.backend.ChatBackend
import com.minashin1120.aiplayground.data.direct.DirectHttp
import com.minashin1120.aiplayground.data.direct.DirectRouter
import com.minashin1120.aiplayground.data.direct.ServerlessDefaults
import com.minashin1120.aiplayground.data.secure.EncryptedFileStore
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.ByteArrayOutputStream
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class LocalChatBackendTokenTest {
    @get:Rule val folder = TemporaryFolder()

    @Test fun largeAttachmentsUseLocalAutomaticCountsButDetailsUseTheProvider() = runBlocking {
        fun crypto(id: Byte): EncryptedFileStore {
            val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            return EncryptedFileStore(byteArrayOf(id)) { key }
        }
        val encrypted = crypto(1)
        val store = LocalChatStore(folder.root, encrypted)
        val settings = LocalSettingsStore(folder.root, encrypted, crypto(2))
        settings.savePreferences(JSONObject().put("gemini_key", "fake-key"))
        val bytes = ByteArray(1024 * 1024 + 1) { 65 }
        val ref = store.saveFile("large.txt", "text/plain", bytes.inputStream(), bytes.size.toLong())
        mockwebserver3.MockWebServer().use { server ->
            server.start()
            repeat(8) { server.enqueue(mockwebserver3.MockResponse.Builder().body("""{"totalTokens":42}""").build()) }
            val router = DirectRouter(DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true),
                mapOf("gemini" to server.url("/").toString().trimEnd('/')))
            val backend = LocalChatBackend(store, settings, ServerlessDefaults(JSONObject()), router, "test", null, { "chat" })
            val body = JSONObject().put("model", "gemini-3-pro-preview").put("message", "hello")
                .put("image_urls", JSONArray(listOf(ref)))
            assertEquals("approximate", backend.post("/api/token_estimate", body).getString("estimate_method"))
            body.put("message", "edited")
            assertEquals("approximate", backend.post("/api/token_estimate", body).getString("estimate_method"))
            assertEquals(0, server.requestCount)
            val detail = backend.post("/api/token_estimate", body.put("include_details", true))
            assertEquals("provider", detail.getString("estimate_method"))
            assertTrue(server.requestCount >= 2)
            assertTrue(detail.has("breakdown"))
        }
    }

    @Test fun countsEncryptedAttachmentsAndReportsMissingFiles() = runBlocking {
        fun crypto(id: Byte): EncryptedFileStore {
            val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            return EncryptedFileStore(byteArrayOf(id)) { key }
        }
        val encrypted = crypto(1)
        val store = LocalChatStore(folder.root, encrypted)
        val backend = LocalChatBackend(store, LocalSettingsStore(folder.root, encrypted, crypto(2)),
            ServerlessDefaults(JSONObject()), DirectRouter(DirectHttp()), "test", null, { "chat" })
        val image = ByteArrayOutputStream().apply {
            val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
            try { bitmap.compress(Bitmap.CompressFormat.PNG, 100, this) } finally { bitmap.recycle() }
        }.toByteArray()
        val ref = store.saveFile("image.png", "image/png", image.inputStream(), image.size.toLong())
        val text = "添付のテキスト"
        val textRef = store.saveFile("test.txt", "text/plain", text.byteInputStream(), text.toByteArray().size.toLong())
        val missing = store.saveFile("missing.png", "image/png", image.inputStream(), image.size.toLong())
        folder.root.resolve("files").listFiles()!!.first { it.name.startsWith(EncryptedFileStore.sha256Hex(missing).take(40)) }.delete()
        val body = JSONObject().put("model", "gemini-3-pro-preview").put("message", "hello")
            .put("image_urls", JSONArray(listOf(ref, textRef, missing)))
        val result = backend.post("/api/token_estimate", body)
        assertEquals(1120 + LocalChatBackend.estimateTokens("[添付ファイル: test.txt]\n$text"), result.getInt("tokens_files"))
        assertEquals(result.getInt("tokens_prompt") + result.getInt("tokens_files"), result.getInt("tokens_total"))
        assertEquals(2, result.getInt("files_counted"))
        assertEquals(1, result.getInt("files_missing"))
        assertEquals(0, result.getInt("files_error"))
        assertEquals(result.toString(), backend.post("/api/token_estimate", body).toString())
        val detail = backend.post("/api/token_estimate", JSONObject(body.toString()).put("include_details", true))
        assertEquals(result.getInt("tokens_total"), detail.getInt("tokens_total"))
        val breakdown = detail.getJSONObject("breakdown")
        assertEquals(3, breakdown.getJSONArray("files").length())
        assertTrue(breakdown.getJSONArray("files").getJSONObject(2).isNull("tokens"))
        assertEquals("missing", breakdown.getJSONArray("files").getJSONObject(2).getString("reason"))

    }

    @Test fun resolvesPrunedLocalAttachmentAliasDuringEstimateAndGenerate() = runBlocking {
        fun crypto(id: Byte): EncryptedFileStore {
            val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            return EncryptedFileStore(byteArrayOf(id)) { key }
        }
        val encrypted = crypto(1)
        val store = LocalChatStore(folder.root, encrypted)
        val settings = LocalSettingsStore(folder.root, encrypted, crypto(2))
        settings.savePreferences(JSONObject().put("gemini_key", "fake-key"))
        val imageBytes = ByteArrayOutputStream().apply {
            val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
            try { bitmap.compress(Bitmap.CompressFormat.PNG, 100, this) } finally { bitmap.recycle() }
        }.toByteArray()
        val thread = store.createThread(false, "編集テスト").getString("id")
        val ref = store.saveFile("photo.png", "image/png", imageBytes.inputStream(), imageBytes.size.toLong())
        store.appendMessage(thread, LocalChatStore.NewMessage("user", "最初", null, files = listOf(ref)))
        val firstUuid = store.messages(thread).single().getString("uuid")
        store.setServerReference(ref, "1/uploaded.png")
        store.markPushed(thread, "srv-chat", mapOf(firstUuid to 11), true)
        store.overlayPending("srv-chat", JSONObject("""{"messages":[{"id":11}]}"""))
        assertFalse(store.fileExists(ref))
        assertNull(store.fileInfo(ref))

        val serverBackend = object : ChatBackend {
            override suspend fun get(path: String, token: String?): JSONObject =
                JSONObject().put("id", "srv-chat").put("title", "編集テスト").put("messages", JSONArray().put(
                    JSONObject().put("id", 11).put("role", "user").put("content", "最初")
                        .put("parent_id", JSONObject.NULL).put("image_url", """["1/uploaded.png"]""")
                ))
            override suspend fun getArray(path: String, token: String?): JSONArray = JSONArray()
            override suspend fun post(path: String, payload: JSONObject, token: String?): JSONObject = JSONObject()
            override suspend fun put(path: String, payload: JSONObject, token: String): JSONObject = JSONObject()
            override suspend fun delete(path: String, token: String): JSONObject = JSONObject()
            override suspend fun stream(path: String, payload: JSONObject, token: String, onAccepted: () -> Unit, onEvent: (JSONObject) -> Unit) = Unit
        }
        val remote = ServerHistory(serverBackend, { "session" },
            { serverRef, _ -> assertEquals("1/uploaded.png", serverRef); imageBytes },
            { null }, { _, _ -> null }, { false }, {})

        mockwebserver3.MockWebServer().use { server ->
            server.start()
            server.enqueue(mockwebserver3.MockResponse.Builder()
                .addHeader("Content-Type", "text/event-stream")
                .body("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}\n\n")
                .build())
            val router = DirectRouter(DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true),
                mapOf("gemini" to server.url("/").toString().trimEnd('/')))
            val backend = LocalChatBackend(store, settings, ServerlessDefaults(JSONObject()), router, "test",
                serverBackend, { "chat" }, remote = remote)

            val estimateBody = JSONObject().put("model", "gemini-3-pro-preview").put("message", "編集後")
                .put("image_urls", JSONArray(listOf(ref)))
            val estimate = backend.post("/api/token_estimate", estimateBody)
            assertEquals(1, estimate.getInt("files_counted"))
            assertEquals(0, estimate.getInt("files_missing"))

            val sendBody = JSONObject().put("model", "gemini-3-pro-preview").put("thread_id", "srv-chat")
                .put("message", "編集後").put("parent_id", JSONObject.NULL).put("parent_id_explicit", true)
                .put("enable_python", true).put("image_urls", JSONArray(listOf(ref)))
            val events = mutableListOf<JSONObject>()
            backend.stream("/chat_stream", sendBody, "session", {}, { events += it })
            val directReq = server.takeRequest()
            val reqJson = JSONObject(directReq.body!!.utf8())
            val parts = reqJson.getJSONArray("contents").getJSONObject(0).getJSONArray("parts")
            assertTrue((0 until parts.length()).any { parts.getJSONObject(it).has("inlineData") })
            val savedUser = store.pendingRows("srv-chat").first { it.getString("role") == "user" }
            assertEquals("1/uploaded.png", JSONArray(savedUser.getString("image_url")).getString(0))
            assertEquals("done", events.last().getString("type"))
        }
    }
}
