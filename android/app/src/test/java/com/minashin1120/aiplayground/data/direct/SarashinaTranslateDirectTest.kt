package com.minashin1120.aiplayground.data.direct

import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SarashinaTranslateDirectTest {
    private val http = DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true)

    private fun route(server: MockWebServer): SarashinaTranslateDirect =
        DirectRouter(http, mapOf("sarashina" to server.url("/").toString().trimEnd('/')))
            .route("sarashina3.2-translate", "chat")!!.engine as SarashinaTranslateDirect

    private fun run(engine: DirectEngine, req: DirectRequest): Pair<DirectResult, List<JSONObject>> = runBlocking {
        val events = mutableListOf<JSONObject>()
        val result = engine.run(req, { events += it }) { _, _ -> }
        result to events
    }

    @Test fun routerSelectsSarashinaTranslateDirect() {
        val found = DirectRouter(http).route("sarashina3.2-translate", "chat")
        assertEquals("sarashina", found?.provider)
        assertTrue(found?.engine is SarashinaTranslateDirect)
    }

    @Test fun translatesJapaneseToEnglishAndOmitsStyle() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder()
                .addHeader("Content-Type", "application/json")
                .body("""{"translated_text":"Hello world"}""")
                .build())

            val req = DirectRequest(
                model = "sarashina3.2-translate",
                apiKey = "secret-key",
                system = "",
                turns = listOf(DirectTurn("user", "こんにちは世界")),
                options = JSONObject().put("sarashina_translate_style", "polite"),
            )
            val (result, events) = run(route(server), req)
            assertEquals("Hello world", result.content)
            assertEquals("Hello world", events.last { it.optString("type") == "content" }.getString("content"))

            val recorded = server.takeRequest()
            assertEquals("/v1/translate", recorded.target)
            assertEquals("Bearer secret-key", recorded.headers["Authorization"])
            val sent = JSONObject(recorded.body!!.utf8())
            assertEquals("こんにちは世界", sent.getString("text"))
            assertEquals("ja", sent.getString("source_lang"))
            assertEquals("en", sent.getString("target_lang"))
            assertFalse(sent.has("style"))
        }
    }

    @Test fun translatesEnglishToJapaneseWithStyleAndAttachments() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder()
                .addHeader("Content-Type", "application/json")
                .body("""{"translated_text":"こんにちは"}""")
                .build())

            val turns = listOf(
                DirectTurn(
                    role = "user",
                    text = "Hello",
                    attachments = listOf(DirectAttachment("note.txt", "text/plain", text = "World")),
                ),
            )
            val req = DirectRequest(
                model = "sarashina3.2-translate",
                apiKey = "secret-key",
                system = "",
                turns = turns,
                options = JSONObject()
                    .put("sarashina_translate_source", "en")
                    .put("sarashina_translate_target", "ja")
                    .put("sarashina_translate_style", "polite"),
            )
            val (result, _) = run(route(server), req)
            assertEquals("こんにちは", result.content)

            val sent = JSONObject(server.takeRequest().body!!.utf8())
            assertEquals("Hello\n\nWorld", sent.getString("text"))
            assertEquals("en", sent.getString("source_lang"))
            assertEquals("ja", sent.getString("target_lang"))
            assertEquals("polite", sent.getString("style"))
        }
    }

    @Test fun rejectsBlankOrTooLongInput() {
        val engine = SarashinaTranslateDirect(http)
        try {
            run(engine, DirectRequest("sarashina3.2-translate", "k", "", listOf(DirectTurn("user", "   ")), JSONObject()))
            fail("Expected DirectApiException for blank input")
        } catch (expected: DirectApiException) {
            assertTrue(expected.message!!.contains("翻訳するテキストを入力"))
        }

        try {
            run(engine, DirectRequest("sarashina3.2-translate", "k", "", listOf(DirectTurn("user", "a".repeat(5001))), JSONObject()))
            fail("Expected DirectApiException for >5000 chars")
        } catch (expected: DirectApiException) {
            assertTrue(expected.message!!.contains("5,000文字"))
        }
    }
}
