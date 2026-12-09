package com.minashin1120.aiplayground.data.direct

import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.util.Base64

class MediaDirectTest {
    private val http = DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true)
    private fun request(model: String, prompt: String, options: JSONObject = JSONObject(), attachments: List<DirectAttachment> = emptyList()) =
        DirectRequest(model, "key-1", "SYSTEM", listOf(DirectTurn("user", prompt, attachments)), options)
    private fun run(engine: DirectEngine, req: DirectRequest) = runBlocking { engine.run(req, {}) { _, _ -> } }

    @Test fun routerCoversMediaModels() {
        val router = DirectRouter(http)
        assertEquals("openai", router.route("gpt-image-2", "image")?.provider)
        assertEquals("xai", router.route("grok-imagine-image-2.0", "image")?.provider)
        assertEquals("gemini", router.route("gemini-2.5-flash-preview-tts", "tts")?.provider)
        assertEquals("google", router.route("google-tts-studio", "tts")?.provider)
        assertEquals("xai", router.route("grok-tts", "tts")?.provider)
        assertEquals("openai", router.route("gpt-4o-mini-tts", "tts")?.provider)
        assertEquals("openai", router.route("gpt-transcribe", "transcription")?.provider)
        assertEquals("gemini", router.route("veo-3.1-generate-preview", "video")?.provider)
        assertEquals("xai", router.route("grok-imagine-video", "video")?.provider)
        assertEquals("xai", router.route("grok-imagine-video-1.5-lite", "video")?.provider)
        assertNull(router.route("lyria-3.5", "music"))
        assertNull(router.route("gpt-realtime-2", "realtime_audio"))
    }

    @Test fun grokVideoLiteGeneratesTextAndImageVideos() {
        for (withImage in listOf(false, true)) {
            MockWebServer().use { server ->
                server.start()
                val clipUrl = server.url("/clip.mp4").toString()
                server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json")
                    .body("""{"request_id":"lite-test"}""").build())
                server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json")
                    .body("""{"status":"done","video":{"url":"$clipUrl"}}""").build())
                server.enqueue(MockResponse.Builder().addHeader("Content-Type", "video/mp4").body("video-bytes").build())
                val resolution = if (withImage) "1080p" else "480p"
                val options = JSONObject().put("grok_video_resolution", resolution).put("grok_video_duration", "15")
                val attachments = if (withImage) listOf(DirectAttachment("a.png", "image/png", bytes = byteArrayOf(1))) else emptyList()
                val result = run(VideoDirect(http, "xai", server.url("/").toString().trimEnd('/')),
                    request("grok-imagine-video-1.5-lite", "日の出", options, attachments))
                assertArrayEquals("video-bytes".toByteArray(), result.files.single().bytes)
                val post = server.takeRequest()
                assertTrue(post.target.endsWith("/v1/videos/generations"))
                val payload = JSONObject(post.body!!.utf8())
                assertEquals("grok-imagine-video-1.5-lite", payload.getString("model"))
                assertEquals(resolution, payload.getString("resolution"))
                assertEquals(15, payload.getInt("duration"))
                assertEquals(withImage, payload.has("image"))
                if (withImage) assertEquals("data:image/png;base64,AQ==", payload.getJSONObject("image").getString("url"))
                assertFalse(payload.has("reference_images"))
                assertFalse(payload.has("reference_audios"))
                assertFalse(payload.has("keyframes"))
                assertFalse(payload.has("last_frame"))
                assertTrue(server.takeRequest().target.endsWith("/v1/videos/lite-test"))
                assertNull(server.takeRequest().headers["Authorization"])
            }
        }
    }

    @Test fun gptImageUsesTheImageGenerationToolAndEditsWithImages() {
        val engine = OpenAiImageDirect(http)
        val plain = engine.buildPayload(request("gpt-image-2", "猫", JSONObject().put("image_size", "1024x1536").put("image_quality", "max")))
        val tool = plain.getJSONArray("tools").getJSONObject(0)
        assertEquals("generate", tool.getString("action"))
        assertEquals("1024x1536", tool.getString("size"))
        assertEquals("auto", tool.getString("quality"))
        assertFalse(plain.toString().contains("SYSTEM"))
        val edit = engine.buildPayload(request("gpt-image-2.5-flare", "猫", JSONObject().put("image_quality", "max"),
            listOf(DirectAttachment("a.png", "image/png", bytes = byteArrayOf(1)))))
        assertEquals("edit", edit.getJSONArray("tools").getJSONObject(0).getString("action"))
        assertEquals("max", edit.getJSONArray("tools").getJSONObject(0).getString("quality"))
        assertEquals(2, edit.getJSONArray("input").getJSONObject(0).getJSONArray("content").length())
        // PNG is lossless: the API rejects output_compression below 100 for it.
        val png = engine.buildPayload(request("gpt-image-2.5-flare", "猫", JSONObject().put("image_compression", "85")))
        assertFalse(png.getJSONArray("tools").getJSONObject(0).has("output_compression"))
        val jpeg = engine.buildPayload(request("gpt-image-2.5-flare", "猫", JSONObject().put("image_format", "jpeg").put("image_compression", "85")))
        assertEquals(85, jpeg.getJSONArray("tools").getJSONObject(0).getInt("output_compression"))
    }

    @Test fun gptImage26UsesTheImagesApiWithComplexityAndGif() {
        val engine = OpenAiImageDirect(http)
        val plain = engine.buildImagesApiPayload(request("gpt-image-2.6-sunburst", "猫",
            JSONObject().put("image_size", "1536x1024").put("image_quality", "max").put("image_complexity", "medium")))
        assertEquals("gpt-image-2.6-sunburst", plain.getString("model"))
        assertEquals("1536x1024", plain.getString("size"))
        assertEquals("max", plain.getString("quality"))
        assertEquals("medium", plain.getString("complexity"))
        assertFalse(plain.has("images"))
        val gif = engine.buildImagesApiPayload(request("gpt-image-2.6-flare", "猫",
            JSONObject().put("image_format", "gif").put("image_frame_count", "12").put("image_frame_duration_ms", "120")))
        assertEquals("gif", gif.getString("output_format"))
        assertEquals(12, gif.getInt("frame_count"))
        assertEquals(120, gif.getInt("frame_duration_ms"))
        assertFalse(gif.has("output_compression"))
        val edit = engine.buildImagesApiPayload(request("gpt-image-2.6-flare", "猫", JSONObject(),
            listOf(DirectAttachment("a.png", "image/png", bytes = byteArrayOf(1)))))
        assertEquals(1, edit.getJSONArray("images").length())
    }

    @Test fun imageModelsEditTheChatsEarlierImageOnAFollowUp() {
        val first = DirectAttachment("first.png", "image/png", bytes = byteArrayOf(1))
        val second = DirectAttachment("second.png", "image/png", bytes = byteArrayOf(2))
        fun followUp(model: String) = DirectRequest(model, "key-1", "SYSTEM", listOf(
            DirectTurn("user", "猫を描いて"),
            DirectTurn("assistant", "Generated Image for: 猫を描いて", generated = listOf(first)),
            DirectTurn("user", "もっと丸く"),
            DirectTurn("assistant", "Generated Image for: もっと丸く", generated = listOf(second)),
            DirectTurn("user", "色を青に"),
        ), JSONObject())
        val gpt = OpenAiImageDirect(http).buildPayload(followUp("gpt-image-2.5-flare"))
        assertEquals("edit", gpt.getJSONArray("tools").getJSONObject(0).getString("action"))
        val content = gpt.getJSONArray("input").getJSONObject(0).getJSONArray("content")
        assertEquals(3, content.length())
        val prompt = content.getJSONObject(0).getString("text")
        assertTrue(prompt.startsWith("Conversation context for this image follow-up:"))
        assertTrue(prompt.contains("User: 猫を描いて\nAssistant: Generated Image for: 猫を描いて"))
        assertTrue(prompt.endsWith("Current user request:\n\n色を青に"))
        // The newest image first, as the server does.
        assertTrue(content.getJSONObject(1).getString("image_url").endsWith(Base64.getEncoder().encodeToString(byteArrayOf(2))))
        val grok = XaiImageDirect(http).buildPayload(followUp("grok-imagine-image-2.0"))
        assertEquals(2, grok.getJSONArray("images").length())
        assertTrue(grok.getString("prompt").endsWith("色を青に"))
        val gemini = GeminiDirect(http).imageRequest(followUp("gemini-3-pro-image"))
        assertEquals(listOf(second, first), gemini.turns.single().attachments)
        // Nano Banana 2.1 and 3 take at most 14 images: the attached ones come first.
        assertEquals(14, GeminiDirect(http).imageRequest(followUp("gemini-nano-banana-2.1").let { request ->
            request.copy(turns = request.turns.dropLast(1) + DirectTurn("user", "色を青に",
                List(14) { DirectAttachment("a$it.png", "image/png", bytes = byteArrayOf(3)) }))
        }).turns.single().attachments.size)
        assertEquals(14, GeminiDirect(http).imageRequest(followUp("gemini-nano-banana-3").let { request ->
            request.copy(turns = request.turns.dropLast(1) + DirectTurn("user", "色を青に",
                List(14) { DirectAttachment("a$it.png", "image/png", bytes = byteArrayOf(3)) }))
        }).turns.single().attachments.size)
        // Nano Banana 3 SVG layering is single-turn only (does not pull earlier history images).
        val nb3SvgReq = GeminiDirect(http).imageRequest(followUp("gemini-nano-banana-3").copy(
            options = JSONObject().put("gemini_image_task", "svg_layering"),
        ))
        assertEquals(1, nb3SvgReq.turns.size)
        assertTrue(nb3SvgReq.turns.single().attachments.isEmpty())
        assertEquals(5, GeminiDirect(http).imageRequest(followUp("gemini-3-flash")).turns.size)
    }

    @Test fun nanoBanana3PayloadFeatures() {
        val base = DirectAttachment("photo.png", "image/png", bytes = byteArrayOf(1, 2))
        val mask = DirectAttachment("mask.png", "image/png", bytes = byteArrayOf(3, 4))
        // 8K + transparent background forces PNG (even if JPEG was requested) + hard mask metadata
        val maskedPayload = GeminiDirect(http).buildPayload(DirectRequest(
            "gemini-nano-banana-3", "key-1", "SYSTEM",
            listOf(DirectTurn("user", "replace mug", listOf(base))),
            JSONObject()
                .put("gemini_image_aspect", "16:9")
                .put("gemini_image_size", "8K")
                .put("gemini_image_background", "transparent")
                .put("gemini_image_format", "image/jpeg")
                .put("thinking_level", "high")
                .put("enable_search", true),
            maskImage = mask,
        ))
        val genCfg = maskedPayload.getJSONObject("generationConfig")
        val imgCfg = genCfg.getJSONObject("imageConfig")
        assertEquals("16:9", imgCfg.getString("aspectRatio"))
        assertEquals("8K", imgCfg.getString("imageSize"))
        assertEquals("TRANSPARENT", imgCfg.getString("background"))
        assertEquals("IMAGE_PNG", genCfg.getJSONObject("responseFormat").getJSONObject("image").getString("mimeType"))
        assertEquals("HIGH", genCfg.getJSONObject("thinkingConfig").getString("thinkingLevel"))
        assertEquals(1, maskedPayload.getJSONArray("tools").length())
        val parts = maskedPayload.getJSONArray("contents").getJSONObject(0).getJSONArray("parts")
        assertEquals("BASE_IMAGE", parts.getJSONObject(0).getJSONObject("imageMetadata").getString("referenceType"))
        assertEquals("MASK", parts.getJSONObject(1).getJSONObject("imageMetadata").getString("referenceType"))
        assertEquals("replace mug", parts.getJSONObject(2).getString("text"))

        // Direct upsampling omits text, aspectRatio, tools, and defaults 1K -> 2K
        val upscalePayload = GeminiDirect(http).buildPayload(request(
            "gemini-nano-banana-3", "should be omitted",
            JSONObject()
                .put("gemini_image_task", "upscale")
                .put("gemini_image_aspect", "16:9")
                .put("gemini_image_size", "1K")
                .put("enable_search", true),
            listOf(base),
        ))
        val upImgCfg = upscalePayload.getJSONObject("generationConfig").getJSONObject("imageConfig")
        assertEquals("UPSCALE", upImgCfg.getString("task"))
        assertEquals("2K", upImgCfg.getString("imageSize"))
        assertFalse(upImgCfg.has("aspectRatio"))
        assertFalse(upscalePayload.has("tools"))
        val upParts = upscalePayload.getJSONArray("contents").getJSONObject(0).getJSONArray("parts")
        assertEquals(1, upParts.length())
        assertTrue(upParts.getJSONObject(0).has("inlineData"))
        assertEquals("svg", extensionFor("image/svg+xml"))
    }

    @Test fun gptImageReturnsTheGeneratedFile() {
        MockWebServer().use { server ->
            server.start()
            val png = Base64.getEncoder().encodeToString(byteArrayOf(9, 9))
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json")
                .body("""{"output":[{"type":"image_generation_call","result":"$png"}]}""").build())
            val result = run(OpenAiImageDirect(http, server.url("/").toString().trimEnd('/')), request("gpt-image-2", "猫"))
            assertArrayEquals(byteArrayOf(9, 9), result.files.single().bytes)
            assertEquals("image/png", result.files.single().mime)
            assertEquals("Bearer key-1", server.takeRequest().headers["Authorization"])
        }
    }

    @Test fun grokImagePayloadAndResponse() {
        val payload = XaiImageDirect(http).buildPayload(request("grok-imagine-image-2.0", "犬", JSONObject().put("grok_image_resolution", "2K")))
        assertEquals("2k", payload.getString("resolution"))
        assertEquals("b64_json", payload.getString("response_format"))
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json")
                .body("""{"data":[{"b64_json":"${Base64.getEncoder().encodeToString(byteArrayOf(5))}"}]}""").build())
            val result = run(XaiImageDirect(http, server.url("/").toString().trimEnd('/')), request("grok-imagine-image", "犬"))
            assertArrayEquals(byteArrayOf(5), result.files.single().bytes)
            assertTrue(server.takeRequest().target.endsWith("/v1/images/generations"))
        }
    }

    @Test fun openAiSpeechIsSavedAsMp3() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "audio/mpeg").body("ID3data").build())
            val result = run(TtsDirect(http, "openai", server.url("/").toString().trimEnd('/')), request("gpt-4o-mini-tts", "こんにちは"))
            assertEquals("audio/mpeg", result.files.single().mime)
            assertEquals("ID3data", String(result.files.single().bytes))
            assertTrue(server.takeRequest().target.endsWith("/v1/audio/speech"))
        }
    }

    @Test fun pcmIsWrappedAsWav() {
        val wav = pcmToWav(ByteArray(4), 24000)
        assertEquals(48, wav.size)
        assertEquals("RIFF", String(wav.copyOfRange(0, 4)))
        assertEquals("WAVE", String(wav.copyOfRange(8, 12)))
        assertEquals("data", String(wav.copyOfRange(36, 40)))
    }

    @Test fun xaiTtsVoiceUsesLowercasePresetOrCustomId() {
        assertEquals("rex", xaiTtsVoiceId("Rex", ""))
        assertEquals("eve", xaiTtsVoiceId("bogus", ""))
        assertEquals("abc123xy", xaiTtsVoiceId("Eve", "abc123xy"))
        // A Google voice name left in the shared field is not sent to xAI.
        assertEquals("ara", xaiTtsVoiceId("Ara", "ja-JP-Neural2-B"))
    }

    @Test fun geminiTtsJoinsPartsAndKeepsWavHeaders() {
        fun part(bytes: ByteArray, mime: String) = JSONObject().put("inlineData",
            JSONObject().put("data", Base64.getEncoder().encodeToString(bytes)).put("mimeType", mime))
        val pcm = org.json.JSONArray().put(part(ByteArray(4), "audio/L16;codec=pcm;rate=16000")).put(part(ByteArray(2), "audio/L16;codec=pcm;rate=16000"))
        val wav = geminiTtsWav(pcm)!!
        assertEquals(44 + 6, wav.size)
        assertEquals(16000, java.nio.ByteBuffer.wrap(wav, 24, 4).order(java.nio.ByteOrder.LITTLE_ENDIAN).int)
        val already = pcmToWav(ByteArray(8), 24000)
        assertArrayEquals(already, geminiTtsWav(org.json.JSONArray().put(part(already, "audio/wav"))))
        assertNull(geminiTtsWav(org.json.JSONArray()))
    }

    @Test fun gemini38TtsUsesInteractionsWithStyleAndCustomVoice() {
        val payload = geminiInteractionsTtsPayload("gemini-3.8-flash-tts", "Hello",
            JSONObject().put("tts_voice", "Puck").put("tts_voice_custom", "voice_abc123").put("tts_style", "cheerful"))
        val content = payload.getJSONArray("input").getJSONObject(0).getJSONArray("content").getJSONObject(0)
        assertEquals("Hello", content.getString("text"))
        assertEquals("cheerful", content.getJSONArray("annotations").getJSONObject(0).getString("style"))
        assertEquals("voice_abc123", payload.getJSONObject("generation_config").getJSONArray("speech_config").getJSONObject(0).getString("voice"))
        assertEquals("Puck", geminiTtsVoice("Puck", ""))
        assertEquals("Kore", geminiTtsVoice("bogus", "bad id!"))
        val wav = pcmToWav(ByteArray(8), 24000)
        val reply = JSONObject().put("steps", org.json.JSONArray().put(JSONObject().put("type", "model_output")
            .put("content", org.json.JSONArray().put(JSONObject().put("type", "audio").put("mime_type", "audio/wav")
                .put("data", Base64.getEncoder().encodeToString(wav))))))
        assertArrayEquals(wav, geminiInteractionsTtsWav(reply))
        assertNull(geminiInteractionsTtsWav(JSONObject()))
    }

    @Test fun diarizedTranscriptListsSpeakers() {
        val json = JSONObject().put("text", "hi there").put("segments", org.json.JSONArray()
            .put(JSONObject().put("speaker", "A").put("text", "hi"))
            .put(JSONObject().put("speaker", "B").put("text", "there")))
        assertEquals("A: hi\nB: there", TranscriptionDirect.diarizedTranscript(json))
    }

    @Test fun downloadsFollowRedirectsWithoutTheKey() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().code(302).addHeader("Location", "/final.mp4").build())
            server.enqueue(MockResponse.Builder().body("VIDEO").build())
            val bytes = runBlocking { http.download(server.url("/start").toString(), mapOf("x-goog-api-key" to "secret"), 1024) }
            assertEquals("VIDEO", String(bytes))
            assertEquals("secret", server.takeRequest().headers["x-goog-api-key"])
            assertNull(server.takeRequest().headers["x-goog-api-key"])
        }
    }
}
