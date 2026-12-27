package com.minashin1120.aiplayground.data.direct

import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class DirectEnginesTest {
    private val http = DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true)
    private fun sse(vararg events: String) = MockResponse.Builder().addHeader("Content-Type", "text/event-stream")
        .body(events.joinToString("") { "data: $it\n\n" }).build()
    private fun request(options: JSONObject = JSONObject(), turns: List<DirectTurn> = listOf(DirectTurn("user", "こんにちは"))) =
        DirectRequest("model-x", "secret-key", "system text", turns, options)

    private fun run(engine: DirectEngine, req: DirectRequest): Pair<DirectResult, List<JSONObject>> = runBlocking {
        val events = mutableListOf<JSONObject>()
        val result = engine.run(req, { events += it }) { _, _ -> }
        result to events
    }

    @Test fun searchCitationsRemainInTheSavedAnswer() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"type":"response.output_text.delta","delta":"answer"}""",
                """{"type":"response.output_text.annotation.added","annotation":{"type":"url_citation","url":"https://example.com/source","title":"Source"}}""",
                """{"type":"response.output_item.done","item":{"type":"message","content":[{"annotations":[{"type":"url_citation","url":"https://example.com/source","title":"Source"}]}]}}""",
            ))
            val (result, events) = run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), request())
            assertTrue(result.content.contains("**Sources:**"))
            assertEquals(1, Regex("example.com/source").findAll(result.content).count())
            assertEquals(result.content, events.filter { it.optString("type") == "content" }.joinToString("") { it.getString("content") })
        }
    }

    @Test fun responseReasoningSnapshotsAreRetainedWithoutDuplicatingDeltas() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"type":"response.reasoning_summary_text.delta","item_id":"r1","summary_index":0,"delta":"first"}""",
                """{"type":"response.reasoning_summary_text.done","item_id":"r1","summary_index":0,"text":"first thought"}""",
                """{"type":"response.reasoning_summary_part.done","item_id":"r1","summary_index":0,"part":{"type":"summary_text","text":"first thought"}}""",
                """{"type":"response.output_item.done","item":{"id":"r1","type":"reasoning","summary":[{"type":"summary_text","text":"first thought"}]}}""",
                """{"type":"response.output_item.done","item":{"id":"r2","type":"reasoning","summary":[{"type":"summary_text","text":"second thought"}]}}""",
                """{"type":"response.output_text.delta","delta":"answer"}""",
            ))
            val (result, events) = run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), request())
            assertEquals("first thought\n\nsecond thought", result.thought)
            assertEquals(result.thought, events.filter { it.optString("type") == "thought" }.joinToString("") { it.getString("content") })
        }
    }

    @Test fun largeJsonIsWrittenIncrementallyWithValidEscapesAndLength() {
        val original = JSONObject().put("image", "a".repeat(2 * 1024 * 1024))
            .put("unicode", "x".repeat(4095) + "😀\n\"\\")
            .put("array", org.json.JSONArray().put(true).put(JSONObject.NULL).put(42))
        val body = StreamingJsonBody(original)
        val sink = okio.Buffer()
        body.writeTo(sink)
        assertEquals(sink.size, body.contentLength())
        val restored = JSONObject(sink.readUtf8())
        assertEquals(original.getString("image"), restored.getString("image"))
        assertEquals(original.getString("unicode"), restored.getString("unicode"))
        assertEquals(original.getJSONArray("array").toString(), restored.getJSONArray("array").toString())
    }

    @Test fun responseCompletionRetainsReasoningWhenIntermediateEventsAreMissing() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"type":"response.output_text.delta","delta":"answer"}""",
                """{"type":"response.completed","response":{"output":[{"id":"r1","type":"reasoning","summary":[{"type":"summary_text","text":"first thought"}]},{"id":"r2","type":"reasoning","content":[{"type":"reasoning_text","text":"second thought"}]}],"usage":{"output_tokens_details":{"reasoning_tokens":7}}}}""",
            ))
            val (result, events) = run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), request())
            assertEquals("first thought\n\nsecond thought", result.thought)
            assertEquals(7, result.tokensThought)
            assertEquals(result.thought, events.filter { it.optString("type") == "thought" }.joinToString("") { it.getString("content") })
        }
    }

    @Test fun responseCompletionDoesNotRepeatStreamedReasoning() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"type":"response.reasoning_summary_text.delta","item_id":"r1","summary_index":0,"delta":"first"}""",
                """{"type":"response.output_item.done","item":{"id":"r1","type":"reasoning","summary":[{"type":"summary_text","text":"first thought"}]}}""",
                """{"type":"response.completed","response":{"output":[{"id":"r1","type":"reasoning","summary":[{"type":"summary_text","text":"first thought"}]}]}}""",
            ))
            val (result, events) = run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), request())
            assertEquals("first thought", result.thought)
            assertEquals(result.thought, events.filter { it.optString("type") == "thought" }.joinToString("") { it.getString("content") })
        }
    }

    @Test fun pythonImageUploadFailureDoesNotSilentlyContinueWithoutContainerFiles() {
        for (status in listOf(200, 500)) MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().code(status).body("{}").build())
            server.enqueue(sse("""{"type":"response.output_text.delta","delta":"vision only"}"""))
            val req = request(JSONObject().put("enable_python", true), listOf(DirectTurn("user", "crop",
                listOf(DirectAttachment("shot.png", "image/png", byteArrayOf(1, 2, 3))))))
            val error = runCatching {
                run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), req)
            }.exceptionOrNull()
            assertTrue(error is DirectApiException)
            assertEquals(1, server.requestCount)
            assertEquals("/v1/files", server.takeRequest().target)
        }
    }

    @Test fun streamedImageIsSavedBeforeItsLiveReferenceIsEmitted() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"AQID"}}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"text":"finished"}]}}]}""",
            ))
            var saved = false
            val req = request().copy(saveOutput = { image ->
                assertArrayEquals(byteArrayOf(1, 2, 3), image.bytes)
                saved = true
                "local/output.png"
            })
            val (result, events) = run(GeminiDirect(http, server.url("/").toString().trimEnd('/')), req)
            assertTrue(saved)
            assertTrue(result.files.isEmpty())
            assertTrue(events.any { it.optString("type") == "content" && it.optString("content").contains("local/output.png") })
            assertTrue(result.content.contains("local/output.png"))
        }
    }

    @Test fun geminiIncludesPreviouslyGeneratedImagesInFollowupContext() {
        val image = DirectAttachment("plot.png", "image/png", byteArrayOf(1, 2, 3))
        val engine = GeminiDirect(http)
        val payload = engine.buildPayload(request(turns = listOf(
            DirectTurn("assistant", "plot", generated = listOf(image)), DirectTurn("user", "Explain it"))))
        val model = payload.getJSONArray("contents").getJSONObject(0)
        assertEquals("model", model.getString("role"))
        assertEquals("AQID", model.getJSONArray("parts").getJSONObject(0).getJSONObject("inlineData").getString("data"))
    }

    @Test fun geminiReceivesCodeExecutionImagesLargerThanEightMiB() {
        MockWebServer().use { server ->
            server.start()
            val encoded = "AAAA".repeat(2 * 1024 * 1024 + 1)
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"$encoded"}}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"text":"finished"}]}}]}""",
            ))
            val (result, _) = run(GeminiDirect(http, server.url("/").toString().trimEnd('/')), request())
            assertEquals("finished", result.content)
            assertEquals(1, result.files.size)
            assertEquals(encoded.length / 4 * 3, result.files.single().bytes.size)
        }
    }

    @Test fun geminiExplainsAProviderRecitationBlockOnAudioInsteadOfAskingToRetry() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"text":"考え","thought":true}]}}]}""",
                """{"candidates":[{"content":{"parts":[]},"finishReason":"RECITATION"}],"usageMetadata":{"thoughtsTokenCount":1}}""",
            ))
            val req = request(turns = listOf(DirectTurn("user", "書き起こし",
                listOf(DirectAttachment("voice.m4a", "audio/mp4", byteArrayOf(1, 2, 3))))))
            val error = runCatching {
                run(GeminiDirect(http, server.url("/").toString().trimEnd('/')), req)
            }.exceptionOrNull()
            assertTrue("expected DirectApiException but was $error", error is DirectApiException)
            val message = (error as DirectApiException).message
            assertTrue("recitation reason should be explained: $message", message.contains("著作権"))
            assertTrue("audio transcription should suggest the transcription model: $message", message.contains("Gemini 3.5 Transcribe"))
            assertFalse("a provider block must not ask for the same retry: $message", message.contains("時間をおいて再試行"))
        }
    }

    @Test fun geminiKeepsTheGenericEmptyAnswerMessageForAnUnclassifiedStop() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}""",
            ))
            val error = runCatching {
                run(GeminiDirect(http, server.url("/").toString().trimEnd('/')), request())
            }.exceptionOrNull()
            assertTrue("expected DirectApiException but was $error", error is DirectApiException)
            val message = (error as DirectApiException).message
            assertEquals("モデルから回答本文が返されませんでした。時間をおいて再試行してください。", message)
        }
    }

    @Test fun geminiStreamsTextThoughtsPythonAndUsage() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"text":"考え","thought":true}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"executableCode":{"code":"print(1)"}},{"codeExecutionResult":{"output":"1"}}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"text":"答え","thoughtSignature":"sig1"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":2}}""",
            ))
            val engine = GeminiDirect(http, server.url("/").toString().trimEnd('/'))
            val (result, events) = run(engine, request(JSONObject().put("enable_thinking", true).put("thinking_level", "low").put("enable_search", true)))
            assertTrue(result.content.endsWith("答え"))
            assertTrue(result.content.contains("```python\nprint(1)"))
            assertEquals("考え", result.thought)
            assertEquals(listOf(com.minashin1120.aiplayground.data.PythonExecution("print(1)", "1")),
                com.minashin1120.aiplayground.data.extractPythonExecutions(result.content).second)
            assertEquals(listOf("sig1"), result.thoughtSignatures)
            assertEquals(10, result.tokensIn)
            assertEquals(7, result.tokensOut)
            assertTrue(events.any { it.optString("type") == "python" && it.getJSONObject("content").optString("output") == "1" })
            val sent = server.takeRequest()
            assertEquals("secret-key", sent.headers["x-goog-api-key"])
            assertTrue(sent.target.contains("/v1beta/models/model-x:streamGenerateContent?alt=sse"))
            val body = engine.buildPayload(request(JSONObject().put("enable_thinking", true).put("thinking_level", "low").put("enable_search", true)))
            assertEquals("system text", body.getJSONObject("systemInstruction").getJSONArray("parts").getJSONObject(0).getString("text"))
            assertEquals("LOW", body.getJSONObject("generationConfig").getJSONObject("thinkingConfig").getString("thinkingLevel"))
            assertTrue(body.getJSONArray("tools").toString().contains("google_search"))
        }
    }

    @Test fun geminiKeepsSearchSourcesAndCitationsInTheAnswer() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"text":"Tokyo is big."}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"text":" It rains."}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example/","title":"A"}},{"web":{"uri":"https://b.example/"}}],"groundingSupports":[{"segment":{"endIndex":13},"groundingChunkIndices":[0,1]},{"segment":{"endIndex":99},"groundingChunkIndices":[0]}]},"urlContextMetadata":{"urlMetadata":[{"retrievedUrl":"https://c.example/","urlRetrievalStatus":"URL_RETRIEVAL_STATUS_SUCCESS"}]}}]}""",
            ))
            val engine = GeminiDirect(http, server.url("/").toString().trimEnd('/'))
            val options = JSONObject().put("enable_search", true).put("enable_url_context", true)
            val (result, events) = run(engine, request(options))
            assertEquals(
                "Tokyo is big.[1](https://a.example/)[2](https://b.example/) It rains." +
                    "\n\n**Sources:**\n- [1] [A](https://a.example/)\n- [2] [https://b.example/](https://b.example/)\n" +
                    "\n\n**URL Context:**\n- [https://c.example/](https://c.example/)\n",
                result.content,
            )
            assertTrue(events.any { it.optString("type") == "content" && it.optString("content").startsWith("\n\n**Sources:**") })
            assertEquals("done", events.last { it.optString("type") == "search_status" }.optString("content"))
        }
    }

    @Test fun geminiCitesByUtf8ByteOffsetAndShowsOnlyFailedUrlStatus() {
        MockWebServer().use { server ->
            server.start()
            val end = "東京は大きい。".toByteArray(Charsets.UTF_8).size
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"executableCode":{"code":"print(1)"}}]}}]}""",
                """{"candidates":[{"content":{"parts":[{"text":"東京は大きい。雨が降る。"}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example/","title":"A"}}],"groundingSupports":[{"segment":{"endIndex":$end,"text":"東京は大きい。"},"groundingChunkIndices":[0]}]},"urlContextMetadata":{"urlMetadata":[{"retrievedUrl":"https://c.example/","urlRetrievalStatus":"URL_RETRIEVAL_STATUS_ERROR"}]}}]}""",
            ))
            val engine = GeminiDirect(http, server.url("/").toString().trimEnd('/'))
            val options = JSONObject().put("enable_search", true).put("enable_url_context", true)
            val (result, _) = run(engine, request(options))
            assertEquals(
                "\n```python\nprint(1)\n```\n東京は大きい。[1](https://a.example/)雨が降る。" +
                    "\n\n**Sources:**\n- [1] [A](https://a.example/)\n" +
                    "\n\n**URL Context:**\n- [https://c.example/](https://c.example/) (URL_RETRIEVAL_STATUS_ERROR)\n",
                result.content,
            )
        }
    }

    @Test fun geminiLeavesSourcesOutWhenSearchIsOff() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"candidates":[{"content":{"parts":[{"text":"答え"}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example/","title":"A"}}]}}]}""",
            ))
            val engine = GeminiDirect(http, server.url("/").toString().trimEnd('/'))
            val (result, _) = run(engine, request())
            assertEquals("答え", result.content)
        }
    }

    @Test fun geminiSendsImagesInlineAndHistoryRoles() {
        val turns = listOf(
            DirectTurn("user", "前", listOf(DirectAttachment("a.png", "image/png", bytes = byteArrayOf(1, 2)))),
            DirectTurn("assistant", "返答"),
            DirectTurn("user", "次", listOf(DirectAttachment("n.txt", "text/plain", text = "中身"))),
        )
        val body = GeminiDirect(http).buildPayload(request(turns = turns))
        val contents = body.getJSONArray("contents")
        assertEquals("model", contents.getJSONObject(1).getString("role"))
        assertEquals("AQI=", contents.getJSONObject(0).getJSONArray("parts").getJSONObject(0).getJSONObject("inlineData").getString("data"))
        assertTrue(contents.getJSONObject(2).getJSONArray("parts").getJSONObject(0).getString("text").contains("中身"))
    }

    @Test fun geminiReusesLargeImagesAcrossEnginesAndReuploadsMissingFiles() {
        MockWebServer().use { server ->
            server.start()
            val base = server.url("/").toString().trimEnd('/')
            val json = { body: String -> MockResponse.Builder().addHeader("Content-Type", "application/json").body(body).build() }
            fun enqueueUpload(id: String) {
                server.enqueue(MockResponse.Builder().addHeader("X-Goog-Upload-URL", "$base/upload-$id").body("").build())
                server.enqueue(json("""{"file":{"name":"files/$id","uri":"$base/files/$id","mimeType":"image/jpeg","state":"ACTIVE"}}"""))
                server.enqueue(sse("""{"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}"""))
            }
            val bytes = ByteArray(1024 * 1024 + 1) { 7 }
            fun body() = request(turns = listOf(DirectTurn("user", "describe", listOf(
                DirectAttachment("image.jpg", "image/jpeg", bytes = bytes.copyOf())))))
            enqueueUpload("one")
            assertEquals("ok", run(GeminiDirect(http, base), body()).first.content)
            assertTrue(server.takeRequest().target.startsWith("/upload/v1beta/files"))
            assertEquals(bytes.size.toLong(), server.takeRequest().bodySize)
            assertFalse(JSONObject(server.takeRequest().body!!.utf8()).toString().contains("inlineData"))
            server.enqueue(json("""{"state":"ACTIVE"}"""))
            server.enqueue(sse("""{"candidates":[{"content":{"parts":[{"text":"cached"}]}}]}"""))
            assertEquals("cached", run(GeminiDirect(http, base), body()).first.content)
            assertEquals("/v1beta/files/one", server.takeRequest().target)
            val cached = JSONObject(server.takeRequest().body!!.utf8()).toString()
            assertTrue(cached.contains("$base/files/one"))
            assertFalse(cached.contains("inlineData"))
            server.enqueue(MockResponse.Builder().code(404).body("{}").build())
            enqueueUpload("two")
            assertEquals("ok", run(GeminiDirect(http, base), body()).first.content)
            assertEquals("/v1beta/files/one", server.takeRequest().target)
            assertTrue(server.takeRequest().target.startsWith("/upload/v1beta/files"))
            server.takeRequest()
            assertTrue(JSONObject(server.takeRequest().body!!.utf8()).toString().contains("$base/files/two"))
            enqueueUpload("different-key")
            run(GeminiDirect(http, base), body().copy(apiKey = "another-key"))
            val otherKey = server.takeRequest()
            assertTrue(otherKey.target.startsWith("/upload/v1beta/files"))
            assertEquals("another-key", otherKey.headers["x-goog-api-key"])
            server.takeRequest()
            server.takeRequest()
        }
    }

    @Test fun geminiUploadsVideosThroughFilesApiInsteadOfInline() {
        MockWebServer().use { server ->
            server.start()
            val json = { body: String -> MockResponse.Builder().addHeader("Content-Type", "application/json").body(body).build() }
            server.enqueue(MockResponse.Builder().addHeader("X-Goog-Upload-URL", server.url("/upload-session?upload_id=1").toString()).body("").build())
            server.enqueue(json("""{"file":{"name":"files/v1","uri":"https://example.invalid/files/v1","mimeType":"video/mp4","state":"PROCESSING"}}"""))
            server.enqueue(json("""{"name":"files/v1","uri":"https://example.invalid/files/v1","mimeType":"video/mp4","state":"ACTIVE"}"""))
            server.enqueue(sse("""{"candidates":[{"content":{"parts":[{"text":"動画の内容"}]}}]}"""))
            val engine = GeminiDirect(http, server.url("/").toString().trimEnd('/'))
            val turns = listOf(DirectTurn("user", "これは？", listOf(DirectAttachment("clip.mp4", "video/mp4", bytes = byteArrayOf(9, 8, 7)))))
            val (result, events) = run(engine, request(turns = turns))
            assertEquals("動画の内容", result.content)
            assertTrue(events.any { it.optString("content") == "動画をGeminiへアップロード中..." })
            val start = server.takeRequest()
            assertTrue(start.target.startsWith("/upload/v1beta/files"))
            assertEquals("start", start.headers["X-Goog-Upload-Command"])
            assertEquals("3", start.headers["X-Goog-Upload-Header-Content-Length"])
            val upload = server.takeRequest()
            assertEquals("upload, finalize", upload.headers["X-Goog-Upload-Command"])
            assertEquals(3L, upload.bodySize)
            assertTrue(server.takeRequest().target.endsWith("/v1beta/files/v1"))
            val body = JSONObject(server.takeRequest().body!!.utf8())
            val parts = body.getJSONArray("contents").getJSONObject(0).getJSONArray("parts")
            assertEquals("https://example.invalid/files/v1", parts.getJSONObject(0).getJSONObject("fileData").getString("fileUri"))
            assertFalse(body.toString().contains("inlineData"))
        }
    }

    @Test fun gpt6AstraAndSolMapUnsupportedNoneToMedium() {
        val engine = OpenAiResponsesDirect(http, baseUrl = "https://api.openai.com")
        for (effort in listOf("none", "low", "medium", "high", "xhigh", "max")) {
            val terra = DirectRequest("gpt-6.1-terra", "sk-test", "", listOf(DirectTurn("user", "hi")),
                JSONObject().put("reasoning_effort", effort).put("enable_thinking", effort != "none"))
            val payload = engine.buildPayload(terra)
            assertEquals("gpt-6.1-terra", payload.getString("model"))
            assertEquals(effort, payload.getJSONObject("reasoning").getString("effort"))
        }
        val astra = DirectRequest("gpt-6-astra", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("reasoning_effort", "none").put("enable_thinking", true))
        assertEquals("medium", engine.buildPayload(astra).getJSONObject("reasoning").getString("effort"))
        val astra63 = DirectRequest("gpt-6.3-astra", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("reasoning_effort", "none").put("enable_thinking", true))
        assertEquals("medium", engine.buildPayload(astra63).getJSONObject("reasoning").getString("effort"))
        val sol = DirectRequest("gpt-6.1-sol", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("reasoning_effort", "max").put("enable_thinking", true))
        assertEquals("max", engine.buildPayload(sol).getJSONObject("reasoning").getString("effort"))
        val luna = DirectRequest("gpt-6-luna", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("reasoning_effort", "none").put("enable_thinking", true))
        assertEquals("none", engine.buildPayload(luna).getJSONObject("reasoning").getString("effort"))
    }

    @Test fun openAiResponsesStreamsAndBuildsReasoning() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "text/event-stream").body(
                "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"思考\"}\n\n" +
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n" +
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":4,\"output_tokens_details\":{\"reasoning_tokens\":1}}}}\n\n"
            ).build())
            val engine = OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/'))
            val req = DirectRequest("gpt-5.5", "sk-test", "sys", listOf(DirectTurn("user", "hi")), JSONObject().put("reasoning_effort", "high").put("enable_search", true))
            val (result, _) = run(engine, req)
            assertEquals("Hello", result.content)
            assertEquals("思考", result.thought)
            assertEquals(3, result.tokensIn)
            val sent = server.takeRequest()
            assertEquals("Bearer sk-test", sent.headers["Authorization"])
            val body = engine.buildPayload(req)
            assertEquals("high", body.getJSONObject("reasoning").getString("effort"))
            assertEquals("sys", body.getString("instructions"))
            assertFalse(body.getBoolean("store"))
            assertEquals("web_search", body.getJSONArray("tools").getJSONObject(0).getString("type"))
        }
    }

    @Test fun providerErrorsCarryTheProviderMessage() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().code(401).addHeader("Content-Type", "application/json")
                .body("""{"error":{"message":"Incorrect API key provided"}}""").build())
            val engine = OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/'))
            val failure = runCatching { run(engine, request()) }.exceptionOrNull()
            assertTrue(failure is DirectApiException)
            assertEquals(401, (failure as DirectApiException).status)
            assertEquals("Incorrect API key provided", failure.message)
        }
    }

    @Test fun anthropicStreamsThinkingAndText() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"type":"message_start","message":{"usage":{"input_tokens":12}}}""",
                """{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"ふむ"}}""",
                """{"type":"content_block_delta","delta":{"type":"text_delta","text":"結論"}}""",
                """{"type":"message_delta","usage":{"output_tokens":6}}""",
                """{"type":"message_stop"}""",
            ))
            val engine = AnthropicDirect(http, server.url("/").toString().trimEnd('/'))
            val (result, _) = run(engine, request(JSONObject().put("enable_thinking", true).put("thinking_budget", "100")))
            assertEquals("結論", result.content)
            assertEquals("ふむ", result.thought)
            assertEquals(12, result.tokensIn)
            assertEquals(6, result.tokensOut)
            val sent = server.takeRequest()
            assertEquals("secret-key", sent.headers["x-api-key"])
            assertEquals("true", sent.headers["anthropic-dangerous-direct-browser-access"])
            val body = engine.buildPayload(request(JSONObject().put("enable_thinking", true).put("thinking_budget", "100")))
            assertEquals(1024, body.getJSONObject("thinking").getInt("budget_tokens"))
            assertEquals("system text", body.getString("system"))
        }
    }

    @Test fun chatCompletionsReadsReasoningContentAndUsage() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(sse(
                """{"choices":[{"delta":{"reasoning_content":"r"}}]}""",
                """{"choices":[{"delta":{"content":"ok"}}]}""",
                """{"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}""",
                "[DONE]",
            ))
            val engine = ChatCompletionsDirect(http, server.url("/v1").toString(), acceptsImages = false)
            val turns = listOf(DirectTurn("user", "添付", listOf(DirectAttachment("doc.pdf", "application/pdf", bytes = byteArrayOf(1)))))
            val (result, _) = run(engine, request(turns = turns))
            assertEquals("ok", result.content)
            assertEquals("r", result.thought)
            assertEquals(3, result.tokensOut)
            val body = engine.buildPayload(request(turns = turns))
            assertEquals("system", body.getJSONArray("messages").getJSONObject(0).getString("role"))
            assertTrue(body.getJSONArray("messages").getJSONObject(1).getString("content").contains("読み取れない形式"))
        }
    }

    @Test fun chatCompletionsRejectsImagesOnNonVisionModelsButAllowsHistoryImages() {
        MockWebServer().use { server ->
            server.start()
            val engine = DirectRouter(http, mapOf("sarashina" to server.url("/").toString().trimEnd('/')))
                .route("sarashina3.2-mini-thinking", "chat")!!.engine as ChatCompletionsDirect
            val latestImageTurns = listOf(
                DirectTurn("user", "画像", listOf(DirectAttachment("x.png", "image/png", bytes = byteArrayOf(1)))),
            )
            val error = runCatching {
                run(engine, DirectRequest("sarashina3.2-mini-thinking", "secret-key", "", latestImageTurns, JSONObject()))
            }.exceptionOrNull()
            assertTrue("expected DirectApiException, got $error", error is DirectApiException)
            assertTrue(error!!.message!!.contains("画像入力に非対応"))
            assertEquals(0, server.requestCount)

            val historyImageTurns = listOf(
                DirectTurn("user", "前の画像", listOf(DirectAttachment("old.png", "image/png", bytes = byteArrayOf(1)))),
                DirectTurn("assistant", "確認しました"),
                DirectTurn("user", "続きを教えて"),
            )
            val body = engine.buildPayload(
                DirectRequest("sarashina3.2-mini-thinking", "secret-key", "", historyImageTurns, JSONObject()),
            )
            val messages = body.getJSONArray("messages")
            assertEquals(3, messages.length())
            assertTrue(messages.getJSONObject(0).getString("content").contains("読み取れない形式"))
            assertEquals("続きを教えて", messages.getJSONObject(2).getString("content"))
        }
    }

    @Test fun deepSeekFlashSendsTheApiAliasAndImages() {
        val engine = DirectRouter(http).route("deepseek-v4.1-flash", "chat")!!.engine as ChatCompletionsDirect
        val turns = listOf(DirectTurn("user", "画像", listOf(DirectAttachment("x.png", "image/png", bytes = byteArrayOf(1)))))
        val body = engine.buildPayload(DirectRequest("deepseek-v4.1-flash", "secret-key", "", turns, JSONObject()))
        assertEquals("deepseek-flash", body.getString("model"))
        val parts = body.getJSONArray("messages").getJSONObject(0).getJSONArray("content")
        assertEquals("image_url", parts.getJSONObject(0).getString("type"))
        assertEquals("deepseek-v4-flash", ChatCompletionsDirect.apiModelId("deepseek-v4-flash-0731"))
        assertEquals("deepseek-v4-pro", ChatCompletionsDirect.apiModelId("deepseek-v4-pro"))
    }

    @Test fun deepSeekSearchRunsThroughTheOfficialSearchApiAndAddsSources() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json")
                .body("""{"results":[{"title":"Example","url":"https://example.com/news","summary":"Latest news.","snippet":"short"}]}""").build())
            server.enqueue(sse("""{"choices":[{"delta":{"content":"ok"}}]}""", "[DONE]"))
            val engine = ChatCompletionsDirect(http, server.url("/").toString().trimEnd('/'), acceptsImages = false)
            val req = DirectRequest("deepseek-v4-pro", "secret-key", "system text",
                listOf(DirectTurn("user", "最新ニュースは？")), JSONObject().put("enable_search", true))
            val (result, events) = run(engine, req)
            assertEquals("ok\n\n**Sources:**\n- [Example](https://example.com/news)", result.content)
            assertTrue(events.any { it.optString("type") == "search_status" && it.optString("content") == "searching" })
            val searchRequest = server.takeRequest()
            assertEquals("/v1/tools/search", searchRequest.target)
            assertTrue(searchRequest.body!!.utf8().contains("最新ニュースは？"))
            val chatRequest = server.takeRequest()
            assertEquals("/chat/completions", chatRequest.target)
            assertTrue(chatRequest.body!!.utf8().contains("Latest news."))
        }
    }

    @Test fun onlyProviderHostsAreReachable() {
        val strict = DirectHttp()
        assertTrue(runCatching { strict.request("https://evil.example/v1", emptyMap()) }.isFailure)
        assertTrue(runCatching { strict.request("http://api.openai.com/v1", emptyMap()) }.isFailure)
        assertTrue(runCatching { strict.request("https://api.openai.com/v1/responses", emptyMap()) }.isSuccess)
    }

    @Test fun routerPicksTheProviderApi() {
        val router = DirectRouter(http)
        assertEquals("gemini", router.route("gemini-3.6-flash", "chat")?.provider)
        assertEquals("gemini", router.route("gemini-3-pro-image", "image")?.provider)
        assertEquals("anthropic", router.route("claude-opus-4-6", "chat")?.provider)
        assertEquals("xai", router.route("grok-4.6", "chat")?.provider)
        assertEquals("openai", router.route("gpt-5-search-api", "chat")?.provider)
        assertEquals("deepseek", router.route("deepseek-v4-pro", "chat")?.provider)
        // Media models run on the device since 1.40.0; music and realtime sessions still do not.
        assertEquals("gemini", router.route("veo-3.1-generate-preview", "video")?.provider)
        assertEquals("openai", router.route("gpt-image-2", "image")?.provider)
        assertNull(router.route("lyria-3.5", "music"))
    }

    @Test fun openAiPythonToolCarriesContainerFileIdsOnlyWhenProvided() {
        val engine = OpenAiResponsesDirect(http, baseUrl = "https://api.openai.com")
        val withFiles = engine.buildPayload(request(JSONObject().put("enable_python", true)), listOf("file-abc"))
        val container = withFiles.getJSONArray("tools").getJSONObject(0).getJSONObject("container")
        assertEquals("auto", container.getString("type"))
        assertEquals("file-abc", container.getJSONArray("file_ids").getString(0))
        assertEquals("code_interpreter_call.outputs", withFiles.getJSONArray("include").getString(0))
        val plain = engine.buildPayload(request(JSONObject().put("enable_python", true)))
        assertFalse(plain.getJSONArray("tools").getJSONObject(0).getJSONObject("container").has("file_ids"))
        assertFalse(engine.buildPayload(request(), listOf("file-abc")).has("tools"))
        val xai = OpenAiResponsesDirect(http, xai = true, baseUrl = "https://api.x.ai")
        assertFalse(xai.buildPayload(request(JSONObject().put("enable_python", true)), listOf("file-abc")).has("tools"))
    }

    @Test fun openAiCodeInterpreterReceivesImageFilesAndSavesCitedImages() {
        MockWebServer().use { server ->
            server.start()
            val base = server.url("/").toString().trimEnd('/')
            server.enqueue(MockResponse.Builder().addHeader("Content-Type", "application/json").body("""{"id":"file-abc"}""").build())
            server.enqueue(sse(
                """{"type":"response.output_text.delta","delta":"[切り抜き](sandbox:/mnt/data/crop.png)"}""",
                """{"type":"response.output_text.annotation.added","annotation":{"type":"container_file_citation","container_id":"cntr_abc","file_id":"cfile_xyz","filename":"crop.png"}}""",
                """{"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","annotations":[{"type":"container_file_citation","container_id":"cntr_abc","file_id":"cfile_xyz","filename":"crop.png"}]}]}],"usage":{"input_tokens":2,"output_tokens":3}}}""",
            ))
            server.enqueue(MockResponse.Builder().body(byteArrayOf(9, 8, 7).toString(Charsets.ISO_8859_1)).build())
            val engine = OpenAiResponsesDirect(http, baseUrl = base)
            var saved: ByteArray? = null
            val image = DirectAttachment("shot.png", "image/png", byteArrayOf(1, 2, 3))
            val req = DirectRequest(
                "gpt-6-astra", "sk-test", "",
                listOf(DirectTurn("user", "拡大して", listOf(image))),
                JSONObject().put("enable_python", true),
                saveOutput = { file -> saved = file.bytes; "local/crop.png" },
            )
            val (result, events) = run(engine, req)
            val upload = server.takeRequest()
            assertEquals("/v1/files", upload.target)
            assertEquals("Bearer sk-test", upload.headers["Authorization"])
            val form = upload.body!!.utf8()
            assertTrue(form.contains("user_data"))
            assertTrue(form.contains("input_1.png"))
            val responses = server.takeRequest()
            assertEquals("/v1/responses", responses.target)
            val payload = JSONObject(responses.body!!.utf8())
            val container = payload.getJSONArray("tools").getJSONObject(0).getJSONObject("container")
            assertEquals("file-abc", container.getJSONArray("file_ids").getString(0))
            assertTrue(payload.toString().contains("input_image"))
            val download = server.takeRequest()
            assertEquals("/v1/containers/cntr_abc/files/cfile_xyz/content", download.target)
            assertEquals("Bearer sk-test", download.headers["Authorization"])
            assertArrayEquals(byteArrayOf(9, 8, 7), saved)
            assertEquals(1, Regex("Agentic View").findAll(result.content).count())
            assertTrue(result.content.contains("local/crop.png"))
            assertTrue(result.content.contains("![切り抜き](local/crop.png)"))
            assertFalse(result.content.contains("sandbox:"))
            assertTrue(events.any { it.optString("type") == "status" && it.optString("content").contains("コード実行環境") })
        }
    }

    @Test fun openAiSavesCodeInterpreterImagesFromTheCompletedResponse() {
        MockWebServer().use { server ->
            server.start()
            val base = server.url("/").toString().trimEnd('/')
            val imageUrl = "$base/v1/files/file-out/content"
            server.enqueue(sse(
                """{"type":"response.completed","response":{"output":[{"type":"code_interpreter_call","id":"ci_1","container_id":"cntr_done","code":"print(1)","outputs":[{"type":"logs","logs":"1"},{"type":"image","url":"$imageUrl"}]}]}}""",
            ))
            server.enqueue(MockResponse.Builder().body(byteArrayOf(4, 5).toString(Charsets.ISO_8859_1)).build())
            var saved: ByteArray? = null
            val req = request().copy(saveOutput = { file -> saved = file.bytes; "local/out.png" })
            val (result, _) = run(OpenAiResponsesDirect(http, baseUrl = base), req)
            assertTrue(result.content.contains("```python\nprint(1)"))
            assertTrue(result.content.contains("**Output:**"))
            assertArrayEquals(byteArrayOf(4, 5), saved)
            assertEquals(1, Regex("local/out.png").findAll(result.content).count())
            assertTrue(server.takeRequest().target.startsWith("/v1/responses"))
            assertEquals("/v1/files/file-out/content", server.takeRequest().target)
        }
    }

    @Test fun openAiInlineThinkingImagesAreSavedOnceAndAttachedToThePythonRun() {
        MockWebServer().use { server ->
            server.start()
            val item = """{"type":"code_interpreter_call","id":"ci_inline","code":"display(crop)","outputs":[{"type":"image","url":"data:image/png;base64,AQID"},{"type":"image","url":"data:image/png;base64,BAUG"}]}"""
            server.enqueue(sse(
                """{"type":"response.output_item.done","item":$item}""",
                """{"type":"response.output_text.delta","delta":"解析しました。"}""",
                """{"type":"response.completed","response":{"output":[$item]}}""",
            ))
            val images = mutableListOf<ByteArray>()
            val req = request().copy(saveOutput = { file -> images += file.bytes; "local/step${images.size}.png" })
            val (result, events) = run(OpenAiResponsesDirect(http, baseUrl = server.url("/").toString().trimEnd('/')), req)
            assertEquals(2, images.size)
            assertArrayEquals(byteArrayOf(1, 2, 3), images[0])
            assertArrayEquals(byteArrayOf(4, 5, 6), images[1])
            val (text, runs) = com.minashin1120.aiplayground.data.extractPythonExecutions(result.content)
            assertEquals(1, runs.size)
            assertEquals(listOf("local/step1.png", "local/step2.png"), runs.single().images)
            assertTrue(text.contains("step1.png"))
            assertTrue(text.contains("step2.png"))
            assertTrue(events.any { it.optString("type") == "python" && it.getJSONObject("content").optJSONArray("images")?.length() == 2 })
            assertEquals(1, server.requestCount)
        }
        assertNull(OpenAiResponsesDirect.decodeInterpreterImage("data:image/png;base64,%%%"))
        assertNull(OpenAiResponsesDirect.decodeInterpreterImage("data:text/html;base64,AQID"))
    }

    @Test fun openAiAndKimiPromptCachingMatchServerRules() {
        val openai = OpenAiResponsesDirect(http, baseUrl = "https://api.openai.com")
        // GPT-5.6+ / GPT-6.x with PromptCache OFF must send explicit mode to prevent automatic 1.25x cache writes.
        for (model in listOf("gpt-6-luna", "gpt-5.6-sol", "gpt-6.3-astra")) {
            val req = DirectRequest(model, "sk-test", "", listOf(DirectTurn("user", "hi")),
                JSONObject().put("enable_prompt_caching", false).put("prompt_cache_key", "thread-1"))
            val body = openai.buildPayload(req)
            assertFalse(body.has("prompt_cache_key"))
            assertFalse(body.has("prompt_cache_retention"))
            val pc = body.getJSONObject("prompt_cache_options")
            assertEquals("explicit", pc.getString("mode"))
            assertFalse(pc.has("ttl"))
        }
        // Pre-5.6 models send nothing when PromptCache is OFF.
        for (model in listOf("gpt-5.5", "gpt-5.4", "gpt-4.1")) {
            val req = DirectRequest(model, "sk-test", "", listOf(DirectTurn("user", "hi")),
                JSONObject().put("enable_prompt_caching", false).put("prompt_cache_key", "thread-1"))
            val body = openai.buildPayload(req)
            assertFalse(body.has("prompt_cache_key"))
            assertFalse(body.has("prompt_cache_retention"))
            assertFalse(body.has("prompt_cache_options"))
        }
        // GPT-5.6+ / GPT-6.x with PromptCache ON send key + implicit mode with 30m/12h TTL.
        val luna12h = openai.buildPayload(DirectRequest("gpt-6-luna", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-abc").put("prompt_cache_ttl", "12h")))
        assertEquals("thread-abc", luna12h.getString("prompt_cache_key"))
        assertEquals("implicit", luna12h.getJSONObject("prompt_cache_options").getString("mode"))
        assertEquals("12h", luna12h.getJSONObject("prompt_cache_options").getString("ttl"))

        val solDefault = openai.buildPayload(DirectRequest("gpt-5.6-sol", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-abc")))
        assertEquals("30m", solDefault.getJSONObject("prompt_cache_options").getString("ttl"))

        // Extended retention models (GPT-5.5 / 5.4 / 4.1).
        val gpt55 = openai.buildPayload(DirectRequest("gpt-5.5", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-55").put("prompt_cache_ttl", "in_memory")))
        assertEquals("24h", gpt55.getString("prompt_cache_retention"))
        val gpt54 = openai.buildPayload(DirectRequest("gpt-5.4", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-54").put("prompt_cache_ttl", "in_memory")))
        assertEquals("in_memory", gpt54.getString("prompt_cache_retention"))

        // xAI Grok never receives OpenAI-only caching options.
        val xai = OpenAiResponsesDirect(http, xai = true, baseUrl = "https://api.x.ai")
        val grokOn = xai.buildPayload(DirectRequest("grok-4.7", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-g").put("prompt_cache_ttl", "12h")))
        assertEquals("thread-g", grokOn.getString("prompt_cache_key"))
        assertFalse(grokOn.has("prompt_cache_options"))
        assertFalse(grokOn.has("prompt_cache_retention"))
        val grokOff = xai.buildPayload(DirectRequest("grok-4.7", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", false).put("prompt_cache_key", "thread-g")))
        assertFalse(grokOff.has("prompt_cache_key"))
        assertFalse(grokOff.has("prompt_cache_options"))

        // Kimi Chat Completions prompt caching.
        val kimi = ChatCompletionsDirect(http, "https://api.moonshot.ai/v1", acceptsImages = false)
        val kimiOff = kimi.buildPayload(DirectRequest("kimi-k3", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", false).put("prompt_cache_key", "thread-k")))
        assertFalse(kimiOff.has("prompt_cache_key"))
        assertFalse(kimiOff.has("prompt_cache_options"))
        val kimiOn = kimi.buildPayload(DirectRequest("kimi-k3", "sk-test", "", listOf(DirectTurn("user", "hi")),
            JSONObject().put("enable_prompt_caching", true).put("prompt_cache_key", "thread-k").put("prompt_cache_ttl", "1h")))
        assertEquals("thread-k", kimiOn.getString("prompt_cache_key"))
        assertEquals("implicit", kimiOn.getJSONObject("prompt_cache_options").getString("mode"))
        assertEquals("1h", kimiOn.getJSONObject("prompt_cache_options").getString("ttl"))
    }
}
