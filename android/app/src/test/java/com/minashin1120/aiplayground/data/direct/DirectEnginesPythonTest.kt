package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import com.minashin1120.aiplayground.data.python.PythonInputImage
import com.minashin1120.aiplayground.data.python.PythonOutputImage
import com.minashin1120.aiplayground.data.python.PythonRunResult
import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class DirectEnginesPythonTest {
    private val http = DirectHttp(allowedHosts = emptySet(), allowCleartextLocalhost = true)

    private fun sse(vararg events: String) = MockResponse.Builder()
        .addHeader("Content-Type", "text/event-stream")
        .body(events.joinToString("") { "data: $it\n\n" })
        .build()

    private class FakePythonExecutor(
        private val handler: (String, List<PythonInputImage>) -> PythonRunResult,
    ) : EmbeddedPythonExecutor {
        override val isAvailable: Boolean = true
        val calls = mutableListOf<Pair<String, List<PythonInputImage>>>()
        override suspend fun execute(code: String, inputImages: List<PythonInputImage>, timeoutMs: Long): PythonRunResult {
            calls += code to inputImages
            return handler(code, inputImages)
        }
        override fun release() = Unit
    }

    @Test fun deepSeekChatCompletionsExecutesEmbeddedPythonAndEmitsOutputs() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(
                sse(
                    """{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"execute_python","arguments":"{\"code\":\"print(6*7)\"}"}}]}}]}""",
                    "[DONE]",
                ),
            )
            server.enqueue(
                sse(
                    """{"choices":[{"delta":{"content":"結果は42です。"}}]}""",
                    "[DONE]",
                ),
            )
            val fakePython = FakePythonExecutor { _, _ ->
                PythonRunResult(
                    output = "42",
                    images = listOf(PythonOutputImage("chart.png", "image/png", byteArrayOf(1, 2, 3))),
                )
            }
            val savedFiles = mutableListOf<String>()
            val req = DirectRequest(
                model = "deepseek-v4.1-flash",
                apiKey = "secret",
                system = "sys",
                turns = listOf(DirectTurn("user", "6*7を計算して")),
                options = JSONObject().put("enable_python", true),
                saveOutput = { file ->
                    val ref = "local/${file.name}"
                    savedFiles += ref
                    ref
                },
                pythonExecutor = fakePython,
            )
            val events = mutableListOf<JSONObject>()
            val engine = ChatCompletionsDirect(http, server.url("/").toString().trimEnd('/'), acceptsImages = true)
            val result = engine.run(req, { events += it }) { _, _ -> }

            assertEquals("Fake Python executor should be invoked once", 1, fakePython.calls.size)
            assertEquals("Code passed to executor should match", "print(6*7)", fakePython.calls.single().first)
            assertEquals("Generated image should be saved via saveOutput", listOf("local/chart.png"), savedFiles)
            assertTrue("Result content should contain model answer: ${result.content}", result.content.contains("結果は42です。"))
            assertTrue("Result content should include pyexec block: ${result.content}", result.content.contains("```pyexec"))
            assertTrue("Result content should include generated image link: ${result.content}", result.content.contains("![Agentic View](local/chart.png)"))

            val firstReq = JSONObject(server.takeRequest().body!!.utf8())
            val tools = firstReq.optJSONArray("tools")
            assertNotNull("ChatCompletions payload must attach tools when embedded Python is enabled", tools)
            val toolNames = (0 until tools!!.length()).map { tools.getJSONObject(it).getJSONObject("function").getString("name") }
            assertTrue("execute_python tool must be attached: $toolNames", "execute_python" in toolNames)
            assertTrue("list_branch_images tool must be attached: $toolNames", "list_branch_images" in toolNames)
            assertTrue("import_branch_images tool must be attached: $toolNames", "import_branch_images" in toolNames)

            val secondReq = JSONObject(server.takeRequest().body!!.utf8())
            val messages = secondReq.getJSONArray("messages")
            val toolMsg = (0 until messages.length()).map { messages.getJSONObject(it) }.first { it.getString("role") == "tool" }
            assertTrue("Tool output sent back to model should include stdout: $toolMsg", toolMsg.getString("content").contains("42"))
        }
    }

    @Test fun grokResponsesUsesEmbeddedPythonToolLoop() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(
                sse(
                    """{"type":"response.created","response":{"id":"resp_1"}}""",
                    """{"type":"response.output_item.done","item":{"type":"function_call","call_id":"fc_1","name":"execute_python","arguments":"{\"code\":\"print(2+3)\"}"}}""",
                    """{"type":"response.completed","response":{"id":"resp_1","output":[{"type":"function_call","call_id":"fc_1","name":"execute_python","arguments":"{\"code\":\"print(2+3)\"}"}]}}""",
                ),
            )
            server.enqueue(
                sse(
                    """{"type":"response.created","response":{"id":"resp_2"}}""",
                    """{"type":"response.output_text.delta","delta":"答えは5です。"}""",
                    """{"type":"response.completed","response":{"id":"resp_2","output":[]}}""",
                ),
            )
            val fakePython = FakePythonExecutor { _, _ -> PythonRunResult(output = "5") }
            val req = DirectRequest(
                model = "grok-4.5-fast",
                apiKey = "secret",
                system = "sys",
                turns = listOf(DirectTurn("user", "2+3を計算して")),
                options = JSONObject().put("enable_python", true),
                pythonExecutor = fakePython,
            )
            val engine = OpenAiResponsesDirect(http, xai = true, baseUrl = server.url("/").toString().trimEnd('/'))
            val result = engine.run(req, {}) { _, _ -> }

            assertEquals("Grok should execute embedded Python once", 1, fakePython.calls.size)
            assertEquals("Grok code should match", "print(2+3)", fakePython.calls.single().first)
            assertTrue("Final answer should contain model text: ${result.content}", result.content.contains("答えは5です。"))

            val firstReq = JSONObject(server.takeRequest().body!!.utf8())
            val tools = firstReq.getJSONArray("tools")
            val names = (0 until tools.length()).map { tools.getJSONObject(it).optString("name") }
            assertTrue("Grok tools should include execute_python: $names", "execute_python" in names)
        }
    }

    @Test fun geminiNonImageAttachmentRunsLocalExecuteBlocks() = runBlocking {
        MockWebServer().use { server ->
            server.start()
            val modelOutput = "計算します。\n```python\n# EXECUTE\nprint(10 * 10)\n```\n以上です。"
            server.enqueue(
                sse(
                    JSONObject().put(
                        "candidates",
                        org.json.JSONArray().put(
                            JSONObject().put(
                                "content",
                                JSONObject().put(
                                    "parts",
                                    org.json.JSONArray().put(JSONObject().put("text", modelOutput)),
                                ),
                            ),
                        ),
                    ).toString(),
                ),
            )
            val fakePython = FakePythonExecutor { _, _ -> PythonRunResult(output = "100") }
            val req = DirectRequest(
                model = "gemini-3.5-flash",
                apiKey = "secret",
                system = "sys",
                turns = listOf(
                    DirectTurn(
                        "user",
                        "PDFの値を計算して",
                        listOf(DirectAttachment("doc.pdf", "application/pdf", byteArrayOf(0x25, 0x50, 0x44, 0x46))),
                    ),
                ),
                options = JSONObject().put("enable_python", true),
                pythonExecutor = fakePython,
            )
            val events = mutableListOf<JSONObject>()
            val engine = GeminiDirect(http, baseUrl = server.url("/").toString().trimEnd('/'))
            val result = engine.run(req, { events += it }) { _, _ -> }

            assertEquals("Gemini local Python should run the # EXECUTE block once", 1, fakePython.calls.size)
            assertEquals("Extracted code should omit the # EXECUTE marker", "print(10 * 10)", fakePython.calls.single().first)
            assertTrue("Result should append Output block: ${result.content}", result.content.contains("100"))
            assertTrue("Python event should be emitted", events.any { it.optString("type") == "python" })

            val sent = JSONObject(server.takeRequest().body!!.utf8())
            val tools = sent.optJSONArray("tools")
            val hasCloudCodeExec = tools != null && (0 until tools.length()).any { tools.getJSONObject(it).has("codeExecution") }
            assertFalse("Gemini with PDF attachment must not send cloud codeExecution tool", hasCloudCodeExec)
        }
    }

    @Test fun extractGeminiExecuteBlocksIgnoresOrdinaryCodeBlocks() {
        val md = """
            ```python
            print("just an example")
            ```
            ```python
            # EXECUTE
            x = 1 + 2
            print(x)
            ```
            ```python
            # exec
            print("ok")
            ```
        """.trimIndent()
        val blocks = PythonTool.extractGeminiExecuteBlocks(md)
        assertEquals("Expected 2 executable blocks, got $blocks", 2, blocks.size)
        assertEquals("x = 1 + 2\nprint(x)", blocks[0])
        assertEquals("print(\"ok\")", blocks[1])
    }

    @Test fun branchImageSessionListsAndImportsEarlierImages() = runBlocking {
        val req = DirectRequest(
            model = "deepseek-v4.1-flash",
            apiKey = "secret",
            system = "",
            turns = listOf(
                DirectTurn("user", "old", listOf(DirectAttachment("old.png", "image/png", byteArrayOf(1, 2)))),
                DirectTurn("assistant", "done", generated = listOf(DirectAttachment("gen.jpg", "image/jpeg", byteArrayOf(3, 4)))),
                DirectTurn("user", "latest", listOf(DirectAttachment("now.png", "image/png", byteArrayOf(5, 6)))),
            ),
            options = JSONObject(),
        )
        val session = BranchImageSession(req)
        assertEquals("Latest turn image should be auto-imported", 1, session.currentImages.size)
        assertEquals("now.png", session.currentImages.single().name)

        val listed = JSONObject(session.listJson()).getJSONArray("images")
        assertEquals("All 3 branch images should be listed", 3, listed.length())

        val imported = JSONObject(session.importImages(listOf("all")))
        assertEquals("Remaining 2 images should be imported", 2, imported.getInt("imported_count"))
        assertEquals("All 3 images should now be available in /work", 3, session.currentImages.size)
    }
}
