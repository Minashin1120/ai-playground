package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.PythonExecution
import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import com.minashin1120.aiplayground.data.pythonExecutionMarkdown
import org.json.JSONArray
import org.json.JSONObject

/**
 * Client-side `execute_python` tool definition and execution bridge for Direct engines
 * (DeepSeek / Grok / Kimi / Mistral and Gemini non-image local Python).
 */
object PythonTool {
    const val NAME = "execute_python"
    const val MAX_ROUNDS = 12

    private val GEMINI_PYTHON_BLOCK_REGEX = Regex("```python\\s*\\n(.*?)```", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
    private val EXECUTE_MARKERS = setOf("# EXECUTE", "#EXECUTE", "# EXEC")

    private fun functionBody(detailed: Boolean): JSONObject = JSONObject()
        .put("name", NAME)
        .put(
            "description",
            if (detailed) {
                "Execute Python code for calculations, verification, or data analysis. " +
                    "The isolated environment has no network access. " +
                    "Print text results. Save output images in /work as PNG, JPEG, WebP or SVG; they are displayed immediately. " +
                    "Attached images are /work/input_1.<ext>, input_2.<ext>, etc.; use glob to locate them."
            } else {
                "Execute Python code for calculations or data analysis. Isolated environment, no internet access. " +
                    "Attached images are /work/input_1.<ext>, input_2.<ext>, and so on."
            },
        )
        .put(
            "parameters",
            JSONObject()
                .put("type", "object")
                .put(
                    "properties",
                    JSONObject().put(
                        "code",
                        JSONObject()
                            .put("type", "string")
                            .put(
                                "description",
                                "Python source code to execute. Use print(...) for every value you need in the tool result.",
                            ),
                    ),
                )
                .put("required", JSONArray().put("code"))
                .put("additionalProperties", false),
        )

    fun openAiChatDefinition(): JSONObject =
        JSONObject().put("type", "function").put("function", functionBody(detailed = true))

    fun openAiResponsesDefinition(): JSONObject =
        functionBody(detailed = false).put("type", "function")

    /**
     * Runs [code] inside [executor], emits live `python` status cards and output images, appends
     * `pyexec` metadata to [content], and returns the tool result string for the next model turn.
     */
    suspend fun executeAndPublish(
        code: String,
        executor: EmbeddedPythonExecutor,
        branchImages: BranchImageSession,
        request: DirectRequest,
        content: StringBuilder,
        files: MutableList<DirectOutputFile>,
        emit: (JSONObject) -> Unit,
    ): String {
        val runId = "py_${System.nanoTime()}"
        emit(event("python", JSONObject().put("id", runId).put("code", code)))
        val result = executor.execute(code, branchImages.currentImages)
        val savedRefs = mutableListOf<String>()
        result.images.forEach { img ->
            val outputFile = DirectOutputFile(img.name, img.mime, img.bytes)
            val saved = request.saveOutput?.invoke(outputFile)
            if (saved != null) {
                savedRefs += saved
                val markdown = "\n![Agentic View]($saved)\n"
                content.append(markdown)
                emit(event("content", markdown))
            } else {
                files += outputFile
            }
        }
        val record = PythonExecution(code = code, output = result.output, images = savedRefs)
        val pyexecMarkdown = pythonExecutionMarkdown(record)
        content.append(pyexecMarkdown)
        emit(event("content", pyexecMarkdown))
        emit(
            event(
                "python",
                JSONObject()
                    .put("id", runId)
                    .put("code", code)
                    .put("output", result.output)
                    .put("images", JSONArray(savedRefs)),
            ),
        )
        return if (savedRefs.isEmpty()) result.output
        else "${result.output}\n\n[Displayed ${savedRefs.size} generated image(s) to the user.]"
    }

    /** Server `background_stream_gemini_tail.py`: extracts `# EXECUTE` Python blocks from a Gemini answer. */
    fun extractGeminiExecuteBlocks(markdown: String): List<String> {
        if (markdown.isEmpty()) return emptyList()
        val blocks = mutableListOf<String>()
        for (match in GEMINI_PYTHON_BLOCK_REGEX.findAll(markdown)) {
            val raw = match.groupValues.getOrNull(1).orEmpty()
            val lines = raw.lines()
            var markerIdx: Int? = null
            for (i in lines.indices) {
                val trimmed = lines[i].trim()
                if (trimmed.isEmpty()) continue
                if (trimmed.uppercase() in EXECUTE_MARKERS) markerIdx = i
                break
            }
            if (markerIdx == null) continue
            val runCode = lines.drop(markerIdx + 1).joinToString("\n").trim()
            if (runCode.isNotEmpty()) blocks += runCode
        }
        return blocks
    }

    /** Runs all `# EXECUTE` blocks emitted by Gemini in non-image local Python mode. */
    suspend fun runGeminiLocalBlocks(
        answerText: String,
        executor: EmbeddedPythonExecutor,
        branchImages: BranchImageSession,
        request: DirectRequest,
        content: StringBuilder,
        files: MutableList<DirectOutputFile>,
        emit: (JSONObject) -> Unit,
    ) {
        val blocks = extractGeminiExecuteBlocks(answerText)
        for (code in blocks) {
            val runId = "gem_local_py_${System.nanoTime()}"
            emit(event("python", JSONObject().put("id", runId).put("code", code)))
            val result = executor.execute(code, branchImages.currentImages)
            val outBlock = "\n**Output:**\n```\n${result.output}\n```\n"
            content.append(outBlock)
            emit(event("content", outBlock))
            val savedRefs = mutableListOf<String>()
            result.images.forEach { img ->
                val outputFile = DirectOutputFile(img.name, img.mime, img.bytes)
                val saved = request.saveOutput?.invoke(outputFile)
                if (saved != null) {
                    savedRefs += saved
                    val markdown = "\n![Agentic View]($saved)\n"
                    content.append(markdown)
                    emit(event("content", markdown))
                } else {
                    files += outputFile
                }
            }
            val pyexecMarkdown = pythonExecutionMarkdown(PythonExecution(code, result.output, savedRefs))
            content.append(pyexecMarkdown)
            emit(event("content", pyexecMarkdown))
            emit(
                event(
                    "python",
                    JSONObject()
                        .put("id", runId)
                        .put("code", code)
                        .put("output", result.output)
                        .put("images", JSONArray(savedRefs)),
                ),
            )
        }
    }
}
