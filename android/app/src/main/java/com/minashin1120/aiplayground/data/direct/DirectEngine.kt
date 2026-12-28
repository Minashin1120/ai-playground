package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import org.json.JSONObject

/** One attachment sent to a provider: raw bytes (images, PDF, audio) or text extracted on the device. */
data class DirectAttachment(val name: String, val mime: String, val bytes: ByteArray? = null, val text: String? = null)

/** One turn of the conversation sent to a provider (history and the new message). */
data class DirectTurn(
    val role: String,
    val text: String,
    val attachments: List<DirectAttachment> = emptyList(),
    /** Gemini thought signatures of this assistant turn, sent back unchanged. */
    val thoughtSignatures: List<String> = emptyList(),
    /** Images this assistant turn generated; only the image models send them again (server `_load_history_image_parts`). */
    val generated: List<DirectAttachment> = emptyList(),
)

/** Everything a provider call needs; [options] is the chat request body (`enable_search`, `thinking_level`, …). */
data class DirectRequest(
    val model: String,
    val apiKey: String,
    val system: String,
    val turns: List<DirectTurn>,
    val options: JSONObject,
    /** Uploaded image mask for Ideogram Object Remover. */
    val maskImage: DirectAttachment? = null,
    /** Saves a streamed output before exposing its reference in the live answer. */
    val saveOutput: ((DirectOutputFile) -> String)? = null,
    /** On-demand project shared file reader (`read_project_file`), null when the chat has no project files. */
    val readProjectFile: (suspend (name: String, offset: Int, limit: Int) -> String)? = null,
    /** On-device sandboxed Python executor (available in the embedded Python edition). */
    val pythonExecutor: EmbeddedPythonExecutor? = null,
)

/** A file the model produced (generated image or audio), saved by the caller. */
data class DirectOutputFile(val name: String, val mime: String, val bytes: ByteArray)

data class DirectResult(
    val content: String,
    val thought: String = "",
    val tokensIn: Int? = null,
    val tokensOut: Int? = null,
    val tokensThought: Int? = null,
    val files: List<DirectOutputFile> = emptyList(),
    val thoughtSignatures: List<String> = emptyList(),
)

/**
 * A provider call that streams the same events as the server's `/chat_stream` NDJSON (`status`, `thought`,
 * `content`, `search_status`, `python`), so the chat screen shows it unchanged. [emit] is called on a
 * background thread; the partial text is also reported through [onProgress] so it can be saved while
 * the answer is still arriving.
 */
interface DirectEngine {
    suspend fun run(request: DirectRequest, emit: (JSONObject) -> Unit, onProgress: (content: String, thought: String) -> Unit): DirectResult
}

internal fun event(type: String, content: Any): JSONObject = JSONObject().put("type", type).put("content", content)

internal fun JSONObject.flag(name: String): Boolean = optBoolean(name) || optString(name) == "true"
