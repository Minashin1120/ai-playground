package com.minashin1120.aiplayground.data.direct

import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import com.minashin1120.aiplayground.data.python.PythonInputImage
import org.json.JSONArray
import org.json.JSONObject

/**
 * Tracks images available in the conversation branch for `list_branch_images` /
 * `import_branch_images` (matching server `create_file.py`). Latest-turn attachments are
 * imported automatically; earlier turns can be imported on demand by image id.
 */
class BranchImageSession(request: DirectRequest) {
    private data class Entry(
        val id: String,
        val filename: String,
        val role: String,
        val turnPosition: String,
        val image: PythonInputImage,
    )

    private val entries: List<Entry>
    private val importedIds = LinkedHashSet<String>()

    init {
        val collected = mutableListOf<Entry>()
        val lastUserIndex = request.turns.indexOfLast { it.role != "assistant" }
        var nextIndex = 1
        // 1. Latest user turn attachments are imported automatically.
        if (lastUserIndex >= 0) {
            val latest = request.turns[lastUserIndex]
            latest.attachments.forEach { attachment ->
                val bytes = attachment.bytes
                if (bytes != null && bytes.isNotEmpty() && attachment.mime.startsWith("image/") &&
                    bytes.size <= EmbeddedPythonExecutor.MAX_IMAGE_BYTES
                ) {
                    val id = "img_${nextIndex++}"
                    val entry = Entry(
                        id = id,
                        filename = attachment.name.ifBlank { "$id.png" },
                        role = "user",
                        turnPosition = "latest message",
                        image = PythonInputImage(attachment.name.ifBlank { "$id.png" }, attachment.mime, bytes),
                    )
                    collected += entry
                    if (importedIds.size < EmbeddedPythonExecutor.MAX_INPUT_IMAGES) {
                        importedIds += id
                    }
                }
            }
        }
        // 2. Earlier conversation turns (user uploads + assistant generated images).
        val totalTurns = request.turns.size
        request.turns.forEachIndexed { turnIndex, turn ->
            if (turnIndex == lastUserIndex) return@forEachIndexed
            val turnsAgo = (totalTurns - 1 - turnIndex).coerceAtLeast(1)
            val label = if (turnsAgo == 1) "1 turn ago" else "$turnsAgo turns ago"
            val sources = if (turn.role == "assistant") turn.generated + turn.attachments else turn.attachments
            sources.forEach { attachment ->
                val bytes = attachment.bytes
                if (bytes != null && bytes.isNotEmpty() && attachment.mime.startsWith("image/") &&
                    bytes.size <= EmbeddedPythonExecutor.MAX_IMAGE_BYTES
                ) {
                    val id = "img_${nextIndex++}"
                    collected += Entry(
                        id = id,
                        filename = attachment.name.ifBlank { "$id.png" },
                        role = if (turn.role == "assistant") "assistant" else "user",
                        turnPosition = label,
                        image = PythonInputImage(attachment.name.ifBlank { "$id.png" }, attachment.mime, bytes),
                    )
                }
            }
        }
        entries = collected
    }

    val currentImages: List<PythonInputImage>
        get() = entries.filter { it.id in importedIds }.take(EmbeddedPythonExecutor.MAX_INPUT_IMAGES).map { it.image }

    fun listJson(): String {
        if (entries.isEmpty()) {
            return JSONObject().put("images", JSONArray()).put("message", "No images are available in this conversation branch.").toString()
        }
        val arr = JSONArray()
        var slot = 0
        entries.forEach { entry ->
            val isImported = entry.id in importedIds
            val item = JSONObject()
                .put("image_id", entry.id)
                .put("filename", entry.filename)
                .put("role", entry.role)
                .put("position", entry.turnPosition)
                .put("imported", isImported)
            if (isImported) {
                slot++
                val ext = EmbeddedPythonExecutor.normalizeInputExtension(entry.image.mime, entry.image.name)
                item.put("sandbox_path", "/work/input_$slot.$ext")
            }
            arr.put(item)
        }
        return JSONObject().put("images", arr).toString()
    }

    suspend fun importImages(
        requestedIds: List<String>,
        onImported: (suspend (PythonInputImage) -> Unit)? = null,
    ): String {
        if (entries.isEmpty()) return "No images are available in this conversation branch."
        val wantAll = requestedIds.any { it.equals("all", ignoreCase = true) }
        val targets = if (wantAll) entries else entries.filter { it.id in requestedIds }
        if (targets.isEmpty()) {
            return "No matching image_ids found. Call list_branch_images to check available image IDs."
        }
        val newlyImported = mutableListOf<String>()
        for (entry in targets) {
            if (entry.id in importedIds) continue
            if (importedIds.size >= EmbeddedPythonExecutor.MAX_INPUT_IMAGES) break
            importedIds += entry.id
            onImported?.invoke(entry.image)
            newlyImported += entry.id
        }
        val mapping = currentImages.mapIndexed { idx, img ->
            val ext = EmbeddedPythonExecutor.normalizeInputExtension(img.mime, img.name)
            "/work/input_${idx + 1}.$ext (${img.name})"
        }
        return JSONObject()
            .put("imported_count", newlyImported.size)
            .put("imported_ids", JSONArray(newlyImported))
            .put("sandbox_files", JSONArray(mapping))
            .toString()
    }
}

object BranchImageTool {
    const val LIST_NAME = "list_branch_images"
    const val IMPORT_NAME = "import_branch_images"

    private fun listBody(): JSONObject = JSONObject()
        .put("name", LIST_NAME)
        .put(
            "description",
            "List all images available in the current chat branch / conversation history. " +
                "Returns image IDs (e.g. 'img_1'), filenames, sender role (user upload or assistant generation), " +
                "turn positions (e.g. '1 turn ago'), and whether they are already imported into the code execution environment. " +
                "Use this tool when the user asks to edit, inspect, or process previous images from the conversation branch.",
        )
        .put(
            "parameters",
            JSONObject()
                .put("type", "object")
                .put("properties", JSONObject())
                .put("additionalProperties", false),
        )

    private fun importBody(): JSONObject = JSONObject()
        .put("name", IMPORT_NAME)
        .put(
            "description",
            "Import specified image(s) from the conversation branch into the Python code execution environment. " +
                "Images attached in the latest user message are already imported automatically. " +
                "Images from earlier conversation turns must be imported with this tool before they can be opened in Python code. " +
                "Pass the image_ids (e.g. ['img_1']) obtained from list_branch_images, or ['all'] to import all branch images.",
        )
        .put(
            "parameters",
            JSONObject()
                .put("type", "object")
                .put(
                    "properties",
                    JSONObject().put(
                        "image_ids",
                        JSONObject()
                            .put("type", "array")
                            .put("items", JSONObject().put("type", "string"))
                            .put("description", "List of image_ids to import (e.g. ['img_1']), or ['all'] to import all available images."),
                    ),
                )
                .put("required", JSONArray().put("image_ids"))
                .put("additionalProperties", false),
        )

    fun openAiChatDefinitions(): List<JSONObject> = listOf(
        JSONObject().put("type", "function").put("function", listBody()),
        JSONObject().put("type", "function").put("function", importBody()),
    )

    fun openAiResponsesDefinitions(): List<JSONObject> = listOf(
        listBody().put("type", "function"),
        importBody().put("type", "function"),
    )

    fun parseImageIds(args: JSONObject): List<String> {
        val arr = args.optJSONArray("image_ids") ?: return emptyList()
        return (0 until arr.length()).mapNotNull { arr.optString(it).trim().takeIf(String::isNotEmpty) }
    }
}
