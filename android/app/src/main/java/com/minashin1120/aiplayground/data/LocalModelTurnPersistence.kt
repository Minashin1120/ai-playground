package com.minashin1120.aiplayground.data

import com.minashin1120.aiplayground.data.local.LocalChatStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.UUID

internal data class LocalTurnImage(
    val fileName: String,
    val mime: String,
    val bytes: ByteArray?,
    val existingRef: String? = null,
)

internal data class LocalTurnSaveResult(
    val syncedOnline: Boolean,
    val threadId: String?,
    val queuedOffline: Boolean,
    val outputRefs: List<String>,
)

/**
 * Persists a locally computed image turn (Waifu2x or Anime Denoise) with zero server-side inference:
 * - Online & signed-in: uploads static input/output images via `/upload` and saves via `POST /api/local_model/save`.
 * - Offline / transient error / serverless / no-account: stores encrypted into [outboxStore] so
 *   `SyncEngine` automatically pushes it to the account as soon as connectivity returns.
 */
internal object LocalModelTurnPersistence {
    suspend fun saveOrQueue(
        api: PlaygroundApi,
        token: String,
        offline: Boolean,
        localProfile: Boolean,
        serverless: Boolean,
        outboxStore: LocalChatStore?,
        model: String,
        threadId: String?,
        projectId: String?,
        temporaryChat: Boolean,
        userText: String,
        assistantSummary: String,
        inputImages: List<LocalTurnImage>,
        outputImages: List<LocalTurnImage>,
        promptOptions: JSONObject,
    ): LocalTurnSaveResult = withContext(Dispatchers.IO) {
        val canTryOnline = !localProfile && !serverless && !offline && token.isNotBlank()
        if (canTryOnline) {
            try {
                val uploadedInputs = inputImages.mapNotNull { img ->
                    val existing = img.existingRef?.takeIf { !LocalChatStore.isLocalReference(it) }
                    existing ?: img.bytes?.let { bytes ->
                        api.upload(img.fileName, uploadBytesBody(bytes, img.mime) {}, token).getString("filename")
                    }
                }
                val uploadedOutputs = outputImages.mapNotNull { img ->
                    img.bytes?.let { bytes ->
                        api.upload(img.fileName, uploadBytesBody(bytes, img.mime) {}, token).getString("filename")
                    }
                }
                val mdPrefix = uploadedOutputs.mapIndexed { idx, ref ->
                    val name = outputImages.getOrNull(idx)?.fileName ?: "result_${idx + 1}.png"
                    "![$name](/files/$ref)"
                }.joinToString("\n\n")
                val fullAssistant = if (mdPrefix.isNotBlank()) "$mdPrefix\n\n$assistantSummary" else assistantSummary

                val payload = JSONObject()
                    .put("client_request_id", "${model.replace("-", "")}_${UUID.randomUUID().toString().replace("-", "").take(24)}")
                    .put("model", model)
                    .put("message", userText)
                    .put("assistant_content", fullAssistant)
                    .put("temporary_chat", temporaryChat)
                    .put("image_urls", JSONArray(uploadedInputs))
                    .put("assistant_image_urls", JSONArray(uploadedOutputs))
                    .put("prompt_options", promptOptions)
                if (!threadId.isNullOrBlank() && !LocalChatStore.isDeviceThreadId(threadId)) {
                    payload.put("thread_id", threadId)
                }
                if (!projectId.isNullOrBlank()) {
                    payload.put("project_id", projectId)
                }
                val resp = api.post("/api/local_model/save", payload, token)
                return@withContext LocalTurnSaveResult(
                    syncedOnline = true,
                    threadId = resp.optString("thread_id").ifBlank { threadId },
                    queuedOffline = false,
                    outputRefs = uploadedOutputs,
                )
            } catch (e: Exception) {
                val retryable = e is IOException || (e is ApiException && (e.status >= 500 || e.status == 408 || e.status == 425 || e.status == 429))
                if (!retryable || outboxStore == null) throw e
            }
        }

        val store = outboxStore ?: throw IOException("オフライン保存先の端末ストアが利用できません。")
        val targetThreadId = when {
            threadId.isNullOrBlank() -> store.createThread(
                temporary = temporaryChat,
                title = userText.take(60).ifBlank {
                    when (model) {
                        "waifu2x" -> "Waifu2x"
                        "realesrgan" -> "Real-ESRGAN"
                        else -> "ノイズ除去"
                    }
                },
                projectId = projectId,
            ).getString("id")
            LocalChatStore.isDeviceThreadId(threadId) -> threadId
            else -> store.ensureOutboxThread(threadId)
        }
        val localInputs = inputImages.mapNotNull { img ->
            val existing = img.existingRef
            if (existing != null && (!LocalChatStore.isLocalReference(existing) || store.fileExists(existing))) {
                existing
            } else {
                img.bytes?.let { bytes -> store.saveFile(img.fileName, img.mime, bytes.inputStream(), bytes.size.toLong()) }
            }
        }
        val localOutputs = outputImages.mapNotNull { img ->
            img.bytes?.let { bytes -> store.saveFile(img.fileName, img.mime, bytes.inputStream(), bytes.size.toLong()) }
        }
        val mdPrefix = localOutputs.mapIndexed { idx, ref ->
            val name = outputImages.getOrNull(idx)?.fileName ?: "result_${idx + 1}.png"
            "![$name]($ref)"
        }.joinToString("\n\n")
        val fullAssistant = if (mdPrefix.isNotBlank()) "$mdPrefix\n\n$assistantSummary" else assistantSummary

        val userId = store.appendMessage(
            targetThreadId,
            LocalChatStore.NewMessage(
                role = "user",
                content = userText,
                parentId = null,
                model = model,
                files = localInputs,
                promptOptions = promptOptions,
            ),
        )
        store.appendMessage(
            targetThreadId,
            LocalChatStore.NewMessage(
                role = "assistant",
                content = fullAssistant,
                parentId = userId,
                model = model,
                files = localOutputs,
            ),
        )
        LocalTurnSaveResult(
            syncedOnline = false,
            threadId = threadId ?: targetThreadId,
            queuedOffline = !localProfile,
            outputRefs = localOutputs,
        )
    }
}
