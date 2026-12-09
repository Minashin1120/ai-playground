package com.minashin1120.aiplayground

import android.app.Application
import android.net.Uri
import android.os.Build
import com.minashin1120.aiplayground.data.AnimeDenoiser
import com.minashin1120.aiplayground.data.IMAGE_SPLIT_SAVE_FOLDER
import com.minashin1120.aiplayground.data.LocalModelTurnPersistence
import com.minashin1120.aiplayground.data.LocalTurnImage
import com.minashin1120.aiplayground.data.PlaygroundApi
import com.minashin1120.aiplayground.data.ServerOrigin
import com.minashin1120.aiplayground.data.buildDenoisedFileName
import com.minashin1120.aiplayground.data.local.LocalChatStore
import com.minashin1120.aiplayground.data.saveDenoisedPngToDevice
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.IOException
import java.util.Locale
import kotlin.math.roundToInt

internal enum class AnimeDenoiseSourceMode {
    MESSAGE_IMAGE,
    EXISTING_ATTACHMENT,
    LOCAL_FILE,
}

internal data class AnimeDenoiseUiState(
    val mode: AnimeDenoiseSourceMode,
    val reference: String? = null,
    val fileName: String = "image.png",
    val originalBytes: ByteArray? = null,
    val resultBytes: ByteArray? = null,
    val width: Int = 0,
    val height: Int = 0,
    val elapsedMs: Long? = null,
    val downscale: Float = AnimeDenoiser.DEFAULT_DOWNSCALE,
    val l0Lambda: Float = AnimeDenoiser.DEFAULT_L0_LAMBDA,
    val running: Boolean = false,
    val progressLabel: String = "",
    val progress: Float = 0f,
    val error: String? = null,
)

/**
 * Local anime image denoising collaborator (Web `#anime-denoise-modal` parity).
 * Delegates execution to [LocalImageJobManager] + [LocalImageProcessingService] so closing
 * the modal, switching apps, or turning off the screen keeps inference running in the background.
 */
internal class ChatAnimeDenoiseManager(
    private val scope: CoroutineScope,
    private val app: Application,
    private val state: StateFlow<ChatState>,
    private val attachmentFiles: ChatAttachmentFiles,
    private val attachmentUploader: ChatAttachmentUploader,
    private val api: PlaygroundApi,
    private val token: () -> String,
    private val outboxStore: () -> LocalChatStore?,
    private val scheduleSync: () -> Unit,
    private val reloadThread: suspend (String) -> Unit,
    private val refreshThreads: suspend () -> Unit,
    private val notify: (String) -> Unit,
) {
    private val jobs: LocalImageJobManager
        get() = (app as PlaygroundApplication).localImageJobs

    val dialogState: StateFlow<AnimeDenoiseUiState?> get() = jobs.animeDenoiseState
    val minimized: StateFlow<Boolean> get() = jobs.animeDenoiseMinimized

    private val overridesMutable = MutableStateFlow<Map<String, ByteArray>>(emptyMap())
    val localOverrides: StateFlow<Map<String, ByteArray>> = overridesMutable.asStateFlow()

    private fun currentServerBase(): String? {
        val currentState = state.value
        return if (currentState.localProfile || currentState.serverless) null else ServerOrigin.base
    }

    fun openForMessageImage(reference: String) {
        val fileName = reference.substringBefore('?').substringAfterLast('/').ifBlank { "image.png" }
        jobs.startAnimeDenoise(
            initial = AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.MESSAGE_IMAGE,
                reference = reference,
                fileName = fileName,
                running = true,
                progressLabel = "画像を読み込み中...",
                progress = 0.01f,
            ),
            serverBaseUrl = currentServerBase(),
        ) {
            attachmentFiles.loadBytes(reference, thumbnail = false, limit = 256L * 1024L * 1024L)
                ?: throw IOException("画像を読み込めませんでした。")
        }
    }

    fun openForAttachment(reference: String, displayName: String) {
        val fileName = displayName.ifBlank { reference.substringAfterLast('/').ifBlank { "attachment.png" } }
        jobs.startAnimeDenoise(
            initial = AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.EXISTING_ATTACHMENT,
                reference = reference,
                fileName = fileName,
                running = true,
                progressLabel = "添付画像を読み込み中...",
                progress = 0.01f,
            ),
            serverBaseUrl = currentServerBase(),
        ) {
            attachmentFiles.loadBytes(reference, thumbnail = false, limit = 256L * 1024L * 1024L)
                ?: throw IOException("添付画像を読み込めませんでした。")
        }
    }

    fun openForLocalUri(uri: Uri) {
        val meta = runCatching { queryLocalAttachment(app.contentResolver, uri) }.getOrNull()
        val fileName = meta?.name?.ifBlank { "image.png" } ?: "image.png"
        jobs.startAnimeDenoise(
            initial = AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.LOCAL_FILE,
                reference = null,
                fileName = fileName,
                running = true,
                progressLabel = "画像を読み込み中...",
                progress = 0.01f,
            ),
            serverBaseUrl = currentServerBase(),
        ) {
            app.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?: throw IOException("選択した画像を開けませんでした。")
        }
    }

    fun rerun(downscale: Float, l0Lambda: Float) {
        jobs.rerunAnimeDenoise(downscale, l0Lambda, currentServerBase())
    }

    fun minimize() {
        jobs.minimizeAnimeDenoise()
        notify("バックグラウンドでノイズ除去を続行します。")
    }

    fun restore() {
        clearLocalImageResultNotification(app)
        jobs.restoreAnimeDenoise()
    }

    fun cancelRun() {
        jobs.cancelAnimeDenoise()
    }

    fun close() {
        val wasRunning = dialogState.value?.running == true
        jobs.dismissAnimeDenoise(forceDiscard = false)
        if (wasRunning) {
            notify("バックグラウンドでノイズ除去を続行します。")
        }
    }

    fun saveResultToDevice(tree: Uri? = null) {
        val current = dialogState.value ?: return
        val png = current.resultBytes ?: return
        val outName = buildDenoisedFileName(current.fileName)
        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    saveDenoisedPngToDevice(app, outName, png, tree)
                }
                notify(
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        "ノイズ除去後のPNGを「Pictures/$IMAGE_SPLIT_SAVE_FOLDER」に保存しました。"
                    } else {
                        "ノイズ除去後のPNGを保存しました。"
                    },
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                notify("保存に失敗しました: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    fun saveResultToChat() {
        val current = dialogState.value ?: return
        val png = current.resultBytes ?: return
        val outName = buildDenoisedFileName(current.fileName)
        val chatState = state.value
        val downPct = (current.downscale * 100f).roundToInt()
        val secs = current.elapsedMs?.let { String.format(Locale.US, "%.1f秒", it / 1000.0) }.orEmpty()
        val meta = listOfNotNull(
            if (current.width > 0 && current.height > 0) "${current.width}×${current.height}" else null,
            secs.ifBlank { null },
            "端末内処理",
            "$downPct% + L0 ${current.l0Lambda}",
        ).joinToString(" • ")

        scope.launch {
            try {
                val res = LocalModelTurnPersistence.saveOrQueue(
                    api = api,
                    token = token(),
                    offline = chatState.offline,
                    localProfile = chatState.localProfile,
                    serverless = chatState.serverless,
                    outboxStore = outboxStore(),
                    model = "anime-denoise",
                    threadId = chatState.selected?.id,
                    projectId = chatState.activeProjectId,
                    temporaryChat = chatState.newThreadTemporary,
                    userText = "ノイズ除去 ($downPct% + L0 ${current.l0Lambda})",
                    assistantSummary = "**ノイズ除去 完了（端末内処理）**\n- $outName: $meta",
                    inputImages = listOfNotNull(
                        current.originalBytes?.let { bytes ->
                            LocalTurnImage(current.fileName, "image/png", bytes, current.reference)
                        },
                    ),
                    outputImages = listOf(LocalTurnImage(outName, "image/png", png)),
                    promptOptions = JSONObject()
                        .put("anime_denoise_down", current.downscale.toString())
                        .put("anime_denoise_l0", current.l0Lambda.toString()),
                )
                jobs.dismissAnimeDenoise(forceDiscard = true)
                if (res.syncedOnline) {
                    notify("ノイズ除去結果をチャットへ保存・同期しました。")
                    res.threadId?.let { runCatching { reloadThread(it) } }
                    runCatching { refreshThreads() }
                } else if (res.queuedOffline) {
                    scheduleSync()
                    notify("オフラインのため端末に保存しました。オンライン復帰時に自動同期します。")
                } else {
                    notify("ノイズ除去結果を端末のチャットへ保存しました。")
                    res.threadId?.let { runCatching { reloadThread(it) } }
                    runCatching { refreshThreads() }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                notify("チャットへの保存に失敗しました: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    fun toggleMessagePreviewOverride() {
        val current = dialogState.value ?: return
        val ref = current.reference ?: return
        val png = current.resultBytes ?: return
        if (overridesMutable.value.containsKey(ref)) {
            overridesMutable.update { it - ref }
            notify("元の画像表示に戻しました。")
        } else {
            overridesMutable.update { it + (ref to png) }
            notify("チャット上の表示を除去後の画像に切り替えました（端末内のみ）。")
        }
    }

    fun isMessagePreviewOverridden(reference: String?): Boolean =
        reference != null && overridesMutable.value.containsKey(reference)

    fun applyToAttachment() {
        val current = dialogState.value ?: return
        val ref = current.reference ?: return
        val png = current.resultBytes ?: return
        jobs.dismissAnimeDenoise(forceDiscard = true)
        attachmentUploader.uploadEditedAttachment(ref, png, attachOriginal = false)
        notify("添付画像をノイズ除去後の画像に更新しました。")
    }

    fun attachResultAsNewFile() {
        val current = dialogState.value ?: return
        val png = current.resultBytes ?: return
        val outName = buildDenoisedFileName(current.fileName)
        jobs.dismissAnimeDenoise(forceDiscard = true)
        scope.launch {
            try {
                val uploaded = attachmentUploader.uploadPrepared(
                    listOf(LocalUpload(outName, png.size.toLong(), "image/png") { png.inputStream() }),
                )
                if (uploaded > 0) notify("ノイズ除去後の画像を添付しました。")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                notify("ノイズ除去後の画像の添付に失敗しました。")
            }
        }
    }

    fun clearLocalOverrides() {
        overridesMutable.value = emptyMap()
    }

    fun clearModelCache(): Boolean {
        val a = jobs.clearAnimeDenoiseCache()
        val w = jobs.clearWaifu2xCache()
        val r = jobs.clearRealEsrganCache()
        return a && w && r
    }

    fun release() {
        // Keep background jobs alive in LocalImageJobManager; only clear UI-local overrides.
        overridesMutable.value = emptyMap()
    }
}
