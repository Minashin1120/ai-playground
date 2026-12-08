package com.minashin1120.aiplayground

import android.app.Application
import android.net.Uri
import android.os.Build
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.AnimeDenoiseModelStore
import com.minashin1120.aiplayground.data.AnimeDenoiser
import com.minashin1120.aiplayground.data.IMAGE_SPLIT_SAVE_FOLDER
import com.minashin1120.aiplayground.data.ServerOrigin
import com.minashin1120.aiplayground.data.buildDenoisedFileName
import com.minashin1120.aiplayground.data.saveDenoisedPngToDevice
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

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
 * Runs entirely on-device without uploading images during denoising.
 */
internal class ChatAnimeDenoiseManager(
    private val scope: CoroutineScope,
    private val app: Application,
    private val state: StateFlow<ChatState>,
    private val attachmentFiles: ChatAttachmentFiles,
    private val attachmentUploader: ChatAttachmentUploader,
    private val notify: (String) -> Unit,
) {
    private val modelStore = AnimeDenoiseModelStore(File(app.filesDir, "models"))
    private val denoiser = AnimeDenoiser(modelStore)

    private val mutable = MutableStateFlow<AnimeDenoiseUiState?>(null)
    val dialogState: StateFlow<AnimeDenoiseUiState?> = mutable.asStateFlow()

    private val overridesMutable = MutableStateFlow<Map<String, ByteArray>>(emptyMap())
    val localOverrides: StateFlow<Map<String, ByteArray>> = overridesMutable.asStateFlow()

    private var activeJob: Job? = null

    fun openForMessageImage(reference: String) {
        val fileName = reference.substringBefore('?').substringAfterLast('/').ifBlank { "image.png" }
        startOpen(
            AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.MESSAGE_IMAGE,
                reference = reference,
                fileName = fileName,
                running = true,
                progressLabel = "画像を読み込み中...",
                progress = 0.01f,
            ),
        ) {
            attachmentFiles.loadBytes(reference, thumbnail = false, limit = 50L * 1024L * 1024L)
                ?: throw IOException("画像を読み込めませんでした。")
        }
    }

    fun openForAttachment(reference: String, displayName: String) {
        val fileName = displayName.ifBlank { reference.substringAfterLast('/').ifBlank { "attachment.png" } }
        startOpen(
            AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.EXISTING_ATTACHMENT,
                reference = reference,
                fileName = fileName,
                running = true,
                progressLabel = "添付画像を読み込み中...",
                progress = 0.01f,
            ),
        ) {
            attachmentFiles.loadBytes(reference, thumbnail = false, limit = 50L * 1024L * 1024L)
                ?: throw IOException("添付画像を読み込めませんでした。")
        }
    }

    fun openForLocalUri(uri: Uri) {
        val meta = runCatching { queryLocalAttachment(app.contentResolver, uri) }.getOrNull()
        val fileName = meta?.name?.ifBlank { "image.png" } ?: "image.png"
        startOpen(
            AnimeDenoiseUiState(
                mode = AnimeDenoiseSourceMode.LOCAL_FILE,
                reference = null,
                fileName = fileName,
                running = true,
                progressLabel = "画像を読み込み中...",
                progress = 0.01f,
            ),
        ) {
            app.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?: throw IOException("選択した画像を開けませんでした。")
        }
    }

    private fun startOpen(initial: AnimeDenoiseUiState, loadBytes: suspend () -> ByteArray) {
        activeJob?.cancel()
        mutable.value = initial
        activeJob = scope.launch {
            try {
                val bytes = withContext(Dispatchers.IO) { loadBytes() }
                ensureActive()
                mutable.update { it?.copy(originalBytes = bytes) }
                runPipeline(bytes, initial.downscale, initial.l0Lambda)
            } catch (e: CancellationException) {
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("anime_denoise.error")
                mutable.update { it?.copy(running = false, error = "画像が大きすぎるため処理できませんでした。") }
            } catch (e: Exception) {
                ActivityLog.log("anime_denoise.error")
                mutable.update { it?.copy(running = false, error = e.message ?: "ノイズ除去に失敗しました。") }
            }
        }
    }

    fun rerun(downscale: Float, l0Lambda: Float) {
        val current = mutable.value ?: return
        val bytes = current.originalBytes ?: return
        activeJob?.cancel()
        mutable.value = current.copy(
            downscale = downscale,
            l0Lambda = l0Lambda,
            running = true,
            error = null,
            progressLabel = "再処理中...",
            progress = 0.02f,
        )
        activeJob = scope.launch {
            try {
                runPipeline(bytes, downscale, l0Lambda)
            } catch (e: CancellationException) {
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("anime_denoise.error")
                mutable.update { it?.copy(running = false, error = "画像が大きすぎるため処理できませんでした。") }
            } catch (e: Exception) {
                ActivityLog.log("anime_denoise.error")
                mutable.update { it?.copy(running = false, error = e.message ?: "ノイズ除去に失敗しました。") }
            }
        }
    }

    private suspend fun runPipeline(bytes: ByteArray, downscale: Float, l0Lambda: Float) {
        val currentState = state.value
        val serverBase = if (currentState.localProfile || currentState.serverless) null else ServerOrigin.base
        ActivityLog.log("anime_denoise.start", "scale" to downscale)
        val result = withContext(Dispatchers.Default) {
            val ctx = coroutineContext
            denoiser.denoise(
                imageBytes = bytes,
                serverBaseUrl = serverBase,
                downscale = downscale,
                l0Lambda = l0Lambda,
                checkCancel = { ctx.ensureActive() },
                onProgress = { label, prog ->
                    mutable.update { it?.copy(progressLabel = label, progress = prog) }
                },
            )
        }
        ActivityLog.log(
            "anime_denoise.done",
            "ms" to result.elapsedMs,
            "width" to result.width,
            "height" to result.height,
        )
        mutable.update {
            it?.copy(
                resultBytes = result.pngBytes,
                width = result.width,
                height = result.height,
                elapsedMs = result.elapsedMs,
                running = false,
                progressLabel = "",
                progress = 1f,
                error = null,
            )
        }
    }

    fun cancelRun() {
        activeJob?.cancel()
        activeJob = null
        mutable.update { it?.copy(running = false, progressLabel = "") }
        ActivityLog.log("anime_denoise.cancelled")
    }

    fun close() {
        activeJob?.cancel()
        activeJob = null
        denoiser.clearIntermediateCache()
        mutable.value = null
    }

    fun saveResultToDevice(tree: Uri? = null) {
        val current = mutable.value ?: return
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

    fun toggleMessagePreviewOverride() {
        val current = mutable.value ?: return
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
        val current = mutable.value ?: return
        val ref = current.reference ?: return
        val png = current.resultBytes ?: return
        close()
        attachmentUploader.uploadEditedAttachment(ref, png, attachOriginal = false)
        notify("添付画像をノイズ除去後の画像に更新しました。")
    }

    fun attachResultAsNewFile() {
        val current = mutable.value ?: return
        val png = current.resultBytes ?: return
        val outName = buildDenoisedFileName(current.fileName)
        close()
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
        denoiser.close()
        return modelStore.clear()
    }

    fun release() {
        activeJob?.cancel()
        activeJob = null
        denoiser.close()
        overridesMutable.value = emptyMap()
    }
}
