package com.minashin1120.aiplayground

import android.app.Application
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.AnimeDenoiseModelStore
import com.minashin1120.aiplayground.data.AnimeDenoiser
import com.minashin1120.aiplayground.data.RealEsrganCatalog
import com.minashin1120.aiplayground.data.RealEsrganEngine
import com.minashin1120.aiplayground.data.RealEsrganModelStore
import com.minashin1120.aiplayground.data.RealEsrganOptions
import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.data.Waifu2xEngine
import com.minashin1120.aiplayground.data.Waifu2xModelStore
import com.minashin1120.aiplayground.data.Waifu2xOptions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

internal data class Waifu2xOverlayItem(
    val fileName: String,
    val originalBytes: ByteArray,
    val resultBytes: ByteArray? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val width: Int = 0,
    val height: Int = 0,
    val elapsedMs: Long? = null,
    val backendLabel: String? = null,
)

internal data class Waifu2xOverlayJobState(
    val items: List<Waifu2xOverlayItem> = emptyList(),
    val options: Waifu2xOptions = Waifu2xOptions(),
    val running: Boolean = false,
    val progressLabel: String = "",
    val progress: Float = 0f,
    val error: String? = null,
) {
    val hasResults: Boolean get() = items.isNotEmpty() && items.all { it.resultBytes != null } && !running
}

internal data class RealEsrganOverlayJobState(
    val items: List<Waifu2xOverlayItem> = emptyList(),
    val options: RealEsrganOptions = RealEsrganOptions(),
    val running: Boolean = false,
    val progressLabel: String = "",
    val progress: Float = 0f,
    val error: String? = null,
) {
    val hasResults: Boolean get() = items.isNotEmpty() && items.all { it.resultBytes != null } && !running
}

internal enum class LocalImageJobKind {
    WAIFU2X_OVERLAY,
    REALESRGAN_OVERLAY,
    ANIME_DENOISE,
}

internal data class LocalImageBgNotification(
    val kind: LocalImageJobKind,
    val title: String,
    val label: String,
    val progress: Float,
    val running: Boolean,
    val finishedSuccess: Boolean = false,
    val error: String? = null,
)

/**
 * Process-wide owner for local on-device image jobs (Waifu2x overlay & Anime Denoise)
 * so inference survives closing the modal, leaving the app, or turning off the screen.
 */
class LocalImageJobManager(private val app: Application) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    val waifu2xModelStore = Waifu2xModelStore(File(app.filesDir, "models/waifu2x"))
    val waifu2xEngine = Waifu2xEngine(waifu2xModelStore)

    val realEsrganModelStore = RealEsrganModelStore(File(app.filesDir, "models/realesrgan"))
    val realEsrganEngine = RealEsrganEngine(realEsrganModelStore)

    internal val animeDenoiseModelStore = AnimeDenoiseModelStore(File(app.filesDir, "models"))
    internal val animeDenoiser = AnimeDenoiser(animeDenoiseModelStore)

    private val waifu2xOverlayMutable = MutableStateFlow<Waifu2xOverlayJobState?>(null)
    internal val waifu2xOverlayState: StateFlow<Waifu2xOverlayJobState?> = waifu2xOverlayMutable.asStateFlow()

    private val realEsrganOverlayMutable = MutableStateFlow<RealEsrganOverlayJobState?>(null)
    internal val realEsrganOverlayState: StateFlow<RealEsrganOverlayJobState?> = realEsrganOverlayMutable.asStateFlow()

    private val animeDenoiseMutable = MutableStateFlow<AnimeDenoiseUiState?>(null)
    internal val animeDenoiseState: StateFlow<AnimeDenoiseUiState?> = animeDenoiseMutable.asStateFlow()

    private val animeDenoiseMinimizedMutable = MutableStateFlow(false)
    val animeDenoiseMinimized: StateFlow<Boolean> = animeDenoiseMinimizedMutable.asStateFlow()

    private val bgNotificationMutable = MutableStateFlow<LocalImageBgNotification?>(null)
    internal val bgNotification: StateFlow<LocalImageBgNotification?> = bgNotificationMutable.asStateFlow()

    private var waifu2xJob: Job? = null
    private var realEsrganJob: Job? = null
    private var animeDenoiseJob: Job? = null

    internal fun setWaifu2xOverlayItems(items: List<Waifu2xOverlayItem>, options: Waifu2xOptions = Waifu2xOptions()) {
        waifu2xJob?.cancel()
        waifu2xJob = null
        waifu2xOverlayMutable.value = Waifu2xOverlayJobState(
            items = items,
            options = Waifu2xCatalog.normalizeOptions(options),
            running = false,
        )
        refreshBgNotification()
    }

    internal fun updateWaifu2xOverlayOptions(options: Waifu2xOptions) {
        val norm = Waifu2xCatalog.normalizeOptions(options)
        waifu2xOverlayMutable.update { it?.copy(options = norm) }
    }

    internal fun startWaifu2xOverlay(options: Waifu2xOptions) {
        val current = waifu2xOverlayMutable.value ?: return
        if (current.items.isEmpty()) return
        val norm = Waifu2xCatalog.normalizeOptions(options)
        waifu2xJob?.cancel()
        waifu2xOverlayMutable.value = current.copy(
            options = norm,
            items = current.items.map { it.copy(resultBytes = null, elapsedMs = null, backendLabel = null) },
            running = true,
            progressLabel = "Waifu2x を準備中...",
            progress = 0.02f,
            error = null,
        )
        refreshBgNotification()
        LocalImageProcessingService.start(app)

        waifu2xJob = scope.launch {
            ActivityLog.log("waifu2x.start", "scale" to norm.scale)
            try {
                val updatedItems = current.items.toMutableList()
                val total = updatedItems.size
                withContext(Dispatchers.Default) {
                    val ctx = coroutineContext
                    for (idx in updatedItems.indices) {
                        ctx.ensureActive()
                        val item = updatedItems[idx]
                        val prefix = if (total > 1) "[${idx + 1}/$total] " else ""
                        val res = waifu2xEngine.upscale(
                            imageBytes = item.originalBytes,
                            options = norm,
                            checkCancel = { ctx.ensureActive() },
                            onProgress = { label, prog ->
                                val overall = (idx + prog).coerceIn(0f, total.toFloat()) / total.toFloat()
                                waifu2xOverlayMutable.update { st ->
                                    st?.copy(progressLabel = "$prefix$label", progress = overall)
                                }
                                refreshBgNotification()
                            },
                        )
                        updatedItems[idx] = item.copy(
                            resultBytes = res.pngBytes,
                            inputWidth = res.inputWidth,
                            inputHeight = res.inputHeight,
                            width = res.width,
                            height = res.height,
                            elapsedMs = res.elapsedMs,
                            backendLabel = res.backendLabel,
                        )
                        ActivityLog.log("waifu2x.done", "ms" to res.elapsedMs, "width" to res.width, "height" to res.height)
                    }
                }
                waifu2xOverlayMutable.update {
                    it?.copy(
                        items = updatedItems,
                        running = false,
                        progressLabel = "",
                        progress = 1f,
                        error = null,
                    )
                }
                emitFinishedNotification(LocalImageJobKind.WAIFU2X_OVERLAY, "Waifu2x の高画質化が完了しました", null)
            } catch (e: CancellationException) {
                ActivityLog.log("waifu2x.cancelled")
                waifu2xOverlayMutable.update { it?.copy(running = false, progressLabel = "") }
                refreshBgNotification()
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("waifu2x.error")
                val msg = "画像が大きすぎるため処理できませんでした。"
                waifu2xOverlayMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.WAIFU2X_OVERLAY, "Waifu2x の処理に失敗しました", msg)
            } catch (e: Exception) {
                ActivityLog.log("waifu2x.error")
                val msg = e.message ?: "Waifu2x 処理に失敗しました。"
                waifu2xOverlayMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.WAIFU2X_OVERLAY, "Waifu2x の処理に失敗しました", msg)
            }
        }
    }

    fun cancelWaifu2xOverlay() {
        waifu2xJob?.cancel()
        waifu2xJob = null
        waifu2xOverlayMutable.update { it?.copy(running = false, progressLabel = "") }
        refreshBgNotification()
    }

    fun clearWaifu2xOverlay() {
        cancelWaifu2xOverlay()
        waifu2xOverlayMutable.value = null
        refreshBgNotification()
    }

    // ---- Background-capable Real-ESRGAN Overlay ----

    internal fun setRealEsrganOverlayItems(items: List<Waifu2xOverlayItem>, options: RealEsrganOptions = RealEsrganOptions()) {
        realEsrganJob?.cancel()
        realEsrganJob = null
        realEsrganOverlayMutable.value = RealEsrganOverlayJobState(
            items = items,
            options = RealEsrganCatalog.normalizeOptions(options),
            running = false,
        )
        refreshBgNotification()
    }

    internal fun updateRealEsrganOverlayOptions(options: RealEsrganOptions) {
        val norm = RealEsrganCatalog.normalizeOptions(options)
        realEsrganOverlayMutable.update { it?.copy(options = norm) }
    }

    internal fun startRealEsrganOverlay(options: RealEsrganOptions) {
        val current = realEsrganOverlayMutable.value ?: return
        if (current.items.isEmpty()) return
        val norm = RealEsrganCatalog.normalizeOptions(options)
        val scale = RealEsrganCatalog.effectiveScale(norm)
        realEsrganJob?.cancel()
        realEsrganOverlayMutable.value = current.copy(
            options = norm,
            items = current.items.map { it.copy(resultBytes = null, elapsedMs = null, backendLabel = null) },
            running = true,
            progressLabel = "Real-ESRGAN を準備中...",
            progress = 0.02f,
            error = null,
        )
        refreshBgNotification()
        LocalImageProcessingService.start(app)

        realEsrganJob = scope.launch {
            ActivityLog.log("realesrgan.start", "scale" to scale)
            try {
                val updatedItems = current.items.toMutableList()
                val total = updatedItems.size
                withContext(Dispatchers.Default) {
                    val ctx = coroutineContext
                    for (idx in updatedItems.indices) {
                        ctx.ensureActive()
                        val item = updatedItems[idx]
                        val prefix = if (total > 1) "[${idx + 1}/$total] " else ""
                        val res = realEsrganEngine.upscale(
                            imageBytes = item.originalBytes,
                            options = norm,
                            checkCancel = { ctx.ensureActive() },
                            onProgress = { label, prog ->
                                val overall = (idx + prog).coerceIn(0f, total.toFloat()) / total.toFloat()
                                realEsrganOverlayMutable.update { st ->
                                    st?.copy(progressLabel = "$prefix$label", progress = overall)
                                }
                                refreshBgNotification()
                            },
                        )
                        updatedItems[idx] = item.copy(
                            resultBytes = res.pngBytes,
                            inputWidth = res.inputWidth,
                            inputHeight = res.inputHeight,
                            width = res.width,
                            height = res.height,
                            elapsedMs = res.elapsedMs,
                            backendLabel = res.backendLabel,
                        )
                        ActivityLog.log("realesrgan.done", "ms" to res.elapsedMs, "width" to res.width, "height" to res.height)
                    }
                }
                realEsrganOverlayMutable.update {
                    it?.copy(
                        items = updatedItems,
                        running = false,
                        progressLabel = "",
                        progress = 1f,
                        error = null,
                    )
                }
                emitFinishedNotification(LocalImageJobKind.REALESRGAN_OVERLAY, "Real-ESRGAN の高画質化が完了しました", null)
            } catch (e: CancellationException) {
                ActivityLog.log("realesrgan.cancelled")
                realEsrganOverlayMutable.update { it?.copy(running = false, progressLabel = "") }
                refreshBgNotification()
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("realesrgan.error")
                val msg = "画像が大きすぎるため処理できませんでした。"
                realEsrganOverlayMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.REALESRGAN_OVERLAY, "Real-ESRGAN の処理に失敗しました", msg)
            } catch (e: Exception) {
                ActivityLog.log("realesrgan.error")
                val msg = e.message ?: "Real-ESRGAN 処理に失敗しました。"
                realEsrganOverlayMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.REALESRGAN_OVERLAY, "Real-ESRGAN の処理に失敗しました", msg)
            }
        }
    }

    fun cancelRealEsrganOverlay() {
        realEsrganJob?.cancel()
        realEsrganJob = null
        realEsrganOverlayMutable.update { it?.copy(running = false, progressLabel = "") }
        refreshBgNotification()
    }

    fun clearRealEsrganOverlay() {
        cancelRealEsrganOverlay()
        realEsrganOverlayMutable.value = null
        refreshBgNotification()
    }

    // ---- Background-capable Anime Denoise ----

    internal fun startAnimeDenoise(
        initial: AnimeDenoiseUiState,
        serverBaseUrl: String?,
        loadBytes: suspend () -> ByteArray,
    ) {
        animeDenoiseJob?.cancel()
        animeDenoiseMinimizedMutable.value = false
        animeDenoiseMutable.value = initial
        refreshBgNotification()
        LocalImageProcessingService.start(app)

        animeDenoiseJob = scope.launch {
            try {
                val bytes = withContext(Dispatchers.IO) { loadBytes() }
                ensureActive()
                animeDenoiseMutable.update { it?.copy(originalBytes = bytes) }
                runAnimeDenoisePipeline(bytes, initial.downscale, initial.l0Lambda, serverBaseUrl)
            } catch (e: CancellationException) {
                ActivityLog.log("anime_denoise.cancelled")
                animeDenoiseMutable.update { it?.copy(running = false, progressLabel = "") }
                refreshBgNotification()
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("anime_denoise.error")
                val msg = "画像が大きすぎるため処理できませんでした。"
                animeDenoiseMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.ANIME_DENOISE, "ノイズ除去に失敗しました", msg)
            } catch (e: Exception) {
                ActivityLog.log("anime_denoise.error")
                val msg = e.message ?: "ノイズ除去に失敗しました。"
                animeDenoiseMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.ANIME_DENOISE, "ノイズ除去に失敗しました", msg)
            }
        }
    }

    internal fun rerunAnimeDenoise(downscale: Float, l0Lambda: Float, serverBaseUrl: String?) {
        val current = animeDenoiseMutable.value ?: return
        val bytes = current.originalBytes ?: return
        animeDenoiseJob?.cancel()
        animeDenoiseMinimizedMutable.value = false
        animeDenoiseMutable.value = current.copy(
            downscale = downscale,
            l0Lambda = l0Lambda,
            running = true,
            error = null,
            progressLabel = "再処理中...",
            progress = 0.02f,
        )
        refreshBgNotification()
        LocalImageProcessingService.start(app)

        animeDenoiseJob = scope.launch {
            try {
                runAnimeDenoisePipeline(bytes, downscale, l0Lambda, serverBaseUrl)
            } catch (e: CancellationException) {
                ActivityLog.log("anime_denoise.cancelled")
                animeDenoiseMutable.update { it?.copy(running = false, progressLabel = "") }
                refreshBgNotification()
                throw e
            } catch (e: OutOfMemoryError) {
                ActivityLog.log("anime_denoise.error")
                val msg = "画像が大きすぎるため処理できませんでした。"
                animeDenoiseMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.ANIME_DENOISE, "ノイズ除去に失敗しました", msg)
            } catch (e: Exception) {
                ActivityLog.log("anime_denoise.error")
                val msg = e.message ?: "ノイズ除去に失敗しました。"
                animeDenoiseMutable.update { it?.copy(running = false, error = msg) }
                emitFinishedNotification(LocalImageJobKind.ANIME_DENOISE, "ノイズ除去に失敗しました", msg)
            }
        }
    }

    private suspend fun runAnimeDenoisePipeline(
        bytes: ByteArray,
        downscale: Float,
        l0Lambda: Float,
        serverBaseUrl: String?,
    ) {
        ActivityLog.log("anime_denoise.start", "scale" to downscale)
        val result = withContext(Dispatchers.Default) {
            val ctx = coroutineContext
            animeDenoiser.denoise(
                imageBytes = bytes,
                serverBaseUrl = serverBaseUrl,
                downscale = downscale,
                l0Lambda = l0Lambda,
                checkCancel = { ctx.ensureActive() },
                onProgress = { label, prog ->
                    animeDenoiseMutable.update { it?.copy(progressLabel = label, progress = prog) }
                    refreshBgNotification()
                },
            )
        }
        ActivityLog.log(
            "anime_denoise.done",
            "ms" to result.elapsedMs,
            "width" to result.width,
            "height" to result.height,
        )
        animeDenoiseMutable.update {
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
        if ((app as? PlaygroundApplication)?.isInForeground == true && animeDenoiseMinimizedMutable.value) {
            animeDenoiseMinimizedMutable.value = false
        }
        emitFinishedNotification(LocalImageJobKind.ANIME_DENOISE, "ノイズ除去が完了しました", null)
    }

    fun minimizeAnimeDenoise() {
        if (animeDenoiseMutable.value != null) {
            animeDenoiseMinimizedMutable.value = true
        }
    }

    fun restoreAnimeDenoise() {
        animeDenoiseMinimizedMutable.value = false
    }

    fun cancelAnimeDenoise() {
        animeDenoiseJob?.cancel()
        animeDenoiseJob = null
        animeDenoiseMutable.update { it?.copy(running = false, progressLabel = "") }
        refreshBgNotification()
    }

    fun dismissAnimeDenoise(forceDiscard: Boolean = false) {
        val current = animeDenoiseMutable.value
        if (current != null && current.running && !forceDiscard) {
            minimizeAnimeDenoise()
            return
        }
        cancelAnimeDenoise()
        animeDenoiseMinimizedMutable.value = false
        animeDenoiser.clearIntermediateCache()
        animeDenoiseMutable.value = null
        refreshBgNotification()
    }

    fun cancelAllActive() {
        if (waifu2xOverlayMutable.value?.running == true) cancelWaifu2xOverlay()
        if (realEsrganOverlayMutable.value?.running == true) cancelRealEsrganOverlay()
        if (animeDenoiseMutable.value?.running == true) cancelAnimeDenoise()
    }

    fun clearWaifu2xCache(): Boolean {
        waifu2xEngine.close()
        return waifu2xModelStore.clearAll()
    }

    fun clearRealEsrganCache(): Boolean {
        realEsrganEngine.close()
        return realEsrganModelStore.clearAll()
    }

    fun clearAnimeDenoiseCache(): Boolean {
        animeDenoiser.close()
        return animeDenoiseModelStore.clear()
    }

    private fun refreshBgNotification() {
        val w = waifu2xOverlayMutable.value
        val r = realEsrganOverlayMutable.value
        val d = animeDenoiseMutable.value
        bgNotificationMutable.value = when {
            w != null && w.running -> LocalImageBgNotification(
                kind = LocalImageJobKind.WAIFU2X_OVERLAY,
                title = "Waifu2x で高画質化中",
                label = w.progressLabel.ifBlank { "処理中..." },
                progress = w.progress,
                running = true,
            )
            r != null && r.running -> LocalImageBgNotification(
                kind = LocalImageJobKind.REALESRGAN_OVERLAY,
                title = "Real-ESRGAN で高画質化中",
                label = r.progressLabel.ifBlank { "処理中..." },
                progress = r.progress,
                running = true,
            )
            d != null && d.running -> LocalImageBgNotification(
                kind = LocalImageJobKind.ANIME_DENOISE,
                title = "ノイズ除去を処理中",
                label = d.progressLabel.ifBlank { "処理中..." },
                progress = d.progress,
                running = true,
            )
            else -> null
        }
    }

    private fun emitFinishedNotification(kind: LocalImageJobKind, title: String, error: String?) {
        val anotherRunning = when (kind) {
            LocalImageJobKind.WAIFU2X_OVERLAY ->
                realEsrganOverlayMutable.value?.running == true || animeDenoiseMutable.value?.running == true
            LocalImageJobKind.REALESRGAN_OVERLAY ->
                waifu2xOverlayMutable.value?.running == true || animeDenoiseMutable.value?.running == true
            LocalImageJobKind.ANIME_DENOISE ->
                waifu2xOverlayMutable.value?.running == true || realEsrganOverlayMutable.value?.running == true
        }
        if (anotherRunning) {
            refreshBgNotification()
        } else {
            bgNotificationMutable.value = LocalImageBgNotification(
                kind = kind,
                title = title,
                label = error ?: "タップして結果を確認できます",
                progress = 1f,
                running = false,
                finishedSuccess = error == null,
                error = error,
            )
        }
    }
}
