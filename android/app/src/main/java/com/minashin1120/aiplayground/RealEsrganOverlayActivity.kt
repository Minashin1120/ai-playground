package com.minashin1120.aiplayground

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import com.minashin1120.aiplayground.data.RealEsrganCatalog
import com.minashin1120.aiplayground.ui.PlaygroundTheme
import com.minashin1120.aiplayground.ui.RealEsrganOverlayDialog

/**
 * Translucent share-sheet activity ("Real-ESRGANで高画質化") that upscales shared images 100% on-device.
 * Inference runs inside [LocalImageJobManager] + [LocalImageProcessingService], so closing this
 * overlay or switching apps lets upscaling finish in the background with a completion notification.
 */
class RealEsrganOverlayActivity : ComponentActivity() {
    private val jobs: LocalImageJobManager
        get() = (application as PlaygroundApplication).localImageJobs

    private var pendingSaveTree = false
    private val pickFolder = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { tree ->
        val shouldSave = pendingSaveTree
        pendingSaveTree = false
        if (shouldSave && tree != null) saveAll(tree)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        clearLocalImageResultNotification(this)
        handleIncomingIntent(intent, isNewCreate = savedInstanceState == null)
        setContent {
            PlaygroundTheme {
                val state by jobs.realEsrganOverlayState.collectAsState()
                val current = state
                if (current != null) {
                    RealEsrganOverlayDialog(
                        state = current,
                        onOptionsChange = { jobs.updateRealEsrganOverlayOptions(it) },
                        onStart = { jobs.startRealEsrganOverlay(it) },
                        onRunInBackground = {
                            showOverlayToast("バックグラウンドで Real-ESRGAN を続行します。完了したら通知でお知らせします。")
                            finish()
                        },
                        onCancelRun = { jobs.cancelRealEsrganOverlay() },
                        onSave = {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) saveAll(null)
                            else { pendingSaveTree = true; pickFolder.launch(null) }
                        },
                        onShare = { shareAll() },
                        onClearCache = {
                            jobs.clearRealEsrganCache()
                            showOverlayToast("Real-ESRGAN モデルキャッシュを削除しました。")
                        },
                        onDismiss = {
                            if (current.running) {
                                showOverlayToast("バックグラウンドで Real-ESRGAN を続行します。")
                            } else {
                                jobs.clearRealEsrganOverlay()
                            }
                            finish()
                        },
                    )
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        clearLocalImageResultNotification(this)
        handleIncomingIntent(intent, isNewCreate = true)
    }

    private fun handleIncomingIntent(intent: Intent?, isNewCreate: Boolean) {
        handleLocalImageOverlayIntent(
            intent = intent,
            isNewCreate = isNewCreate,
            resumeExtraKey = EXTRA_RESUME_REALESRGAN_OVERLAY,
            hasExistingState = { jobs.realEsrganOverlayState.value != null },
            onItemsLoaded = { jobs.setRealEsrganOverlayItems(it) },
        )
    }

    private fun completedOutputs(): List<Pair<String, ByteArray>> {
        val current = jobs.realEsrganOverlayState.value ?: return emptyList()
        return current.items.mapNotNull { item ->
            val bytes = item.resultBytes ?: return@mapNotNull null
            RealEsrganCatalog.buildOutputFileName(item.fileName, current.options) to bytes
        }
    }

    private fun saveAll(tree: Uri?) = saveOverlayPngOutputs(completedOutputs(), tree)

    private fun shareAll() = shareOverlayPngOutputs(
        outputs = completedOutputs(),
        cacheSubdir = "shared/realesrgan",
        clipLabel = "Real-ESRGAN 高画質化画像",
    )
}
