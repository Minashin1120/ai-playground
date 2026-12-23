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
import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.ui.PlaygroundTheme
import com.minashin1120.aiplayground.ui.Waifu2xOverlayDialog

/**
 * Translucent share-sheet activity ("Waifu2xで高画質化") that upscales shared images 100% on-device.
 * Inference runs inside [LocalImageJobManager] + [LocalImageProcessingService], so closing this
 * overlay or switching apps lets upscaling finish in the background with a completion notification.
 */
class Waifu2xOverlayActivity : ComponentActivity() {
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
                val state by jobs.waifu2xOverlayState.collectAsState()
                val current = state
                if (current != null) {
                    Waifu2xOverlayDialog(
                        state = current,
                        onOptionsChange = { jobs.updateWaifu2xOverlayOptions(it) },
                        onStart = { jobs.startWaifu2xOverlay(it) },
                        onRunInBackground = {
                            showOverlayToast("バックグラウンドで Waifu2x を続行します。完了したら通知でお知らせします。")
                            finish()
                        },
                        onCancelRun = { jobs.cancelWaifu2xOverlay() },
                        onSave = {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) saveAll(null)
                            else { pendingSaveTree = true; pickFolder.launch(null) }
                        },
                        onShare = { shareAll() },
                        onClearCache = {
                            jobs.clearWaifu2xCache()
                            showOverlayToast("Waifu2x モデルキャッシュを削除しました。")
                        },
                        onDismiss = {
                            if (current.running) {
                                showOverlayToast("バックグラウンドで Waifu2x を続行します。")
                            } else {
                                jobs.clearWaifu2xOverlay()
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
            resumeExtraKey = EXTRA_RESUME_WAIFU2X_OVERLAY,
            hasExistingState = { jobs.waifu2xOverlayState.value != null },
            onItemsLoaded = { jobs.setWaifu2xOverlayItems(it) },
        )
    }

    private fun completedOutputs(): List<Pair<String, ByteArray>> {
        val current = jobs.waifu2xOverlayState.value ?: return emptyList()
        return current.items.mapNotNull { item ->
            val bytes = item.resultBytes ?: return@mapNotNull null
            Waifu2xCatalog.buildOutputFileName(item.fileName, current.options) to bytes
        }
    }

    private fun saveAll(tree: Uri?) = saveOverlayPngOutputs(completedOutputs(), tree)

    private fun shareAll() = shareOverlayPngOutputs(
        outputs = completedOutputs(),
        cacheSubdir = "shared/waifu2x",
        clipLabel = "Waifu2x 高画質化画像",
    )
}
