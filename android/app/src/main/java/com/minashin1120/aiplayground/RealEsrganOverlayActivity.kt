package com.minashin1120.aiplayground

import android.content.ClipData
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import com.minashin1120.aiplayground.data.IMAGE_SPLIT_SAVE_FOLDER
import com.minashin1120.aiplayground.data.RealEsrganCatalog
import com.minashin1120.aiplayground.data.saveRealEsrganPngToDevice
import com.minashin1120.aiplayground.ui.PlaygroundTheme
import com.minashin1120.aiplayground.ui.RealEsrganOverlayDialog
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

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
                            toast("バックグラウンドで Real-ESRGAN を続行します。完了したら通知でお知らせします。")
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
                            toast("Real-ESRGAN モデルキャッシュを削除しました。")
                        },
                        onDismiss = {
                            if (current.running) {
                                toast("バックグラウンドで Real-ESRGAN を続行します。")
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
        if (intent == null) {
            if (jobs.realEsrganOverlayState.value == null) finish()
            return
        }
        if (intent.getBooleanExtra(EXTRA_RESUME_REALESRGAN_OVERLAY, false)) {
            if (jobs.realEsrganOverlayState.value == null) finish()
            return
        }
        if (!isNewCreate && jobs.realEsrganOverlayState.value != null) return

        val uris = extractSharedUris(intent).take(4)
        if (uris.isEmpty()) {
            if (jobs.realEsrganOverlayState.value == null) {
                toast("共有された画像が見つかりませんでした。")
                finish()
            }
            return
        }

        lifecycleScope.launch {
            val loaded = withContext(Dispatchers.IO) {
                uris.mapNotNull { uri ->
                    runCatching {
                        val meta = runCatching { queryLocalAttachment(contentResolver, uri) }.getOrNull()
                        val name = meta?.name?.ifBlank { "image.png" } ?: "image.png"
                        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: return@runCatching null
                        Waifu2xOverlayItem(fileName = name, originalBytes = bytes)
                    }.getOrNull()
                }
            }
            if (loaded.isEmpty()) {
                toast("共有された画像を読み込めませんでした。")
                finish()
                return@launch
            }
            jobs.setRealEsrganOverlayItems(loaded)
        }
    }

    @Suppress("DEPRECATION")
    private fun extractSharedUris(intent: Intent): List<Uri> = when (intent.action) {
        Intent.ACTION_SEND -> listOfNotNull(
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            },
        )
        Intent.ACTION_SEND_MULTIPLE -> (
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                intent.getParcelableArrayListExtra<Uri>(Intent.EXTRA_STREAM)
            }
        ).orEmpty()
        else -> emptyList()
    }

    private fun saveAll(tree: Uri?) {
        val current = jobs.realEsrganOverlayState.value ?: return
        val completed = current.items.filter { it.resultBytes != null }
        if (completed.isEmpty()) return
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    completed.forEach { item ->
                        val outName = RealEsrganCatalog.buildOutputFileName(item.fileName, current.options)
                        saveRealEsrganPngToDevice(this@RealEsrganOverlayActivity, outName, item.resultBytes!!, tree)
                    }
                }
                toast(
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        "${completed.size}枚の画像を「Pictures/$IMAGE_SPLIT_SAVE_FOLDER」に保存しました。"
                    } else {
                        "${completed.size}枚の画像を保存しました。"
                    },
                )
            } catch (e: Exception) {
                toast("保存に失敗しました: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    private fun shareAll() {
        val current = jobs.realEsrganOverlayState.value ?: return
        val completed = current.items.filter { it.resultBytes != null }
        if (completed.isEmpty()) return
        lifecycleScope.launch {
            try {
                val uris = withContext(Dispatchers.IO) {
                    val dir = File(cacheDir, "shared/realesrgan/${UUID.randomUUID()}").apply { mkdirs() }
                    completed.map { item ->
                        val outName = RealEsrganCatalog.buildOutputFileName(item.fileName, current.options)
                        val file = File(dir, outName)
                        file.writeBytes(item.resultBytes!!)
                        FileProvider.getUriForFile(this@RealEsrganOverlayActivity, "${packageName}.files", file)
                    }
                }
                val send = if (uris.size == 1) {
                    Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, uris.single())
                } else {
                    Intent(Intent.ACTION_SEND_MULTIPLE).setType("image/png")
                        .putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(uris))
                }
                send.clipData = ClipData.newUri(contentResolver, "Real-ESRGAN 高画質化画像", uris.first()).apply {
                    uris.drop(1).forEach { addItem(ClipData.Item(it)) }
                }
                send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                startActivity(Intent.createChooser(send, "高画質化した画像を共有"))
            } catch (e: Exception) {
                toast("共有に失敗しました: ${e.message ?: e.javaClass.simpleName}")
            }
        }
    }

    private fun toast(message: String) = Toast.makeText(this, message, Toast.LENGTH_LONG).show()
}
