package com.minashin1120.aiplayground

import android.content.ClipData
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import com.minashin1120.aiplayground.data.IMAGE_SPLIT_SAVE_FOLDER
import com.minashin1120.aiplayground.data.saveLocalPngToDevice
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

/** Extracts `ACTION_SEND` / `ACTION_SEND_MULTIPLE` image URIs shared from another app. */
@Suppress("DEPRECATION")
internal fun extractSharedImageUris(intent: Intent): List<Uri> = when (intent.action) {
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

/** Shared intent handling for translucent local image upscaler overlays (Real-ESRGAN / Waifu2x). */
internal fun ComponentActivity.handleLocalImageOverlayIntent(
    intent: Intent?,
    isNewCreate: Boolean,
    resumeExtraKey: String,
    hasExistingState: () -> Boolean,
    onItemsLoaded: (List<Waifu2xOverlayItem>) -> Unit,
) {
    if (intent == null) {
        if (!hasExistingState()) finish()
        return
    }
    if (intent.getBooleanExtra(resumeExtraKey, false)) {
        if (!hasExistingState()) finish()
        return
    }
    if (!isNewCreate && hasExistingState()) return

    val uris = extractSharedImageUris(intent).take(4)
    if (uris.isEmpty()) {
        if (!hasExistingState()) {
            showOverlayToast("共有された画像が見つかりませんでした。")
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
            showOverlayToast("共有された画像を読み込めませんでした。")
            finish()
            return@launch
        }
        onItemsLoaded(loaded)
    }
}

/** Saves completed PNG outputs to device storage and shows a completion or error toast. */
internal fun ComponentActivity.saveOverlayPngOutputs(
    outputs: List<Pair<String, ByteArray>>,
    tree: Uri?,
) {
    if (outputs.isEmpty()) return
    lifecycleScope.launch {
        try {
            withContext(Dispatchers.IO) {
                outputs.forEach { (outName, bytes) ->
                    saveLocalPngToDevice(this@saveOverlayPngOutputs, outName, bytes, tree)
                }
            }
            showOverlayToast(
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    "${outputs.size}枚の画像を「Pictures/$IMAGE_SPLIT_SAVE_FOLDER」に保存しました。"
                } else {
                    "${outputs.size}枚の画像を保存しました。"
                },
            )
        } catch (e: Exception) {
            showOverlayToast("保存に失敗しました: ${e.message ?: e.javaClass.simpleName}")
        }
    }
}

/** Writes completed PNG outputs to temporary share storage and opens the Android share sheet. */
internal fun ComponentActivity.shareOverlayPngOutputs(
    outputs: List<Pair<String, ByteArray>>,
    cacheSubdir: String,
    clipLabel: String,
) {
    if (outputs.isEmpty()) return
    lifecycleScope.launch {
        try {
            val uris = withContext(Dispatchers.IO) {
                val dir = File(cacheDir, "$cacheSubdir/${UUID.randomUUID()}").apply { mkdirs() }
                outputs.map { (outName, bytes) ->
                    val file = File(dir, outName)
                    file.writeBytes(bytes)
                    FileProvider.getUriForFile(this@shareOverlayPngOutputs, "$packageName.files", file)
                }
            }
            val send = if (uris.size == 1) {
                Intent(Intent.ACTION_SEND).setType("image/png").putExtra(Intent.EXTRA_STREAM, uris.single())
            } else {
                Intent(Intent.ACTION_SEND_MULTIPLE).setType("image/png")
                    .putParcelableArrayListExtra(Intent.EXTRA_STREAM, ArrayList(uris))
            }
            send.clipData = ClipData.newUri(contentResolver, clipLabel, uris.first()).apply {
                uris.drop(1).forEach { addItem(ClipData.Item(it)) }
            }
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            startActivity(Intent.createChooser(send, "高画質化した画像を共有"))
        } catch (e: Exception) {
            showOverlayToast("共有に失敗しました: ${e.message ?: e.javaClass.simpleName}")
        }
    }
}

internal fun ComponentActivity.showOverlayToast(message: String) =
    Toast.makeText(this, message, Toast.LENGTH_LONG).show()
