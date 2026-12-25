package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.window.DialogWindowProvider
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.Attachment
import com.minashin1120.aiplayground.data.isDenoisableStaticImageReference
import com.minashin1120.aiplayground.data.isImageReference

/** Web `#vision-model-info`: DeepSeek models without native image input analyse images with the Vision Model. */
internal fun needsVisionModelNotice(model: String): Boolean {
    val m = model.lowercase()
    return (m.contains("deepseek") && m != "deepseek-v4.1-flash" && m != "deepseek-v4-flash-vision-exp") ||
        (m.startsWith("glm-") && m !in setOf("glm-5.3-flash", "glm-5.3-flashx", "glm-4.6v", "glm-4.6v-flashx", "glm-4.6v-flash", "glm-4.5v"))
}

/**
 * Web `#upload-modal` as a bottom sheet (ANDROID_ONLY.md): the same title, buttons, Vision Model row,
 * progress line and `#upload-list` rows (in attachment order, oldest first). The drop zone is left out because there is no
 * drag and drop on Android. 「画像を分割」 is Android-only and opens the 画像分割 dialog.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun UploadSheet(
    state: ChatState,
    model: ChatViewModel,
    loader: FileBytesLoader?,
    onDismiss: () -> Unit,
    onPickFiles: () -> Unit,
    onCamera: () -> Unit,
    onPhotos: () -> Unit,
    onSplitImage: () -> Unit,
    onDenoiseLocal: () -> Unit = {},
    onLibrary: () -> Unit,
    onChangeVisionModel: () -> Unit,
    onOpenFile: (String) -> Unit,
    onEditImage: (Attachment) -> Unit,
    onDenoiseAttachment: (Attachment) -> Unit = {},
) {
    val web = LocalWebPalette.current
    val backdropBlur = LocalBackdropBlurEnabled.current
    val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var renaming by remember { mutableStateOf<Attachment?>(null) }
    val sheetContainer = if (backdropBlur) {
        if (web.isLight) Color.White.copy(alpha = 0.78f) else Color(10, 15, 30).copy(alpha = 0.76f)
    } else web.twBg(Tw.gray800)
    val sheetScrim = if (backdropBlur) {
        if (web.isLight) Color(15, 23, 42).copy(alpha = 0.22f) else Color(3, 7, 16).copy(alpha = 0.44f)
    } else androidx.compose.material3.BottomSheetDefaults.ScrimColor
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheet,
        containerColor = sheetContainer,
        scrimColor = sheetScrim,
    ) {
        if (backdropBlur) {
            val view = LocalView.current
            val blurPx = with(LocalDensity.current) { 22.dp.roundToPx() }
            DisposableEffect(view, blurPx) {
                val window = (view.parent as? DialogWindowProvider)?.window
                applyWindowBackdropBlur(window, blurPx)
                onDispose { applyWindowBackdropBlur(window, 0) }
            }
        }
        NoticeWindowHost()
        val columns = if (LocalConfiguration.current.screenWidthDp >= 768) 3 else 2
        Column(
            Modifier.fillMaxWidth().verticalScroll(rememberScrollState())
                .padding(start = 24.dp, end = 24.dp, bottom = 24.dp),
        ) {
            Row(Modifier.fillMaxWidth().padding(bottom = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                FaIcon(R.drawable.fa_solid_paperclip, null, size = 16.dp, tint = web.twText(Tw.blue400))
                Text("ファイルアップロード", fontSize = 18.sp, fontWeight = FontWeight.Bold, color = web.text,
                    modifier = Modifier.padding(start = 8.dp).weight(1f))
                Box(
                    Modifier.size(32.dp).clip(CircleShape).clickable(role = Role.Button, onClick = onDismiss),
                    contentAlignment = Alignment.Center,
                ) { FaIcon(R.drawable.fa_solid_times, "閉じる", size = 14.dp, tint = Tw.gray400) }
            }
            val buttons = listOf<Triple<String, Color, () -> Unit>>(
                Triple("ファイルを選択", Tw.blue600, onPickFiles),
                Triple("カメラで撮影", Tw.emerald600, onCamera),
                Triple("写真", Tw.sky600, onPhotos),
                Triple("画像を分割", Tw.violet600, onSplitImage),
                Triple("ノイズ除去", Color(0xFF0284C7), onDenoiseLocal),
                Triple("ライブラリから選択", Tw.gray700, onLibrary),
                Triple("リストをクリア", Tw.gray700, { model.resetUploads() }),
            )
            Column(Modifier.padding(bottom = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                buttons.chunked(columns).forEach { row ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        row.forEach { (label, color, action) -> UploadModalButton(label, color, Modifier.weight(1f), action) }
                        repeat(columns - row.size) { Spacer(Modifier.weight(1f)) }
                    }
                }
            }
            if (needsVisionModelNotice(state.model)) {
                val shape = RoundedCornerShape(4.dp)
                val vision = state.visionModel ?: state.preferences?.defaultVisionModel
                val display = vision?.let { id -> state.account?.models?.firstOrNull { it.id == id }?.name ?: id } ?: "設定から選択"
                Row(
                    Modifier.fillMaxWidth().padding(bottom = 12.dp).clip(shape).background(web.twBg(Tw.gray900, 0.5f))
                        .border(1.dp, web.twBorder(Tw.gray700), shape).padding(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Vision Model（画像解析用）", fontSize = 10.sp, color = Tw.gray400)
                        Text(display, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = web.twText(Tw.gray200))
                    }
                    Text("変更", fontSize = 10.sp, color = web.twText(Tw.gray300),
                        modifier = Modifier.clip(shape).background(web.twBg(Tw.gray700))
                            .clickable(role = Role.Button, onClick = onChangeVisionModel).padding(horizontal = 8.dp, vertical = 4.dp))
                }
            }
            Row(Modifier.fillMaxWidth().padding(bottom = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                val status = if (state.uploading) " (${state.uploadCompleted}/${state.uploadCount})" else ""
                Text("進行状況$status", fontSize = 12.sp, color = Tw.gray400, modifier = Modifier.weight(1f))
                if (state.uploading) {
                    Box(Modifier.width(128.dp).height(6.dp).clip(CircleShape).background(web.twBg(Tw.gray900))) {
                        Box(Modifier.fillMaxHeight().fillMaxWidth(uploadFraction(state)).background(Tw.blue500))
                    }
                }
            }
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                val showMainBadge = isImageGenerationModel(state.model)
                val firstImageRef = if (showMainBadge) {
                    state.attachments.firstOrNull { isImageReference(it.name) || it.mime.startsWith("image/") }?.reference
                } else null
                state.attachments.forEach { attachment ->
                    key(attachment.reference) {
                        val image = isImageReference(attachment.name) || attachment.mime.startsWith("image/")
                        val denoisable = image && isDenoisableStaticImageReference(attachment.reference, attachment.name)
                        val isMain = showMainBadge && image && attachment.reference == firstImageRef
                        val canSetMain = showMainBadge && image && firstImageRef != null && attachment.reference != firstImageRef
                        val preview: (@Composable (Modifier) -> Unit)? = if (image) {
                            { modifier ->
                                ProtectedImage(attachment.reference, loader, onOpen = onOpenFile, modifier = modifier,
                                    compact = false, shape = RoundedCornerShape(4.dp), contentScale = ContentScale.Crop, contentDescription = attachment.name)
                            }
                        } else null
                        UploadRow(
                            name = attachment.name,
                            status = when {
                                state.editingAttachment == attachment.reference -> "編集反映中..."
                                attachment.source == "library" -> "ready"
                                else -> "完了"
                            },
                            progress = 1f,
                            edited = attachment.edited,
                            isMain = isMain,
                            preview = preview,
                            onOpen = { onOpenFile(attachment.reference) },
                            onSetMain = if (canSetMain) ({ model.setMainAttachment(attachment.reference) }) else null,
                            onDenoise = if (denoisable) ({ onDenoiseAttachment(attachment) }) else null,
                            onEdit = if (image) ({ onEditImage(attachment) }) else null,
                            onRename = { renaming = attachment },
                            onRemove = { model.removeAttachment(attachment.reference) },
                        )
                    }
                }
                if (state.uploading && state.uploadName.isNotBlank()) {
                    val pct = if (state.uploadTotal > 0) (state.uploadSent * 100 / state.uploadTotal).toInt().coerceIn(0, 100) else 0
                    UploadRow(
                        name = state.uploadName, status = "$pct%", progress = pct / 100f, preview = null,
                        onRemove = model::cancelUpload,
                    )
                }
                if (state.attachments.isEmpty() && !state.uploading) {
                    Text("まだアップロードがありません。", fontSize = 12.sp, color = Tw.gray500)
                }
            }
        }
    }
    renaming?.let { attachment ->
        BrowserPromptDialog("送信時のファイル名を入力してください（空欄でデフォルトに戻す）", attachment.name) { input ->
            renaming = null
            if (input != null) model.renameAttachment(attachment.reference, input)
        }
    }
}

internal fun uploadFraction(state: ChatState): Float {
    if (state.uploadCount <= 0) return 0f
    val current = if (state.uploadTotal > 0) (state.uploadSent.toFloat() / state.uploadTotal).coerceIn(0f, 1f) else 0f
    return ((state.uploadCompleted + current) / state.uploadCount).coerceIn(0f, 1f)
}

@Composable
private fun UploadModalButton(label: String, color: Color, modifier: Modifier, onClick: () -> Unit) {
    val shape = RoundedCornerShape(4.dp)
    Box(
        modifier.heightIn(min = 40.dp).clip(shape).background(color).clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 10.dp),
        contentAlignment = Alignment.Center,
    ) { Text(label, fontSize = 14.sp, fontWeight = FontWeight.Bold, color = Tw.white, maxLines = 1, overflow = TextOverflow.Ellipsis) }
}

/** `.upload-row`: preview, name, status (+ "編集済み"), 画像編集 / 送信名 / 削除, and the progress bar. */
@Composable
private fun UploadRow(
    name: String,
    status: String,
    progress: Float,
    preview: (@Composable (Modifier) -> Unit)?,
    edited: Boolean = false,
    isMain: Boolean = false,
    onOpen: (() -> Unit)? = null,
    onSetMain: (() -> Unit)? = null,
    onDenoise: (() -> Unit)? = null,
    onEdit: (() -> Unit)? = null,
    onRename: (() -> Unit)? = null,
    onRemove: () -> Unit,
) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    Column(
        Modifier.fillMaxWidth().clip(shape).background(web.twBg(Tw.gray900, 0.6f))
            .border(1.dp, Color(148, 163, 184).copy(alpha = 0.14f), shape).padding(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            val thumb = Modifier.size(48.dp).clip(shape).border(1.dp, web.twBorder(Tw.gray700), shape)
            if (preview != null) preview(thumb)
            else Box(
                thumb.background(web.twBg(Tw.gray800)).then(if (onOpen != null) Modifier.clickable(onClick = onOpen) else Modifier),
                contentAlignment = Alignment.Center,
            ) { Text("FILE", fontSize = 14.sp, color = Tw.gray400) }
            Column(Modifier.weight(1f)) {
                Text(name, fontSize = 12.sp, color = web.twText(Tw.gray200), maxLines = 1, overflow = TextOverflow.Ellipsis)
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(status, fontSize = 10.sp, color = Tw.gray400)
                    if (isMain) Text("メイン", fontSize = 10.sp, fontWeight = FontWeight.Medium, color = Color(0xFF93C5FD),
                        modifier = Modifier.clip(RoundedCornerShape(4.dp)).background(Color(37, 99, 235).copy(alpha = 0.28f))
                            .border(1.dp, Color(59, 130, 246).copy(alpha = 0.4f), RoundedCornerShape(4.dp)).padding(horizontal = 6.dp, vertical = 1.dp))
                    if (edited) Text("編集済み", fontSize = 10.sp, color = Color(0xFFFDE68A),
                        modifier = Modifier.clip(CircleShape).background(Color(250, 204, 21).copy(alpha = 0.16f))
                            .border(1.dp, Color(250, 204, 21).copy(alpha = 0.3f), CircleShape).padding(horizontal = 6.dp, vertical = 1.dp))
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                if (onSetMain != null) RowButton("メインに変更", Color(0xFF93C5FD), Color(37, 99, 235).copy(alpha = 0.16f),
                    Color(59, 130, 246).copy(alpha = 0.4f), onSetMain)
                if (onDenoise != null) RowButton("ノイズ除去", Color(0xFFBAE6FD), Color(0x290284C7),
                    Color(0x6B38BDF8), onDenoise)
                if (onEdit != null) RowButton("画像編集", Color(0xFFFDE68A), Color(250, 204, 21).copy(alpha = 0.14f),
                    Color(250, 204, 21).copy(alpha = 0.35f), onEdit)
                if (onRename != null) RowButton("送信名", web.twText(Tw.gray300), Color.Transparent, web.twBorder(Tw.gray700), onRename)
                RowButton("削除", Tw.gray400, Color.Transparent, web.twBorder(Tw.gray700), onRemove)
            }
        }
        Box(
            Modifier.padding(top = 8.dp).fillMaxWidth().height(8.dp).clip(shape)
                .background(web.theme.rgb(0.2f)),
        ) {
            Box(Modifier.fillMaxHeight().fillMaxWidth(progress.coerceIn(0f, 1f))
                .background(Brush.horizontalGradient(listOf(web.theme.t300, web.theme.t500))))
        }
    }
}

@Composable
private fun RowButton(label: String, color: Color, background: Color, border: Color, onClick: () -> Unit, padding: Dp = 8.dp) {
    val shape = RoundedCornerShape(4.dp)
    Text(label, fontSize = 10.sp, color = color, maxLines = 1,
        modifier = Modifier.clip(shape).background(background).border(1.dp, border, shape)
            .clickable(role = Role.Button, onClick = onClick).padding(horizontal = padding, vertical = 4.dp))
}

private fun isImageGenerationModel(model: String): Boolean {
    val m = model.lowercase()
    if (m.isEmpty()) return false
    if (m.contains("grok") && (m.contains("imagine") || m.contains("image")) && !m.contains("video")) return true
    if (m.contains("gpt-image") || m.contains("imagen")) return true
    if (m.startsWith("ideogram-")) return true
    if (m.contains("gemini") && (m.contains("image") || m.contains("nano"))) return true
    return false
}
