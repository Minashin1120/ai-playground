@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.minashin1120.aiplayground.ui

import android.content.ContentResolver
import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.content.consume
import androidx.compose.foundation.content.contentReceiver
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.input.InputTransformation
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.foundation.text.input.setTextAndPlaceCursorAtEnd
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.FeedbackItem
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

private const val FEEDBACK_IMAGE_MAX_COUNT = 4
private const val FEEDBACK_IMAGE_MAX_BYTES = 5L * 1024 * 1024
private const val FEEDBACK_ADMIN_FILE_MAX_BYTES = 20L * 1024 * 1024
private const val FEEDBACK_IMAGES_NOTE = "PNG・JPEG・WebP・GIF、4枚まで、1枚5MBまで"
private const val FEEDBACK_ADMIN_FILES_NOTE = "任意のファイル、4件まで、1件20MBまで"
private val FEEDBACK_IMAGE_TYPES = setOf("image/png", "image/jpeg", "image/webp", "image/gif")
private const val FEEDBACK_CHAT_COPY_LABEL = "現在開いているチャットのコピーを送信する"
private const val FEEDBACK_CHAT_COPY_DESCRIPTION = "開いているチャットのメッセージ、回答、思考過程、添付ファイル、チャットの設定と、そのチャットに関するエラーログなどの記録を復号して、不具合の調査用に送信します。送信したコピーは、チャットを削除しても残ります。"

private fun queryFeedbackDisplayName(context: Context, uri: Uri): String {
    return runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }
    }.getOrNull()?.takeIf { it.isNotBlank() } ?: uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.isNotBlank() } ?: "file"
}

/** Web `#fb-images-list`: a 64dp thumbnail of an image (or a file chip for admin non-image attachments), with a remove button. */
@Composable
private fun FeedbackImageThumb(uri: Uri, onRemove: () -> Unit) {
    val context = LocalContext.current
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    val mimeType = remember(uri) { context.contentResolver.getType(uri) }
    val isImage = mimeType in FEEDBACK_IMAGE_TYPES
    val bitmap by produceState<ImageBitmap?>(null, uri, isImage) {
        value = if (isImage) withContext(Dispatchers.IO) { runCatching { decodeFeedbackThumb(context, uri) }.getOrNull() } else null
    }
    val fileName by produceState("file", uri, isImage) {
        value = if (!isImage) withContext(Dispatchers.IO) { queryFeedbackDisplayName(context, uri) } else ""
    }
    if (bitmap != null) {
        Box(Modifier.size(64.dp).clip(shape).border(1.dp, web.twBorder(Tw.gray600), shape)) {
            Image(bitmap!!, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
            Text("×", Modifier.align(Alignment.TopEnd).background(Color.Black.copy(alpha = 0.7f)).clickable(onClick = onRemove)
                .padding(horizontal = 4.dp, vertical = 2.dp), fontSize = 10.sp, color = Color.White)
        }
    } else {
        Box(
            Modifier.width(96.dp).height(64.dp).clip(shape)
                .background(web.twBg(Tw.gray900))
                .border(1.dp, web.twBorder(Tw.gray600), shape)
                .padding(horizontal = 6.dp, vertical = 6.dp),
        ) {
            Column(Modifier.align(Alignment.Center), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                FaIcon(R.drawable.fa_solid_file, null, size = 16.dp, tint = Tw.gray300)
                Text(fileName.ifBlank { "file" }, fontSize = 9.sp, color = Tw.gray300, maxLines = 1)
            }
            Text("×", Modifier.align(Alignment.TopEnd).background(Color.Black.copy(alpha = 0.7f)).clickable(onClick = onRemove)
                .padding(horizontal = 4.dp, vertical = 2.dp), fontSize = 10.sp, color = Color.White)
        }
    }
}

private fun decodeFeedbackThumb(context: Context, uri: Uri): ImageBitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
    var sample = 1
    while (bounds.outWidth / sample > 256 || bounds.outHeight / sample > 256) sample *= 2
    val options = BitmapFactory.Options().apply { inSampleSize = sample }
    return context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }?.asImageBitmap()
}

/** Web `.fb-status` in `#fb-admin-list`. */
private val FEEDBACK_STATUS_OPTIONS = webOptions(
    "new" to "new", "in_review" to "in_review", "replied" to "replied", "rejected" to "rejected", "resolved" to "resolved",
    "resolved_unreleased" to "resolved（non-released）",
)
private const val FEEDBACK_DELETE_CONFIRM = "このフィードバックを削除しますか？\n一緒に送信した操作ログとチャットのコピーも削除されます。"
private const val FEEDBACK_LOGS_LABEL = "ログを一緒に送信する"
private const val FEEDBACK_LOGS_DESCRIPTION = "保存期間内の操作ログと、記録が有効なサーバー調査ログを添付します。ログは「ログの収集を強化」で記録できます。チェックしない場合は添付しません。"
private const val FEEDBACK_REPLY_LOGS_LABEL = "保存期間内の操作ログを一緒に送信する"
private const val FEEDBACK_REPLY_LOGS_ON = "チェックしたときだけ、「ログの収集を強化」で記録した保存期間内のログを返信と一緒に送信します。"
private const val FEEDBACK_REPLY_LOGS_OFF = "「ログの収集を強化」がオフのため、ログは送信できません。"
private const val FEEDBACK_SEARCH_PLACEHOLDER = "タイトル・本文・返信・IDで検索"
private const val FEEDBACK_SUMMARY_DESCRIPTION = "表示中のフィードバックのタイトル・本文・返信・画像（ログ除く）をファイルとしてチャットに添付し、要約用プロンプトを入力します。送信前に内容やモデルを編集できます。"

private fun feedbackMatchesQuery(item: FeedbackItem, query: String, isAdmin: Boolean): Boolean {
    val tokens = query.trim().lowercase().split(Regex("\\s+")).filter { it.isNotEmpty() }
    if (tokens.isEmpty()) return true
    val parts = mutableListOf(
        item.publicId,
        item.title,
        item.message,
        item.status,
        if (item.status == "resolved_unreleased") "resolved（non-released）" else "",
        item.createdAt,
    )
    if (isAdmin) {
        if (item.agentName.isNotBlank()) parts += "agent:${item.agentName}"
        if (item.handledBy.isNotBlank()) parts += item.handledBy
        if (item.userId != null) parts += "user:${item.userId}"
    }
    item.replies.forEach { r ->
        parts += r.message
        if (isAdmin && r.author.isNotBlank()) parts += r.author
    }
    val haystack = parts.joinToString("\n").lowercase()
    return tokens.all { haystack.contains(it) }
}

/** Shared image picker callback so a list of hundreds of feedback items registers only one launcher. */
private class FeedbackImagePickerHost(
    private val launchPicker: () -> Unit,
) {
    var pendingTarget: Pair<List<Uri>, (List<Uri>) -> Unit>? = null

    fun pick(current: List<Uri>, onChange: (List<Uri>) -> Unit) {
        pendingTarget = current to onChange
        launchPicker()
    }
}

private fun appendFeedbackImages(
    context: Context,
    current: List<Uri>,
    incoming: List<Uri>,
    notify: (String) -> Unit,
    allowAnyFile: Boolean = false,
): List<Uri> {
    var next = current
    val maxBytes = if (allowAnyFile) FEEDBACK_ADMIN_FILE_MAX_BYTES else FEEDBACK_IMAGE_MAX_BYTES
    for (uri in incoming) {
        val type = context.contentResolver.getType(uri)
        val size = runCatching { context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length } }.getOrNull() ?: -1L
        if (!allowAnyFile && (type == null || type !in FEEDBACK_IMAGE_TYPES)) { notify("PNG・JPEG・WebP・GIF の画像を選択してください"); continue }
        if (size > maxBytes) { notify(if (allowAnyFile) "ファイルは1件20MBまでです" else "画像は1枚5MBまでです"); continue }
        if (next.size >= FEEDBACK_IMAGE_MAX_COUNT) { notify(if (allowAnyFile) "添付できるファイルは4件までです" else "添付できる画像は4枚までです"); break }
        next = next + uri
    }
    return next
}

/** Matches `SettingsTextField` styling while using `TextFieldState` so clipboard/keyboard images can be pasted. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun FeedbackPasteTextField(
    value: String,
    onChange: (String) -> Unit,
    onPasteUris: (List<Uri>) -> Unit,
    modifier: Modifier = Modifier,
    placeholder: String = "",
    minHeight: Dp = 0.dp,
    fontSize: TextUnit = 13.sp,
    maxLength: Int = 100_000,
) {
    val colors = settingsFieldColors(deep = false)
    val shape = RoundedCornerShape(12.dp)
    val style = TextStyle(
        fontSize = fontSize,
        lineHeight = fontSize * 1.45f,
        color = colors.text,
        fontFamily = WebFonts.sans,
    )
    val field = remember { TextFieldState(value) }
    val latestValue by rememberUpdatedState(value)
    val latestOnChange by rememberUpdatedState(onChange)
    val latestOnPasteUris by rememberUpdatedState(onPasteUris)
    LaunchedEffect(value) {
        if (value != field.text.toString()) field.setTextAndPlaceCursorAtEnd(value)
    }
    LaunchedEffect(field) {
        snapshotFlow { field.text.toString() }.collect {
            val clamped = it.take(maxLength)
            if (clamped != latestValue) latestOnChange(clamped)
            if (it.length > maxLength) field.setTextAndPlaceCursorAtEnd(clamped)
        }
    }
    BasicTextField(
        state = field,
        inputTransformation = remember(maxLength) {
            InputTransformation { latestOnChange(asCharSequence().toString().take(maxLength)) }
        },
        textStyle = style,
        cursorBrush = SolidColor(colors.text),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Text),
        modifier = modifier
            .heightIn(min = minHeight)
            .clip(shape)
            .background(colors.background)
            .border(1.dp, colors.border, shape)
            .contentReceiver { content ->
                val uris = mutableListOf<Uri>()
                val rest = content.consume { item ->
                    val uri = item.uri?.takeIf { it.scheme == ContentResolver.SCHEME_CONTENT }
                    if (uri != null) uris += uri
                    uri != null
                }
                if (uris.isNotEmpty()) latestOnPasteUris(uris)
                rest
            },
        decorator = { inner ->
            Box(Modifier.padding(horizontal = 12.dp, vertical = 10.dp)) {
                if (field.text.isEmpty() && placeholder.isNotEmpty()) Text(placeholder, style = style.copy(color = colors.placeholder))
                inner()
            }
        },
    )
}

@Composable
private fun rememberFeedbackImagePicker(notify: (String) -> Unit, allowAnyFile: Boolean = false): (List<Uri>, (List<Uri>) -> Unit) -> Unit {
    val context = LocalContext.current
    val notifyLatest by rememberUpdatedState(notify)
    val allowAnyLatest by rememberUpdatedState(allowAnyFile)
    lateinit var host: FeedbackImagePickerHost
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { picked ->
        val target = host.pendingTarget ?: return@rememberLauncherForActivityResult
        host.pendingTarget = null
        target.second(appendFeedbackImages(context, target.first, picked, notifyLatest, allowAnyLatest))
    }
    host = remember(launcher) { FeedbackImagePickerHost { launcher.launch(if (allowAnyLatest) "*/*" else "image/*") } }
    return remember(host) { { current, onChange -> host.pick(current, onChange) } }
}

/** Lazily virtualized Feedback tab body so large admin lists never compose every row or launcher at once. */
@Composable
internal fun FeedbackTabContent(
    state: ChatState,
    model: ChatViewModel,
    notify: (String) -> Unit,
    form: SettingsForm,
    onDismiss: () -> Unit = {},
) {
    val web = LocalWebPalette.current
    val isAdmin = state.feedbackAdmin || state.preferences?.isAdmin == true
    val showSkeleton = state.feedbackItems.isEmpty() && (
        state.feedbackLoading || (!state.feedbackLoaded && !state.feedbackLoadFailed && !state.offline && state.account != null)
    )
    val pickImages = rememberFeedbackImagePicker(notify, allowAnyFile = isAdmin)
    val listState = rememberLazyListState()
    var deleting by remember { mutableStateOf<FeedbackItem?>(null) }
    var statusFilter by remember { mutableStateOf("all") }
    var searchQuery by remember { mutableStateOf("") }
    val focusId = state.feedbackFocusId

    val filteredItems = remember(state.feedbackItems, isAdmin, statusFilter, searchQuery) {
        state.feedbackItems.filter { item ->
            val statusOk = !isAdmin || statusFilter == "all" || if (statusFilter == "unresolved")
                item.status in listOf("new", "in_review", "replied") else item.status == statusFilter
            statusOk && feedbackMatchesQuery(item, searchQuery, isAdmin = isAdmin)
        }
    }

    LaunchedEffect(focusId, state.feedbackItems, isAdmin) {
        val targetId = focusId ?: return@LaunchedEffect
        val targetIdx = state.feedbackItems.indexOfFirst { it.publicId == targetId || it.id.toString() == targetId }
        if (targetIdx >= 0) {
            if (isAdmin) statusFilter = "all"
            searchQuery = ""
            delay(180)
            // Fixed header items: send(0), activity-log(1), list-header(2).
            listState.animateScrollToItem(3 + targetIdx)
            delay(1600)
            model.clearFeedbackFocus()
        }
    }

    val cardBase = if (web.isLight) Color.Transparent else Color(8, 12, 24).copy(alpha = 0.95f)
    val cardBorder = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.08f) else Tw.white.copy(alpha = 0.08f)
    val topShape = RoundedCornerShape(topStart = 16.dp, topEnd = 16.dp)
    val bottomShape = RoundedCornerShape(bottomStart = 16.dp, bottomEnd = 16.dp)
    val showEmptyState = showSkeleton || (state.feedbackLoadFailed && state.feedbackItems.isEmpty()) || filteredItems.isEmpty()

    LazyColumn(
        state = listState,
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, end = 12.dp, top = 12.dp, bottom = 14.dp),
    ) {
        item(key = "fb-send") {
            Box(Modifier.padding(bottom = 10.dp)) {
                WebSettingsCard(title = null, compact = true) {
                    Row(Modifier.padding(bottom = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                        FaIcon(R.drawable.fa_solid_bug, null, size = 12.dp, tint = web.theme300, modifier = Modifier.padding(end = 8.dp))
                        Text("フィードバック送信", color = web.theme300, fontSize = 13.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.26.sp)
                    }
                    FeedbackSubmitCardBody(state, model, notify, pickImages)
                }
            }
        }
        item(key = "fb-activity-log") {
            Box(Modifier.padding(bottom = 10.dp)) {
                WebSettingsCard(title = null, compact = true) {
                    Row(Modifier.padding(bottom = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                        FaIcon(R.drawable.fa_solid_file_lines, null, size = 12.dp, tint = web.theme300, modifier = Modifier.padding(end = 8.dp))
                        Text("ログの収集を強化", color = web.theme300, fontSize = 13.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.26.sp)
                    }
                    FeedbackActivityLogCardBody(state, form)
                }
            }
        }
        item(key = if (isAdmin) "fb-admin-header" else "fb-mine-header") {
            Column(
                Modifier.fillMaxWidth()
                    .clip(topShape)
                    .background(cardBase)
                    .drawBehind {
                        drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, 0f), androidx.compose.ui.geometry.Offset(size.width, 0f), 1.dp.toPx())
                        drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, 0f), androidx.compose.ui.geometry.Offset(0f, size.height), 1.dp.toPx())
                        drawLine(cardBorder, androidx.compose.ui.geometry.Offset(size.width, 0f), androidx.compose.ui.geometry.Offset(size.width, size.height), 1.dp.toPx())
                    }
                    .padding(start = 18.dp, end = 18.dp, top = 16.dp, bottom = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    if (isAdmin) "管理者: すべてのフィードバック" else "あなたのフィードバック",
                    color = web.theme300,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.26.sp,
                )
                if (isAdmin) {
                    Text("状態で絞り込み", fontSize = 12.sp, color = web.text)
                    SettingsSelect(statusFilter, webOptions("all" to "すべて", "unresolved" to "未解決") + FEEDBACK_STATUS_OPTIONS, { statusFilter = it })
                }
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        SettingsTextField(searchQuery, { searchQuery = it }, Modifier.weight(1f), placeholder = FEEDBACK_SEARCH_PLACEHOLDER, fontSize = 12.sp)
                        SettingsSmallButton(
                            "チャットで要約",
                            { model.prepareFeedbackSummaryInChat(filteredItems, isAdmin = isAdmin, onPrepared = onDismiss) },
                            tone = SettingsButtonTone.Blue,
                            enabled = !state.feedbackBusy && !showSkeleton && filteredItems.isNotEmpty(),
                            icon = R.drawable.fa_solid_comments,
                        )
                    }
                    SettingsDesc(FEEDBACK_SUMMARY_DESCRIPTION)
                }
            }
        }
        if (showEmptyState) {
            item(key = if (isAdmin) "fb-admin-state" else "fb-mine-state") {
                Column(
                    Modifier.fillMaxWidth()
                        .clip(bottomShape)
                        .background(cardBase)
                        .drawBehind {
                            drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, 0f), androidx.compose.ui.geometry.Offset(0f, size.height), 1.dp.toPx())
                            drawLine(cardBorder, androidx.compose.ui.geometry.Offset(size.width, 0f), androidx.compose.ui.geometry.Offset(size.width, size.height), 1.dp.toPx())
                            drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, size.height), androidx.compose.ui.geometry.Offset(size.width, size.height), 1.dp.toPx())
                        }
                        .padding(start = 18.dp, end = 18.dp, bottom = 16.dp),
                ) {
                    when {
                        showSkeleton -> FeedbackSkeletonList(admin = isAdmin)
                        state.feedbackLoadFailed && state.feedbackItems.isEmpty() -> FeedbackLoadErrorBox(onRetry = model::loadFeedback)
                        else -> SettingsDesc("該当するフィードバックはありません。")
                    }
                }
            }
        } else {
            itemsIndexed(
                items = filteredItems,
                key = { _, item -> if (isAdmin) "admin-${item.id}" else "mine-${item.id}" },
            ) { index, item ->
                val isLast = index == filteredItems.lastIndex
                val focused = focusId != null && (item.publicId == focusId || item.id.toString() == focusId)
                Box(
                    Modifier.fillMaxWidth()
                        .then(if (isLast) Modifier.clip(bottomShape) else Modifier)
                        .background(cardBase)
                        .drawBehind {
                            drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, 0f), androidx.compose.ui.geometry.Offset(0f, size.height), 1.dp.toPx())
                            drawLine(cardBorder, androidx.compose.ui.geometry.Offset(size.width, 0f), androidx.compose.ui.geometry.Offset(size.width, size.height), 1.dp.toPx())
                            if (isLast) {
                                drawLine(cardBorder, androidx.compose.ui.geometry.Offset(0f, size.height), androidx.compose.ui.geometry.Offset(size.width, size.height), 1.dp.toPx())
                            }
                        }
                        .padding(start = 18.dp, end = 18.dp, bottom = if (isLast) 16.dp else 12.dp),
                ) {
                    if (isAdmin) {
                        AdminFeedbackRow(
                            item = item,
                            enabled = !state.feedbackBusy,
                            notify = notify,
                            onSave = { status -> model.updateFeedback(item, status) },
                            onReply = { message, withLogs, images, withChat -> model.replyFeedback(item, message, withLogs, images, withChat) },
                            serverLogs = state.preferences?.enableServerDiagnosticLog == true,
                            chatAvailable = state.selected != null,
                            onDelete = { deleting = item },
                            focused = focused,
                            onPickImages = pickImages,
                        )
                    } else {
                        UserFeedbackRow(
                            item = item,
                            enabled = !state.feedbackBusy,
                            notify = notify,
                            onReply = { message, withLogs, images, withChat -> model.replyFeedback(item, message, withLogs, images, withChat) },
                            serverLogs = state.preferences?.enableServerDiagnosticLog == true,
                            chatAvailable = state.selected != null,
                            onDelete = { deleting = item },
                            focused = focused,
                            onPickImages = pickImages,
                        )
                    }
                }
            }
        }
    }

    deleting?.let { item ->
        BrowserConfirmDialog(FEEDBACK_DELETE_CONFIRM) { ok ->
            deleting = null
            if (ok) model.deleteFeedback(item)
        }
    }
}

@Composable
private fun FeedbackSubmitCardBody(
    state: ChatState,
    model: ChatViewModel,
    notify: (String) -> Unit,
    onPickImages: ((List<Uri>, (List<Uri>) -> Unit) -> Unit)? = null,
) {
    val web = LocalWebPalette.current
    val context = LocalContext.current
    val isAdmin = state.feedbackAdmin || state.preferences?.isAdmin == true
    var title by remember { mutableStateOf("") }
    var message by remember { mutableStateOf("") }
    var attachChat by remember { mutableStateOf(false) }
    var attachLogs by remember { mutableStateOf(true) }
    var images by remember { mutableStateOf<List<Uri>>(emptyList()) }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        SettingsTextField(title, { title = it.take(200) }, Modifier.fillMaxWidth(), placeholder = "タイトル (任意)")
        FeedbackPasteTextField(
            message,
            { message = it },
            onPasteUris = { uris -> images = appendFeedbackImages(context, images, uris, notify, allowAnyFile = isAdmin) },
            modifier = Modifier.fillMaxWidth(),
            placeholder = "バグ報告・要望などを入力してください",
            minHeight = 112.dp,
        )
        Column {
            SettingsCheck(FEEDBACK_LOGS_LABEL, attachLogs, { attachLogs = it }, boxSize = 14.dp, labelColor = web.text)
            SettingsDesc(FEEDBACK_LOGS_DESCRIPTION, Modifier.padding(start = 22.dp, top = 4.dp))
        }
        Column {
            SettingsCheck(FEEDBACK_CHAT_COPY_LABEL, attachChat, { attachChat = it }, boxSize = 14.dp, labelColor = web.text)
            SettingsDesc(FEEDBACK_CHAT_COPY_DESCRIPTION, Modifier.padding(start = 22.dp, top = 4.dp))
        }
        FeedbackImagesField(images, notify, onPickImages, allowAnyFile = isAdmin) { images = it }
        SettingsSmallButton("送信", {
            val chatId = state.selected?.id
            when {
                message.isBlank() -> notify("フィードバック内容を入力してください")
                attachChat && chatId == null -> notify("コピーを送信するチャットが開かれていません")
                else -> {
                    model.submitFeedback(title.trim(), message.trim(), if (attachChat) chatId else null, images, attachLogs) {
                        title = ""; message = ""; attachChat = false; attachLogs = true; images = emptyList()
                    }
                }
            }
        }, tone = SettingsButtonTone.Blue, enabled = !state.feedbackBusy, fill = true)
    }
}

@Composable
private fun FeedbackActivityLogCardBody(state: ChatState, form: SettingsForm) {
    val log = rememberActivityLogInfo()
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        SettingsSwitchRow("操作ログを記録する", ACTIVITY_LOG_DESCRIPTION, log.enabled, { log.setEnabled(it) }, accent = Tw.amber600)
        if (!state.localProfile) SettingsSwitchRow("サーバー調査ログを記録する", "このアカウントのサーバー処理の段階・結果を記録します。同じアカウントのWeb版・Android版で共通です。保存期間は設定した時間で、ログを添付したフィードバック・返信には調査用のコピーを残します。変更は「保存」で反映します。", form.serverDiagnosticLog, { form.serverDiagnosticLog = it }, accent = Tw.amber600)
        var localHours by remember { mutableStateOf(ActivityLog.retentionHours.toString()) }
        var localHoursFocused by remember { mutableStateOf(false) }
        SettingsFieldLabel("操作ログの保存時間（時間）")
        SettingsTextField(localHours, { localHours = it }, Modifier.fillMaxWidth().onFocusChanged { focus ->
            if (localHoursFocused && !focus.isFocused) {
                localHours.toIntOrNull()?.takeIf { it in 1..8760 }?.let { ActivityLog.setRetentionHours(it) }
            }
            localHoursFocused = focus.isFocused
        }, number = true)
        if (localHours.toIntOrNull()?.let { it in 1..8760 } != true) SettingsDesc("1〜8760時間の整数で指定してください。")
        if (!state.localProfile) {
            SettingsFieldLabel("サーバー調査ログの保存時間（時間）")
            SettingsTextField(form.serverDiagnosticLogRetentionHours, { form.serverDiagnosticLogRetentionHours = it }, Modifier.fillMaxWidth(), number = true)
            if (form.serverDiagnosticLogRetentionHours.toIntOrNull()?.let { it in 1..8760 } != true) SettingsDesc("1〜8760時間の整数で指定してください。")
        }
        SettingsDesc("1〜8760時間の整数で指定できます。操作ログはこの端末に即時反映し、サーバー調査ログは「保存」で反映します。時間を延ばしても削除済みのログは復元されません。")
        SettingsDesc(if (log.enabled) "記録中です。フィードバック・返信でログの添付を選択した場合に送信します。（${log.usage}）" else "記録していません。")
    }
}

@Composable
private fun UserFeedbackRow(
    item: FeedbackItem,
    enabled: Boolean,
    notify: (String) -> Unit,
    onReply: (String, Boolean, List<Uri>, Boolean) -> Unit,
    serverLogs: Boolean = false,
    chatAvailable: Boolean = true,
    onDelete: () -> Unit,
    focused: Boolean = false,
    modifier: Modifier = Modifier,
    onPickImages: ((List<Uri>, (List<Uri>) -> Unit) -> Unit)? = null,
) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    Column(
        modifier.fillMaxWidth().clip(shape).background(web.twBg(Tw.gray800).copy(alpha = 0.5f))
            .border(if (focused) 2.dp else 1.dp, if (focused) Tw.amber400 else web.twBorder(Tw.gray700), shape).padding(8.dp),
    ) {
        if (item.publicId.isBlank()) Text(item.createdAt, fontSize = 11.sp, color = Tw.gray400)
        else FeedbackIdLine(item.publicId, " / ${item.createdAt}", notify)
        Text(item.title.ifBlank { "No Title" }, fontSize = 14.sp, fontWeight = FontWeight.Bold, color = web.text)
        Text(item.message, fontSize = 14.sp, color = web.text)
        Text("Status: ${if (item.status == "resolved_unreleased") "resolved（non-released）" else item.status}", fontSize = 11.sp, color = Tw.gray400, modifier = Modifier.padding(top = 4.dp))
        if (item.imageCount > 0) Text("添付画像: ${item.imageCount}枚", fontSize = 11.sp, color = Tw.gray400, modifier = Modifier.padding(top = 4.dp))
        FeedbackReplies(item, admin = false)
        FeedbackReplyForm(enabled, notify, serverLogs, chatAvailable, onPickImages, onReply)
        SettingsSmallButton("削除", onDelete, modifier = Modifier.padding(top = 8.dp),
            tone = SettingsButtonTone.Red, fontSize = 10.sp, enabled = enabled)
    }
}

@OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)
internal fun feedbackCards(state: ChatState, model: ChatViewModel, notify: (String) -> Unit, form: SettingsForm, onDismiss: () -> Unit = {}): List<SettingsCardSpec> {
    val isAdmin = state.feedbackAdmin || state.preferences?.isAdmin == true
    return listOfNotNull(
    SettingsCardSpec(SettingsTab.Feedback, "send", "フィードバック送信",
        "フィードバック送信 タイトル (任意) バグ報告・要望などを入力してください $FEEDBACK_LOGS_LABEL $FEEDBACK_LOGS_DESCRIPTION $FEEDBACK_CHAT_COPY_LABEL $FEEDBACK_CHAT_COPY_DESCRIPTION 画像を添付 $FEEDBACK_IMAGES_NOTE 送信",
        titleIcon = R.drawable.fa_solid_bug) {
        FeedbackSubmitCardBody(state, model, notify)
    },
    SettingsCardSpec(SettingsTab.Feedback, "activity-log", "ログの収集を強化",
        "ログの収集を強化 操作ログを記録する $ACTIVITY_LOG_DESCRIPTION", titleIcon = R.drawable.fa_solid_file_lines) {
        FeedbackActivityLogCardBody(state, form)
    },
    SettingsCardSpec(SettingsTab.Feedback, "mine", "あなたのフィードバック", "あなたのフィードバック 検索 チャットで要約 返信内容 画像を添付 $FEEDBACK_REPLY_LOGS_LABEL 返信 削除") {
        // Rendered via FeedbackTabContent (LazyColumn) in SettingsDialog.
    },
    if (!isAdmin) null else SettingsCardSpec(SettingsTab.Feedback, "admin", "管理者: すべてのフィードバック",
        "管理者: すべてのフィードバック 検索 チャットで要約 状態を保存 返信内容 画像を添付 $FEEDBACK_REPLY_LOGS_LABEL 返信 削除") {
        // Rendered via FeedbackTabContent (LazyColumn) in SettingsDialog.
    },
    )
}

/** Web `feedbackRepliesHtml`: the replies of a feedback, oldest first; [admin] shows who answered and the logs. */
@Composable
private fun FeedbackReplies(item: FeedbackItem, admin: Boolean) {
    if (item.replies.isEmpty()) return
    val web = LocalWebPalette.current
    Row(Modifier.fillMaxWidth().padding(top = 8.dp).height(IntrinsicSize.Min)) {
        Box(Modifier.width(2.dp).fillMaxHeight().background(web.twBorder(Tw.gray700)))
        Column(Modifier.padding(start = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            item.replies.forEach { reply ->
                val who = when {
                    reply.role == "admin" -> if (admin && reply.author.isNotBlank()) "管理者 (${reply.author})" else "管理者"
                    admin -> "送信者"
                    else -> "あなた"
                }
                Column {
                    Text("$who / ${reply.createdAt}", fontSize = 11.sp, color = Tw.gray400)
                    Text(reply.message, fontSize = 14.sp, color = if (reply.role == "admin") Tw.green300 else web.twText(Tw.gray200))
                    if (admin) {
                        if (reply.logFile.isNotBlank()) Text("操作ログ: ${reply.logFile}", fontSize = 11.sp, color = Tw.amber300)
                        if (reply.chatFile.isNotBlank()) Text("チャットのコピー: ${reply.chatFile}", fontSize = 11.sp, color = Tw.amber300)
                        if (reply.imageDir.isNotBlank()) Text("添付画像（${reply.imageCount}枚）: ${reply.imageDir}", fontSize = 11.sp, color = Tw.amber300)
                    } else if (reply.imageCount > 0) Text("添付画像: ${reply.imageCount}枚", fontSize = 11.sp, color = Tw.gray400)
                }
            }
        }
    }
}

/** Web `createFbImagePicker`: 画像を添付 (or ファイルを添付 for admins), the note and the thumbnails/chips; the server checks again. */
@Composable
private fun FeedbackImagesField(
    images: List<Uri>,
    notify: (String) -> Unit,
    onPickImages: ((List<Uri>, (List<Uri>) -> Unit) -> Unit)? = null,
    allowAnyFile: Boolean = false,
    onChange: (List<Uri>) -> Unit,
) {
    val current by rememberUpdatedState(images)
    val change by rememberUpdatedState(onChange)
    val picker = if (onPickImages != null) onPickImages else rememberFeedbackImagePicker(notify, allowAnyFile = allowAnyFile)
    val launchPick: () -> Unit = { picker(current, change) }
    Column {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsSmallButton(
                if (allowAnyFile) "ファイルを添付" else "画像を添付",
                launchPick,
                icon = if (allowAnyFile) R.drawable.fa_solid_paperclip else R.drawable.fa_solid_image,
            )
            SettingsDesc(if (allowAnyFile) FEEDBACK_ADMIN_FILES_NOTE else FEEDBACK_IMAGES_NOTE, Modifier.weight(1f))
        }
        if (images.isNotEmpty()) Row(Modifier.padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            images.forEach { uri -> FeedbackImageThumb(uri) { change(current - uri) } }
        }
    }
}

/** Web `feedbackReplyFormHtml`: the reply box under the history; each 返信 adds to it. The log box needs ログの収集を強化. */
@Composable
private fun FeedbackReplyForm(
    enabled: Boolean,
    notify: (String) -> Unit,
    serverLogs: Boolean = false,
    chatAvailable: Boolean = true,
    onPickImages: ((List<Uri>, (List<Uri>) -> Unit) -> Unit)? = null,
    allowAnyFile: Boolean = false,
    onSend: (String, Boolean, List<Uri>, Boolean) -> Unit,
) {
    val web = LocalWebPalette.current
    val context = LocalContext.current
    var message by remember { mutableStateOf("") }
    var withLogs by remember { mutableStateOf(false) }
    var withChat by remember { mutableStateOf(false) }
    var images by remember { mutableStateOf<List<Uri>>(emptyList()) }
    val logsOn = ActivityLog.enabled || serverLogs
    Column(Modifier.fillMaxWidth().padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        FeedbackPasteTextField(
            message,
            { message = it },
            onPasteUris = { uris -> images = appendFeedbackImages(context, images, uris, notify, allowAnyFile = allowAnyFile) },
            modifier = Modifier.fillMaxWidth(),
            placeholder = "返信内容",
            minHeight = 48.dp,
            fontSize = 12.sp,
        )
        FeedbackImagesField(images, notify, onPickImages, allowAnyFile = allowAnyFile) { images = it }
        Column {
            SettingsCheck(FEEDBACK_REPLY_LOGS_LABEL, withLogs && logsOn, { withLogs = it }, enabled = logsOn, boxSize = 14.dp, labelColor = web.text)
            SettingsDesc(if (logsOn) FEEDBACK_REPLY_LOGS_ON else FEEDBACK_REPLY_LOGS_OFF, Modifier.padding(start = 22.dp, top = 4.dp))
        }
        Column {
            SettingsCheck(FEEDBACK_CHAT_COPY_LABEL, withChat, { withChat = it }, boxSize = 14.dp, labelColor = web.text)
            SettingsDesc(FEEDBACK_CHAT_COPY_DESCRIPTION, Modifier.padding(start = 22.dp, top = 4.dp))
        }
        SettingsSmallButton("返信", {
            if (message.isBlank()) notify("返信内容を入力してください")
            else if (withChat && !chatAvailable) notify("コピーを送信するチャットが開かれていません")
            else { onSend(message.trim(), withLogs && logsOn, images, withChat); message = ""; withLogs = false; withChat = false; images = emptyList() }
        }, tone = SettingsButtonTone.Blue, enabled = enabled)
    }
}

/** Web `#fb-admin-list` item: who sent it, the saved files, the status, 状態を保存, 削除, the replies and the reply box. */
@Composable
private fun AdminFeedbackRow(
    item: FeedbackItem, enabled: Boolean, notify: (String) -> Unit, onSave: (String) -> Unit,
    onReply: (String, Boolean, List<Uri>, Boolean) -> Unit, serverLogs: Boolean = false, chatAvailable: Boolean = true, onDelete: () -> Unit,
    focused: Boolean = false, modifier: Modifier = Modifier,
    onPickImages: ((List<Uri>, (List<Uri>) -> Unit) -> Unit)? = null,
) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    var status by remember(item.status) { mutableStateOf(item.status.ifBlank { "new" }) }
    val sender = if (item.agentName.isNotBlank()) "agent:${item.agentName}" else "user:${item.userId ?: ""}"
    val handled = if (item.handledBy.isNotBlank()) " / 対応: ${item.handledBy}" else ""
    val files = listOfNotNull(
        item.logFile.takeIf { it.isNotBlank() }?.let { "操作ログ: $it" },
        item.chatFile.takeIf { it.isNotBlank() }?.let { "チャットのコピー: $it" },
        item.imageDir.takeIf { it.isNotBlank() }?.let { "添付画像（${item.imageCount}枚）: $it" },
    )
    Column(
        modifier.fillMaxWidth().clip(shape).background(web.twBg(Tw.gray800).copy(alpha = 0.5f))
            .border(if (focused) 2.dp else 1.dp, if (focused) Tw.amber400 else web.twBorder(Tw.gray700), shape).padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        FeedbackIdLine(item.publicId, " / $sender / ${item.createdAt}$handled", notify)
        Text(item.title.ifBlank { "No Title" }, fontSize = 14.sp, fontWeight = FontWeight.Bold, color = web.text)
        Text(item.message, fontSize = 14.sp, color = web.text)
        files.forEach { Text(it, fontSize = 11.sp, color = Tw.amber300) }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsSelect(status, FEEDBACK_STATUS_OPTIONS, { status = it }, fillWidth = false, fontSize = 12.sp)
            SettingsSmallButton("状態を保存", { onSave(status) }, tone = SettingsButtonTone.Blue, enabled = enabled)
            SettingsSmallButton("削除", onDelete, tone = SettingsButtonTone.Red, enabled = enabled)
        }
        FeedbackReplies(item, admin = true)
        FeedbackReplyForm(enabled, notify, serverLogs, chatAvailable, onPickImages, allowAnyFile = true, onSend = onReply)
    }
}

/** Web `loadFeedback`: tapping the ID copies it to the clipboard and shows a toast. */
@Composable
private fun FeedbackIdLine(id: String, rest: String, notify: (String) -> Unit) {
    val clipboard = LocalClipboardManager.current
    val copyable = id.isNotBlank()
    SelectionContainer {
        FlowRow(
            horizontalArrangement = Arrangement.Start,
            verticalArrangement = Arrangement.Center,
        ) {
            Text("ID: ", fontSize = 11.sp, color = Tw.gray400)
            if (copyable) {
                val copyText = "ID: $id"
                Text(
                    id,
                    fontSize = 11.sp,
                    color = Tw.gray400,
                    fontFamily = FontFamily.Monospace,
                    textDecoration = TextDecoration.Underline,
                    modifier = Modifier.clickable {
                        clipboard.setText(AnnotatedString(copyText))
                        notify("コピーしました: $copyText")
                    },
                )
            }
            Text(rest, fontSize = 11.sp, color = Tw.gray400)
        }
    }
}

/** Web `.fb-skeleton-item`: shimmer skeleton cards shown while the feedback list loads. */
@Composable
private fun FeedbackSkeletonList(admin: Boolean, count: Int = 3) {
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    val shift = if (reduce) -1f else rememberInfiniteTransition(label = "feedback skeleton shimmer").animateFloat(
        initialValue = -1f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(1500, easing = LinearEasing), RepeatMode.Restart),
        label = "feedback skeleton shimmer x",
    ).value
    val shine = web.theme.rgb(if (web.isLight) 0.20f else 0.28f)
    val baseFill = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.08f) else Color(148, 163, 184).copy(alpha = 0.14f)
    val cardBg = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.03f) else web.twBg(Tw.gray800).copy(alpha = 0.5f)
    val cardBorder = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.12f) else web.twBorder(Tw.gray700)
    val shimmer = Modifier.drawBehind {
        if (!reduce) {
            val w = size.width
            drawRect(Brush.horizontalGradient(listOf(Color.Transparent, shine, Color.Transparent), startX = shift * w, endX = shift * w + w))
        }
    }
    val shape = RoundedCornerShape(4.dp)
    val metaWidths = listOf(0.52f, 0.46f, 0.58f)
    val titleWidths = listOf(0.68f, 0.60f, 0.74f)
    val body1Widths = listOf(0.96f, 0.92f, 0.98f)
    val body2Widths = listOf(0.74f, 0.64f, 0.80f)
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        repeat(count) { idx ->
            Column(
                Modifier
                    .fillMaxWidth()
                    .clip(shape)
                    .background(cardBg)
                    .border(1.dp, cardBorder, shape)
                    .padding(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Box(Modifier.fillMaxWidth(metaWidths[idx % metaWidths.size]).height(10.dp).clip(CircleShape).background(baseFill).then(shimmer))
                Box(Modifier.fillMaxWidth(titleWidths[idx % titleWidths.size]).height(14.dp).clip(CircleShape).background(baseFill).then(shimmer))
                Box(Modifier.fillMaxWidth(body1Widths[idx % body1Widths.size]).height(12.dp).clip(CircleShape).background(baseFill).then(shimmer))
                Box(Modifier.fillMaxWidth(body2Widths[idx % body2Widths.size]).height(12.dp).clip(CircleShape).background(baseFill).then(shimmer))
                if (admin) {
                    Row(
                        Modifier.padding(top = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Box(Modifier.width(96.dp).height(24.dp).clip(shape).background(baseFill).then(shimmer))
                        Box(Modifier.width(72.dp).height(24.dp).clip(shape).background(baseFill).then(shimmer))
                        Box(Modifier.width(48.dp).height(24.dp).clip(shape).background(baseFill).then(shimmer))
                    }
                } else {
                    Box(Modifier.fillMaxWidth(0.28f).height(10.dp).clip(CircleShape).background(baseFill).then(shimmer))
                }
            }
        }
    }
}

/** Web `renderFeedbackLoadError`: error row with a retry button when the initial feedback load fails. */
@Composable
private fun FeedbackLoadErrorBox(onRetry: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    Row(
        Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(web.twBg(Tw.gray800).copy(alpha = 0.5f))
            .border(1.dp, web.twBorder(Tw.gray700), shape)
            .padding(8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text("フィードバック一覧の読み込みに失敗しました。", fontSize = 12.sp, color = web.text, modifier = Modifier.weight(1f))
        SettingsSmallButton("再読み込み", onRetry, tone = SettingsButtonTone.Gray, fontSize = 11.sp)
    }
}
