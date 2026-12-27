package com.minashin1120.aiplayground.ui

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.media.MediaPlayer
import android.os.ParcelFileDescriptor
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.MediaController
import android.widget.VideoView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.ContentTransform
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.AttachmentKind
import com.minashin1120.aiplayground.data.attachmentKind
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.charset.Charset

internal data class FileViewRequest(
    val reference: String,
    val displayName: String = "",
    val ext: String = "",
    val mime: String = "",
    /** Web `openImageViewer`: the chat's images the viewer steps through ("n / total"). */
    val gallery: List<String> = emptyList(),
    val editAttachment: Boolean = false,
)

/** What the Web image viewer toolbar does with the shown image. */
internal class ImageViewerActions(
    val onDownload: (String) -> Unit = {},
    val onCopyUrl: (String) -> Unit = {},
    /** Returns whether the image was added (the viewer then closes, as on Web). */
    val onReuse: (String) -> Boolean = { false },
    val onEdit: ((String) -> Unit)? = null,
    val onDenoise: ((String) -> Unit)? = null,
    val onDelete: ((String) -> Unit)? = null,
)

internal fun fileViewerTitle(reference: String, displayName: String = ""): String {
    val named = displayName.trim()
    if (named.isNotBlank()) return named
    val fromPath = reference.substringBefore('?').substringAfterLast('/').trim()
    return fromPath.ifBlank { "ファイル" }
}

internal fun fileViewerKind(request: FileViewRequest): AttachmentKind {
    val title = fileViewerTitle(request.reference, request.displayName)
    val hinted = if (title.substringAfterLast('.', "").isBlank() && request.ext.isNotBlank()) {
        "$title.${request.ext.trim().trimStart('.')}"
    } else title
    return attachmentKind(hinted.ifBlank { request.reference }, request.mime)
}

/** Returns UTF-8/UTF-16 text, or null when the bytes look binary. */
internal fun decodePreviewText(bytes: ByteArray): String? {
    if (bytes.isEmpty()) return ""
    var offset = 0
    var charset: Charset = Charsets.UTF_8
    if (bytes.size >= 3 && bytes[0] == 0xEF.toByte() && bytes[1] == 0xBB.toByte() && bytes[2] == 0xBF.toByte()) {
        offset = 3
    } else if (bytes.size >= 2 && bytes[0] == 0xFF.toByte() && bytes[1] == 0xFE.toByte()) {
        offset = 2
        charset = Charsets.UTF_16LE
    } else if (bytes.size >= 2 && bytes[0] == 0xFE.toByte() && bytes[1] == 0xFF.toByte()) {
        offset = 2
        charset = Charsets.UTF_16BE
    }
    val text = String(bytes, offset, bytes.size - offset, charset)
    val sample = text.take(4096)
    if (sample.indexOf('\u0000') >= 0) return null
    if (sample.isNotEmpty()) {
        val replacement = sample.count { it == '\uFFFD' }
        if (replacement * 10 > sample.length) return null
    }
    return text
}

@Composable
internal fun FileViewerDialog(
    request: FileViewRequest,
    loader: FileBytesLoader,
    download: suspend (String) -> Pair<File, String>,
    onDismiss: () -> Unit,
    onOpenExternal: (String) -> Unit,
    imageActions: ImageViewerActions = ImageViewerActions(),
) {
    val title = fileViewerTitle(request.reference, request.displayName)
    val kind = fileViewerKind(request)
    val officeFormat = officeDocumentFormat(title, request.ext, request.mime)
    val mhtmlFile = isMhtmlFile(title, request.ext, request.mime)
    if (kind == AttachmentKind.IMAGE) {
        ImageViewer(request, loader, onDismiss, imageActions)
        return
    }
    // Web `#file-viewer`: a dark panel with the file name and the round close button.
    val backdropBlur = LocalBackdropBlurEnabled.current
    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
    ) {
        WebModalWindow(if (backdropBlur) 20.dp else 0.dp)
        Box(
            Modifier.fillMaxSize().modalBackdropDismiss(enabled = true, onDismissRequest = onDismiss),
            contentAlignment = Alignment.Center,
        ) {
            WebModalScrim(androidx.compose.ui.graphics.Color(2, 6, 16).copy(alpha = 0.94f))
            ModalPanelMotion(
                fullScreen = false,
                onDismissRequest = onDismiss,
                modifier = Modifier.safeDrawingPadding(),
            ) {
                val web = LocalWebPalette.current
                val shape = RoundedCornerShape(16.dp)
                val screen = LocalConfiguration.current
                Column(
                    Modifier.width(minOf(screen.screenWidthDp.dp * 0.92f, 980.dp)).heightIn(max = screen.screenHeightDp.dp * 0.86f)
                        .modalPanelTaps()
                        .backdropGlassModalPanel(
                            web = web,
                            shape = shape,
                            cornerRadius = 16.dp,
                            fallbackColor = androidx.compose.ui.graphics.Color(10, 16, 30).copy(alpha = 0.92f),
                            fallbackBorder = web.line,
                            glassTint = androidx.compose.ui.graphics.Color(10, 16, 30).copy(alpha = 0.72f),
                        ),
                ) {
                    Row(
                        Modifier.fillMaxWidth()
                            .backdropGlassSurface(
                                web = web,
                                fallbackColor = androidx.compose.ui.graphics.Color.Transparent,
                                glassTint = androidx.compose.ui.graphics.Color(10, 16, 30).copy(alpha = 0.44f),
                                blurRadius = 18.dp,
                                useClipFallback = false,
                            )
                            .drawBehind {
                            drawRect(androidx.compose.ui.graphics.Color(148, 163, 184).copy(alpha = 0.12f),
                                Offset(0f, size.height - 1.dp.toPx()), androidx.compose.ui.geometry.Size(size.width, 1.dp.toPx()))
                        }.padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(title, fontSize = 12.sp, color = androidx.compose.ui.graphics.Color(0xFFE5E7EB), maxLines = 1,
                            overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                        Box(Modifier.size(32.dp).clip(CircleShape).background(androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.7f))
                            .border(1.dp, web.line, CircleShape)
                            .clickable(role = Role.Button, onClickLabel = "ダウンロード") { imageActions.onDownload(request.reference) },
                            contentAlignment = Alignment.Center) {
                            FaIcon(R.drawable.fa_solid_download, "ダウンロード", size = 12.dp, tint = androidx.compose.ui.graphics.Color(0xFFE5E7EB))
                        }
                        Box(Modifier.size(32.dp).clip(CircleShape).background(androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.7f))
                            .border(1.dp, web.line, CircleShape)
                            .clickable(role = Role.Button, onClickLabel = "外部アプリで開く") { onOpenExternal(request.reference) },
                            contentAlignment = Alignment.Center) {
                            FaIcon(R.drawable.fa_solid_up_right_from_square, "外部アプリで開く", size = 11.dp, tint = androidx.compose.ui.graphics.Color(0xFFE5E7EB))
                        }
                        Box(Modifier.size(32.dp).clip(CircleShape).background(androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.7f))
                            .border(1.dp, web.line, CircleShape).clickable(role = Role.Button, onClick = onDismiss),
                            contentAlignment = Alignment.Center) {
                            FaIcon(R.drawable.fa_solid_times, "close", size = 12.dp, tint = androidx.compose.ui.graphics.Color(0xFFE5E7EB))
                        }
                    }
                    Box(Modifier.weight(1f, fill = false).fillMaxWidth().padding(10.dp)) {
                        when {
                            officeFormat != null -> OfficeDocumentPreview(
                                reference = request.reference,
                                format = officeFormat,
                                loader = loader,
                                onDownload = { imageActions.onDownload(request.reference) },
                                onOpenExternal = { onOpenExternal(request.reference) },
                            )
                            mhtmlFile -> MhtmlPreview(
                                reference = request.reference,
                                loader = loader,
                                onDownload = { imageActions.onDownload(request.reference) },
                                onOpenExternal = { onOpenExternal(request.reference) },
                            )
                            kind == AttachmentKind.TEXT -> TextPreview(request.reference, loader)
                            kind == AttachmentKind.PDF -> DownloadedPreview(request.reference, download) { file, _ -> PdfPreview(file) }
                            kind == AttachmentKind.AUDIO -> DownloadedPreview(request.reference, download) { file, _ -> AudioPreview(file) }
                            kind == AttachmentKind.VIDEO -> DownloadedPreview(request.reference, download) { file, _ -> VideoPreview(file) }
                            else -> UnsupportedPreview(onDownload = { imageActions.onDownload(request.reference) },
                                onOpen = { onOpenExternal(request.reference) })
                        }
                    }
                }
            }
        }
    }
}

internal fun filePreviewContentTransform(reduce: Boolean): ContentTransform = if (reduce) {
    ContentTransform(
        targetContentEnter = EnterTransition.None,
        initialContentExit = ExitTransition.None,
        sizeTransform = SizeTransform(clip = true) { _, _ -> snap<IntSize>() },
    )
} else {
    ContentTransform(
        targetContentEnter = fadeIn(tween(PlaygroundMotion.MEDIUM, delayMillis = 40, easing = PlaygroundMotion.WebEaseOut)) +
            scaleIn(tween(PlaygroundMotion.LONG, easing = PlaygroundMotion.WebEaseOut), initialScale = 0.985f),
        initialContentExit = fadeOut(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.WebStandard)),
        sizeTransform = SizeTransform(clip = true) { _, _ ->
            tween<IntSize>(PlaygroundMotion.LONG, easing = PlaygroundMotion.WebEaseOut)
        },
    )
}

@Composable
internal fun <T : Any> FilePreviewContentTransition(
    targetState: T,
    contentKey: (T) -> Any = { it::class },
    modifier: Modifier = Modifier,
    content: @Composable (T) -> Unit,
) {
    val reduce = LocalReduceMotion.current
    AnimatedContent(
        targetState = targetState,
        modifier = modifier.fillMaxWidth(),
        transitionSpec = { filePreviewContentTransform(reduce) },
        contentAlignment = Alignment.TopCenter,
        label = "file preview content",
        contentKey = contentKey,
    ) { state ->
        content(state)
    }
}

private sealed interface TextPreviewState {
    data object Loading : TextPreviewState
    data object Failed : TextPreviewState
    data class Ready(val text: String) : TextPreviewState
}

@Composable
private fun TextPreview(reference: String, loader: FileBytesLoader) {
    var state by remember(reference) { mutableStateOf<TextPreviewState>(TextPreviewState.Loading) }
    LaunchedEffect(reference) {
        state = TextPreviewState.Loading
        val bytes = runCatching { loader(reference, false, 2L * 1024 * 1024) }.getOrNull()
        val decoded = bytes?.let { decodePreviewText(it) }
        state = if (decoded != null) TextPreviewState.Ready(decoded) else TextPreviewState.Failed
    }
    FilePreviewContentTransition(targetState = state) { current ->
        when (current) {
            TextPreviewState.Failed -> Text(
                "このファイルはテキストとして表示できません。外部アプリで開いてください。",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            TextPreviewState.Loading -> Box(
                Modifier.fillMaxWidth().heightIn(min = 180.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator()
            }
            is TextPreviewState.Ready -> SelectionContainer {
                Text(
                    current.text,
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
                )
            }
        }
    }
}

private sealed interface DownloadPreviewState {
    data object Loading : DownloadPreviewState
    data class Error(val message: String) : DownloadPreviewState
    data class Ready(val file: File, val mime: String) : DownloadPreviewState
}

@Composable
private fun DownloadedPreview(
    reference: String,
    download: suspend (String) -> Pair<File, String>,
    content: @Composable (File, String) -> Unit,
) {
    var state by remember(reference) { mutableStateOf<DownloadPreviewState>(DownloadPreviewState.Loading) }
    LaunchedEffect(reference) {
        state = DownloadPreviewState.Loading
        runCatching { download(reference) }
            .onSuccess { state = DownloadPreviewState.Ready(it.first, it.second) }
            .onFailure {
                state = DownloadPreviewState.Error(it.message?.ifBlank { null } ?: "ファイルを読み込めませんでした。")
            }
    }
    FilePreviewContentTransition(targetState = state) { current ->
        when (current) {
            is DownloadPreviewState.Error -> Text(
                current.message,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            DownloadPreviewState.Loading -> Box(
                Modifier.fillMaxWidth().heightIn(min = 180.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator()
            }
            is DownloadPreviewState.Ready -> content(current.file, current.mime)
        }
    }
}

private sealed interface PdfPreviewState {
    data object Loading : PdfPreviewState
    data class Error(val message: String) : PdfPreviewState
    data class Ready(val pages: List<Bitmap>, val truncated: Boolean) : PdfPreviewState
}

@Composable
private fun PdfPreview(file: File) {
    var pages by remember(file) { mutableStateOf<List<Bitmap>>(emptyList()) }
    var state by remember(file) { mutableStateOf<PdfPreviewState>(PdfPreviewState.Loading) }
    DisposableEffect(pages) {
        val held = pages
        onDispose { held.forEach { if (!it.isRecycled) it.recycle() } }
    }
    LaunchedEffect(file) {
        state = PdfPreviewState.Loading
        val rendered = withContext(Dispatchers.IO) {
            runCatching { renderPdfPages(file, 40) }.getOrElse { return@withContext null }
        }
        if (rendered == null) {
            state = PdfPreviewState.Error("PDFを表示できませんでした。外部アプリで開いてください。")
        } else {
            pages = rendered.first
            state = PdfPreviewState.Ready(rendered.first, rendered.second)
        }
    }
    FilePreviewContentTransition(targetState = state) { current ->
        when (current) {
            is PdfPreviewState.Error -> Text(
                current.message,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            PdfPreviewState.Loading -> Box(
                Modifier.fillMaxWidth().heightIn(min = 180.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator()
            }
            is PdfPreviewState.Ready -> LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (current.truncated) item(key = "truncated") {
                    Text(
                        "先頭40ページまで表示しています。続きは外部アプリで開けます。",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                items(current.pages.size, key = { "pdf-$it" }) { index ->
                    val page = current.pages[index]
                    if (!page.isRecycled) {
                        Image(
                            page.asImageBitmap(),
                            "ページ ${index + 1}",
                            modifier = Modifier.fillMaxWidth(),
                            contentScale = ContentScale.FillWidth,
                        )
                    }
                }
            }
        }
    }
}

private fun renderPdfPages(file: File, maxPages: Int): Pair<List<Bitmap>, Boolean> {
    val pfd = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    val renderer = PdfRenderer(pfd)
    try {
        val count = renderer.pageCount
        val limit = minOf(count, maxPages)
        val bitmaps = (0 until limit).map { index ->
            renderer.openPage(index).use { page ->
                val width = 1080
                val height = (page.height * (width.toFloat() / page.width.coerceAtLeast(1))).toInt().coerceAtLeast(1)
                Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { bitmap ->
                    bitmap.eraseColor(Color.WHITE)
                    page.render(bitmap, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                }
            }
        }
        return bitmaps to (count > maxPages)
    } finally {
        renderer.close()
        pfd.close()
    }
}

@Composable
private fun AudioPreview(file: File) {
    var playing by remember(file) { mutableStateOf(false) }
    var ready by remember(file) { mutableStateOf(false) }
    var durationMs by remember(file) { mutableIntStateOf(0) }
    var failed by remember(file) { mutableStateOf(false) }
    val player = remember(file) { MediaPlayer() }
    DisposableEffect(file) {
        player.setOnPreparedListener {
            durationMs = player.duration.coerceAtLeast(0)
            ready = true
        }
        player.setOnCompletionListener { playing = false }
        player.setOnErrorListener { _, _, _ -> failed = true; true }
        val started = runCatching {
            player.setDataSource(file.absolutePath)
            player.prepareAsync()
        }.isSuccess
        if (!started) failed = true
        onDispose {
            player.setOnPreparedListener(null)
            player.setOnCompletionListener(null)
            player.setOnErrorListener(null)
            runCatching { player.stop() }
            player.release()
        }
    }
    if (failed) {
        Text("音声を再生できませんでした。外部アプリで開いてください。",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        return
    }
    Column(
        Modifier.fillMaxWidth().padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("音声プレビュー", style = MaterialTheme.typography.titleMedium)
        if (durationMs > 0) {
            Text("${durationMs / 1000 / 60}:${"%02d".format((durationMs / 1000) % 60)}",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (!ready) CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
        else FilledIconButton(onClick = {
            if (player.isPlaying) {
                player.pause()
                playing = false
            } else {
                player.start()
                playing = true
            }
        }) {
            FaIcon(if (playing) R.drawable.fa_solid_pause else R.drawable.fa_solid_play, if (playing) "一時停止" else "再生", size = 16.dp)
        }
    }
}

@Composable
internal fun VideoPreview(file: File, autoPlay: Boolean = true) {
    AndroidView(
        factory = { context ->
            FrameLayout(context).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                val video = VideoView(context).apply {
                    setVideoPath(file.absolutePath)
                    setOnPreparedListener { if (autoPlay) start() }
                }
                addView(
                    video,
                    FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT,
                    ),
                )
                val controller = MediaController(context)
                controller.setAnchorView(this)
                video.setMediaController(controller)
            }
        },
        modifier = Modifier.fillMaxSize(),
        onRelease = { frame ->
            val video = frame.getChildAt(0) as? VideoView
            video?.stopPlayback()
        },
    )
}

/** Web `#file-viewer .fallback`: no preview, with ダウンロード and 新しいタブで開く. */
@Composable
internal fun UnsupportedPreview(onDownload: () -> Unit, onOpen: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Text("この形式はプレビューできません。", fontSize = 12.sp, color = androidx.compose.ui.graphics.Color(0xFFCBD5F5))
        Row(Modifier.padding(top = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf("ダウンロード" to onDownload, "新しいタブで開く" to onOpen).forEach { (label, action) ->
                val shape = RoundedCornerShape(4.dp)
                Text(label, fontSize = 12.sp, color = androidx.compose.ui.graphics.Color.White,
                    modifier = Modifier.clip(shape).background(Tw.gray800).border(1.dp, Tw.gray700, shape)
                        .clickable(role = Role.Button, onClick = action).padding(horizontal = 12.dp, vertical = 4.dp))
            }
        }
    }
}
