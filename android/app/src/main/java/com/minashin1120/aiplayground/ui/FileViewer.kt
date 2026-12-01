package com.minashin1120.aiplayground.ui

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.media.MediaPlayer
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.MediaController
import android.widget.VideoView
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.ContentTransform
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.PagerDefaults
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.AttachmentKind
import com.minashin1120.aiplayground.data.attachmentKind
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.abs
import kotlin.math.roundToInt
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
    if (kind == AttachmentKind.IMAGE) {
        ImageViewer(request, loader, onDismiss, imageActions)
        return
    }
    // Web `#file-viewer`: a dark panel with the file name and the round close button.
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        WebModalWindow(0.dp)
        Box(
            Modifier.fillMaxSize().modalBackdropDismiss(enabled = true, onDismissRequest = onDismiss),
            contentAlignment = Alignment.Center,
        ) {
            WebModalScrim(androidx.compose.ui.graphics.Color(2, 6, 16).copy(alpha = 0.94f))
            ModalPanelMotion(fullScreen = false, onDismissRequest = onDismiss) {
                val web = LocalWebPalette.current
                val shape = RoundedCornerShape(16.dp)
                val screen = LocalConfiguration.current
                Column(
                    Modifier.width(minOf(screen.screenWidthDp.dp * 0.92f, 980.dp)).heightIn(max = screen.screenHeightDp.dp * 0.86f)
                        .modalPanelTaps()
                        .clip(shape).background(androidx.compose.ui.graphics.Color(10, 16, 30).copy(alpha = 0.92f)).border(1.dp, web.line, shape),
                ) {
                    Row(
                        Modifier.fillMaxWidth().drawBehind {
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

internal data class ImageViewerTransition(
    val translationX: Float,
    val translationY: Float,
    val scale: Float,
    /** Fitted image rect in the stage's local coordinate system (before scale/translation). */
    val targetLeft: Float = 0f,
    val targetTop: Float = 0f,
    val targetWidth: Float = 0f,
    val targetHeight: Float = 0f,
    /** Per-side local inset clipped at progress == 0 so ContentScale.Crop origins match without a snap. */
    val clipInsetX: Float = 0f,
    val clipInsetY: Float = 0f,
    /** Per-corner radii (screen px) of the source frame at progress == 0. */
    val corners: ImageOriginCorners = ImageOriginCorners(),
)

internal fun ImageViewerTransition.clipRectAt(progress: Float): Rect? {
    if (clipInsetX <= 0.5f && clipInsetY <= 0.5f && !corners.hasAny) return null
    if (targetWidth <= 0f || targetHeight <= 0f) return null
    val t = 1f - progress.coerceIn(0f, 1f)
    val dx = clipInsetX * t
    val dy = clipInsetY * t
    val left = targetLeft + dx
    val top = targetTop + dy
    val right = (targetLeft + targetWidth - dx).coerceAtLeast(left + 1f)
    val bottom = (targetTop + targetHeight - dy).coerceAtLeast(top + 1f)
    return Rect(left, top, right, bottom)
}

internal fun ImageViewerTransition.clipRoundRectAt(progress: Float): RoundRect? {
    val rect = clipRectAt(progress) ?: return null
    val clamped = progress.coerceIn(0f, 1f)
    val t = 1f - clamped
    val currentScale = (scale + (1f - scale) * clamped).coerceAtLeast(0.05f)
    val tl = (corners.topLeft * t) / currentScale
    val tr = (corners.topRight * t) / currentScale
    val br = (corners.bottomRight * t) / currentScale
    val bl = (corners.bottomLeft * t) / currentScale
    return RoundRect(
        rect = rect,
        topLeft = CornerRadius(tl, tl),
        topRight = CornerRadius(tr, tr),
        bottomRight = CornerRadius(br, br),
        bottomLeft = CornerRadius(bl, bl),
    )
}

private const val IMAGE_VIEWER_CLOSE_DURATION_MS = 260
private const val IMAGE_VIEWER_MIN_CLOSE_DURATION_MS = 120
private const val IMAGE_VIEWER_PREDICTIVE_BACK_MAX_CLOSE = 0.45f

/**
 * Maps a system predictive-back gesture progress (0..1) to the viewer's open progress
 * (1..0.55) so the image shrinks partway back toward its origin while the user drags.
 */
internal fun imageViewerPredictiveBackProgress(backProgress: Float): Float =
    1f - IMAGE_VIEWER_PREDICTIVE_BACK_MAX_CLOSE * backProgress.coerceIn(0f, 1f)

/**
 * Duration for finishing the close animation from [currentProgress] to 0, shortened when a
 * predictive-back gesture has already moved the viewer partway closed.
 */
internal fun imageViewerCloseDurationMs(currentProgress: Float): Int =
    (IMAGE_VIEWER_CLOSE_DURATION_MS * currentProgress.coerceIn(0f, 1f))
        .roundToInt()
        .coerceIn(IMAGE_VIEWER_MIN_CLOSE_DURATION_MS, IMAGE_VIEWER_CLOSE_DURATION_MS)

/**
 * Computes the transform that aligns the viewer's fitted image with [sourceBoundsInStage] so the
 * image can expand from its on-screen origin when opening and return to it when closing.
 */
internal fun computeImageViewerTransition(
    sourceBoundsInStage: Rect?,
    stageSize: IntSize,
    imageSize: IntSize?,
    sourceCropped: Boolean = false,
    sourceCorners: ImageOriginCorners = ImageOriginCorners(),
): ImageViewerTransition? {
    if (sourceBoundsInStage == null) return null
    if (sourceBoundsInStage.width < 4f || sourceBoundsInStage.height < 4f) return null
    if (stageSize.width <= 0 || stageSize.height <= 0) return null
    if (sourceBoundsInStage.right <= 0f || sourceBoundsInStage.left >= stageSize.width.toFloat() ||
        sourceBoundsInStage.bottom <= 0f || sourceBoundsInStage.top >= stageSize.height.toFloat()
    ) return null
    val natW = imageSize?.width?.takeIf { it > 0 }?.toFloat() ?: sourceBoundsInStage.width
    val natH = imageSize?.height?.takeIf { it > 0 }?.toFloat() ?: sourceBoundsInStage.height
    val fit = minOf(stageSize.width / natW, stageSize.height / natH)
    val targetW = natW * fit
    val targetH = natH * fit
    if (targetW <= 0f || targetH <= 0f) return null
    val targetCenterX = stageSize.width / 2f
    val targetCenterY = stageSize.height / 2f
    val rx = sourceBoundsInStage.width / targetW
    val ry = sourceBoundsInStage.height / targetH
    val rawScale = if (sourceCropped) maxOf(rx, ry) else minOf(rx, ry)
    val scale = rawScale.coerceIn(0.05f, 2f)
    val clipInsetX = if (sourceCropped) ((targetW - sourceBoundsInStage.width / scale) / 2f).coerceAtLeast(0f) else 0f
    val clipInsetY = if (sourceCropped) ((targetH - sourceBoundsInStage.height / scale) / 2f).coerceAtLeast(0f) else 0f
    return ImageViewerTransition(
        translationX = sourceBoundsInStage.center.x - targetCenterX,
        translationY = sourceBoundsInStage.center.y - targetCenterY,
        scale = scale,
        targetLeft = targetCenterX - targetW / 2f,
        targetTop = targetCenterY - targetH / 2f,
        targetWidth = targetW,
        targetHeight = targetH,
        clipInsetX = clipInsetX,
        clipInsetY = clipInsetY,
        corners = sourceCorners,
    )
}

/**
 * Web `#image-viewer`: the image on a dark backdrop with pinch zoom, "n / total • name" at the top, the
 * previous / next buttons for the chat's other images and the Download / Copy URL / Reuse / Close toolbar.
 * A sideways swipe at 1× shows the neighbour image and moves to it past 22% of the width or with a flick.
 */
@Composable
private fun ImageViewer(request: FileViewRequest, loader: FileBytesLoader, onDismiss: () -> Unit, actions: ImageViewerActions) {
    val items = request.gallery.takeIf { request.reference in it } ?: listOf(request.reference)
    val pager = rememberPagerState(initialPage = items.indexOf(request.reference).coerceAtLeast(0)) { items.size }
    val index = pager.currentPage.coerceIn(items.indices)
    val current = items[index]
    val scope = rememberCoroutineScope()
    val reduceMotion = LocalReduceMotion.current
    val modalVisible = LocalModalVisible.current
    val initialOrigin = remember(request.reference) { ImageOriginRegistry.resolveOriginForOpen(request.reference) }
    val initialSourceScreenBounds = initialOrigin?.bounds
    val initialSourceInstanceId = initialOrigin?.instanceId
    val progress = remember(request.reference) { Animatable(if (reduceMotion) 1f else 0f) }
    var closing by remember(request.reference) { mutableStateOf(false) }
    var predictiveBackActive by remember(request.reference) { mutableStateOf(false) }
    var activeTransition by remember(request.reference) { mutableStateOf<ImageViewerTransition?>(null) }
    var stageOriginOnScreen by remember { mutableStateOf<Offset?>(null) }
    var stageSize by remember { mutableStateOf(IntSize.Zero) }
    val pageImageSizes = remember(request.reference) { mutableStateMapOf<String, IntSize>() }
    // Web: while zoomed, one finger pans the image instead of swiping.
    var zoomed by remember { mutableStateOf(false) }
    LaunchedEffect(pager.settledPage) { zoomed = false }
    // ログの収集を強化: when the viewer opened, what it showed, and how long each image took to arrive.
    var lastPage by remember(request.reference) { mutableIntStateOf(index) }
    LaunchedEffect(pager.currentPage) { lastPage = pager.currentPage }
    val openedAt = remember(request.reference) { SystemClock.elapsedRealtime() }
    val closeLogged = remember(request.reference) { mutableStateOf(false) }
    fun logClose(reason: String) {
        if (closeLogged.value) return
        closeLogged.value = true
        ActivityLog.log("ui.viewer", "state" to "close", "images" to items.size,
            "index" to (lastPage + 1), "ms" to (SystemClock.elapsedRealtime() - openedAt), "reason" to reason)
    }
    DisposableEffect(request.reference, current, reduceMotion) {
        if (!reduceMotion) {
            val targetInstanceId = if (current == request.reference) {
                initialSourceInstanceId ?: ImageOriginRegistry.resolveInstanceId(current)
            } else {
                ImageOriginRegistry.resolveInstanceId(current)
            }
            ImageOriginRegistry.setHidden(current, targetInstanceId)
        }
        onDispose { }
    }
    DisposableEffect(request.reference) {
        ActivityLog.log("ui.viewer", "state" to "open", "images" to items.size, "index" to (index + 1),
            "reference" to request.reference, "has_origin" to (initialSourceScreenBounds != null))
        onDispose {
            ImageOriginRegistry.clearHidden()
            logClose("dispose")
        }
    }
    fun resolveCloseTransition(): ImageViewerTransition? {
        val origin = stageOriginOnScreen
        val closeOrigin = ImageOriginRegistry.resolveOriginForClose(current, request.reference, initialOrigin)
        val closeInStage = if (origin != null && closeOrigin != null) {
            closeOrigin.bounds.translate(-origin.x, -origin.y)
        } else null
        return computeImageViewerTransition(
            closeInStage,
            stageSize,
            pageImageSizes[current],
            sourceCropped = closeOrigin?.crop == true,
            sourceCorners = closeOrigin?.corners ?: ImageOriginCorners(),
        )
    }
    LaunchedEffect(request.reference) {
        if (reduceMotion) return@LaunchedEffect
        val measured = withTimeoutOrNull(120L) {
            snapshotFlow { stageOriginOnScreen to stageSize }
                .first { (origin, size) -> origin != null && size.width > 0 && size.height > 0 }
        }
        if (closing || predictiveBackActive) return@LaunchedEffect
        if (measured != null) {
            val (origin, size) = measured
            val sourceInStage = origin?.let { o -> initialSourceScreenBounds?.translate(-o.x, -o.y) }
            activeTransition = computeImageViewerTransition(
                sourceInStage,
                size,
                pageImageSizes[request.reference],
                sourceCropped = initialOrigin?.crop == true,
                sourceCorners = initialOrigin?.corners ?: ImageOriginCorners(),
            )
            progress.animateTo(1f, tween(300, easing = PlaygroundMotion.WebEaseOut))
        } else {
            progress.animateTo(1f, tween(280, easing = PlaygroundMotion.WebEaseOut))
        }
    }
    fun dismissAnimated(immediate: Boolean = false) {
        if (closing) return
        closing = true
        predictiveBackActive = false
        logClose("dismiss")
        if (immediate || reduceMotion) {
            onDismiss()
            return
        }
        activeTransition = resolveCloseTransition()
        val durationMs = imageViewerCloseDurationMs(progress.value)
        scope.launch {
            try {
                progress.animateTo(0f, tween(durationMs, easing = PlaygroundMotion.WebEaseOut))
                // Reveal the source image underneath while the landed viewer image still covers it,
                // then wait two frames so the host window has drawn it before removing the dialog.
                ImageOriginRegistry.clearHidden()
                withFrameNanos { }
                withFrameNanos { }
            } finally {
                ImageOriginRegistry.clearHidden()
                onDismiss()
            }
        }
    }
    val dismissOnce: () -> Unit = { dismissAnimated(immediate = false) }
    val glass = androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.45f)
    val edge = androidx.compose.ui.graphics.Color.White.copy(alpha = 0.18f)
    Dialog(onDismissRequest = dismissOnce, properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        WebModalWindow(0.dp)
        val dialogWindowView = LocalView.current
        DisposableEffect(dialogWindowView) {
            (dialogWindowView.parent as? DialogWindowProvider)?.window?.setWindowAnimations(0)
            onDispose { }
        }
        PredictiveBackHandler(enabled = modalVisible && !closing) { events ->
            var started = false
            try {
                events.collect { event ->
                    if (reduceMotion) return@collect
                    if (!started) {
                        started = true
                        predictiveBackActive = true
                        activeTransition = resolveCloseTransition()
                    }
                    progress.snapTo(imageViewerPredictiveBackProgress(event.progress))
                }
                predictiveBackActive = false
                dismissAnimated(immediate = false)
            } catch (e: CancellationException) {
                if (started) {
                    predictiveBackActive = false
                    if (!closing) {
                        scope.launch {
                            progress.animateTo(1f, tween(200, easing = PlaygroundMotion.WebEaseOut))
                        }
                    }
                }
                throw e
            }
        }
        val dialogView = LocalView.current
        val p = progress.value
        val chromeAlpha = ((p - 0.15f) / 0.85f).coerceIn(0f, 1f)
        // Web `#image-viewer` / `.viewer-content` click: a tap anywhere but the image or the controls closes.
        Box(
            Modifier.fillMaxSize().background(androidx.compose.ui.graphics.Color(2, 6, 16).copy(alpha = 0.96f * p))
                .pointerInput(Unit) { detectTapGestures { dismissOnce() } }.safeDrawingPadding(),
        ) {
            HorizontalPager(
                pager, Modifier.fillMaxSize(), beyondViewportPageCount = 1, userScrollEnabled = !zoomed && !closing && !predictiveBackActive, key = { items[it] },
                flingBehavior = PagerDefaults.flingBehavior(pager, snapPositionalThreshold = 0.22f),
            ) { page ->
                val pageRef = items[page]
                val measureStage = if (page == index) {
                    Modifier.onGloballyPositioned { coords ->
                        val win = coords.boundsInWindow()
                        val loc = IntArray(2)
                        dialogView.rootView.getLocationOnScreen(loc)
                        stageOriginOnScreen = Offset(win.left + loc[0], win.top + loc[1])
                        stageSize = coords.size
                    }
                } else Modifier
                Box(Modifier.fillMaxSize().padding(horizontal = 8.dp, vertical = 64.dp).then(measureStage)) {
                    Box(
                        Modifier.fillMaxSize().graphicsLayer {
                            if (page == index && p < 0.999f) {
                                val tr = activeTransition
                                if (tr != null) {
                                    translationX = tr.translationX * (1f - p)
                                    translationY = tr.translationY * (1f - p)
                                    val s = tr.scale + (1f - tr.scale) * p
                                    scaleX = s
                                    scaleY = s
                                    alpha = 1f
                                    val clipRoundRect = tr.clipRoundRectAt(p)
                                    if (clipRoundRect != null) {
                                        clip = true
                                        shape = object : Shape {
                                            override fun createOutline(size: Size, layoutDirection: LayoutDirection, density: Density): Outline =
                                                Outline.Rounded(clipRoundRect)
                                        }
                                    } else {
                                        clip = false
                                        shape = RectangleShape
                                    }
                                } else {
                                    clip = false
                                    shape = RectangleShape
                                    val s = 0.92f + 0.08f * p
                                    scaleX = s
                                    scaleY = s
                                    alpha = p
                                }
                            } else {
                                clip = false
                                shape = RectangleShape
                                // Web `onViewerTouchMove`: the image being left shrinks slightly and fades; the next one fades in at 97%.
                                val drag = abs(pager.currentPage + pager.currentPageOffsetFraction - pager.settledPage)
                                if (page == pager.settledPage) {
                                    val shrink = 1f - minOf(drag / 4f, 0.04f)
                                    scaleX = shrink; scaleY = shrink
                                    alpha = maxOf(1f - minOf(drag / 0.45f, 0.55f), 0.4f)
                                } else {
                                    scaleX = 0.97f; scaleY = 0.97f
                                    alpha = minOf(drag / 0.3f, 1f)
                                }
                            }
                        },
                    ) {
                        ImagePreview(
                            pageRef,
                            loader,
                            dismissOnce,
                            onZoomed = { if (page == pager.currentPage) zoomed = it },
                            onMeasuredImageSize = { size -> pageImageSizes[pageRef] = size },
                            closingProgress = if (page == index) p else 1f,
                        )
                    }
                }
            }
            Text(
                "${index + 1} / ${items.size} • ${fileViewerTitle(current, if (current == request.reference) request.displayName else "")}",
                fontSize = 13.sp, color = androidx.compose.ui.graphics.Color(0xFFF8FAFC), maxLines = 1, overflow = TextOverflow.Ellipsis,
                modifier = Modifier.align(Alignment.TopCenter).padding(top = 16.dp).fillMaxWidth(0.8f).wrapContentWidth()
                    .graphicsLayer { alpha = chromeAlpha }
                    .clip(CircleShape).background(glass).border(1.dp, edge, CircleShape).padding(horizontal = 20.dp, vertical = 8.dp),
            )
            if (items.size > 1) {
                listOf(-1 to R.drawable.fa_solid_chevron_left, 1 to R.drawable.fa_solid_chevron_right).forEach { (step, icon) ->
                    val enabled = index + step in items.indices && !closing
                    Box(
                        Modifier.align(if (step < 0) Alignment.CenterStart else Alignment.CenterEnd).padding(horizontal = 16.dp).size(48.dp)
                            .graphicsLayer { alpha = (if (index + step in items.indices) 1f else 0.3f) * chromeAlpha }.clip(CircleShape)
                            .background(androidx.compose.ui.graphics.Color.White.copy(alpha = 0.08f))
                            .border(1.dp, androidx.compose.ui.graphics.Color.White.copy(alpha = 0.12f), CircleShape)
                            .clickable(enabled = enabled, role = Role.Button) { scope.launch { pager.animateScrollToPage(index + step) } },
                        contentAlignment = Alignment.Center,
                    ) { FaIcon(icon, if (step < 0) "前へ" else "次へ", size = 16.dp, tint = androidx.compose.ui.graphics.Color.White) }
                }
            }
            Row(
                Modifier.align(Alignment.BottomCenter).padding(bottom = 24.dp)
                    .graphicsLayer { alpha = chromeAlpha }
                    .clip(CircleShape).background(glass).border(1.dp, edge, CircleShape)
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                (listOfNotNull<Triple<Int, String, () -> Unit>>(
                    actions.onEdit?.takeIf { request.editAttachment }?.let { edit ->
                        Triple(R.drawable.fa_solid_pen, "画像編集", { dismissAnimated(immediate = true); edit(current) })
                    },
                ) + listOf<Triple<Int, String, () -> Unit>>(
                    Triple(R.drawable.fa_solid_download, "Download", { actions.onDownload(current) }),
                    Triple(R.drawable.fa_solid_link, "Copy URL", { actions.onCopyUrl(current) }),
                    Triple(R.drawable.fa_solid_reply, "Reuse as Attachment", { if (actions.onReuse(current)) dismissOnce() }),
                    Triple(R.drawable.fa_solid_times, "Close", dismissOnce),
                )).forEach { (icon, label, action) ->
                    Box(Modifier.size(40.dp).clip(CircleShape).clickable(enabled = !closing, role = Role.Button, onClickLabel = label, onClick = action),
                        contentAlignment = Alignment.Center) { FaIcon(icon, label, size = 16.dp, tint = androidx.compose.ui.graphics.Color(0xFFF1F5F9)) }
                }
            }
        }
    }
}

@Composable
private fun ImagePreview(
    reference: String,
    loader: FileBytesLoader,
    onBackdropTap: () -> Unit,
    onZoomed: (Boolean) -> Unit = {},
    onMeasuredImageSize: (IntSize) -> Unit = {},
    closingProgress: Float = 1f,
) {
    var scale by remember(reference) { mutableFloatStateOf(1f) }
    var offset by remember(reference) { mutableStateOf(Offset.Zero) }
    var viewport by remember(reference) { mutableStateOf(IntSize.Zero) }
    var imageSize by remember(reference) { mutableStateOf<IntSize?>(null) }
    var imageReady by remember(reference) { mutableStateOf(false) }
    var imageFailed by remember(reference) { mutableStateOf(false) }
    val loadStartedAt = remember(reference) { SystemClock.elapsedRealtime() }
    LaunchedEffect(scale > 1f) { onZoomed(scale > 1f) }
    val effectiveScale = 1f + (scale - 1f) * closingProgress
    val effectiveOffset = offset * closingProgress
    Box(
        Modifier.fillMaxSize().onSizeChanged { viewport = it }.pointerInput(reference) {
            detectTapGestures { tap ->
                val onImage = isOnFittedImage(tap, viewport, imageSize, scale, offset)
                val closes = viewerTapCloses(tap, viewport, imageSize, scale, offset, imageReady, imageFailed)
                // ログの収集を強化: why a tap did or did not close the viewer (never any image content).
                ActivityLog.log("ui.viewer.tap", "reference" to reference,
                    "x" to (tap.x / density).toInt(), "y" to (tap.y / density).toInt(),
                    "on_image" to onImage, "closes" to closes, "ready" to imageReady, "failed" to imageFailed,
                    "scale" to (scale * 100).roundToInt() / 100f)
                if (closes) onBackdropTap()
            }
        }.pointerInput(reference) {
            // Pinch zooms and a zoomed image pans; one finger at 1× is left to the pager's swipe.
            awaitEachGesture {
                val scaleAtStart = scale
                val gestureStartedAt = SystemClock.elapsedRealtime()
                var pinched = false
                awaitFirstDown(requireUnconsumed = false)
                while (true) {
                    val event = awaitPointerEvent()
                    if (event.changes.none { it.pressed }) break
                    if (event.changes.count { it.pressed } >= 2) pinched = true
                    if (event.changes.count { it.pressed } < 2 && scale <= 1f) continue
                    val oldScale = scale
                    val nextScale = (oldScale * event.calculateZoom()).coerceIn(1f, 6f)
                    val ratio = nextScale / oldScale
                    val center = Offset(viewport.width / 2f, viewport.height / 2f)
                    val focalPoint = event.calculateCentroid() - center
                    val nextOffset = offset + event.calculatePan() + (focalPoint - offset) * (1f - ratio)
                    scale = nextScale
                    offset = if (nextScale == 1f) Offset.Zero
                    else clampImagePreviewOffset(nextOffset, nextScale, viewport)
                    event.changes.forEach { if (it.positionChanged()) it.consume() }
                }
                // ログの収集を強化: whether a two-finger pinch reached the viewer and how far it zoomed.
                if (pinched) {
                    ActivityLog.log("ui.viewer.zoom", "reference" to reference,
                        "from" to (scaleAtStart * 100).roundToInt() / 100f,
                        "to" to (scale * 100).roundToInt() / 100f,
                        "ms" to (SystemClock.elapsedRealtime() - gestureStartedAt))
                }
            }
        },
        contentAlignment = Alignment.Center,
    ) {
        ProtectedImage(
            reference, loader, onOpen = null,
            modifier = Modifier.fillMaxSize().graphicsLayer {
                scaleX = effectiveScale
                scaleY = effectiveScale
                translationX = effectiveOffset.x
                translationY = effectiveOffset.y
            },
            thumbnail = false,
            compact = false,
            maxDecodeWidth = 2048,
            limitBytes = 24L * 1024 * 1024,
            contentDescription = "画像プレビュー",
            shape = RectangleShape,
            background = androidx.compose.ui.graphics.Color.Transparent,
            registerOrigin = false,
            onImageSize = {
                imageSize = it
                imageReady = it.width > 0 && it.height > 0
                if (imageReady) {
                    onMeasuredImageSize(it)
                    // ログの収集を強化: the full image arrived (reference and size only, never its content).
                    ActivityLog.log("ui.viewer.image", "state" to "loaded", "reference" to reference,
                        "w" to it.width, "h" to it.height,
                        "ms" to (SystemClock.elapsedRealtime() - loadStartedAt))
                }
            },
            onLoadFailed = {
                imageFailed = true
                ActivityLog.log("ui.viewer.image", "state" to "failed", "reference" to reference,
                    "ms" to (SystemClock.elapsedRealtime() - loadStartedAt))
            },
        )
        // The full image comes from the server and can take a moment; show that the viewer is working
        // instead of leaving only the shimmer, which reads as an image that failed to open.
        if (!imageReady && !imageFailed && closingProgress >= 0.999f) {
            CircularProgressIndicator(
                Modifier.align(Alignment.Center).size(28.dp), strokeWidth = 2.dp,
                color = androidx.compose.ui.graphics.Color.White.copy(alpha = 0.8f),
            )
        }
    }
}

/**
 * Whether a tap on the viewer closes it. While the full image is still loading ([ready] and [failed] both
 * false), a tap does nothing: the server can take seconds to deliver the image, and a second tap on the
 * still-empty viewer used to close it before the user could see or zoom the image. After a failure the
 * backdrop still closes the viewer, so an image that never loads cannot trap the user.
 */
internal fun viewerTapCloses(
    tap: Offset,
    viewport: IntSize,
    image: IntSize?,
    scale: Float,
    offset: Offset,
    ready: Boolean,
    failed: Boolean,
): Boolean = (ready || failed) && !isOnFittedImage(tap, viewport, image, scale, offset)

/**
 * Whether [tap] lands on the image as drawn: fitted (ContentScale.Fit) and centered in [viewport], then
 * zoomed by [scale] and moved by [offset]. Before the image has loaded ([image] null) nothing counts as image.
 */
internal fun isOnFittedImage(tap: Offset, viewport: IntSize, image: IntSize?, scale: Float, offset: Offset): Boolean {
    if (image == null || image.width <= 0 || image.height <= 0 || viewport.width <= 0 || viewport.height <= 0) return false
    val fit = minOf(viewport.width / image.width.toFloat(), viewport.height / image.height.toFloat())
    val halfW = image.width * fit * scale / 2f
    val halfH = image.height * fit * scale / 2f
    val centerX = viewport.width / 2f + offset.x
    val centerY = viewport.height / 2f + offset.y
    return tap.x in (centerX - halfW)..(centerX + halfW) && tap.y in (centerY - halfH)..(centerY + halfH)
}

private fun clampImagePreviewOffset(offset: Offset, scale: Float, viewport: IntSize): Offset {
    val maxX = (viewport.width * (scale - 1f) / 2f).coerceAtLeast(0f)
    val maxY = (viewport.height * (scale - 1f) / 2f).coerceAtLeast(0f)
    return Offset(
        offset.x.coerceIn(-maxX, maxX),
        offset.y.coerceIn(-maxY, maxY),
    )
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
private fun UnsupportedPreview(onDownload: () -> Unit, onOpen: () -> Unit) {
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
