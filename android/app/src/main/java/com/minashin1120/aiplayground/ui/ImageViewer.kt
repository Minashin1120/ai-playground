package com.minashin1120.aiplayground.ui

import android.os.SystemClock
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.PagerDefaults
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.PointerEvent
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.isDenoisableStaticImageReference
import com.minashin1120.aiplayground.data.ActivityLog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt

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

internal data class ImageViewerSwipeDismissMetrics(
    val progress: Float,
    val scale: Float,
    val backdropAlpha: Float,
    val chromeAlpha: Float,
)

/**
 * Web `computeViewerSwipeDismissMetrics`: maps vertical drag distance to image scale,
 * backdrop opacity multiplier, and chrome opacity while swiping up or down to dismiss.
 */
internal fun computeImageViewerSwipeDismissMetrics(
    dragY: Float,
    stageHeight: Float,
): ImageViewerSwipeDismissMetrics {
    val h = stageHeight.coerceAtLeast(1f)
    val progress = (abs(dragY) / (h * 0.45f)).coerceIn(0f, 1f)
    return ImageViewerSwipeDismissMetrics(
        progress = progress,
        scale = 1f - progress * 0.16f,
        backdropAlpha = 1f - progress * 0.72f,
        chromeAlpha = (1f - progress * 2.5f).coerceIn(0f, 1f),
    )
}

/**
 * Web `shouldViewerSwipeDismiss`: closes the viewer when dragged past the distance threshold
 * or flicked quickly in the same vertical direction (up or down).
 */
internal fun shouldImageViewerSwipeDismiss(
    dragY: Float,
    velocityYPxPerMs: Float,
    stageHeight: Float,
): Boolean {
    val h = stageHeight.coerceAtLeast(1f)
    val threshold = (h * 0.16f).coerceIn(72f, 140f)
    if (abs(dragY) >= threshold) return true
    val sameDirection = (velocityYPxPerMs >= 0f) == (dragY >= 0f)
    return abs(velocityYPxPerMs) >= 0.55f && abs(dragY) >= 24f && sameDirection
}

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
internal fun ImageViewer(request: FileViewRequest, loader: FileBytesLoader, onDismiss: () -> Unit, actions: ImageViewerActions) {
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
    var dismissOffsetX by remember(request.reference) { mutableFloatStateOf(0f) }
    var dismissOffsetY by remember(request.reference) { mutableFloatStateOf(0f) }
    var resetJob by remember(request.reference) { mutableStateOf<Job?>(null) }
    var verticalDragging by remember(request.reference) { mutableStateOf(false) }
    var swipeDismissDir by remember(request.reference) { mutableFloatStateOf(0f) }
    LaunchedEffect(pager.settledPage) {
        resetJob?.cancel()
        resetJob = null
        zoomed = false
        verticalDragging = false
        swipeDismissDir = 0f
        dismissOffsetX = 0f
        dismissOffsetY = 0f
    }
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
    fun resolveOpenTransition(origin: Offset, size: IntSize, imageSize: IntSize?): ImageViewerTransition? {
        val sourceInStage = initialSourceScreenBounds?.translate(-origin.x, -origin.y)
        return computeImageViewerTransition(
            sourceInStage,
            size,
            imageSize,
            sourceCropped = initialOrigin?.crop == true,
            sourceCorners = initialOrigin?.corners ?: ImageOriginCorners(),
        )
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
            pageImageSizes[current] ?: closeOrigin?.imageSize,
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
            if (origin != null) {
                activeTransition = resolveOpenTransition(
                    origin,
                    size,
                    pageImageSizes[request.reference] ?: initialOrigin?.imageSize,
                )
            }
            progress.animateTo(1f, tween(300, easing = PlaygroundMotion.WebEaseOut))
        } else {
            progress.animateTo(1f, tween(280, easing = PlaygroundMotion.WebEaseOut))
        }
    }
    val initialMeasuredImageSize = pageImageSizes[request.reference]
    LaunchedEffect(request.reference, initialMeasuredImageSize) {
        if (reduceMotion || closing || predictiveBackActive) return@LaunchedEffect
        val imageSize = initialMeasuredImageSize ?: return@LaunchedEffect
        val origin = stageOriginOnScreen ?: return@LaunchedEffect
        if (stageSize.width <= 0 || stageSize.height <= 0 || progress.value >= 0.999f) return@LaunchedEffect
        activeTransition = resolveOpenTransition(origin, stageSize, imageSize)
    }
    fun dismissAnimated(immediate: Boolean = false, reason: String = "dismiss") {
        if (closing) return
        closing = true
        predictiveBackActive = false
        verticalDragging = false
        resetJob?.cancel()
        resetJob = null
        logClose(reason)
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
    fun resetVerticalDismiss() {
        verticalDragging = false
        swipeDismissDir = 0f
        resetJob?.cancel()
        val startX = dismissOffsetX
        val startY = dismissOffsetY
        if (reduceMotion || (abs(startX) < 0.5f && abs(startY) < 0.5f)) {
            dismissOffsetX = 0f
            dismissOffsetY = 0f
            resetJob = null
            return
        }
        resetJob = scope.launch {
            launch { Animatable(startX).animateTo(0f, tween(240, easing = PlaygroundMotion.WebEaseOut)) { dismissOffsetX = value } }
            launch { Animatable(startY).animateTo(0f, tween(240, easing = PlaygroundMotion.WebEaseOut)) { dismissOffsetY = value } }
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
        val dragX = dismissOffsetX
        val dragY = dismissOffsetY
        val swipeMetrics = computeImageViewerSwipeDismissMetrics(dragY, stageSize.height.toFloat())
        val chromeAlpha = ((p - 0.15f) / 0.85f).coerceIn(0f, 1f) * swipeMetrics.chromeAlpha
        // Web `#image-viewer` / `.viewer-content` click: a tap anywhere but the image or the controls closes.
        Box(
            Modifier.fillMaxSize().background(androidx.compose.ui.graphics.Color(2, 6, 16).copy(alpha = 0.96f * p * swipeMetrics.backdropAlpha))
                .pointerInput(Unit) { detectTapGestures { dismissOnce() } }.safeDrawingPadding(),
        ) {
            HorizontalPager(
                pager, Modifier.fillMaxSize(), beyondViewportPageCount = 1, userScrollEnabled = !zoomed && !closing && !predictiveBackActive && !verticalDragging, key = { items[it] },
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
                    val transformModifier = Modifier.graphicsLayer {
                        if (page == index && p < 0.999f) {
                            val tr = activeTransition
                            if (tr != null) {
                                translationX = tr.translationX * (1f - p) + dragX * p
                                translationY = tr.translationY * (1f - p) + dragY * p
                                val s = tr.scale + (swipeMetrics.scale - tr.scale) * p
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
                                if (swipeDismissDir != 0f) {
                                    val h = stageSize.height.toFloat().coerceAtLeast(1f)
                                    translationX = dragX
                                    translationY = dragY + swipeDismissDir * h * 0.75f * (1f - p)
                                    val s = swipeMetrics.scale * (0.85f + 0.15f * p)
                                    scaleX = s
                                    scaleY = s
                                    alpha = p
                                } else {
                                    val s = 0.92f + 0.08f * p
                                    scaleX = s
                                    scaleY = s
                                    alpha = p
                                }
                            }
                        } else if (page == index && (verticalDragging || abs(dragY) > 0.5f || abs(dragX) > 0.5f)) {
                            clip = false
                            shape = RectangleShape
                            translationX = dragX
                            translationY = dragY
                            scaleX = swipeMetrics.scale
                            scaleY = swipeMetrics.scale
                            alpha = 1f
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
                    }
                    ImagePreview(
                        pageRef,
                        loader,
                        dismissOnce,
                        onZoomed = { if (page == pager.currentPage) zoomed = it },
                        onMeasuredImageSize = { size -> pageImageSizes[pageRef] = size },
                        closingProgress = if (page == index) p else 1f,
                        transformModifier = transformModifier,
                        allowVerticalDismiss = page == index && !closing && !predictiveBackActive,
                        onVerticalDragStart = {
                            if (page == index && !closing && !predictiveBackActive) {
                                resetJob?.cancel()
                                resetJob = null
                                swipeDismissDir = 0f
                                verticalDragging = true
                            }
                        },
                        onVerticalDrag = { dx, dy ->
                            if (page == index && !closing) {
                                resetJob?.cancel()
                                resetJob = null
                                dismissOffsetX = dx * 0.25f
                                dismissOffsetY = dy
                            }
                        },
                        onVerticalDragEnd = { _, dy, vy ->
                            if (page == index && !closing) {
                                if (shouldImageViewerSwipeDismiss(dy, vy, stageSize.height.toFloat())) {
                                    swipeDismissDir = if (dy >= 0f) 1f else -1f
                                    dismissAnimated(immediate = false, reason = "swipe_dismiss")
                                } else {
                                    resetVerticalDismiss()
                                }
                            }
                        },
                        onVerticalDragCancel = {
                            if (page == index && !closing) resetVerticalDismiss()
                        },
                    )
                }
            }
            val web = LocalWebPalette.current
            Text(
                "${index + 1} / ${items.size} • ${fileViewerTitle(current, if (current == request.reference) request.displayName else "")}",
                fontSize = 13.sp, color = androidx.compose.ui.graphics.Color(0xFFF8FAFC), maxLines = 1, overflow = TextOverflow.Ellipsis,
                modifier = Modifier.align(Alignment.TopCenter).padding(top = 16.dp).fillMaxWidth(0.8f).wrapContentWidth()
                    .graphicsLayer { alpha = chromeAlpha }
                    .backdropGlassSurface(
                        web = web,
                        fallbackColor = glass,
                        glassTint = androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.44f),
                        shape = CircleShape,
                        cornerRadius = 999.dp,
                        blurRadius = 20.dp,
                        saturation = 1.55f,
                        highlightAlpha = 0.16f,
                    )
                    .clip(CircleShape).border(1.dp, edge, CircleShape).padding(horizontal = 20.dp, vertical = 8.dp),
            )
            if (items.size > 1) {
                listOf(-1 to R.drawable.fa_solid_chevron_left, 1 to R.drawable.fa_solid_chevron_right).forEach { (step, icon) ->
                    val enabled = index + step in items.indices && !closing
                    Box(
                        Modifier.align(if (step < 0) Alignment.CenterStart else Alignment.CenterEnd).padding(horizontal = 16.dp).size(48.dp)
                            .graphicsLayer { alpha = (if (index + step in items.indices) 1f else 0.3f) * chromeAlpha }
                            .backdropGlassSurface(
                                web = web,
                                fallbackColor = androidx.compose.ui.graphics.Color.White.copy(alpha = 0.08f),
                                glassTint = androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.36f),
                                shape = CircleShape,
                                cornerRadius = 999.dp,
                                blurRadius = 18.dp,
                                saturation = 1.50f,
                                highlightAlpha = 0.16f,
                            )
                            .clip(CircleShape)
                            .border(1.dp, androidx.compose.ui.graphics.Color.White.copy(alpha = 0.16f), CircleShape)
                            .clickable(enabled = enabled, role = Role.Button) { scope.launch { pager.animateScrollToPage(index + step) } },
                        contentAlignment = Alignment.Center,
                    ) { FaIcon(icon, if (step < 0) "前へ" else "次へ", size = 16.dp, tint = androidx.compose.ui.graphics.Color.White) }
                }
            }
            val toolbarActions = listOfNotNull<Triple<Int, String, () -> Unit>>(
                actions.onEdit?.takeIf { request.editAttachment }?.let { edit ->
                    Triple(R.drawable.fa_solid_pen, "画像編集", { dismissAnimated(immediate = true); edit(current) })
                },
                actions.onDenoise?.takeIf { isDenoisableStaticImageReference(current) }?.let { denoise ->
                    Triple(R.drawable.fa_solid_wand_magic_sparkles, "ノイズ除去", { dismissAnimated(immediate = true); denoise(current) })
                },
            ) + listOfNotNull<Triple<Int, String, () -> Unit>>(
                Triple(R.drawable.fa_solid_download, "Download", { actions.onDownload(current) }),
                Triple(R.drawable.fa_solid_link, "Copy URL", { actions.onCopyUrl(current) }),
                Triple(R.drawable.fa_solid_reply, "Reuse as Attachment", { if (actions.onReuse(current)) dismissOnce() }),
                actions.onDelete?.takeIf { request.editAttachment }?.let { delete ->
                    Triple(R.drawable.fa_solid_trash, "添付を削除", {
                        ActivityLog.log("ui.viewer", "state" to "delete", "images" to items.size, "index" to (index + 1))
                        dismissAnimated(immediate = true, reason = "delete")
                        delete(current)
                    })
                },
                Triple(R.drawable.fa_solid_times, "Close", dismissOnce),
            )
            val compactToolbar = toolbarActions.size >= 7
            Row(
                Modifier.align(Alignment.BottomCenter).padding(bottom = 24.dp)
                    .graphicsLayer { alpha = chromeAlpha }
                    .backdropGlassSurface(
                        web = web,
                        fallbackColor = glass,
                        glassTint = androidx.compose.ui.graphics.Color(13, 21, 40).copy(alpha = 0.44f),
                        shape = CircleShape,
                        cornerRadius = 999.dp,
                        blurRadius = 22.dp,
                        saturation = 1.60f,
                        highlightAlpha = 0.16f,
                    )
                    .clip(CircleShape).border(1.dp, edge, CircleShape)
                    .padding(horizontal = if (compactToolbar) 12.dp else 20.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.spacedBy(if (compactToolbar) 6.dp else 12.dp),
            ) {
                toolbarActions.forEach { (icon, label, action) ->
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
    transformModifier: Modifier = Modifier,
    allowVerticalDismiss: Boolean = true,
    onVerticalDragStart: () -> Unit = {},
    onVerticalDrag: (Float, Float) -> Unit = { _, _ -> },
    onVerticalDragEnd: (Float, Float, Float) -> Unit = { _, _, _ -> },
    onVerticalDragCancel: () -> Unit = {},
) {
    var scale by remember(reference) { mutableFloatStateOf(1f) }
    var offset by remember(reference) { mutableStateOf(Offset.Zero) }
    var viewport by remember(reference) { mutableStateOf(IntSize.Zero) }
    var imageSize by remember(reference) { mutableStateOf<IntSize?>(null) }
    var imageReady by remember(reference) { mutableStateOf(false) }
    var imageFailed by remember(reference) { mutableStateOf(false) }
    // The pinch cap stays at the Web value (6×) and only grows when the picture is more than six
    // times the stage wide, so zooming can always reach the image's real pixels (never shown as a
    // downscaled copy). Zooming further would only stretch pixels, so the ceiling stops there.
    val maxZoom = remember(viewport, imageSize) {
        val img = imageSize
        if (img != null && img.width > 0 && img.height > 0 && viewport.width > 0 && viewport.height > 0) {
            val fit = minOf(viewport.width / img.width.toFloat(), viewport.height / img.height.toFloat())
            if (fit > 0f) (1f / fit).coerceAtMost(16f).coerceAtLeast(6f) else 6f
        } else 6f
    }
    LaunchedEffect(maxZoom) { if (scale > maxZoom) scale = maxZoom }
    // pointerInput(reference) keeps its lambda across recompositions, so read the cap through state.
    val currentMaxZoom by rememberUpdatedState(maxZoom)
    val loadStartedAt = remember(reference) { SystemClock.elapsedRealtime() }
    val currentAllowVerticalDismiss by rememberUpdatedState(allowVerticalDismiss)
    val currentOnVerticalDragStart by rememberUpdatedState(onVerticalDragStart)
    val currentOnVerticalDrag by rememberUpdatedState(onVerticalDrag)
    val currentOnVerticalDragEnd by rememberUpdatedState(onVerticalDragEnd)
    val currentOnVerticalDragCancel by rememberUpdatedState(onVerticalDragCancel)
    val coroutineScope = rememberCoroutineScope()
    var zoomAnimJob by remember(reference) { mutableStateOf<Job?>(null) }
    var pendingSingleTapJob by remember(reference) { mutableStateOf<Job?>(null) }
    var lastTapTimeMs by remember(reference) { mutableLongStateOf(0L) }
    var lastTapPosition by remember(reference) { mutableStateOf(Offset.Zero) }
    DisposableEffect(reference) {
        onDispose {
            pendingSingleTapJob?.cancel()
            pendingSingleTapJob = null
            zoomAnimJob?.cancel()
            zoomAnimJob = null
        }
    }
    LaunchedEffect(scale > 1f) { onZoomed(scale > 1f) }
    val effectiveScale = 1f + (scale - 1f) * closingProgress
    val effectiveOffset = offset * closingProgress
    Box(
        Modifier.fillMaxSize().onSizeChanged { viewport = it }.pointerInput(reference) {
            // Pinch zooms and a zoomed image pans; at 1× one finger drags vertically to dismiss
            // while horizontal swipes are left to the pager. Double-tap zooms in/out around the
            // tapped point, and double-tap + vertical drag adjusts zoom continuously.
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                zoomAnimJob?.cancel()
                val scaleAtStart = scale
                val offsetAtStart = offset
                val gestureStartedAt = SystemClock.elapsedRealtime()
                val downPos = down.position
                val doubleTapSlop = (viewConfiguration.touchSlop * 3f).coerceAtLeast(48f)
                val isDoubleTapCandidate = imageReady &&
                    lastTapTimeMs > 0L &&
                    (gestureStartedAt - lastTapTimeMs) <= viewConfiguration.doubleTapTimeoutMillis &&
                    (downPos - lastTapPosition).getDistance() <= doubleTapSlop
                if (isDoubleTapCandidate) {
                    pendingSingleTapJob?.cancel()
                    pendingSingleTapJob = null
                    lastTapTimeMs = 0L
                    down.consume()
                }
                var pinched = false
                var verticalDragActive = false
                var quickZoomActive = false
                var quickZoomStartY = downPos.y
                var movedBeyondTap = false
                var handedToPager = false
                var lastDx = 0f
                var lastDy = 0f
                var lastY = downPos.y
                var lastTimeMs = down.uptimeMillis
                var velocityYPxPerMs = 0f
                var lastUpEvent: PointerEvent? = null
                val touchSlop = viewConfiguration.touchSlop.coerceAtLeast(10f)
                val center = Offset(viewport.width / 2f, viewport.height / 2f)
                try {
                    while (true) {
                        val event = awaitPointerEvent()
                        if (event.changes.none { it.pressed }) {
                            lastUpEvent = event
                            break
                        }
                        val pressedCount = event.changes.count { it.pressed }
                        if (pressedCount >= 2) {
                            pinched = true
                            movedBeyondTap = true
                            if (verticalDragActive) {
                                verticalDragActive = false
                                currentOnVerticalDragCancel()
                            }
                        }
                        if (pressedCount == 1 && quickZoomActive) {
                            val change = event.changes.firstOrNull { it.pressed } ?: continue
                            val dy = change.position.y - quickZoomStartY
                            val next = computeQuickZoomTransform(
                                startScale = scaleAtStart,
                                startOffset = offsetAtStart,
                                anchorPosition = downPos,
                                dragDyPx = dy,
                                density = density,
                                viewport = viewport,
                                maxZoom = currentMaxZoom,
                            )
                            scale = next.scale
                            offset = next.offset
                            change.consume()
                            continue
                        }
                        if (pressedCount == 1 && isDoubleTapCandidate && !pinched && !quickZoomActive) {
                            val change = event.changes.firstOrNull { it.pressed } ?: continue
                            val dx = change.position.x - downPos.x
                            val dy = change.position.y - downPos.y
                            if (abs(dx) >= touchSlop || abs(dy) >= touchSlop) {
                                movedBeyondTap = true
                                quickZoomActive = true
                                quickZoomStartY = change.position.y
                            }
                            change.consume()
                            continue
                        }
                        if (pressedCount < 2 && scale <= 1f) {
                            if (handedToPager || !currentAllowVerticalDismiss) continue
                            val change = event.changes.firstOrNull { it.pressed } ?: continue
                            if (!verticalDragActive) {
                                if (change.isConsumed) {
                                    handedToPager = true
                                    continue
                                }
                                val dx = change.position.x - downPos.x
                                val dy = change.position.y - downPos.y
                                if (abs(dx) < touchSlop && abs(dy) < touchSlop) continue
                                movedBeyondTap = true
                                if (abs(dx) >= abs(dy) * 1.15f) {
                                    handedToPager = true
                                    continue
                                }
                                verticalDragActive = true
                                lastY = change.position.y
                                lastTimeMs = change.uptimeMillis
                                currentOnVerticalDragStart()
                            }
                            val dx = change.position.x - downPos.x
                            val dy = change.position.y - downPos.y
                            val nowMs = change.uptimeMillis
                            val dt = (nowMs - lastTimeMs).coerceAtLeast(1L)
                            val instantVy = (change.position.y - lastY) / dt.toFloat()
                            velocityYPxPerMs = instantVy * 0.6f + velocityYPxPerMs * 0.4f
                            lastY = change.position.y
                            lastTimeMs = nowMs
                            lastDx = dx
                            lastDy = dy
                            currentOnVerticalDrag(dx, dy)
                            change.consume()
                            continue
                        }
                        movedBeyondTap = true
                        val oldScale = scale
                        val nextScale = (oldScale * event.calculateZoom()).coerceIn(1f, currentMaxZoom)
                        val ratio = nextScale / oldScale
                        val focalPoint = event.calculateCentroid() - center
                        val nextOffset = offset + event.calculatePan() + (focalPoint - offset) * (1f - ratio)
                        scale = nextScale
                        offset = if (nextScale == 1f) Offset.Zero
                        else clampImagePreviewOffset(nextOffset, nextScale, viewport)
                        event.changes.forEach { if (it.positionChanged()) it.consume() }
                    }
                    if (!handedToPager) {
                        lastUpEvent?.changes?.forEach { it.consume() }
                    }
                    if (verticalDragActive) {
                        verticalDragActive = false
                        currentOnVerticalDragEnd(lastDx, lastDy, velocityYPxPerMs)
                    } else if (!movedBeyondTap && !pinched && (SystemClock.elapsedRealtime() - gestureStartedAt) < viewConfiguration.longPressTimeoutMillis) {
                        if (isDoubleTapCandidate) {
                            val target = computeDoubleTapZoomTransform(
                                currentScale = scale,
                                currentOffset = offset,
                                tapPosition = downPos,
                                viewport = viewport,
                                maxZoom = currentMaxZoom,
                            )
                            val startScale = scale
                            val startOffset = offset
                            zoomAnimJob = coroutineScope.launch {
                                animate(0f, 1f, animationSpec = tween(220)) { p, _ ->
                                    scale = startScale + (target.scale - startScale) * p
                                    offset = startOffset + (target.offset - startOffset) * p
                                }
                                scale = target.scale
                                offset = target.offset
                            }
                            ActivityLog.log("ui.viewer.zoom", "reference" to reference,
                                "from" to (scaleAtStart * 100).roundToInt() / 100f,
                                "to" to (target.scale * 100).roundToInt() / 100f,
                                "max" to (currentMaxZoom * 100).roundToInt() / 100f,
                                "ms" to (SystemClock.elapsedRealtime() - gestureStartedAt))
                        } else {
                            lastTapTimeMs = SystemClock.elapsedRealtime()
                            lastTapPosition = downPos
                            val tapDelay = viewConfiguration.doubleTapTimeoutMillis
                            pendingSingleTapJob = coroutineScope.launch {
                                kotlinx.coroutines.delay(tapDelay)
                                val onImage = isOnFittedImage(downPos, viewport, imageSize, scale, offset)
                                val closes = viewerTapCloses(downPos, viewport, imageSize, scale, offset, imageReady, imageFailed)
                                // ログの収集を強化: why a tap did or did not close the viewer (never any image content).
                                ActivityLog.log("ui.viewer.tap", "reference" to reference,
                                    "x" to (downPos.x / density).toInt(), "y" to (downPos.y / density).toInt(),
                                    "on_image" to onImage, "closes" to closes, "ready" to imageReady, "failed" to imageFailed,
                                    "scale" to (scale * 100).roundToInt() / 100f)
                                if (closes) onBackdropTap()
                            }
                        }
                    }
                } finally {
                    if (verticalDragActive) {
                        verticalDragActive = false
                        currentOnVerticalDragCancel()
                    }
                }
                // ログの収集を強化: whether a two-finger pinch or quick-zoom reached the viewer and how far it zoomed.
                if (pinched || quickZoomActive) {
                    ActivityLog.log("ui.viewer.zoom", "reference" to reference,
                        "from" to (scaleAtStart * 100).roundToInt() / 100f,
                        "to" to (scale * 100).roundToInt() / 100f,
                        "max" to (currentMaxZoom * 100).roundToInt() / 100f,
                        "ms" to (SystemClock.elapsedRealtime() - gestureStartedAt))
                }
            }
        },
        contentAlignment = Alignment.Center,
    ) {
        Box(Modifier.fillMaxSize().then(transformModifier), contentAlignment = Alignment.Center) {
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
                fullResolution = true,
                limitBytes = 64L * 1024 * 1024,
                filterQuality = androidx.compose.ui.graphics.FilterQuality.High,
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

internal data class ImagePreviewTransform(
    val scale: Float,
    val offset: Offset,
)

internal fun computeDoubleTapZoomTransform(
    currentScale: Float,
    currentOffset: Offset,
    tapPosition: Offset,
    viewport: IntSize,
    maxZoom: Float,
    zoomInScale: Float = 2.5f,
): ImagePreviewTransform {
    if (currentScale > 1.01f) {
        return ImagePreviewTransform(scale = 1f, offset = Offset.Zero)
    }
    val targetScale = zoomInScale.coerceIn(1f, maxZoom.coerceAtLeast(1f))
    val ratio = targetScale / currentScale.coerceAtLeast(0.01f)
    val center = Offset(viewport.width / 2f, viewport.height / 2f)
    val focalPoint = tapPosition - center
    val targetOffset = clampImagePreviewOffset(
        currentOffset + (focalPoint - currentOffset) * (1f - ratio),
        targetScale,
        viewport,
    )
    return ImagePreviewTransform(scale = targetScale, offset = targetOffset)
}

internal fun computeQuickZoomTransform(
    startScale: Float,
    startOffset: Offset,
    anchorPosition: Offset,
    dragDyPx: Float,
    density: Float,
    viewport: IntSize,
    maxZoom: Float,
): ImagePreviewTransform {
    val safeDensity = density.coerceAtLeast(1f)
    val dyDp = dragDyPx / safeDensity
    val nextScale = (startScale * exp(dyDp * 0.015f)).coerceIn(1f, maxZoom.coerceAtLeast(1f))
    if (nextScale <= 1.001f) {
        return ImagePreviewTransform(scale = 1f, offset = Offset.Zero)
    }
    val ratio = nextScale / startScale.coerceAtLeast(0.01f)
    val center = Offset(viewport.width / 2f, viewport.height / 2f)
    val focalPoint = anchorPosition - center
    val nextOffset = clampImagePreviewOffset(
        startOffset + (focalPoint - startOffset) * (1f - ratio),
        nextScale,
        viewport,
    )
    return ImagePreviewTransform(scale = nextScale, offset = nextOffset)
}

private fun clampImagePreviewOffset(offset: Offset, scale: Float, viewport: IntSize): Offset {
    val maxX = (viewport.width * (scale - 1f) / 2f).coerceAtLeast(0f)
    val maxY = (viewport.height * (scale - 1f) / 2f).coerceAtLeast(0f)
    return Offset(
        offset.x.coerceIn(-maxX, maxX),
        offset.y.coerceIn(-maxY, maxY),
    )
}
