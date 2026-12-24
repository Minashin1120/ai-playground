package com.minashin1120.aiplayground.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.dismiss
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlin.math.abs

/** Ignore small drags; either a 40dp drag or an intentional vertical flick dismisses one message. */
internal fun noticeSwipeDirection(distance: Float, velocity: Float, density: Float): Int? {
    val motion = when {
        abs(velocity) >= 800f * density -> velocity
        abs(distance) >= 40f * density -> distance
        else -> return null
    }
    return if (motion > 0f) 1 else -1
}

@Composable
internal fun InAppNoticeStack(state: InAppNoticeState, width: Dp, windowPadding: PaddingValues) {
    val reduce = LocalReduceMotion.current
    val list = rememberLazyListState()
    val firstId = state.notices.firstOrNull()?.id
    val progress = state.progress
    LaunchedEffect(firstId, progress != null) {
        // LazyColumn normally preserves the old top item's key when a newer item is prepended.
        list.scrollToItem(0)
    }
    LazyColumn(
        modifier = Modifier.width(width).padding(windowPadding).testTag("in_app_notices"),
        state = list,
        userScrollEnabled = false,
    ) {
        if (progress != null) {
            item(key = "feedback-progress") {
                InAppProgressBar(progress, state.progressText)
            }
        }
        items(state.notices, key = { it.id }) { notice ->
            InAppNoticeBanner(
                notice,
                state,
                Modifier.animateItem(
                    fadeInSpec = null,
                    fadeOutSpec = null,
                    placementSpec = if (reduce) snap() else tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard),
                ),
            )
        }
    }
}

/** Web `showTopProgress`: the slim top bar and its current step, above every notice and dialog. */
@Composable
private fun InAppProgressBar(progress: Float, text: String) {
    val web = LocalWebPalette.current
    val backdropBlur = LocalBackdropBlurEnabled.current
    val fallbackBg = MaterialTheme.colorScheme.surfaceContainerHigh
    Surface(
        modifier = Modifier.fillMaxWidth().padding(bottom = 6.dp).testTag("in_app_progress")
            .backdropGlassSurface(
                web = web,
                fallbackColor = fallbackBg,
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.68f) else Color(14, 20, 40).copy(alpha = 0.66f),
                blurRadius = 20.dp,
                useClipFallback = false,
            )
            .semantics(mergeDescendants = true) {
                contentDescription = "${text} ${(progress * 100).toInt()}%".trim()
            },
        color = if (backdropBlur) Color.Transparent else fallbackBg,
        contentColor = MaterialTheme.colorScheme.onSurface,
        border = BorderStroke(1.dp, if (backdropBlur) Color.White.copy(alpha = if (web.isLight) 0.60f else 0.16f) else MaterialTheme.colorScheme.outlineVariant),
        shadowElevation = if (backdropBlur) 0.dp else 4.dp,
    ) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier.fillMaxWidth().height(3.dp),
                color = MaterialTheme.colorScheme.primary,
                trackColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.2f),
            )
            if (text.isNotBlank()) Text(text, fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun InAppNoticeBanner(notice: InAppNotice, state: InAppNoticeState, modifier: Modifier) {
    val reduce = LocalReduceMotion.current
    val density = LocalDensity.current.density
    val offset = remember(notice.id) { Animatable(if (notice.entered) 0f else -24f * density) }
    val alpha = remember(notice.id) { Animatable(if (notice.entered) 1f else 0f) }
    var height by remember(notice.id) { mutableIntStateOf(1) }
    var dragging by remember(notice.id) { mutableStateOf(false) }
    var dragOffset by remember(notice.id) { mutableFloatStateOf(0f) }
    val velocity = remember(notice.id) { VelocityTracker() }
    val closing by rememberUpdatedState(notice.exitDirection != null)
    val returnOffset by animateFloatAsState(
        dragOffset,
        animationSpec = if (dragging || reduce) snap() else tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Standard),
        label = "notice drag return",
    )
    DisposableEffect(notice.id, state) {
        onDispose { state.setDragging(notice.id, false) }
    }
    LaunchedEffect(notice.id, notice.exitDirection, reduce) {
        val direction = notice.exitDirection
        val duration = if (reduce) 0 else if (direction == null) PlaygroundMotion.MEDIUM else PlaygroundMotion.SHORT
        coroutineScope {
            launch { alpha.animateTo(if (direction == null) 1f else 0f, tween(duration)) }
            launch { offset.animateTo(if (direction == null) 0f else direction * height.toFloat(), tween(duration)) }
        }
        if (direction == null) state.finishEnter(notice.id) else state.finishExit(notice.id)
    }
    val endDrag: () -> Unit = {
        dragging = false
        state.setDragging(notice.id, false)
        dragOffset = 0f
        state.expire()
    }
    val web = LocalWebPalette.current
    val backdropBlur = LocalBackdropBlurEnabled.current
    val fallbackBg = MaterialTheme.colorScheme.surfaceContainerHigh
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .zIndex(if (dragging || notice.exitDirection != null) 1f else 0f)
            .onSizeChanged { height = it.height }
            .testTag("in_app_notice_${notice.id}")
            .graphicsLayer {
                translationY = offset.value + if (dragging) dragOffset else returnOffset
                this.alpha = alpha.value * (1f - (abs(dragOffset) / height).coerceIn(0f, 0.6f))
            }
            .backdropGlassSurface(
                web = web,
                fallbackColor = fallbackBg,
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.68f) else Color(14, 20, 40).copy(alpha = 0.66f),
                blurRadius = 20.dp,
                useClipFallback = false,
            )
            .semantics(mergeDescendants = true) {
                liveRegion = LiveRegionMode.Polite
                dismiss { state.dismiss(notice.id); true }
            }
            .clickable(enabled = notice.actionKind != null) { state.openAction(notice) }
            .pointerInput(notice.id) {
                detectVerticalDragGestures(
                    onDragStart = {
                        if (!closing) {
                            dragOffset = returnOffset
                            dragging = true
                            state.setDragging(notice.id, true)
                            velocity.resetTracking()
                        }
                    },
                    onVerticalDrag = { change, amount ->
                        if (dragging && !closing) {
                            change.consume()
                            dragOffset += amount
                            velocity.addPosition(change.uptimeMillis, change.position)
                        }
                    },
                    onDragEnd = {
                        if (dragging) {
                            val direction = noticeSwipeDirection(dragOffset, velocity.calculateVelocity().y, density)
                            if (direction == null) endDrag()
                            else {
                                dragging = false
                                state.dismiss(notice.id, direction)
                            }
                        }
                    },
                    onDragCancel = endDrag,
                )
            },
        color = if (backdropBlur) Color.Transparent else fallbackBg,
        contentColor = MaterialTheme.colorScheme.onSurface,
        border = BorderStroke(1.dp, if (backdropBlur) Color.White.copy(alpha = if (web.isLight) 0.60f else 0.16f) else MaterialTheme.colorScheme.outlineVariant),
        shadowElevation = if (backdropBlur) 0.dp else 4.dp,
    ) {
        Text(notice.message, Modifier.padding(horizontal = 16.dp, vertical = 14.dp), style = MaterialTheme.typography.bodyMedium)
    }
}
