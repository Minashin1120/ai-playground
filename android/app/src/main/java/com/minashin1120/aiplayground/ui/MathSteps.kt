package com.minashin1120.aiplayground.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.ContentTransform
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.Velocity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import kotlin.math.roundToInt
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.MathStepContext
import com.minashin1120.aiplayground.data.MathStepPart
import com.minashin1120.aiplayground.data.MathStepSectionKind
import com.minashin1120.aiplayground.data.MathStepsConfig
import com.minashin1120.aiplayground.data.buildMathStepViews
import com.minashin1120.aiplayground.data.clampMathStepDragOffset
import com.minashin1120.aiplayground.data.mathStepBadgeText
import com.minashin1120.aiplayground.data.mathStepSwipeDistanceThreshold
import com.minashin1120.aiplayground.data.normalizeMathStepSlashFractions
import com.minashin1120.aiplayground.data.parseMathStepSections
import com.minashin1120.aiplayground.data.parseMathSteps
import com.minashin1120.aiplayground.data.mathStepsCopyText
import com.minashin1120.aiplayground.data.resolveMathStepSwipeDelta
import kotlin.math.abs
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch

/**
 * 「数学ステップ解説」: one step of an answer at a time, with 次へ / 前へ / 最初から and
 * 「もっとやさしく」. Progress is saved on the server (`/api/math_steps/progress`) so another
 * device continues where this one stopped; the answer is never cut up on the server.
 */

/** Whether animated SVG diagrams may run (the user's animation option and reduced-motion). */
internal val LocalSvgAnimation = compositionLocalOf { true }

/** Root-coordinate bounds of the conversation LazyColumn viewport. */
internal data class ConversationViewportBounds(
    val topRootY: Float,
    val bottomRootY: Float,
)

internal val LocalConversationViewportBounds = compositionLocalOf<ConversationViewportBounds?> { null }

/** Holds the LazyColumn item root coordinates so sticky offsets are measured relative to the item (scroll-invariant). */
internal class MessageItemCoordsRef {
    var coords: LayoutCoordinates? = null
}

internal val LocalMessageItemCoordsRef = compositionLocalOf<MessageItemCoordsRef?> { null }

/** Shared layout metrics between [MathStepsContent] and [MessageControlsOverlay] inside a bubble. */
internal class MathStickyHeaderMetrics {
    var containerHeightPx: Int = 0
    var headerHeightPx: Int = 0
    var containerOffsetInItemPx: Float = Float.NaN
    var bubbleOffsetInItemPx: Float = Float.NaN
}

/** Server calls of the step view; [ChatViewModel] supplies them through the conversation. */
internal class MathStepsActions(
    val onProgress: (ChatMessage, Int, Int) -> Unit = { _, _, _ -> },
    /** Calls `/api/math_steps/simplify`; [done] gets the whole easier step list, or null + error message on failure. */
    val onSimplify: (ChatMessage, Int, Int?, (List<MathStepPart>?, String?) -> Unit) -> Unit =
        { _, _, _, done -> done(null, null) },
    /** Calls `/api/math_steps/simplify` with `all_steps = true` for all original steps. */
    val onSimplifyAll: (ChatMessage, (Map<Int, List<MathStepPart>>?, String?) -> Unit) -> Unit =
        { _, done -> done(null, null) },
    /** Removes the saved replacement (expanded step or legacy simplified body) on the server. */
    val onRestoreOriginal: (ChatMessage, Int, Int) -> Unit = { _, _, _ -> },
    /** Calls `/api/math_steps/repair_diagram` for a single mathsvg fence. */
    val onRepairDiagram: (ChatMessage, Int, Int?, Int, (Boolean, String?) -> Unit) -> Unit =
        { _, _, _, _, done -> done(false, null) },
    /** Reports the currently displayed single step for automatic system-prompt context. */
    val onActiveStepChange: (MathStepContext?) -> Unit = {},
    /** Reports a step card's visible height in the conversation viewport so the most visible step wins. */
    val onActiveStepVisibility: (key: String, context: MathStepContext?, visiblePx: Float) -> Unit = { _, _, _ -> },
    /** Smoothly scrolls the conversation list by [deltaPx] (used when entering 「すべて表示」). */
    val onScrollByPx: (Float) -> Unit = {},
    /** Smoothly scrolls the answer bubble's top edge directly below the conversation header. */
    val onScrollToTop: () -> Unit = {},
)

private data class MathStepRenderKey(
    val showAll: Boolean,
    val index: Int,
    val version: Int,
)

/** One answer rendered as steps. Falls back to the normal Markdown when no heading is found. */
@Composable
internal fun MathStepsContent(
    text: String,
    message: ChatMessage,
    actions: MathStepsActions,
    config: MathStepsConfig,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    canvasMode: Boolean,
    flashToken: Long = 0L,
    flashQuote: String? = null,
    flashAlpha: Float = 0f,
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
    stickyControlsTopOffsetPx: (() -> Pair<Int, Int>?)? = null,
    stickyMetrics: MathStickyHeaderMetrics? = null,
    jumpStepIndex: Int? = null,
    jumpStepToken: Long = 0L,
) {
    val original = remember(text) { parseMathSteps(text) }
    if (original.isEmpty()) {
        MarkdownText(text, loader, onOpen, startCollapsed, canvasMode, flashQuote, flashAlpha, onQuoteFlashLocated)
        return
    }
    val saved = message.mathStepsState
    val stateKey = message.conversationKey ?: message.id
    var expanded by remember(stateKey) { mutableStateOf(saved?.expanded.orEmpty()) }
    var simplified by remember(stateKey) { mutableStateOf(saved?.simplified.orEmpty()) }
    val steps = remember(original, expanded) { buildMathStepViews(original, expanded) }
    val lastIndex = steps.lastIndex
    var current by remember(stateKey) { mutableIntStateOf((saved?.current ?: 0).coerceIn(0, lastIndex)) }
    var maxReached by remember(stateKey) { mutableIntStateOf((saved?.maxReached ?: current).coerceIn(0, lastIndex)) }
    var savedCurrent by remember(stateKey) { mutableIntStateOf(saved?.current ?: 0) }
    var simplifying by remember(stateKey) { mutableStateOf(false) }
    var simplifyingAll by remember(stateKey) { mutableStateOf(false) }
    var simplifyError by remember(stateKey) { mutableStateOf<String?>(null) }
    var simplifyStatus by remember(stateKey) { mutableStateOf<String?>(null) }
    var showAll by remember(stateKey) { mutableStateOf(false) }
    var pendingScrollToAllIndex by remember(stateKey) { mutableIntStateOf(-1) }
    val headerBottomRootYRef = remember(stateKey) { floatArrayOf(0f) }
    // A quote jump opens the step that contains the quoted text and holds it against a saved-progress echo.
    var appliedFlashToken by remember(stateKey) { mutableLongStateOf(0L) }
    var appliedJumpToken by remember(stateKey) { mutableLongStateOf(0L) }
    var instantTransitionIndex by remember(stateKey) { mutableIntStateOf(-1) }
    var quoteRevealIndex by remember(stateKey) { mutableIntStateOf(-1) }
    var quoteRevealOriginal by remember(stateKey) { mutableStateOf(false) }
    if (jumpStepToken != 0L && jumpStepToken != appliedJumpToken && jumpStepIndex != null) {
        appliedJumpToken = jumpStepToken
        val targetIndex = jumpStepIndex.coerceIn(0, lastIndex)
        showAll = false
        pendingScrollToAllIndex = -1
        quoteRevealIndex = targetIndex
        quoteRevealOriginal = false
        instantTransitionIndex = targetIndex
        if (current != targetIndex) current = targetIndex
        if (targetIndex > maxReached) maxReached = targetIndex
        savedCurrent = targetIndex
        Diagnostics.log("math_steps.attachment_jump", "index" to targetIndex, "steps" to steps.size)
    }
    val incomingFlash = flashQuote?.takeIf { it.isNotBlank() }
    if (flashToken != 0L && flashToken != appliedFlashToken && incomingFlash != null) {
        appliedFlashToken = flashToken
        val target = findMathQuoteTarget(steps, simplified, incomingFlash, current)
        if (target != null) {
            quoteRevealIndex = target.index
            quoteRevealOriginal = target.revealOriginal
            showAll = false
            instantTransitionIndex = target.index
            if (current != target.index) current = target.index
            if (current > maxReached) maxReached = current
        } else {
            quoteRevealIndex = -1
            quoteRevealOriginal = false
        }
    }

    // A regenerated/shortened answer must never index past the last step.
    LaunchedEffect(lastIndex) {
        if (current > lastIndex) current = lastIndex
        if (maxReached > lastIndex) maxReached = lastIndex
    }

    // Another device (or this one after a reload) may have moved on: follow the server state.
    // A quote jump has just opened a different step; don't let the saved index close it again.
    LaunchedEffect(saved, lastIndex) {
        if (saved == null || quoteRevealIndex >= 0) return@LaunchedEffect
        val bound = lastIndex.coerceAtLeast(0)
        val next = saved.current.coerceIn(0, bound)
        if (next != savedCurrent && next != current) current = next
        if (saved.maxReached > maxReached) maxReached = saved.maxReached.coerceAtMost(bound)
        if (saved.expanded != expanded) expanded = saved.expanded
        if (saved.simplified != simplified) simplified = saved.simplified
        savedCurrent = next
    }

    val reduce = LocalReduceMotion.current
    val density = LocalDensity.current
    val swipeScope = rememberCoroutineScope()
    val dragOffset = remember(stateKey) { Animatable(0f) }

    fun goTo(index: Int, source: String = "button", scrollToTop: Boolean = true) {
        val bound = steps.lastIndex.coerceAtLeast(0)
        val prev = current
        val next = index.coerceIn(0, bound)
        quoteRevealIndex = -1
        quoteRevealOriginal = false
        current = next
        if (next > maxReached) maxReached = next
        savedCurrent = next
        simplifyError = null
        simplifyStatus = null
        if (source != "swipe" && dragOffset.value != 0f) {
            swipeScope.launch { dragOffset.snapTo(0f) }
        }
        if (next != prev) {
            actions.onProgress(message, next, maxReached)
        }
        if (source == "card_jump") {
            Diagnostics.log("math_steps.toggle_show_all", "show_all" to false, "index" to next)
        }
        if (scrollToTop) {
            actions.onScrollToTop()
        }
    }

    val nestedAccumX = remember(stateKey) { floatArrayOf(0f) }
    val nestedAccumY = remember(stateKey) { floatArrayOf(0f) }
    val nestedLockStartX = remember(stateKey) { floatArrayOf(0f) }
    val nestedLocked = remember(stateKey) { intArrayOf(0) } // 0=undecided, 1=horizontal, -1=vertical
    var stageWidthPx by remember(stateKey) { mutableIntStateOf(0) }
    var containerHeightPx by remember(stateKey) { mutableIntStateOf(0) }
    var containerOffsetInItemPx by remember(stateKey) { mutableFloatStateOf(Float.NaN) }
    val itemCoordsRef = LocalMessageItemCoordsRef.current
    var headerHeightPx by remember(stateKey) { mutableIntStateOf(0) }
    val viewportBounds = LocalConversationViewportBounds.current
    val swipeLockPx = with(density) { 16.dp.toPx() }
    val swipeVertCancelPx = with(density) { 22.dp.toPx() }
    val swipeRatio = 1.5f
    val swipeMinThresholdPx = with(density) { 64.dp.toPx() }
    val swipeMaxThresholdPx = with(density) { 108.dp.toPx() }
    val swipeFlickMinPx = with(density) { 32.dp.toPx() }
    val swipeFlickVelocityPx = with(density) { 420.dp.toPx() }
    val swipeBoundaryMaxPx = with(density) { 28.dp.toPx() }
    val stepGapPx = with(density) { 16.dp.roundToPx() }
    val titleSlidePx = with(density) { 16.dp.roundToPx() }
    val stepEase = PlaygroundMotion.WebEaseOut
    val stepDurationMs = 300
    val web = LocalWebPalette.current
    val view = steps[current]
    val title = view.title
    val showAllActive = showAll && steps.size > 1
    val currentStepContext = remember(stateKey, message.id, current, steps.size, view.title, view.body, view.expanded, simplified[view.sourceIndex], showAllActive) {
        if (showAllActive) null
        else {
            val bodyMd = if (view.expanded) view.body else (simplified[view.sourceIndex] ?: view.body)
            val clean = mathStepsCopyText(bodyMd)
            if (clean.isBlank()) null
            else MathStepContext(
                messageId = message.id.toIntOrNull(),
                conversationKey = stateKey,
                stepIndex = current,
                totalSteps = steps.size,
                title = view.title,
                body = clean,
            )
        }
    }
    LaunchedEffect(stateKey, currentStepContext, viewportBounds, stickyControlsTopOffsetPx) {
        if (currentStepContext == null) {
            actions.onActiveStepVisibility(stateKey, null, 0f)
            return@LaunchedEffect
        }
        snapshotFlow {
            val info = stickyControlsTopOffsetPx?.invoke()
            val itemTop = info?.first
            val offsetInItem = containerOffsetInItemPx
            val h = containerHeightPx
            if (viewportBounds != null && itemTop != null && !offsetInItem.isNaN() && h > 0) {
                val viewportHeight = (viewportBounds.bottomRootY - viewportBounds.topRootY).coerceAtLeast(0f)
                val mathTop = itemTop.toFloat() + offsetInItem
                val mathBottom = mathTop + h.toFloat()
                val overlapTop = maxOf(mathTop, 0f)
                val overlapBottom = minOf(mathBottom, viewportHeight)
                (overlapBottom - overlapTop).coerceAtLeast(0f)
            } else 0f
        }.distinctUntilChanged().collect { visPx ->
            if (visPx <= 0f) {
                actions.onActiveStepVisibility(stateKey, null, 0f)
            } else {
                actions.onActiveStepVisibility(stateKey, currentStepContext, visPx)
            }
        }
    }
    DisposableEffect(stateKey) {
        onDispose {
            actions.onActiveStepVisibility(stateKey, null, 0f)
        }
    }
    val latestCurrentState = rememberUpdatedState(current)
    val latestLastIndexState = rememberUpdatedState(lastIndex)
    val latestShowAllState = rememberUpdatedState(showAllActive)
    val latestStageWidthState = rememberUpdatedState(stageWidthPx)
    val latestGoToState = rememberUpdatedState<(Int, String, Boolean) -> Unit> { idx, src, scroll ->
        goTo(idx, src, scroll)
    }
    val latestReduceState = rememberUpdatedState(reduce)

    fun applySwipeDrag(rawEffectiveDrag: Float) {
        val width = latestStageWidthState.value.toFloat()
        val maxDrag = if (width > 0f) (width * 0.65f).coerceAtLeast(swipeMinThresholdPx) else swipeMaxThresholdPx
        val clamped = clampMathStepDragOffset(
            rawDragPx = rawEffectiveDrag,
            current = latestCurrentState.value,
            lastIndex = latestLastIndexState.value,
            maxDragPx = maxDrag,
            boundaryMaxPx = swipeBoundaryMaxPx,
        )
        if (!latestReduceState.value) {
            swipeScope.launch { dragOffset.snapTo(clamped) }
        }
    }

    fun settleSwipe(rawEffectiveDrag: Float, velocityX: Float) {
        val cur = latestCurrentState.value
        val thresholdPx = mathStepSwipeDistanceThreshold(
            containerWidthPx = latestStageWidthState.value.toFloat(),
            minThresholdPx = swipeMinThresholdPx,
            maxThresholdPx = swipeMaxThresholdPx,
        )
        val delta = resolveMathStepSwipeDelta(
            dragPx = rawEffectiveDrag,
            velocityPxPerSec = velocityX,
            current = cur,
            lastIndex = latestLastIndexState.value,
            thresholdPx = thresholdPx,
            flickMinPx = swipeFlickMinPx,
            flickVelocityPxPerSec = swipeFlickVelocityPx,
        )
        if (delta != 0) {
            // Keep the released dragOffset and animate it smoothly to 0 in lockstep with
            // AnimatedContent's full-width slide so outgoing & incoming steps move as one strip.
            latestGoToState.value(cur + delta, "swipe", true)
            swipeScope.launch {
                if (latestReduceState.value) dragOffset.snapTo(0f)
                else dragOffset.animateTo(0f, tween(stepDurationMs, easing = stepEase))
            }
        } else {
            swipeScope.launch {
                if (latestReduceState.value) dragOffset.snapTo(0f)
                else dragOffset.animateTo(0f, tween(220, easing = stepEase))
            }
        }
    }

    val swipeNestedConnection = remember(stateKey) {
        object : NestedScrollConnection {
            override fun onPostScroll(consumed: Offset, available: Offset, source: NestedScrollSource): Offset {
                if (source != NestedScrollSource.UserInput) return Offset.Zero
                if (latestShowAllState.value || latestLastIndexState.value <= 0) return Offset.Zero
                if (nestedLocked[0] == -1) return Offset.Zero
                nestedAccumX[0] += available.x
                nestedAccumY[0] += available.y
                if (nestedLocked[0] == 0) {
                    if (abs(nestedAccumY[0]) >= swipeVertCancelPx && abs(nestedAccumX[0]) < abs(nestedAccumY[0]) * swipeRatio) {
                        nestedLocked[0] = -1
                        return Offset.Zero
                    }
                    if (abs(nestedAccumX[0]) < swipeLockPx) return Offset.Zero
                    if (abs(nestedAccumX[0]) < abs(nestedAccumY[0]) * swipeRatio) {
                        nestedLocked[0] = -1
                        return Offset.Zero
                    }
                    nestedLocked[0] = 1
                    nestedLockStartX[0] = nestedAccumX[0]
                    return Offset(available.x, 0f)
                }
                if (available.x == 0f) return Offset.Zero
                applySwipeDrag(nestedAccumX[0] - nestedLockStartX[0])
                return Offset(available.x, 0f)
            }

            override suspend fun onPreFling(available: Velocity): Velocity {
                val locked = nestedLocked[0]
                val effective = nestedAccumX[0] - nestedLockStartX[0]
                nestedAccumX[0] = 0f
                nestedAccumY[0] = 0f
                nestedLockStartX[0] = 0f
                nestedLocked[0] = 0
                if (locked != 1) return Velocity.Zero
                settleSwipe(effective, available.x)
                return Velocity(available.x, 0f)
            }
        }
    }

    val swipeModifier = Modifier
        .nestedScroll(swipeNestedConnection)
        .pointerInput(stateKey) {
            val minLockPx = maxOf(viewConfiguration.touchSlop, swipeLockPx)
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                var accumX = 0f
                var accumY = 0f
                var lockStartX = 0f
                var lockedH = false
                var aborted = false
                var lockMs = down.uptimeMillis
                var prevMs = down.uptimeMillis
                var prevX = 0f
                var lastMs = down.uptimeMillis
                var lastX = 0f
                while (true) {
                    val event = awaitPointerEvent(PointerEventPass.Main)
                    val change = event.changes.firstOrNull { it.id == down.id } ?: break
                    if (!change.pressed) break
                    if (change.isConsumed) {
                        aborted = true
                        break
                    }
                    val delta = change.position - change.previousPosition
                    accumX += delta.x
                    accumY += delta.y
                    val nowMs = change.uptimeMillis
                    if (!lockedH) {
                        if (abs(accumY) >= swipeVertCancelPx && abs(accumX) < abs(accumY) * swipeRatio) {
                            aborted = true
                            break
                        }
                        if (abs(accumX) < minLockPx) continue
                        if (abs(accumX) < abs(accumY) * swipeRatio || latestShowAllState.value || latestLastIndexState.value <= 0) {
                            aborted = true
                            break
                        }
                        lockedH = true
                        lockStartX = accumX
                        lockMs = nowMs
                        prevMs = nowMs
                        prevX = accumX
                        lastMs = nowMs
                        lastX = accumX
                        change.consume()
                        continue
                    }
                    if (nowMs - prevMs >= 16L) {
                        prevMs = lastMs
                        prevX = lastX
                    }
                    lastMs = nowMs
                    lastX = accumX
                    change.consume()
                    applySwipeDrag(accumX - lockStartX)
                }
                if (lockedH) {
                    if (aborted) {
                        swipeScope.launch {
                            if (latestReduceState.value) dragOffset.snapTo(0f)
                            else dragOffset.animateTo(0f, tween(220, easing = stepEase))
                        }
                    } else {
                        val effectiveDrag = accumX - lockStartX
                        val totalSec = ((lastMs - lockMs).coerceAtLeast(1L)) / 1000f
                        val recentSec = ((lastMs - prevMs).coerceAtLeast(1L)) / 1000f
                        val avgVel = effectiveDrag / totalSec
                        val instVel = (lastX - prevX) / recentSec
                        val vel = if (abs(instVel) > abs(avgVel)) instVel else avgVel
                        settleSwipe(effectiveDrag, vel)
                    }
                }
            }
        }

    fun toggleShowAll() {
        if (steps.size > 1) {
            val next = !showAll
            pendingScrollToAllIndex = if (next) current else -1
            showAll = next
            Diagnostics.log("math_steps.toggle_show_all", "show_all" to next, "index" to current)
            if (!next) actions.onScrollToTop()
        }
    }

    val latestViewState = rememberUpdatedState(view)
    val latestMessageState = rememberUpdatedState(message)
    val latestOriginalState = rememberUpdatedState(original)
    val latestExpandedState = rememberUpdatedState(expanded)
    val latestSimplifiedState = rememberUpdatedState(simplified)
    val latestMaxReachedState = rememberUpdatedState(maxReached)
    val latestSimplifyingState = rememberUpdatedState(simplifying)
    val latestActionsState = rememberUpdatedState(actions)

    fun triggerSimplify() {
        val msg = latestMessageState.value
        if (latestSimplifyingState.value || msg.id.toIntOrNull() == null) return
        val target = latestViewState.value
        val actionSet = latestActionsState.value
        val targetBodyNorm = target.body.replace(Regex("\\s+"), " ").trim()
        simplifying = true
        simplifyingAll = false
        simplifyError = null
        simplifyStatus = null
        actionSet.onSimplify(msg, target.sourceIndex, target.partIndex) { parts, error ->
            simplifying = false
            if (parts.isNullOrEmpty()) simplifyError = error ?: "やさしい説明を作れませんでした"
            else if (target.partIndex == null && parts.size == 1 &&
                parts[0].body.replace(Regex("\\s+"), " ").trim() == targetBodyNorm
            ) {
                simplifyError = "元の説明と同じ内容になったため、やさしい説明を作れませんでした"
                Diagnostics.log("math_steps.simplify_unchanged", "index" to target.sourceIndex)
            } else {
                expanded = latestExpandedState.value + (target.sourceIndex to parts)
                simplified = latestSimplifiedState.value - target.sourceIndex
                quoteRevealIndex = -1
                quoteRevealOriginal = false
                val returnedDepth = parts.getOrNull(target.partIndex ?: 0)?.depth
                    ?: if (target.partIndex != null) 2 else 1
                simplifyStatus = if (target.partIndex != null) {
                    if (returnedDepth >= 3) {
                        "さらにやさしく書き直しました（Lv.$returnedDepth・${parts.size}ステップ）。気になる箇所を選んで「わからない」でも聞けます"
                    } else {
                        "さらにやさしく書き直しました（Lv.$returnedDepth・${parts.size}ステップ）"
                    }
                } else {
                    "やさしい説明に分けました（${parts.size}ステップ）"
                }
            }
        }
    }

    fun triggerSimplifyAll() {
        val msg = latestMessageState.value
        if (latestSimplifyingState.value || msg.id.toIntOrNull() == null) return
        val prevView = latestViewState.value
        val prevSourceIndex = prevView.sourceIndex
        val prevPartIndex = prevView.partIndex
        val actionSet = latestActionsState.value
        simplifying = true
        simplifyingAll = true
        simplifyError = null
        simplifyStatus = null
        actionSet.onSimplifyAll(msg) { nextExpanded, error ->
            simplifying = false
            simplifyingAll = false
            if (nextExpanded.isNullOrEmpty()) simplifyError = error ?: "やさしい説明を作れませんでした"
            else {
                expanded = nextExpanded
                simplified = emptyMap()
                val rebuilt = buildMathStepViews(latestOriginalState.value, nextExpanded)
                val matched = (if (prevPartIndex != null) {
                    rebuilt.indexOfFirst { it.sourceIndex == prevSourceIndex && it.partIndex == prevPartIndex }
                } else -1).let { idx ->
                    if (idx >= 0) idx else rebuilt.indexOfFirst { it.sourceIndex == prevSourceIndex }
                }
                val prevIndex = latestCurrentState.value
                val prevMaxReached = latestMaxReachedState.value
                val targetIndex = (if (matched >= 0) matched else prevIndex).coerceIn(0, rebuilt.lastIndex)
                val nextMaxReached = maxOf(prevMaxReached, targetIndex).coerceAtMost(rebuilt.lastIndex)
                current = targetIndex
                maxReached = nextMaxReached
                savedCurrent = targetIndex
                quoteRevealIndex = -1
                quoteRevealOriginal = false
                if (targetIndex != prevIndex) {
                    actionSet.onProgress(msg, targetIndex, nextMaxReached)
                }
                simplifyStatus = "全ステップをやさしい説明に分けました（計${rebuilt.size}ステップ）"
            }
        }
    }

    var tapEffectToken by remember(stateKey) { mutableLongStateOf(0L) }
    var tapEffectPos by remember(stateKey) { mutableStateOf(Offset.Unspecified) }
    var tapEffectAll by remember(stateKey) { mutableStateOf(false) }
    val tapRippleProgress = remember(stateKey) { Animatable(1f) }
    val tapBadgeProgress = remember(stateKey) { Animatable(1f) }
    val simplifyBtnScale = remember(stateKey) { Animatable(1f) }
    LaunchedEffect(tapEffectToken) {
        if (tapEffectToken == 0L) return@LaunchedEffect
        launch {
            if (reduce) {
                tapRippleProgress.snapTo(1f)
            } else {
                tapRippleProgress.snapTo(0f)
                tapRippleProgress.animateTo(1f, tween(520, easing = PlaygroundMotion.WebEaseOut))
            }
        }
        launch {
            tapBadgeProgress.snapTo(0f)
            tapBadgeProgress.animateTo(1f, tween(if (reduce) 700 else 920, easing = LinearEasing))
        }
        launch {
            if (!reduce) {
                simplifyBtnScale.snapTo(1f)
                simplifyBtnScale.animateTo(0.92f, tween(110, easing = FastOutSlowInEasing))
                simplifyBtnScale.animateTo(1.06f, tween(140, easing = FastOutSlowInEasing))
                simplifyBtnScale.animateTo(1f, tween(150, easing = FastOutSlowInEasing))
            }
        }
    }
    val latestTriggerSimplify = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && !latestSimplifyingState.value && latestMessageState.value.id.toIntOrNull() != null) {
            tapEffectPos = pos
            tapEffectAll = false
            tapEffectToken += 1
        }
        triggerSimplify()
    })
    val latestTriggerSimplifyAll = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && !latestSimplifyingState.value && latestMessageState.value.id.toIntOrNull() != null) {
            tapEffectPos = pos
            tapEffectAll = true
            tapEffectToken += 1
        }
        triggerSimplifyAll()
    })
    val tapJobRef = remember(stateKey) { arrayOfNulls<Job>(1) }
    val tapCountRef = remember(stateKey) { intArrayOf(0) }
    val tapLastMsRef = remember(stateKey) { longArrayOf(0L) }
    DisposableEffect(stateKey) {
        onDispose {
            tapJobRef[0]?.cancel()
            tapJobRef[0] = null
        }
    }
    val bodyMultiTapModifier = Modifier.pointerInput(stateKey) {
        val slop = viewConfiguration.touchSlop
        awaitEachGesture {
            val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Final)
            val downMs = down.uptimeMillis
            val startPos = down.position
            var moved = false
            var upMs = downMs
            while (true) {
                val event = awaitPointerEvent(PointerEventPass.Final)
                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                if ((change.position - startPos).getDistance() > slop) moved = true
                if (!change.pressed) {
                    upMs = change.uptimeMillis
                    break
                }
            }
            if (!moved && (upMs - downMs) <= 350L) {
                if (latestShowAllState.value) {
                    tapJobRef[0]?.cancel()
                    tapJobRef[0] = null
                    tapCountRef[0] = 0
                } else {
                    val now = upMs
                    if (now - tapLastMsRef[0] <= 400L) {
                        tapCountRef[0] += 1
                    } else {
                        tapJobRef[0]?.cancel()
                        tapJobRef[0] = null
                        tapCountRef[0] = 1
                    }
                    tapLastMsRef[0] = now
                    tapJobRef[0]?.cancel()
                    tapJobRef[0] = null
                    if (tapCountRef[0] == 2) {
                        tapJobRef[0] = swipeScope.launch {
                            delay(320L)
                            tapCountRef[0] = 0
                            if (!latestShowAllState.value) {
                                latestTriggerSimplify.value(startPos)
                            }
                        }
                    } else if (tapCountRef[0] >= 3) {
                        tapCountRef[0] = 0
                        latestTriggerSimplifyAll.value(startPos)
                    }
                }
            }
        }
    }

    val stickySurfaceBg = if (web.isLight) Color(0xFAF8FAFC) else Color(0xF80F172A)
    val accentColor = if (web.isLight) web.theme.t700 else web.theme200
    val headerBadge = if (showAllActive) "" else mathStepBadgeText(view)
    val targetProgress = if (showAllActive) 1f else ((current + 1).toFloat() / steps.size.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f)
    val animatedProgress by animateFloatAsState(
        targetValue = targetProgress,
        animationSpec = if (reduce) snap() else tween(durationMillis = stepDurationMs, easing = stepEase),
        label = "math steps progress",
    )
    val stickyHeaderHeightDp = with(density) {
        if (headerHeightPx > 0) headerHeightPx.toDp() else 52.dp
    }
    // Render content first and the sticky header last inside a Box so hit-testing always gives the
    // sticky header (and its 「1つずつ」 button) priority over tall all-steps cards beneath it.
    Box(
        Modifier
            .fillMaxWidth()
            .onGloballyPositioned { coords ->
                containerHeightPx = coords.size.height
                stickyMetrics?.containerHeightPx = coords.size.height
                val itemCoords = itemCoordsRef?.coords
                if (itemCoords != null && itemCoords.isAttached && coords.isAttached) {
                    val offsetInItem = itemCoords.localPositionOf(coords, Offset.Zero).y
                    containerOffsetInItemPx = offsetInItem
                    stickyMetrics?.containerOffsetInItemPx = offsetInItem
                }
            }
            .semantics { contentDescription = "数学ステップ解説" },
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                .padding(top = stickyHeaderHeightDp + 10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
        fun jumpFromShowAll(idx: Int) {
            if (!showAll) return
            showAll = false
            goTo(idx, source = "card_jump", scrollToTop = true)
        }

        if (showAllActive) {
            // Render all-steps directly outside AnimatedContent / SizeTransform(clip=true) /
            // graphicsLayer / clipToBounds and disable nested SelectionContainer so tapping any
            // step card or 「ここから」 reliably switches back to single-step mode.
            CompositionLocalProvider(
                LocalSvgAnimation provides config.animation,
                LocalMessageSelectionEnabled provides false,
            ) {
                Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    steps.forEachIndexed { idx, stepItem ->
                        key(stepItem.index, stepItem.sourceIndex, stepItem.partIndex) {
                            val isCurrent = idx == current
                            val stepBody = if (stepItem.expanded) stepItem.body else (simplified[stepItem.sourceIndex] ?: stepItem.body)
                            Column(
                                Modifier.fillMaxWidth()
                                    .onGloballyPositioned { coords ->
                                        if (pendingScrollToAllIndex == idx) {
                                            pendingScrollToAllIndex = -1
                                            val targetTop = coords.positionInRoot().y
                                            val guard = headerBottomRootYRef[0] + with(density) { 10.dp.toPx() }
                                            val delta = targetTop - guard
                                            if (abs(delta) > 4f) {
                                                actions.onScrollByPx(delta)
                                            }
                                        }
                                    }
                                    .clip(RoundedCornerShape(10.dp))
                                    .border(
                                        1.dp,
                                        if (isCurrent) web.theme.rgb(0.45f) else web.lineSoft,
                                        RoundedCornerShape(10.dp),
                                    )
                                    .background(
                                        if (isCurrent) web.theme.rgb(if (web.isLight) 0.07f else 0.10f)
                                        else Color.Transparent
                                    )
                                    .clickable(role = Role.Button) { jumpFromShowAll(idx) }
                                    .padding(horizontal = 10.dp, vertical = 8.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Row(
                                    Modifier.fillMaxWidth()
                                        .heightIn(min = 32.dp)
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable(role = Role.Button) { jumpFromShowAll(idx) }
                                        .padding(vertical = 2.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Text(
                                        "ステップ ${idx + 1}",
                                        fontSize = 11.sp,
                                        lineHeight = 15.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = accentColor,
                                    )
                                    if (stepItem.problemLabel.isNotBlank()) {
                                        MathStepProblemBadge(stepItem.problemLabel)
                                    }
                                    val itemBadge = mathStepBadgeText(stepItem)
                                    if (itemBadge.isNotEmpty()) {
                                        MathStepBadge(itemBadge, accentColor)
                                    }
                                    if (stepItem.title.isNotBlank()) {
                                        Text(
                                            stepItem.title,
                                            fontSize = 11.sp,
                                            lineHeight = 15.sp,
                                            color = web.muted,
                                            modifier = Modifier.weight(1f),
                                        )
                                    } else {
                                        Spacer(Modifier.weight(1f))
                                    }
                                    Text(
                                        "ここから",
                                        fontSize = 10.sp,
                                        lineHeight = 14.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = accentColor,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(999.dp))
                                            .border(1.dp, web.theme.rgb(if (web.isLight) 0.30f else 0.38f), RoundedCornerShape(999.dp))
                                            .background(web.theme.rgb(if (web.isLight) 0.08f else 0.14f))
                                            .clickable(role = Role.Button) { jumpFromShowAll(idx) }
                                            .padding(horizontal = 8.dp, vertical = 3.dp),
                                    )
                                }
                                val itemRepair = remember(message.id, stepItem.sourceIndex, stepItem.partIndex) {
                                    MathSvgRepairHandler { diagramIndex, done ->
                                        actions.onRepairDiagram(message, stepItem.sourceIndex, stepItem.partIndex, diagramIndex, done)
                                    }
                                }
                                val itemSvgCounter = remember(stepItem.index, stepBody) { intArrayOf(0) }
                                CompositionLocalProvider(
                                    LocalMathSvgRepair provides itemRepair,
                                    LocalMathSvgIndexCounter provides itemSvgCounter,
                                ) {
                                    MathStepsSectionBody(
                                        stepBody, loader, onOpen, startCollapsed, canvasMode,
                                        flashQuote = null, flashAlpha = 0f, onQuoteFlashLocated = null,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        } else {
            val currentBodyVersion = view.body.hashCode() * 31 + (simplified[view.sourceIndex]?.hashCode() ?: 0) + if (view.expanded) 1 else 0
            val renderKey = MathStepRenderKey(showAll = false, index = current, version = currentBodyVersion)
            val dragVisualPx = if (reduce) 0f else dragOffset.value
            val simplifyGlowAlpha = if (simplifying && !reduce) {
                val pulseTransition = rememberInfiniteTransition(label = "math simplify pulse")
                pulseTransition.animateFloat(
                    initialValue = 0.16f,
                    targetValue = 0.56f,
                    animationSpec = infiniteRepeatable(
                        animation = tween(680, easing = FastOutSlowInEasing),
                        repeatMode = RepeatMode.Reverse,
                    ),
                    label = "math simplify glow alpha",
                ).value
            } else if (simplifying) {
                0.35f
            } else {
                0f
            }

            Box(
                Modifier
                    .fillMaxWidth()
                    .onSizeChanged { stageWidthPx = it.width }
                    .then(
                        if (simplifyGlowAlpha > 0f) {
                            Modifier.border(
                                1.5.dp,
                                (if (simplifyingAll) Color(0xFFA855F7) else web.theme.rgb(1f)).copy(alpha = simplifyGlowAlpha),
                                RoundedCornerShape(12.dp),
                            )
                        } else Modifier
                    )
                    .clipToBounds()
                    .then(swipeModifier)
                    .then(bodyMultiTapModifier),
            ) {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .graphicsLayer { translationX = dragVisualPx },
                ) {
                    AnimatedContent(
                        targetState = renderKey,
                        transitionSpec = {
                            val skipAnim = reduce || (instantTransitionIndex >= 0 && targetState.index == instantTransitionIndex)
                            val sizeTransform = SizeTransform(clip = true) { _, _ ->
                                if (skipAnim) snap<IntSize>() else tween<IntSize>(stepDurationMs, easing = stepEase)
                            }
                            if (skipAnim) {
                                ContentTransform(
                                    targetContentEnter = EnterTransition.None,
                                    initialContentExit = ExitTransition.None,
                                    sizeTransform = sizeTransform,
                                )
                            } else if (targetState.index == initialState.index) {
                                ContentTransform(
                                    targetContentEnter = fadeIn(tween(220, easing = stepEase)),
                                    initialContentExit = fadeOut(tween(150, easing = stepEase)),
                                    sizeTransform = sizeTransform,
                                )
                            } else {
                                val forward = targetState.index > initialState.index
                                ContentTransform(
                                    targetContentEnter = slideInHorizontally(tween(stepDurationMs, easing = stepEase)) { fullWidth ->
                                        if (forward) fullWidth + stepGapPx else -(fullWidth + stepGapPx)
                                    },
                                    initialContentExit = slideOutHorizontally(tween(stepDurationMs, easing = stepEase)) { fullWidth ->
                                        if (forward) -(fullWidth + stepGapPx) else fullWidth + stepGapPx
                                    },
                                    sizeTransform = sizeTransform,
                                )
                            }
                        },
                        label = "math step content",
                    ) { state ->
                        if (instantTransitionIndex == state.index) {
                            LaunchedEffect(state.index, appliedFlashToken, appliedJumpToken) {
                                instantTransitionIndex = -1
                            }
                        }
                        val stepView = steps.getOrNull(state.index) ?: view
                        val storedBody = if (stepView.expanded) stepView.body else simplified[stepView.sourceIndex]
                        val revealOriginal = quoteRevealOriginal && quoteRevealIndex == state.index && !stepView.expanded
                        val easyBody = if (revealOriginal) null else storedBody
                        val canRestore = stepView.expanded || storedBody != null
                        val singleRepair = remember(message.id, stepView.sourceIndex, stepView.partIndex) {
                            MathSvgRepairHandler { diagramIndex, done ->
                                actions.onRepairDiagram(message, stepView.sourceIndex, stepView.partIndex, diagramIndex, done)
                            }
                        }
                        val singleSvgCounter = remember(stepView.index, easyBody ?: stepView.body) { intArrayOf(0) }
                        CompositionLocalProvider(
                            LocalSvgAnimation provides config.animation,
                            LocalMathSvgRepair provides singleRepair,
                            LocalMathSvgIndexCounter provides singleSvgCounter,
                        ) {
                            if (easyBody != null) {
                                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                    MathStepsSectionBody(
                                        easyBody, loader, onOpen, startCollapsed, canvasMode,
                                        flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
                                    )
                                    if (canRestore) {
                                        Text(
                                            "元の説明に戻す",
                                            fontSize = 11.sp,
                                            color = web.theme300,
                                            modifier = Modifier.clip(RoundedCornerShape(6.dp))
                                                .clickable(role = Role.Button) {
                                                    val sourceIndex = stepView.sourceIndex
                                                    var restoredIndex = current
                                                    if (stepView.expanded) {
                                                        val without = expanded - sourceIndex
                                                        val nextSteps = buildMathStepViews(original, without)
                                                        val first = nextSteps.indexOfFirst { it.sourceIndex == sourceIndex }
                                                            .takeIf { it >= 0 } ?: 0
                                                        expanded = without
                                                        simplified = simplified - sourceIndex
                                                        current = first.coerceIn(0, nextSteps.lastIndex)
                                                        if (maxReached > nextSteps.lastIndex) maxReached = nextSteps.lastIndex
                                                        restoredIndex = current
                                                    } else {
                                                        simplified = simplified - sourceIndex
                                                    }
                                                    savedCurrent = restoredIndex
                                                    simplifyStatus = "元の説明に戻しました"
                                                    actions.onRestoreOriginal(message, sourceIndex, restoredIndex)
                                                }
                                                .padding(vertical = 6.dp, horizontal = 4.dp),
                                        )
                                    }
                                }
                            } else {
                                MathStepsSectionBody(
                                    stepView.body, loader, onOpen, startCollapsed, canvasMode,
                                    flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
                                )
                            }
                        }
                    }
                }
                // Tap-triggered simplify ripple & floating badge overlay (double/triple tap).
                MathStepsTapEffectOverlay(
                    token = tapEffectToken,
                    tapPos = tapEffectPos,
                    allSteps = tapEffectAll,
                    rippleProgress = tapRippleProgress.value,
                    badgeProgress = tapBadgeProgress.value,
                    reduce = reduce,
                    accentColor = accentColor,
                )
            }
        }

        if (!showAllActive) {
        simplifyError?.let { errText ->
            Text(errText,
                fontSize = 11.sp, lineHeight = 16.sp, color = Tw.rose300)
        }
        simplifyStatus?.takeIf { simplifyError == null }?.let { statusText ->
            Text(statusText,
                fontSize = 11.sp, lineHeight = 16.sp, color = web.muted)
        }

        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            // Web `.math-steps-actions`: the large next/finish button first, then the small actions.
            WebButton(
                onClick = { if (current < lastIndex) goTo(current + 1, source = "next", scrollToTop = true) },
                modifier = Modifier.fillMaxWidth().heightIn(min = 44.dp),
                variant = if (current < lastIndex) WebButtonVariant.Primary else WebButtonVariant.Gray,
                enabled = current < lastIndex,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 22.dp, vertical = 12.dp),
                fontSize = 14.sp,
            ) { Text(if (current < lastIndex) "わかった、次へ" else "完了") }
        }

        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            WebButton(
                onClick = { goTo(current - 1, source = "prev", scrollToTop = true) },
                variant = WebButtonVariant.Gray,
                enabled = current > 0,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                fontSize = 12.sp,
            ) { Text("前へ") }
            Text(
                "最初から",
                fontSize = 11.sp,
                color = web.muted,
                modifier = Modifier.clip(RoundedCornerShape(6.dp))
                    .clickable(enabled = current > 0, role = Role.Button) { goTo(0, source = "restart", scrollToTop = true) }
                    .padding(vertical = 10.dp, horizontal = 6.dp),
            )
            Spacer(Modifier.weight(1f))
            val btnScale = simplifyBtnScale.value
            WebButton(
                onClick = { triggerSimplify() },
                onLongClick = { triggerSimplifyAll() },
                modifier = Modifier.graphicsLayer {
                    scaleX = btnScale
                    scaleY = btnScale
                },
                variant = WebButtonVariant.Gray,
                enabled = !simplifying && message.id.toIntOrNull() != null,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                fontSize = 12.sp,
            ) {
                FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 12.dp)
                Text(
                    when {
                        simplifying && simplifyingAll -> "全ステップをやさしくしています…"
                        simplifying -> "やさしくしています…"
                        else -> "もっとやさしく"
                    }
                )
            }
        }
        }
        }

        // Sticky header placed last in the Box so it stays above all step cards for both drawing and hit-testing.
        Column(
            Modifier
                .align(Alignment.TopStart)
                .fillMaxWidth()
                .offset {
                    val maxShift = (containerHeightPx - headerHeightPx).coerceAtLeast(0)
                    val info = stickyControlsTopOffsetPx?.invoke()
                    val itemTopFromViewportTop = info?.first
                    val offsetInItem = containerOffsetInItemPx
                    val shiftPx = if (itemTopFromViewportTop != null && !offsetInItem.isNaN()) {
                        val mathTopFromViewportTop = itemTopFromViewportTop + offsetInItem
                        (-mathTopFromViewportTop).roundToInt().coerceIn(0, maxShift)
                    } else if (itemTopFromViewportTop != null) {
                        (-itemTopFromViewportTop).coerceIn(0, maxShift)
                    } else {
                        0
                    }
                    IntOffset(0, shiftPx)
                }
                .zIndex(4f)
                .onSizeChanged {
                    headerHeightPx = it.height
                    stickyMetrics?.headerHeightPx = it.height
                }
                .onGloballyPositioned { coords ->
                    headerBottomRootYRef[0] = coords.positionInRoot().y + coords.size.height.toFloat()
                }
                .clip(RoundedCornerShape(8.dp))
                .background(stickySurfaceBg)
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = {},
                ),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                .background(web.theme.rgb(if (web.isLight) 0.06f else 0.10f))
                .padding(horizontal = 10.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FaIcon(R.drawable.fa_solid_lightbulb, null, size = 12.dp, tint = web.theme300)
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        if (showAllActive) "全 ${steps.size} ステップ" else "ステップ ${current + 1} / ${steps.size}",
                        fontSize = 12.sp,
                        lineHeight = 17.sp,
                        fontWeight = FontWeight.Bold,
                        color = accentColor,
                    )
                    if (!showAllActive && view.problemLabel.isNotBlank()) {
                        MathStepProblemBadge(view.problemLabel)
                    }
                    if (headerBadge.isNotEmpty()) {
                        MathStepBadge(headerBadge, accentColor)
                    }
                }
                if (!showAllActive && title.isNotBlank()) {
                    AnimatedContent(
                        targetState = current to title,
                        transitionSpec = {
                            if (reduce || targetState.first == initialState.first) {
                                EnterTransition.None togetherWith ExitTransition.None
                            } else {
                                val forward = targetState.first > initialState.first
                                (fadeIn(tween(240, easing = stepEase)) +
                                    slideInHorizontally(tween(280, easing = stepEase)) { if (forward) titleSlidePx else -titleSlidePx }) togetherWith
                                    (fadeOut(tween(140, easing = stepEase)) +
                                        slideOutHorizontally(tween(200, easing = stepEase)) { if (forward) -titleSlidePx else titleSlidePx })
                            }
                        },
                        label = "math step title",
                    ) { (_, stepTitle) ->
                        Text(stepTitle, fontSize = 11.sp, lineHeight = 16.sp, color = web.muted)
                    }
                }
            }
            if (steps.size > 1) {
                Box(
                    Modifier
                        .heightIn(min = 32.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .clickable(role = Role.Button) { toggleShowAll() }
                        .padding(vertical = 2.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        if (showAllActive) "1つずつ" else "すべて表示",
                        fontSize = 11.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.Bold,
                        color = accentColor,
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .border(1.dp, web.lineStrong, RoundedCornerShape(999.dp))
                            .background(web.theme.rgb(if (web.isLight) 0.06f else 0.12f))
                            .padding(horizontal = 10.dp, vertical = 5.dp),
                    )
                }
            }
        }
        Box(
            Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(999.dp))
                .background(if (web.isLight) Color(0x140F172A) else Color(0x2994A3B8)),
        ) {
            Box(
                Modifier.fillMaxWidth(animatedProgress).fillMaxHeight().clip(RoundedCornerShape(999.dp))
                    .background(if (web.isLight) web.theme.t700 else web.theme300),
            )
        }
        }
    }
}

@Composable
private fun MathStepProblemBadge(text: String) {
    val web = LocalWebPalette.current
    val fg = if (web.isLight) Color(0xFF92400E) else Color(0xFFFDE68A)
    val border = if (web.isLight) Color(0x59D97706) else Color(0x66FBBF24)
    val bg = if (web.isLight) Color(0x1FF59E0B) else Color(0x24F59E0B)
    Text(
        text,
        fontSize = 10.sp,
        lineHeight = 13.sp,
        fontWeight = FontWeight.Bold,
        color = fg,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .border(1.dp, border, RoundedCornerShape(999.dp))
            .background(bg)
            .padding(horizontal = 7.dp, vertical = 2.dp),
    )
}

/** `#math-steps-gear` in the prompt bar: a cog inside the 数学ステップ chip. */
@Composable
private fun MathStepBadge(text: String, accentColor: Color) {
    val web = LocalWebPalette.current
    Text(
        text,
        fontSize = 10.sp,
        lineHeight = 13.sp,
        fontWeight = FontWeight.Bold,
        color = accentColor,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .border(1.dp, web.theme.rgb(if (web.isLight) 0.30f else 0.35f), RoundedCornerShape(999.dp))
            .background(web.theme.rgb(if (web.isLight) 0.10f else 0.14f))
            .padding(horizontal = 7.dp, vertical = 2.dp),
    )
}

/**
 * Renders one step body split into visual cards (`説明` / `ノートに書く式` / `答え`) matching Web CSS.
 * Legacy steps without section headings render inside a subtle bordered container.
 */
@Composable
private fun MathStepsSectionBody(
    markdown: String,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    canvasMode: Boolean,
    flashQuote: String? = null,
    flashAlpha: Float = 0f,
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
    stickyControlsTopOffsetPx: (() -> Pair<Int, Int>?)? = null,
    stickyMetrics: MathStickyHeaderMetrics? = null,
) {
    val web = LocalWebPalette.current
    val normalized = remember(markdown) { normalizeMathStepSlashFractions(markdown) }
    val sections = remember(normalized) { parseMathStepSections(normalized) }
    val shape = RoundedCornerShape(10.dp)
    if (sections.isEmpty()) {
        Box(
            Modifier.fillMaxWidth()
                .clip(shape)
                .border(1.dp, web.lineSoft, shape)
                .background(if (web.isLight) Color(0x060F172A) else Color(0x0A94A3B8))
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            MarkdownText(
                normalized, loader, onOpen, startCollapsed, canvasMode,
                flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
            )
        }
        return
    }
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        sections.forEach { sec ->
            val iconRes = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> R.drawable.fa_solid_comment_dots
                MathStepSectionKind.CALC -> R.drawable.fa_solid_pen
                MathStepSectionKind.ANSWER -> R.drawable.fa_solid_check_circle
            }
            val borderColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> web.lineSoft
                MathStepSectionKind.CALC -> web.theme.rgb(if (web.isLight) 0.28f else 0.34f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Color(0x52059669) else Color(0x6B10B981)
            }
            val barColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Tw.slate500 else Color(0x9994A3B8)
                MathStepSectionKind.CALC -> if (web.isLight) web.theme.t700 else web.theme.rgb(0.90f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Tw.emerald600 else Tw.emerald500
            }
            val bgColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Color(0x080F172A) else Color(0x0F94A3B8)
                MathStepSectionKind.CALC -> web.theme.rgb(if (web.isLight) 0.06f else 0.08f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Color(0x1410B981) else Color(0x1710B981)
            }
            val headColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Tw.slate600 else web.muted
                MathStepSectionKind.CALC -> if (web.isLight) web.theme.t700 else web.theme200
                MathStepSectionKind.ANSWER -> if (web.isLight) Tw.emerald700 else Tw.emerald300
            }
            Column(
                Modifier.fillMaxWidth()
                    .clip(shape)
                    .background(bgColor)
                    .drawBehind {
                        drawRect(barColor, topLeft = Offset.Zero, size = Size(3.dp.toPx(), size.height))
                    }
                    .border(1.dp, borderColor, shape)
                    .padding(start = 13.dp, end = 11.dp, top = 9.dp, bottom = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    FaIcon(iconRes, null, size = 11.dp, tint = headColor)
                    Text(
                        sec.label,
                        fontSize = 11.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.Bold,
                        color = headColor,
                    )
                }
                MarkdownText(
                    sec.body, loader, onOpen, startCollapsed, canvasMode,
                    flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
                )
            }
        }
    }
}
