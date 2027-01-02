package com.minashin1120.aiplayground.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.ContentTransform
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.AnimationVector1D
import androidx.compose.animation.core.Easing
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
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
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.Velocity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import com.minashin1120.aiplayground.MathStepsSimplifyStreamState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.MathStepView
import com.minashin1120.aiplayground.data.MathStepsConfig
import com.minashin1120.aiplayground.data.clampMathStepDragOffset
import com.minashin1120.aiplayground.data.mathStepBadgeText
import com.minashin1120.aiplayground.data.mathStepSwipeDistanceThreshold
import com.minashin1120.aiplayground.data.resolveMathStepSwipeDelta
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Display and navigation callbacks grouped to keep Composable parameter lists compact. */
internal class MathStepsDisplayParams(
    val externalSimplifying: Boolean,
    val externalSimplifyingAllValue: Boolean,
    val loader: FileBytesLoader?,
    val onOpen: (String) -> Unit,
    val startCollapsed: Boolean,
    val canvasMode: Boolean,
    val flashToken: Long,
    val flashQuote: String?,
    val flashAlpha: Float,
    val onQuoteFlashLocated: ((Float) -> Unit)?,
    val stickyControlsTopOffsetPx: (() -> Pair<Int, Int>?)?,
    val stickyMetrics: MathStickyHeaderMetrics?,
    val jumpStepIndex: Int?,
    val jumpStepToken: Long,
)

internal data class MathStepRenderKey(
    val navTick: Int,
    val navDir: Int,
    val stepIndex: Int,
)

internal class MathStepsTapEffectState(
    val modifier: Modifier,
    val token: Long,
    val tapPos: Offset,
    val allSteps: Boolean,
    val mode: String,
    val rippleProgress: Float,
    val badgeProgress: Float,
    val simplifyBtnScale: Float,
    val whyBtnScale: Float,
)

internal class MathStepsSingleStepParams(
    val steps: List<MathStepView>,
    val current: Int,
    val lastIndex: Int,
    val view: MathStepView,
    val simplified: Map<Int, String>,
    val message: ChatMessage,
    val actions: MathStepsActions,
    val config: MathStepsConfig,
    val streaming: Boolean,
    val streamPendingKind: String,
    val isSimplifying: Boolean,
    val isSimplifyingAll: Boolean,
    val simplifyOldBody: String,
    val activeSimplifyStream: MathStepsSimplifyStreamState?,
    val renderKey: MathStepRenderKey,
    val navTick: Int,
    val instantTransitionIndex: Int,
    val appliedFlashToken: Long,
    val appliedJumpToken: Long,
    val quoteRevealIndex: Int,
    val quoteRevealOriginal: Boolean,
    val dragVisualPx: Float,
    val reduce: Boolean,
    val stepDurationMs: Int,
    val stepEase: Easing,
    val stepGapPx: Int,
    val accentColor: Color,
)

internal class MathStepsStickyHeaderParams(
    val stepsCount: Int,
    val current: Int,
    val streaming: Boolean,
    val showAllActive: Boolean,
    val problemLabel: String,
    val headerBadge: String,
    val title: String,
    val animatedProgress: Float,
    val reduce: Boolean,
    val stepEase: Easing,
    val titleSlidePx: Int,
    val accentColor: Color,
    val stickySurfaceBg: Color,
    val containerHeightPx: Int,
    val headerHeightPx: Int,
    val containerOffsetInItemPx: Float,
    val stickyControlsTopOffsetPx: (() -> Pair<Int, Int>?)?,
    val stickyMetrics: MathStickyHeaderMetrics?,
)

@Composable
internal fun rememberMathStepsSwipeModifier(
    stateKey: String,
    current: Int,
    lastIndex: Int,
    showAllActive: Boolean,
    stageWidthPx: Int,
    reduce: Boolean,
    stepDurationMs: Int,
    stepEase: Easing,
    dragOffset: Animatable<Float, AnimationVector1D>,
    swipeScope: CoroutineScope,
    onGoTo: (Int, String, Boolean) -> Unit,
): Modifier {
    val density = LocalDensity.current
    val nestedAccumX = remember(stateKey) { floatArrayOf(0f) }
    val nestedAccumY = remember(stateKey) { floatArrayOf(0f) }
    val nestedLockStartX = remember(stateKey) { floatArrayOf(0f) }
    val nestedLocked = remember(stateKey) { intArrayOf(0) } // 0=undecided, 1=horizontal, -1=vertical
    val swipeLockPx = with(density) { 16.dp.toPx() }
    val swipeVertCancelPx = with(density) { 22.dp.toPx() }
    val swipeRatio = 1.5f
    val swipeMinThresholdPx = with(density) { 64.dp.toPx() }
    val swipeMaxThresholdPx = with(density) { 108.dp.toPx() }
    val swipeFlickMinPx = with(density) { 32.dp.toPx() }
    val swipeFlickVelocityPx = with(density) { 420.dp.toPx() }
    val swipeBoundaryMaxPx = with(density) { 28.dp.toPx() }

    val latestCurrentState = rememberUpdatedState(current)
    val latestLastIndexState = rememberUpdatedState(lastIndex)
    val latestShowAllState = rememberUpdatedState(showAllActive)
    val latestStageWidthState = rememberUpdatedState(stageWidthPx)
    val latestGoToState = rememberUpdatedState(onGoTo)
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

    return Modifier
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
}

@Composable
internal fun rememberMathStepsTapEffect(
    stateKey: String,
    showAllActive: Boolean,
    canTriggerTapEffect: Boolean,
    reduce: Boolean,
    swipeScope: CoroutineScope,
    onTriggerSimplify: () -> Unit,
    onTriggerSimplifyAll: () -> Unit,
    onTriggerWhy: () -> Unit,
    onTriggerWhyAll: () -> Unit,
): MathStepsTapEffectState {
    var tapEffectToken by remember(stateKey) { mutableLongStateOf(0L) }
    var tapEffectPos by remember(stateKey) { mutableStateOf(Offset.Unspecified) }
    var tapEffectAll by remember(stateKey) { mutableStateOf(false) }
    var tapEffectMode by remember(stateKey) { mutableStateOf("simplify") }
    val tapRippleProgress = remember(stateKey) { Animatable(1f) }
    val tapBadgeProgress = remember(stateKey) { Animatable(1f) }
    val simplifyBtnScale = remember(stateKey) { Animatable(1f) }
    val whyBtnScale = remember(stateKey) { Animatable(1f) }

    LaunchedEffect(tapEffectToken) {
        if (tapEffectToken == 0L) return@LaunchedEffect
        launch {
            if (reduce) {
                tapRippleProgress.snapTo(1f)
            } else {
                tapRippleProgress.snapTo(0f)
                val duration = if (tapEffectAll) 1080 else 900
                tapRippleProgress.animateTo(1f, tween(duration, easing = LinearEasing))
            }
        }
        launch {
            tapBadgeProgress.snapTo(0f)
            tapBadgeProgress.animateTo(1f, tween(if (reduce) 750 else 1120, easing = LinearEasing))
        }
        launch {
            if (!reduce) {
                val targetBtnScale = if (tapEffectMode == "why") whyBtnScale else simplifyBtnScale
                targetBtnScale.snapTo(1f)
                targetBtnScale.animateTo(0.92f, tween(110, easing = FastOutSlowInEasing))
                targetBtnScale.animateTo(1.06f, tween(140, easing = FastOutSlowInEasing))
                targetBtnScale.animateTo(1f, tween(150, easing = FastOutSlowInEasing))
            }
        }
    }

    val latestShowAllState = rememberUpdatedState(showAllActive)
    val latestCanTriggerState = rememberUpdatedState(canTriggerTapEffect)
    val latestTriggerSimplify = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && latestCanTriggerState.value) {
            tapEffectPos = pos
            tapEffectAll = false
            tapEffectMode = "simplify"
            tapEffectToken += 1
        }
        onTriggerSimplify()
    })
    val latestTriggerSimplifyAll = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && latestCanTriggerState.value) {
            tapEffectPos = pos
            tapEffectAll = true
            tapEffectMode = "simplify"
            tapEffectToken += 1
        }
        onTriggerSimplifyAll()
    })
    val latestTriggerWhy = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && latestCanTriggerState.value) {
            tapEffectPos = pos
            tapEffectAll = false
            tapEffectMode = "why"
            tapEffectToken += 1
        }
        onTriggerWhy()
    })
    val latestTriggerWhyAll = rememberUpdatedState<(Offset?) -> Unit>({ pos ->
        if (pos != null && latestCanTriggerState.value) {
            tapEffectPos = pos
            tapEffectAll = true
            tapEffectMode = "why"
            tapEffectToken += 1
        }
        onTriggerWhyAll()
    })

    val tapJobRef = remember(stateKey) { arrayOfNulls<Job>(1) }
    val tapCountRef = remember(stateKey) { intArrayOf(0) }
    val tapFingersRef = remember(stateKey) { intArrayOf(0) }
    val tapLastMsRef = remember(stateKey) { longArrayOf(0L) }
    DisposableEffect(stateKey) {
        onDispose {
            tapJobRef[0]?.cancel()
            tapJobRef[0] = null
        }
    }

    val bodyMultiTapModifier = Modifier.pointerInput(stateKey) {
        val slop = viewConfiguration.touchSlop
        val twoFingerSlop = slop * 1.5f
        awaitEachGesture {
            val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Final)
            val downMs = down.uptimeMillis
            val starts = mutableMapOf(down.id to down.position)
            var secondPos: Offset? = null
            var maxPointers = 1
            var moved = false
            var upMs = downMs
            while (true) {
                val event = awaitPointerEvent(PointerEventPass.Final)
                var pressedCount = 0
                for (change in event.changes) {
                    if (change.pressed) {
                        pressedCount += 1
                        if (change.id !in starts) {
                            starts[change.id] = change.position
                            if (secondPos == null && change.id != down.id) {
                                secondPos = change.position
                            }
                        }
                    } else {
                        upMs = maxOf(upMs, change.uptimeMillis)
                    }
                    val startPos = starts[change.id]
                    if (startPos != null) {
                        val allowedSlop = if (maxPointers >= 2) twoFingerSlop else slop
                        if ((change.position - startPos).getDistance() > allowedSlop) {
                            moved = true
                        }
                    }
                }
                if (pressedCount > maxPointers) maxPointers = pressedCount
                if (pressedCount == 0) break
            }
            val maxDurationMs = if (maxPointers == 2) 380L else 350L
            if (!moved && (upMs - downMs) <= maxDurationMs && (maxPointers == 1 || maxPointers == 2)) {
                if (latestShowAllState.value) {
                    tapJobRef[0]?.cancel()
                    tapJobRef[0] = null
                    tapCountRef[0] = 0
                    tapFingersRef[0] = 0
                } else {
                    val now = upMs
                    val fingerCount = maxPointers
                    val tapPos = if (fingerCount == 2 && secondPos != null) {
                        Offset((down.position.x + secondPos!!.x) / 2f, (down.position.y + secondPos!!.y) / 2f)
                    } else {
                        down.position
                    }
                    if (tapFingersRef[0] == fingerCount && now - tapLastMsRef[0] <= 400L) {
                        tapCountRef[0] += 1
                    } else {
                        tapJobRef[0]?.cancel()
                        tapJobRef[0] = null
                        tapFingersRef[0] = fingerCount
                        tapCountRef[0] = 1
                    }
                    tapLastMsRef[0] = now
                    tapJobRef[0]?.cancel()
                    tapJobRef[0] = null
                    if (tapCountRef[0] == 2) {
                        val lockedFingers = fingerCount
                        tapJobRef[0] = swipeScope.launch {
                            delay(320L)
                            tapCountRef[0] = 0
                            tapFingersRef[0] = 0
                            if (!latestShowAllState.value) {
                                if (lockedFingers == 2) latestTriggerWhy.value(tapPos)
                                else latestTriggerSimplify.value(tapPos)
                            }
                        }
                    } else if (tapCountRef[0] >= 3) {
                        val lockedFingers = fingerCount
                        tapCountRef[0] = 0
                        tapFingersRef[0] = 0
                        if (lockedFingers == 2) latestTriggerWhyAll.value(tapPos)
                        else latestTriggerSimplifyAll.value(tapPos)
                    }
                }
            }
        }
    }

    return MathStepsTapEffectState(
        modifier = bodyMultiTapModifier,
        token = tapEffectToken,
        tapPos = tapEffectPos,
        allSteps = tapEffectAll,
        mode = tapEffectMode,
        rippleProgress = tapRippleProgress.value,
        badgeProgress = tapBadgeProgress.value,
        simplifyBtnScale = simplifyBtnScale.value,
        whyBtnScale = whyBtnScale.value,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun MathStepsAllStepsList(
    steps: List<MathStepView>,
    current: Int,
    simplified: Map<Int, String>,
    message: ChatMessage,
    actions: MathStepsActions,
    config: MathStepsConfig,
    accentColor: Color,
    display: MathStepsDisplayParams,
    pendingScrollToAllIndex: Int,
    headerBottomRootYRef: FloatArray,
    onClearPendingScroll: () -> Unit,
    onJumpFromShowAll: (Int) -> Unit,
) {
    val web = LocalWebPalette.current
    val density = LocalDensity.current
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
                                    onClearPendingScroll()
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
                            .clickable(role = Role.Button) { onJumpFromShowAll(idx) }
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Row(
                            Modifier.fillMaxWidth()
                                .heightIn(min = 32.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .clickable(role = Role.Button) { onJumpFromShowAll(idx) }
                                .padding(vertical = 2.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            FlowRow(
                                Modifier.weight(1f),
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalArrangement = Arrangement.spacedBy(4.dp),
                                itemVerticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    "ステップ ${idx + 1}",
                                    fontSize = 11.sp,
                                    lineHeight = 15.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = accentColor,
                                    maxLines = 1,
                                    softWrap = false,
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
                                    )
                                }
                            }
                            Text(
                                "ここから",
                                fontSize = 10.sp,
                                lineHeight = 14.sp,
                                fontWeight = FontWeight.Bold,
                                color = accentColor,
                                maxLines = 1,
                                softWrap = false,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(999.dp))
                                    .border(1.dp, web.theme.rgb(if (web.isLight) 0.30f else 0.38f), RoundedCornerShape(999.dp))
                                    .background(web.theme.rgb(if (web.isLight) 0.08f else 0.14f))
                                    .clickable(role = Role.Button) { onJumpFromShowAll(idx) }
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
                                stepBody, display.loader, display.onOpen, display.startCollapsed, display.canvasMode,
                                flashQuote = null, flashAlpha = 0f, onQuoteFlashLocated = null,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun MathStepsSingleStepStage(
    params: MathStepsSingleStepParams,
    swipeModifier: Modifier,
    tapEffect: MathStepsTapEffectState,
    display: MathStepsDisplayParams,
    onStageWidthChanged: (Int) -> Unit,
    onClearInstantTransition: () -> Unit,
) {
    val web = LocalWebPalette.current
    val simplifyGlowAlpha = if (params.isSimplifying && params.activeSimplifyStream == null && !params.reduce) {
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
    } else if (params.isSimplifying && params.activeSimplifyStream == null) {
        0.35f
    } else {
        0f
    }

    Box(
        Modifier
            .fillMaxWidth()
            .onSizeChanged { onStageWidthChanged(it.width) }
            .then(
                if (simplifyGlowAlpha > 0f) {
                    Modifier.border(
                        1.5.dp,
                        (if (params.isSimplifyingAll) Color(0xFFA855F7) else web.theme.rgb(1f)).copy(alpha = simplifyGlowAlpha),
                        RoundedCornerShape(12.dp),
                    )
                } else Modifier
            )
            .clipToBounds()
            .then(swipeModifier)
            .then(tapEffect.modifier),
    ) {
        Box(
            Modifier
                .fillMaxWidth()
                .graphicsLayer { translationX = params.dragVisualPx },
        ) {
            AnimatedContent(
                targetState = params.renderKey,
                transitionSpec = {
                    val skipAnim = params.reduce ||
                        (params.instantTransitionIndex >= 0 && targetState.stepIndex == params.instantTransitionIndex)
                    val sizeTransform = SizeTransform(clip = true) { _, _ ->
                        if (skipAnim) snap<IntSize>() else tween<IntSize>(params.stepDurationMs, easing = params.stepEase)
                    }
                    if (skipAnim) {
                        ContentTransform(
                            targetContentEnter = EnterTransition.None,
                            initialContentExit = ExitTransition.None,
                            sizeTransform = sizeTransform,
                        )
                    } else if (targetState.navDir == 0) {
                        ContentTransform(
                            targetContentEnter = fadeIn(tween(220, easing = params.stepEase)),
                            initialContentExit = fadeOut(tween(150, easing = params.stepEase)),
                            sizeTransform = sizeTransform,
                        )
                    } else {
                        val forward = targetState.navDir > 0
                        ContentTransform(
                            targetContentEnter = slideInHorizontally(tween(params.stepDurationMs, easing = params.stepEase)) { fullWidth ->
                                if (forward) fullWidth + params.stepGapPx else -(fullWidth + params.stepGapPx)
                            },
                            initialContentExit = slideOutHorizontally(tween(params.stepDurationMs, easing = params.stepEase)) { fullWidth ->
                                if (forward) -(fullWidth + params.stepGapPx) else fullWidth + params.stepGapPx
                            },
                            sizeTransform = sizeTransform,
                        )
                    }
                },
                label = "math step content",
            ) { state ->
                val paneIdx = if (state.navTick == params.navTick) params.current else state.stepIndex
                if (params.instantTransitionIndex == paneIdx) {
                    LaunchedEffect(paneIdx, params.appliedFlashToken, params.appliedJumpToken) {
                        onClearInstantTransition()
                    }
                }
                val stepView = params.steps.getOrNull(paneIdx) ?: params.view
                val storedBody = if (stepView.expanded) stepView.body else params.simplified[stepView.sourceIndex]
                val revealOriginal = params.quoteRevealOriginal && params.quoteRevealIndex == paneIdx && !stepView.expanded
                val displayBody = (if (revealOriginal) null else storedBody) ?: stepView.body
                val singleRepair = remember(params.message.id, stepView.sourceIndex, stepView.partIndex) {
                    MathSvgRepairHandler { diagramIndex, done ->
                        params.actions.onRepairDiagram(params.message, stepView.sourceIndex, stepView.partIndex, diagramIndex, done)
                    }
                }
                val singleSvgCounter = remember(stepView.index, displayBody) { intArrayOf(0) }
                CompositionLocalProvider(
                    LocalSvgAnimation provides params.config.animation,
                    LocalMathSvgRepair provides singleRepair,
                    LocalMathSvgIndexCounter provides singleSvgCounter,
                ) {
                    MathStepsSimplifyRevealHost(
                        body = displayBody,
                        oldBody = params.simplifyOldBody.ifBlank { displayBody },
                        stream = if (state.navTick == params.navTick) params.activeSimplifyStream else null,
                        streamPendingKind = if (params.streaming && paneIdx == params.lastIndex) params.streamPendingKind else "",
                        loader = display.loader,
                        onOpen = display.onOpen,
                        startCollapsed = display.startCollapsed,
                        canvasMode = display.canvasMode,
                        flashQuote = display.flashQuote,
                        flashAlpha = display.flashAlpha,
                        onQuoteFlashLocated = display.onQuoteFlashLocated,
                    )
                }
            }
        }
        // Tap-triggered simplify/why ripple & floating badge overlay (1-finger / 2-finger double/triple tap).
        MathStepsTapEffectOverlay(
            token = tapEffect.token,
            tapPos = tapEffect.tapPos,
            allSteps = tapEffect.allSteps,
            mode = tapEffect.mode,
            rippleProgress = tapEffect.rippleProgress,
            badgeProgress = tapEffect.badgeProgress,
            reduce = params.reduce,
            accentColor = params.accentColor,
        )
    }
}

internal fun mathStepsStickyHeaderShiftPx(
    itemTopFromViewportTop: Int?,
    containerOffsetInItemPx: Float,
    containerHeightPx: Int,
    headerHeightPx: Int,
): Int {
    val maxShift = (containerHeightPx - headerHeightPx).coerceAtLeast(0)
    if (itemTopFromViewportTop == null) return 0
    return if (!containerOffsetInItemPx.isNaN()) {
        val mathTopFromViewportTop = itemTopFromViewportTop + containerOffsetInItemPx
        (-mathTopFromViewportTop).roundToInt().coerceIn(0, maxShift)
    } else {
        (-itemTopFromViewportTop).coerceIn(0, maxShift)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun MathStepsStickyHeader(
    modifier: Modifier,
    params: MathStepsStickyHeaderParams,
    onHeaderHeightChanged: (Int) -> Unit,
    onHeaderBottomRootYChanged: (Float) -> Unit,
    onToggleShowAll: () -> Unit,
) {
    val web = LocalWebPalette.current
    Column(
        modifier
            .fillMaxWidth()
            .offset {
                val info = params.stickyControlsTopOffsetPx?.invoke()
                val shiftPx = mathStepsStickyHeaderShiftPx(
                    itemTopFromViewportTop = info?.first,
                    containerOffsetInItemPx = params.containerOffsetInItemPx,
                    containerHeightPx = params.containerHeightPx,
                    headerHeightPx = params.headerHeightPx,
                )
                IntOffset(0, shiftPx)
            }
            .zIndex(4f)
            .onSizeChanged {
                onHeaderHeightChanged(it.height)
                params.stickyMetrics?.headerHeightPx = it.height
            }
            .onGloballyPositioned { coords ->
                onHeaderBottomRootYChanged(coords.positionInRoot().y + coords.size.height.toFloat())
            }
            .backdropGlassSurface(
                web = web,
                fallbackColor = params.stickySurfaceBg,
                glassTint = if (web.isLight) Color(0x99F8FAFC) else Color(0x8A0F172A),
                shape = RoundedCornerShape(8.dp),
                cornerRadius = 8.dp,
                blurRadius = 18.dp,
            )
            .clip(RoundedCornerShape(8.dp))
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
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    itemVerticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        if (params.showAllActive) "全 ${params.stepsCount}${if (params.streaming) "+" else ""} ステップ"
                        else "ステップ ${params.current + 1} / ${params.stepsCount}${if (params.streaming) "+" else ""}",
                        fontSize = 12.sp,
                        lineHeight = 17.sp,
                        fontWeight = FontWeight.Bold,
                        color = params.accentColor,
                        maxLines = 1,
                        softWrap = false,
                    )
                    if (!params.showAllActive && params.problemLabel.isNotBlank()) {
                        MathStepProblemBadge(params.problemLabel)
                    }
                    if (params.headerBadge.isNotEmpty()) {
                        MathStepBadge(params.headerBadge, params.accentColor)
                    }
                }
                if (!params.showAllActive && params.title.isNotBlank()) {
                    AnimatedContent(
                        targetState = params.current to params.title,
                        transitionSpec = {
                            if (params.reduce || targetState.first == initialState.first) {
                                EnterTransition.None togetherWith ExitTransition.None
                            } else {
                                val forward = targetState.first > initialState.first
                                (fadeIn(tween(240, easing = params.stepEase)) +
                                    slideInHorizontally(tween(280, easing = params.stepEase)) {
                                        if (forward) params.titleSlidePx else -params.titleSlidePx
                                    }) togetherWith
                                    (fadeOut(tween(140, easing = params.stepEase)) +
                                        slideOutHorizontally(tween(200, easing = params.stepEase)) {
                                            if (forward) -params.titleSlidePx else params.titleSlidePx
                                        })
                            }
                        },
                        label = "math step title",
                    ) { (_, stepTitle) ->
                        Text(stepTitle, fontSize = 11.sp, lineHeight = 16.sp, color = web.muted)
                    }
                }
            }
            if (params.stepsCount > 1) {
                Box(
                    Modifier
                        .heightIn(min = 32.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .clickable(role = Role.Button) { onToggleShowAll() }
                        .padding(vertical = 2.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        if (params.showAllActive) "1つずつ" else "すべて表示",
                        fontSize = 11.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.Bold,
                        color = params.accentColor,
                        maxLines = 1,
                        softWrap = false,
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
                Modifier.fillMaxWidth(params.animatedProgress).fillMaxHeight().clip(RoundedCornerShape(999.dp))
                    .background(if (web.isLight) web.theme.t700 else web.theme300),
            )
        }
    }
}
