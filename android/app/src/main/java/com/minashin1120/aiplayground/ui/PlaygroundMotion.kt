package com.minashin1120.aiplayground.ui

import android.content.Context
import android.provider.Settings
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.Easing
import androidx.compose.animation.core.FastOutLinearInEasing
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.FiniteAnimationSpec
import androidx.compose.animation.core.MutableTransitionState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.VisibilityThreshold
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.InteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.composed
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay

/** Shared motion tokens so every surface moves with the same rhythm as the Web `uiEnter*` family. */
internal object PlaygroundMotion {
    const val SHORT = 160
    const val MEDIUM = 260
    const val LONG = 340
    const val EMPHASIZED = 420

    /** Exit length of modal panels (Web `.modal-close`: 220ms); hosts keep the dialog composed at least this long. */
    const val MODAL_EXIT = 220
    /** Modal scrim fade-in length (matches the panel's 320ms opacity enter). */
    const val MODAL_SCRIM_ENTER = 320
    /** Modal scrim fade-out length (matches the panel's 200ms opacity exit so no dark backdrop lingers). */
    const val MODAL_SCRIM_EXIT = 200

    /** Web `--ease-out` and `--ease-standard`. */
    val WebEaseOut: Easing = CubicBezierEasing(0.22f, 1f, 0.36f, 1f)
    val WebStandard: Easing = CubicBezierEasing(0.4f, 0f, 0.2f, 1f)

    val Standard: Easing = FastOutSlowInEasing
    val Emphasized: Easing = CubicBezierEasing(0.2f, 0f, 0f, 1f)
    val Exit: Easing = FastOutLinearInEasing
}

internal fun areSystemAnimationsDisabled(context: Context): Boolean =
    runCatching {
        Settings.Global.getFloat(
            context.contentResolver,
            Settings.Global.ANIMATOR_DURATION_SCALE,
            1f,
        ) == 0f
    }.getOrDefault(false)

/** True when the system "remove animations" setting is on; every Playground motion collapses to an instant change. */
internal val LocalReduceMotion = compositionLocalOf { false }

/** Reads the system animation setting and re-reads it on every resume so toggling it applies without a restart. */
@Composable
internal fun rememberReduceMotion(): Boolean {
    val context = LocalContext.current
    var reduce by remember { mutableStateOf(areSystemAnimationsDisabled(context)) }
    LifecycleResumeEffect(context) {
        reduce = areSystemAnimationsDisabled(context)
        onPauseOrDispose { }
    }
    return reduce
}

internal fun <T> motionTween(
    reduce: Boolean,
    durationMillis: Int = PlaygroundMotion.MEDIUM,
    easing: Easing = PlaygroundMotion.Standard,
): FiniteAnimationSpec<T> = if (reduce) snap() else tween(durationMillis, easing = easing)

/** Vertical reveal for panels and rows that push surrounding content. */
internal fun expandFadeIn(reduce: Boolean): EnterTransition =
    if (reduce) EnterTransition.None
    else expandVertically(tween(PlaygroundMotion.LONG, easing = PlaygroundMotion.Standard)) +
        fadeIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard))

internal fun shrinkFadeOut(reduce: Boolean): ExitTransition =
    if (reduce) ExitTransition.None
    else shrinkVertically(tween(PlaygroundMotion.LONG, easing = PlaygroundMotion.Standard)) +
        fadeOut(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard))

/** Small scale-and-fade used for chips, buttons and badges (Web `tagPopIn` / `btn-swap-pop`). */
internal fun popIn(reduce: Boolean): EnterTransition =
    if (reduce) EnterTransition.None
    else scaleIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Emphasized), initialScale = 0.92f) +
        fadeIn(tween(PlaygroundMotion.SHORT))

internal fun popOut(reduce: Boolean): ExitTransition =
    if (reduce) ExitTransition.None
    else scaleOut(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Exit), targetScale = 0.92f) +
        fadeOut(tween(PlaygroundMotion.SHORT))

/**
 * Web `.modal-overlay .modal-panel`: opens from `translateY(14px) scale(.975)` (transform 400ms `--ease-out`,
 * opacity 320ms) and closes to `translateY(10px) scale(.98)` (220ms / 200ms `--ease-standard`).
 * [risePx] and [dropPx] are the 14px / 10px offsets in pixels.
 */
@Suppress("UNUSED_PARAMETER")
internal fun modalEnter(fullScreen: Boolean, reduce: Boolean, risePx: Int = 0): EnterTransition = if (reduce) {
    EnterTransition.None
} else {
    slideInVertically(tween(400, easing = PlaygroundMotion.WebEaseOut)) { risePx } +
        scaleIn(tween(400, easing = PlaygroundMotion.WebEaseOut), initialScale = 0.975f) +
        fadeIn(tween(320, easing = PlaygroundMotion.WebStandard))
}

@Suppress("UNUSED_PARAMETER")
internal fun modalExit(fullScreen: Boolean, reduce: Boolean, dropPx: Int = 0): ExitTransition = if (reduce) {
    ExitTransition.None
} else {
    slideOutVertically(tween(PlaygroundMotion.MODAL_EXIT, easing = PlaygroundMotion.WebStandard)) { dropPx } +
        scaleOut(tween(PlaygroundMotion.MODAL_EXIT, easing = PlaygroundMotion.WebStandard), targetScale = 0.98f) +
        fadeOut(tween(200, easing = PlaygroundMotion.WebStandard))
}

/** Duration for modal scrim and blur transitions: enters with the panel fade-in and exits with the panel fade-out. */
internal fun modalScrimDurationMs(visible: Boolean): Int =
    if (visible) PlaygroundMotion.MODAL_SCRIM_ENTER else PlaygroundMotion.MODAL_SCRIM_EXIT

/** Scale applied to a modal panel while a predictive back gesture is in progress. */
internal fun predictiveBackScale(progress: Float): Float = 1f - 0.08f * progress.coerceIn(0f, 1f)

/** Whether the surrounding [ModalHost] wants its modal shown; false while the exit animation plays. */
internal val LocalModalVisible = compositionLocalOf { true }

/**
 * Keeps a modal composed until its exit animation has finished so closing animates instead of cutting.
 * Content inside is created fresh on every open, like the previous `if (open)` call sites.
 */
@Composable
internal fun ModalHost(visible: Boolean, content: @Composable () -> Unit) {
    val reduce = LocalReduceMotion.current
    var present by remember { mutableStateOf(visible) }
    LaunchedEffect(visible) {
        if (visible) {
            present = true
        } else {
            if (!reduce) delay(maxOf(PlaygroundMotion.MODAL_EXIT, PlaygroundMotion.MODAL_SCRIM_EXIT) + 40L)
            present = false
        }
    }
    if (!visible && !present) return
    CompositionLocalProvider(LocalModalVisible provides visible) { content() }
}

/** [ModalHost] for modals driven by a nullable value; the last value is kept while the modal animates out. */
@Composable
internal fun <T : Any> ModalValueHost(value: T?, content: @Composable (T) -> Unit) {
    val latest = remember { mutableStateOf<T?>(null) }
    SideEffect { if (value != null) latest.value = value }
    ModalHost(visible = value != null) {
        (value ?: latest.value)?.let { content(it) }
    }
}

/**
 * Animates a modal panel in and out and follows the predictive back gesture before dismissing.
 * Place it directly inside the `Dialog` content.
 */
@Composable
internal fun ModalPanelMotion(
    fullScreen: Boolean,
    onDismissRequest: () -> Unit,
    modifier: Modifier = Modifier,
    predictiveBack: Boolean = true,
    content: @Composable () -> Unit,
) {
    val reduce = LocalReduceMotion.current
    val visible = LocalModalVisible.current
    val transition = remember { MutableTransitionState(false) }
    transition.targetState = visible
    var backProgress by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(visible) { if (visible) backProgress = 0f }
    PredictiveBackHandler(enabled = visible && predictiveBack) { events ->
        try {
            events.collect { event -> backProgress = event.progress }
            onDismissRequest()
        } catch (e: CancellationException) {
            backProgress = 0f
            throw e
        }
    }
    val density = LocalDensity.current
    val risePx = with(density) { 14.dp.roundToPx() }
    val dropPx = with(density) { 10.dp.roundToPx() }
    AnimatedVisibility(
        visibleState = transition,
        modifier = modifier,
        enter = modalEnter(fullScreen, reduce, risePx),
        exit = modalExit(fullScreen, reduce, dropPx),
        label = "modal panel",
    ) {
        Box(Modifier.graphicsLayer {
            val scale = if (reduce) 1f else predictiveBackScale(backProgress)
            scaleX = scale
            scaleY = scale
        }) { content() }
    }
}

/**
 * Web `.modal-overlay` click (`closeModalById`): a tap on the backdrop dismisses the modal. Taps on the
 * panel never get here because [modalPanelTaps] consumes them first. Ignored while the modal animates out.
 */
internal fun Modifier.modalBackdropDismiss(enabled: Boolean, onDismissRequest: () -> Unit): Modifier = composed {
    val visible = LocalModalVisible.current
    val dismiss by rememberUpdatedState(onDismissRequest)
    if (!enabled || !visible) Modifier else Modifier.pointerInput(Unit) { detectTapGestures { dismiss() } }
}

/** Marks the modal panel: a press that starts on it (and its children) never dismisses through the backdrop. */
internal fun Modifier.modalPanelTaps(): Modifier = pointerInput(Unit) {
    awaitEachGesture { awaitFirstDown(requireUnconsumed = false).consume() }
}

/** Keeps the last non-null value so content can still render while it animates out. */
@Composable
internal fun <T : Any> rememberRetained(value: T?): T? {
    val latest = remember { mutableStateOf<T?>(null) }
    SideEffect { if (value != null) latest.value = value }
    return value ?: latest.value
}

/** Pure selector for [rememberWhileVisible]: returns [current] while [visible], otherwise freezes [lastVisible]. */
internal fun <T> retainedWhileVisible(visible: Boolean, current: T, lastVisible: T): T =
    if (visible) current else lastVisible

/** Keeps the last value seen while [visible] is true so closing animations never re-render with a reset flag. */
@Composable
internal fun <T> rememberWhileVisible(visible: Boolean, value: T): T {
    val lastVisible = remember { mutableStateOf(value) }
    SideEffect { if (visible) lastVisible.value = value }
    return retainedWhileVisible(visible, value, lastVisible.value)
}

/** Plays [enter] once when first composed; used for rows that only ever appear (cards, chips). */
@Composable
internal fun AppearOnce(
    enter: (Boolean) -> EnterTransition = ::expandFadeIn,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val reduce = LocalReduceMotion.current
    val state = remember { MutableTransitionState(reduce).apply { targetState = true } }
    AnimatedVisibility(visibleState = state, modifier = modifier, enter = enter(reduce), exit = ExitTransition.None, label = "appear once") {
        content()
    }
}

/** Fades and lifts content in, delayed by [index] steps (Web `uiEnterUp` stagger). */
@Composable
internal fun StaggerIn(index: Int, animate: Boolean = true, content: @Composable () -> Unit) {
    val reduce = LocalReduceMotion.current
    val progress = remember { Animatable(if (reduce || !animate) 1f else 0f) }
    LaunchedEffect(Unit) {
        if (progress.value < 1f) {
            progress.animateTo(1f, tween(PlaygroundMotion.LONG, delayMillis = staggerDelay(index), easing = PlaygroundMotion.Emphasized))
        }
    }
    val lift = with(LocalDensity.current) { 12.dp.toPx() }
    Box(Modifier.graphicsLayer {
        alpha = progress.value
        translationY = (1f - progress.value) * lift
    }) { content() }
}

internal fun staggerDelay(index: Int): Int = index.coerceIn(0, 8) * 40

/** Slightly shrinks a pressable surface while it is held. */
internal fun Modifier.pressScale(interactionSource: InteractionSource): Modifier = composed {
    val reduce = LocalReduceMotion.current
    val pressed by interactionSource.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && !reduce) 0.98f else 1f,
        animationSpec = motionTween(reduce, PlaygroundMotion.SHORT),
        label = "press scale",
    )
    graphicsLayer {
        scaleX = scale
        scaleY = scale
    }
}

/** Fade used when list rows are inserted or removed; null disables it under reduced motion. */
internal fun listFade(reduce: Boolean): FiniteAnimationSpec<Float>? =
    if (reduce) null else tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard)

/** Movement of list rows that shift because others were inserted, removed or reordered. */
internal fun listPlacement(reduce: Boolean): FiniteAnimationSpec<IntOffset>? =
    if (reduce) null else spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = Spring.StiffnessMediumLow, visibilityThreshold = IntOffset.VisibilityThreshold)
