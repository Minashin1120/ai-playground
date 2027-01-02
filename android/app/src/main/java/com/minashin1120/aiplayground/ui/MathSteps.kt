package com.minashin1120.aiplayground.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.minashin1120.aiplayground.MathStepsSimplifyStreamState
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.MathStep
import com.minashin1120.aiplayground.data.MathStepContext
import com.minashin1120.aiplayground.data.MathStepPart
import com.minashin1120.aiplayground.data.MathStepsConfig
import com.minashin1120.aiplayground.data.buildMathStepViews
import com.minashin1120.aiplayground.data.extractCompletedMathStepsStream
import com.minashin1120.aiplayground.data.mathStepBadgeText
import com.minashin1120.aiplayground.data.mathStepsCopyText
import com.minashin1120.aiplayground.data.parseMathSteps
import com.minashin1120.aiplayground.data.shouldHoldMathStepsWaiting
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

/** In-memory step selection carried across the live-stream bubble to stored-message handoff. */
internal data class MathStepsLiveProgress(
    val current: Int,
    val maxReached: Int,
    val showAll: Boolean = false,
)

/**
 * Keeps the reader's step position while a streaming bubble (`LiveMessage`) is replaced by the
 * finalized message row (`MessageBubble`) under the same carried-over [ConversationKeyTracker] key.
 */
internal class MathStepsLiveProgressStore {
    private val entries = HashMap<String, MathStepsLiveProgress>()

    fun save(stateKey: String, current: Int, maxReached: Int, showAll: Boolean) {
        entries[stateKey] = MathStepsLiveProgress(current, maxReached, showAll)
    }

    fun consume(stateKey: String): MathStepsLiveProgress? = entries.remove(stateKey)
}

internal val LocalMathStepsLiveProgressStore = compositionLocalOf<MathStepsLiveProgressStore?> { null }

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
    val onSimplify: (ChatMessage, Int, Int?, String, (List<MathStepPart>?, String?) -> Unit) -> Unit =
        { _, _, _, _, done -> done(null, null) },
    /** Calls `/api/math_steps/simplify` with `all_steps = true` for all original steps. */
    val onSimplifyAll: (ChatMessage, Int?, String, (Map<Int, List<MathStepPart>>?, String?) -> Unit) -> Unit =
        { _, _, _, done -> done(null, null) },
    /** Removes the saved replacement (expanded step or legacy simplified body) on the server. */
    val onRestoreOriginal: (ChatMessage, Int, Int) -> Unit = { _, _, _ -> },
    /** Deletes a simplified math-steps branch subtree and switches back to its source branch. */
    val onRestoreBranch: (ChatMessage, (Boolean, String?) -> Unit) -> Unit = { _, done -> done(false, null) },
    /** Returns true when the given message branch already has follow-up descendants. */
    val hasBranchDescendants: (ChatMessage) -> Boolean = { false },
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

/** One answer rendered as steps. Falls back to the normal Markdown when no heading is found. */
@Composable
internal fun MathStepsContent(
    text: String,
    message: ChatMessage,
    actions: MathStepsActions,
    config: MathStepsConfig,
    /** Non-null while `/api/math_steps/simplify` is running for this message (`true` for all steps). */
    externalSimplifyingAll: Boolean? = null,
    streaming: Boolean = false,
    expectedMathSteps: Boolean = false,
    simplifyStream: MathStepsSimplifyStreamState? = null,
    stateKeyOverride: String? = null,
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
    val streamExtract = remember(text, streaming) {
        if (streaming) extractCompletedMathStepsStream(text) else null
    }
    val effectiveText = streamExtract?.completedText ?: text
    val streamPendingKind = streamExtract?.pendingKind.orEmpty()
    val original = remember(effectiveText) { parseMathSteps(effectiveText) }
    if (original.isEmpty()) {
        if (streaming && shouldHoldMathStepsWaiting(text, expectedMathSteps)) {
            MathStepsStreamWaitingView()
            return
        }
        MarkdownText(text, loader, onOpen, startCollapsed, canvasMode, flashQuote, flashAlpha, onQuoteFlashLocated)
        return
    }
    val display = MathStepsDisplayParams(
        externalSimplifying = externalSimplifyingAll != null,
        externalSimplifyingAllValue = externalSimplifyingAll == true,
        loader = loader,
        onOpen = onOpen,
        startCollapsed = startCollapsed,
        canvasMode = canvasMode,
        flashToken = flashToken,
        flashQuote = flashQuote,
        flashAlpha = flashAlpha,
        onQuoteFlashLocated = onQuoteFlashLocated,
        stickyControlsTopOffsetPx = stickyControlsTopOffsetPx,
        stickyMetrics = stickyMetrics,
        jumpStepIndex = jumpStepIndex,
        jumpStepToken = jumpStepToken,
    )
    MathStepsBody(
        original = original,
        streamPendingKind = streamPendingKind,
        message = message,
        actions = actions,
        config = config,
        streaming = streaming,
        simplifyStream = simplifyStream,
        stateKeyOverride = stateKeyOverride,
        display = display,
    )
}

@Composable
private fun MathStepsBody(
    original: List<MathStep>,
    streamPendingKind: String,
    message: ChatMessage,
    actions: MathStepsActions,
    config: MathStepsConfig,
    streaming: Boolean,
    simplifyStream: MathStepsSimplifyStreamState?,
    stateKeyOverride: String?,
    display: MathStepsDisplayParams,
) {
    val saved = message.mathStepsState
    val stateKey = stateKeyOverride ?: message.conversationKey ?: message.id
    val liveProgressStore = LocalMathStepsLiveProgressStore.current
    val handoff = remember(stateKey, streaming) {
        if (!streaming) liveProgressStore?.consume(stateKey) else null
    }
    var expanded by remember(stateKey) { mutableStateOf(saved?.expanded.orEmpty()) }
    var simplified by remember(stateKey) { mutableStateOf(saved?.simplified.orEmpty()) }
    val steps = remember(original, expanded) { buildMathStepViews(original, expanded) }
    val lastIndex = steps.lastIndex
    val initialCurrent = (handoff?.current ?: saved?.current ?: 0).coerceIn(0, lastIndex)
    val initialMaxReached = maxOf(handoff?.maxReached ?: 0, saved?.maxReached ?: initialCurrent).coerceIn(0, lastIndex)
    var current by remember(stateKey) { mutableIntStateOf(initialCurrent) }
    var maxReached by remember(stateKey) { mutableIntStateOf(initialMaxReached) }
    var savedCurrent by remember(stateKey) { mutableIntStateOf(if (handoff != null) initialCurrent else (saved?.current ?: 0)) }
    var syncedMessageId by remember(stateKey) { mutableStateOf(message.id) }
    var navTick by remember(stateKey) { mutableIntStateOf(0) }
    var navDir by remember(stateKey) { mutableIntStateOf(0) }
    var navStepIndex by remember(stateKey) { mutableIntStateOf(current) }
    var restoringBranch by remember(stateKey) { mutableStateOf(false) }
    var simplifying by remember(stateKey) { mutableStateOf(false) }
    var simplifyingAll by remember(stateKey) { mutableStateOf(false) }
    var simplifyingMode by remember(stateKey) { mutableStateOf("simplify") }
    var simplifyOldBody by remember(stateKey) { mutableStateOf("") }
    val isSimplifying = simplifying || display.externalSimplifying
    val isSimplifyingAll = if (display.externalSimplifying) display.externalSimplifyingAllValue else simplifyingAll
    val activeSimplifyingMode = simplifyStream?.mode ?: simplifyingMode
    var simplifyError by remember(stateKey) { mutableStateOf<String?>(null) }
    var simplifyStatus by remember(stateKey) { mutableStateOf<String?>(null) }
    var showAll by remember(stateKey) { mutableStateOf(handoff?.showAll ?: false) }
    var pendingScrollToAllIndex by remember(stateKey) { mutableIntStateOf(-1) }
    val headerBottomRootYRef = remember(stateKey) { floatArrayOf(0f) }
    // A quote jump opens the step that contains the quoted text and holds it against a saved-progress echo.
    var appliedFlashToken by remember(stateKey) { mutableLongStateOf(0L) }
    var appliedJumpToken by remember(stateKey) { mutableLongStateOf(0L) }
    var instantTransitionIndex by remember(stateKey) { mutableIntStateOf(-1) }
    var quoteRevealIndex by remember(stateKey) { mutableIntStateOf(-1) }
    var quoteRevealOriginal by remember(stateKey) { mutableStateOf(false) }

    val jumpStepIndex = display.jumpStepIndex
    if (display.jumpStepToken != 0L && display.jumpStepToken != appliedJumpToken && jumpStepIndex != null) {
        appliedJumpToken = display.jumpStepToken
        val targetIndex = jumpStepIndex.coerceIn(0, lastIndex)
        showAll = false
        pendingScrollToAllIndex = -1
        quoteRevealIndex = targetIndex
        quoteRevealOriginal = false
        instantTransitionIndex = targetIndex
        if (current != targetIndex) {
            navDir = 0
            navStepIndex = targetIndex
            navTick += 1
            current = targetIndex
        }
        if (targetIndex > maxReached) maxReached = targetIndex
        savedCurrent = targetIndex
        Diagnostics.log("math_steps.attachment_jump", "index" to targetIndex, "steps" to steps.size)
    }
    val incomingFlash = display.flashQuote?.takeIf { it.isNotBlank() }
    if (display.flashToken != 0L && display.flashToken != appliedFlashToken && incomingFlash != null) {
        appliedFlashToken = display.flashToken
        val target = findMathQuoteTarget(steps, simplified, incomingFlash, current)
        if (target != null) {
            quoteRevealIndex = target.index
            quoteRevealOriginal = target.revealOriginal
            showAll = false
            instantTransitionIndex = target.index
            if (current != target.index) {
                navDir = 0
                navStepIndex = target.index
                navTick += 1
                current = target.index
            }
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

    // Persist the reader's step position carried over from the live streaming bubble.
    LaunchedEffect(stateKey, handoff) {
        if (handoff == null || streaming || message.id.toIntOrNull() == null) return@LaunchedEffect
        Diagnostics.log(
            "math_steps.live_handoff",
            "index" to initialCurrent,
            "max" to initialMaxReached,
            "show_all" to handoff.showAll,
        )
        if (initialCurrent > 0 || initialMaxReached > 0) {
            actions.onProgress(message, initialCurrent, initialMaxReached)
        }
    }

    // Follow server state or branch switches (`< 1 / 2 >`) cleanly when this slot's message changes.
    LaunchedEffect(message.id, saved, lastIndex) {
        val messageChanged = message.id != syncedMessageId
        if (messageChanged) {
            val prevId = syncedMessageId
            syncedMessageId = message.id
            if (simplifyStream == null) {
                // Keep the reader's in-progress step when a live bubble transitions to a stored message.
                if (prevId == "live" && saved == null) {
                    if (message.id.toIntOrNull() != null && (current > 0 || maxReached > 0)) {
                        actions.onProgress(message, current, maxReached)
                    }
                    return@LaunchedEffect
                }
                val nextExpanded = saved?.expanded.orEmpty()
                val nextSimplified = saved?.simplified.orEmpty()
                val rebuiltLast = buildMathStepViews(original, nextExpanded).lastIndex.coerceAtLeast(0)
                val nextCur = (saved?.current ?: 0).coerceIn(0, rebuiltLast)
                expanded = nextExpanded
                simplified = nextSimplified
                current = nextCur
                maxReached = (saved?.maxReached ?: nextCur).coerceIn(0, rebuiltLast)
                savedCurrent = nextCur
                simplifyStatus = null
                simplifyError = null
                restoringBranch = false
                navDir = 0
                navStepIndex = nextCur
                navTick += 1
                return@LaunchedEffect
            }
        }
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
        if (next != prev) {
            navDir = if (next > prev) 1 else -1
            navStepIndex = next
            navTick += 1
        }
        current = next
        if (next > maxReached) maxReached = next
        savedCurrent = next
        simplifyError = null
        simplifyStatus = null
        if (source != "swipe" && dragOffset.value != 0f) {
            swipeScope.launch { dragOffset.snapTo(0f) }
        }
        if (streaming || message.id == "live") {
            liveProgressStore?.save(stateKey, next, maxReached, showAll)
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

    var stageWidthPx by remember(stateKey) { mutableIntStateOf(0) }
    var containerHeightPx by remember(stateKey) { mutableIntStateOf(0) }
    var containerOffsetInItemPx by remember(stateKey) { mutableFloatStateOf(Float.NaN) }
    val itemCoordsRef = LocalMessageItemCoordsRef.current
    var headerHeightPx by remember(stateKey) { mutableIntStateOf(0) }
    val viewportBounds = LocalConversationViewportBounds.current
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
    LaunchedEffect(stateKey, currentStepContext, viewportBounds, display.stickyControlsTopOffsetPx) {
        if (currentStepContext == null) {
            actions.onActiveStepVisibility(stateKey, null, 0f)
            return@LaunchedEffect
        }
        snapshotFlow {
            val info = display.stickyControlsTopOffsetPx?.invoke()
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

    val swipeModifier = rememberMathStepsSwipeModifier(
        stateKey = stateKey,
        current = current,
        lastIndex = lastIndex,
        showAllActive = showAllActive,
        stageWidthPx = stageWidthPx,
        reduce = reduce,
        stepDurationMs = stepDurationMs,
        stepEase = stepEase,
        dragOffset = dragOffset,
        swipeScope = swipeScope,
        onGoTo = { idx, src, scroll -> goTo(idx, src, scroll) },
    )

    fun toggleShowAll() {
        if (steps.size > 1) {
            val next = !showAll
            pendingScrollToAllIndex = if (next) current else -1
            showAll = next
            if (streaming || message.id == "live") {
                liveProgressStore?.save(stateKey, current, maxReached, next)
            }
            Diagnostics.log("math_steps.toggle_show_all", "show_all" to next, "index" to current)
            if (!next) actions.onScrollToTop()
        }
    }

    val latestCurrentState = rememberUpdatedState(current)
    val latestViewState = rememberUpdatedState(view)
    val latestMessageState = rememberUpdatedState(message)
    val latestOriginalState = rememberUpdatedState(original)
    val latestExpandedState = rememberUpdatedState(expanded)
    val latestSimplifiedState = rememberUpdatedState(simplified)
    val latestMaxReachedState = rememberUpdatedState(maxReached)
    val latestSimplifyingState = rememberUpdatedState(isSimplifying)
    val latestActionsState = rememberUpdatedState(actions)

    fun triggerSimplify(mode: String = "simplify") {
        val msg = latestMessageState.value
        if (streaming || latestSimplifyingState.value || msg.id.toIntOrNull() == null) return
        val isWhy = mode == "why"
        val resolvedMode = if (isWhy) "why" else "simplify"
        val target = latestViewState.value
        val actionSet = latestActionsState.value
        val targetBodyNorm = target.body.replace(Regex("\\s+"), " ").trim()
        simplifyOldBody = if (target.expanded) target.body else (latestSimplifiedState.value[target.sourceIndex] ?: target.body)
        simplifying = true
        simplifyingAll = false
        simplifyingMode = resolvedMode
        simplifyError = null
        simplifyStatus = null
        actionSet.onSimplify(msg, target.sourceIndex, target.partIndex, resolvedMode) { parts, error ->
            simplifying = false
            if (parts.isNullOrEmpty()) simplifyError = error ?: (if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした")
            else if (target.partIndex == null && parts.size == 1 &&
                parts[0].body.replace(Regex("\\s+"), " ").trim() == targetBodyNorm
            ) {
                simplifyError = if (isWhy) "元の説明と同じ内容になったため、理由を追加できませんでした" else "元の説明と同じ内容になったため、やさしい説明を作れませんでした"
                Diagnostics.log("math_steps.simplify_unchanged", "index" to target.sourceIndex, "mode" to resolvedMode)
            } else {
                expanded = latestExpandedState.value + (target.sourceIndex to parts)
                simplified = latestSimplifiedState.value - target.sourceIndex
                quoteRevealIndex = -1
                quoteRevealOriginal = false
                val returnedDepth = parts.getOrNull(target.partIndex ?: 0)?.depth
                    ?: if (target.partIndex != null) 2 else 1
                simplifyStatus = if (isWhy) {
                    val extra = buildList {
                        if (returnedDepth >= 2) add("Lv.$returnedDepth")
                        if (parts.size > 1) add("${parts.size}ステップ")
                    }
                    if (extra.isNotEmpty()) "理由を追加しました（${extra.joinToString("・")}）" else "理由を追加しました"
                } else if (target.partIndex != null) {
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

    fun triggerSimplifyAll(mode: String = "simplify") {
        val msg = latestMessageState.value
        if (streaming || latestSimplifyingState.value || msg.id.toIntOrNull() == null) return
        val isWhy = mode == "why"
        val resolvedMode = if (isWhy) "why" else "simplify"
        val prevView = latestViewState.value
        val prevSourceIndex = prevView.sourceIndex
        val prevPartIndex = prevView.partIndex
        val actionSet = latestActionsState.value
        simplifyOldBody = if (prevView.expanded) prevView.body else (latestSimplifiedState.value[prevSourceIndex] ?: prevView.body)
        simplifying = true
        simplifyingAll = true
        simplifyingMode = resolvedMode
        simplifyError = null
        simplifyStatus = null
        actionSet.onSimplifyAll(msg, prevSourceIndex, resolvedMode) { nextExpanded, error ->
            simplifying = false
            simplifyingAll = false
            if (nextExpanded.isNullOrEmpty()) simplifyError = error ?: (if (isWhy) "理由を追加できませんでした" else "やさしい説明を作れませんでした")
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
                simplifyStatus = if (isWhy) {
                    "全ステップに理由を追加しました（計${rebuilt.size}ステップ）"
                } else {
                    "全ステップをやさしい説明に分けました（計${rebuilt.size}ステップ）"
                }
            }
        }
    }

    val tapEffect = rememberMathStepsTapEffect(
        stateKey = stateKey,
        showAllActive = showAllActive,
        canTriggerTapEffect = !isSimplifying && message.id.toIntOrNull() != null,
        reduce = reduce,
        swipeScope = swipeScope,
        onTriggerSimplify = { triggerSimplify("simplify") },
        onTriggerSimplifyAll = { triggerSimplifyAll("simplify") },
        onTriggerWhy = { triggerSimplify("why") },
        onTriggerWhyAll = { triggerSimplifyAll("why") },
    )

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
                display.stickyMetrics?.containerHeightPx = coords.size.height
                val itemCoords = itemCoordsRef?.coords
                if (itemCoords != null && itemCoords.isAttached && coords.isAttached) {
                    val offsetInItem = itemCoords.localPositionOf(coords, Offset.Zero).y
                    containerOffsetInItemPx = offsetInItem
                    display.stickyMetrics?.containerOffsetInItemPx = offsetInItem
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
                MathStepsAllStepsList(
                    steps = steps,
                    current = current,
                    simplified = simplified,
                    message = message,
                    actions = actions,
                    config = config,
                    accentColor = accentColor,
                    display = display,
                    pendingScrollToAllIndex = pendingScrollToAllIndex,
                    headerBottomRootYRef = headerBottomRootYRef,
                    onClearPendingScroll = { pendingScrollToAllIndex = -1 },
                    onJumpFromShowAll = { idx -> jumpFromShowAll(idx) },
                )
            } else {
                val renderKey = MathStepRenderKey(navTick = navTick, navDir = navDir, stepIndex = navStepIndex)
                val dragVisualPx = if (reduce) 0f else dragOffset.value
                val activeSimplifyStream = simplifyStream?.takeIf {
                    it.allSteps || it.targetSourceIndex == view.sourceIndex
                }
                MathStepsSingleStepStage(
                    params = MathStepsSingleStepParams(
                        steps = steps,
                        current = current,
                        lastIndex = lastIndex,
                        view = view,
                        simplified = simplified,
                        message = message,
                        actions = actions,
                        config = config,
                        streaming = streaming,
                        streamPendingKind = streamPendingKind,
                        isSimplifying = isSimplifying,
                        isSimplifyingAll = isSimplifyingAll,
                        simplifyOldBody = simplifyOldBody,
                        activeSimplifyStream = activeSimplifyStream,
                        renderKey = renderKey,
                        navTick = navTick,
                        instantTransitionIndex = instantTransitionIndex,
                        appliedFlashToken = appliedFlashToken,
                        appliedJumpToken = appliedJumpToken,
                        quoteRevealIndex = quoteRevealIndex,
                        quoteRevealOriginal = quoteRevealOriginal,
                        dragVisualPx = dragVisualPx,
                        reduce = reduce,
                        stepDurationMs = stepDurationMs,
                        stepEase = stepEase,
                        stepGapPx = stepGapPx,
                        accentColor = accentColor,
                    ),
                    swipeModifier = swipeModifier,
                    tapEffect = tapEffect,
                    display = display,
                    onStageWidthChanged = { stageWidthPx = it },
                    onClearInstantTransition = { instantTransitionIndex = -1 },
                )

                // 「元の説明に戻す」 lives outside AnimatedContent/reveal so adding it never remounts the step body.
                val storedForView = if (view.expanded) view.body else simplified[view.sourceIndex]
                val revealOriginalForView = quoteRevealOriginal && quoteRevealIndex == current && !view.expanded
                val isSimplifiedBranch = saved?.simplifySourceId != null
                val canRestore = isSimplifiedBranch || view.expanded || (!revealOriginalForView && storedForView != null)
                MathStepsRestoreBar(
                    visible = canRestore,
                    isSimplifiedBranch = isSimplifiedBranch,
                    busy = restoringBranch || isSimplifying,
                    hasDescendants = isSimplifiedBranch && actions.hasBranchDescendants(message),
                    onRestoreBranch = {
                        restoringBranch = true
                        simplifyError = null
                        actions.onRestoreBranch(message) { ok, err ->
                            restoringBranch = false
                            if (!ok) simplifyError = err ?: "元の説明に戻せませんでした"
                        }
                    },
                    onRestoreLegacy = {
                        val sourceIndex = view.sourceIndex
                        var restoredIndex = current
                        if (view.expanded) {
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
                        navDir = 0
                        navStepIndex = restoredIndex
                        navTick += 1
                        savedCurrent = restoredIndex
                        simplifyStatus = "元の説明に戻しました"
                        actions.onRestoreOriginal(message, sourceIndex, restoredIndex)
                    },
                )
            }

            if (!showAllActive) {
                MathStepsBottomActions(
                    current = current,
                    lastIndex = lastIndex,
                    streaming = streaming,
                    isSimplifying = isSimplifying,
                    isSimplifyingAll = isSimplifyingAll,
                    simplifyingMode = activeSimplifyingMode,
                    canSimplify = !streaming && !isSimplifying && message.id.toIntOrNull() != null,
                    simplifyBtnScale = tapEffect.simplifyBtnScale,
                    whyBtnScale = tapEffect.whyBtnScale,
                    simplifyError = simplifyError,
                    simplifyStatus = simplifyStatus,
                    onNext = { if (current < lastIndex) goTo(current + 1, source = "next", scrollToTop = true) },
                    onPrev = { goTo(current - 1, source = "prev", scrollToTop = true) },
                    onRestart = { goTo(0, source = "restart", scrollToTop = true) },
                    onSimplify = { triggerSimplify("simplify") },
                    onSimplifyAll = { triggerSimplifyAll("simplify") },
                    onWhy = { triggerSimplify("why") },
                    onWhyAll = { triggerSimplifyAll("why") },
                )
            }
        }

        // Sticky header placed last in the Box so it stays above all step cards for both drawing and hit-testing.
        MathStepsStickyHeader(
            modifier = Modifier.align(Alignment.TopStart),
            params = MathStepsStickyHeaderParams(
                stepsCount = steps.size,
                current = current,
                streaming = streaming,
                showAllActive = showAllActive,
                problemLabel = view.problemLabel,
                headerBadge = headerBadge,
                title = title,
                animatedProgress = animatedProgress,
                reduce = reduce,
                stepEase = stepEase,
                titleSlidePx = titleSlidePx,
                accentColor = accentColor,
                stickySurfaceBg = stickySurfaceBg,
                containerHeightPx = containerHeightPx,
                headerHeightPx = headerHeightPx,
                containerOffsetInItemPx = containerOffsetInItemPx,
                stickyControlsTopOffsetPx = display.stickyControlsTopOffsetPx,
                stickyMetrics = display.stickyMetrics,
            ),
            onHeaderHeightChanged = { headerHeightPx = it },
            onHeaderBottomRootYChanged = { headerBottomRootYRef[0] = it },
            onToggleShowAll = { toggleShowAll() },
        )
    }
}
