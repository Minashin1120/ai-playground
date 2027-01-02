package com.minashin1120.aiplayground.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.animateScrollBy
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.ChatAutoScroll
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.MathStepsConfig
import com.minashin1120.aiplayground.data.buildTokenTotals
import com.minashin1120.aiplayground.data.numericId
import com.minashin1120.aiplayground.data.recentWebModels
import com.minashin1120.aiplayground.data.siblingGroup
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.ChatTransitionKind
import java.util.LinkedHashMap
import java.util.UUID
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch

// region: Conversation screen
/** Top-level conversation area: fades between chats and renders the message list. */
@Composable
internal fun Conversation(
    state: ChatState,
    model: ChatViewModel,
    onFile: (String) -> Unit,
    loader: FileBytesLoader?,
    animationsEnabled: Boolean,
    topOverlay: androidx.compose.ui.unit.Dp = 0.dp,
    bottomOverlay: androidx.compose.ui.unit.Dp = 0.dp,
    onSettingJump: (String) -> Unit = {},
) {
    // What each chat pane last showed, so a leaving pane keeps its own chat while the next one fades in.
    val shownByTransition = remember { LinkedHashMap<Long, ChatState>() }
    shownByTransition.remove(state.chatTransitionId)
    shownByTransition[state.chatTransitionId] = state
    while (shownByTransition.size > 4) shownByTransition.remove(shownByTransition.keys.first())
    val slideOffsetPx = with(LocalDensity.current) { 22.dp.roundToPx() }
    AnimatedContent(
        targetState = state.chatTransitionId,
        modifier = Modifier.fillMaxSize(),
        transitionSpec = {
            if (!animationsEnabled || targetState == initialState) {
                EnterTransition.None togetherWith ExitTransition.None
            } else {
                // Symmetric dissolve with a shared vertical drift so the swap reads as one motion.
                (fadeIn(animationSpec = tween(260, easing = FastOutSlowInEasing)) +
                    slideInVertically(animationSpec = tween(260, easing = FastOutSlowInEasing)) { slideOffsetPx }) togetherWith
                    (fadeOut(animationSpec = tween(260, easing = FastOutSlowInEasing)) +
                        slideOutVertically(animationSpec = tween(260, easing = FastOutSlowInEasing)) { -slideOffsetPx / 2 })
            }
        },
        label = "chat conversation transition",
    ) { transitionId ->
        val contentState = if (transitionId == state.chatTransitionId) state else shownByTransition[transitionId] ?: state
        ProvideQuoteSelection({ quoted -> model.quoteMessage(quoted) }) { ConversationContent(contentState, model, onFile, loader, onSettingJump, topOverlay, bottomOverlay) }
    }
}
// endregion

// region: Chat transition veil
/** Duration of the Web-parity chat transition veil. */
private const val CHAT_TRANSITION_VEIL_MS = 460

/**
 * Piecewise-linear opacity keyframes matching the Web CSS `chatTransitionVeil` / `chatTransitionNew`.
 * New-chat transitions peak earlier and higher than history transitions.
 */
internal fun chatTransitionVeilAlpha(progress: Float, newChat: Boolean): Float {
    val frames = if (newChat) {
        listOf(0f to 0f, 0.36f to 0.58f, 1f to 0f)
    } else {
        listOf(0f to 0f, 0.30f to 0.22f, 0.52f to 0.72f, 1f to 0f)
    }
    val p = progress.coerceIn(0f, 1f)
    for (index in 0 until frames.lastIndex) {
        val (start, startAlpha) = frames[index]
        val (end, endAlpha) = frames[index + 1]
        if (p <= end) return startAlpha + (endAlpha - startAlpha) * ((p - start) / (end - start))
    }
    return frames.last().second
}

/**
 * A quiet theme-colored sweep over the whole screen when a history item is opened or a new chat
 * starts, mirroring the Web `#chat-transition-veil` motion so the swap reads as one continuous move.
 */
@Composable
internal fun ChatTransitionVeil(
    navigationId: Long,
    kind: ChatTransitionKind,
    animationsEnabled: Boolean,
) {
    val accent = MaterialTheme.colorScheme.primary
    val progress = remember { Animatable(0f) }
    var active by remember { mutableStateOf(false) }
    LaunchedEffect(navigationId) {
        if (navigationId <= 0L || !animationsEnabled) return@LaunchedEffect
        active = true
        progress.snapTo(0f)
        progress.animateTo(
            targetValue = 1f,
            animationSpec = tween(durationMillis = CHAT_TRANSITION_VEIL_MS, easing = LinearEasing),
        )
        active = false
    }
    if (!active) return
    val alpha = chatTransitionVeilAlpha(progress.value, kind == ChatTransitionKind.NEW_CHAT)
    if (alpha <= 0.001f) return
    Canvas(Modifier.fillMaxSize()) {
        val width = size.width
        val center = width * (-0.7f + 1.9f * progress.value)
        val half = width * 0.8f
        drawRect(
            brush = Brush.horizontalGradient(
                colors = listOf(Color.Transparent, accent.copy(alpha = 0.30f), Color.Transparent),
                startX = center - half,
                endX = center + half,
            ),
            alpha = alpha,
        )
    }
}
// endregion

// region: Conversation content
@Composable
private fun ConversationContent(
    state: ChatState,
    model: ChatViewModel,
    onFile: (String) -> Unit,
    loader: FileBytesLoader?,
    onSettingJump: (String) -> Unit = {},
    topOverlay: androidx.compose.ui.unit.Dp = 0.dp,
    bottomOverlay: androidx.compose.ui.unit.Dp = 0.dp,
) {
    val reduce = LocalReduceMotion.current
    val scroll = rememberLazyListState()
    val sendMotion = LocalPromptSendMotion.current
    val scope = rememberCoroutineScope()
    val keys = remember { ConversationKeyTracker() }
    val answerMotions = remember(state.chatNavigationId) { AnswerBubbleMotions() }
    val promptCollapsedOverrides = remember(state.chatNavigationId) { mutableStateMapOf<String, Boolean>() }
    val streamActive = state.streaming || state.liveContent.isNotEmpty() || state.liveThought.isNotEmpty() || state.cards.isNotEmpty()
    // Web `buildChatLoadingSkeletonHtml` in `#chat-container` while an opened chat's history loads.
    val loadingThread = state.threadLoadingId != 0L && state.threadLoadingId == state.chatTransitionId && state.messages.isEmpty()
    keys.update(state.messages, state.streaming, streamActive, loadingHistory = loadingThread)
    // Once the stored reply has taken over the streamed row, the placeholder must not reappear.
    val live = streamActive && !keys.liveConsumed
    // Web `part05` auto-scroll, restarted for every opened or new chat (Web `resumeChatAutoScroll` in `loadMessages`).
    val thresholdPx = with(LocalDensity.current) { 64.dp.toPx() }
    val follow = remember(state.chatNavigationId) { ChatAutoScroll(thresholdPx) }
    fun distanceToBottom(): Float {
        val info = scroll.layoutInfo
        val last = info.visibleItemsInfo.lastOrNull() ?: return 0f
        if (last.index < info.totalItemsCount - 1) return Float.MAX_VALUE
        return (last.offset + last.size + info.afterContentPadding - info.viewportEndOffset).toFloat().coerceAtLeast(0f)
    }
    // Web `performChatAutoScroll` (`scrollTop = scrollHeight`): the very end, even inside a long last message.
    suspend fun jumpToBottom() {
        val last = scroll.layoutInfo.totalItemsCount - 1
        if (last < 0) return
        try {
            scroll.scrollToItem(last)
            scroll.scrollBy(1_000_000f)
        } catch (e: CancellationException) {
            // A finger on the list wins over the programmatic scroll; only a cancelled effect stops here.
            currentCoroutineContext().ensureActive()
        }
    }
    // Web ResizeObserver / MutationObserver: new rows, streamed text, composer height changes, opened thoughts and loaded images.
    LaunchedEffect(follow) {
        snapshotFlow {
            val info = scroll.layoutInfo
            val last = info.visibleItemsInfo.lastOrNull()
            listOf(info.totalItemsCount, last?.index, last?.size, info.afterContentPadding, info.viewportEndOffset)
        }.collect { if (follow.following) jumpToBottom() }
    }
    LaunchedEffect(follow) { snapshotFlow { distanceToBottom() }.collect { follow.onPosition(it) } }
    // Preserve a reader's paused position when sending; only existing followers jump.
    LaunchedEffect(state.streaming) { if (state.streaming && follow.following) jumpToBottom() }
    SideEffect { sendMotion?.following = follow.following }
    DisposableEffect(follow) { onDispose { sendMotion?.finish() } }
    val quoteFocusManager = LocalFocusManager.current
    // The row the last quote jump landed on and the selection to flash there; the token restarts it.
    var quoteFlashRow by remember(state.chatNavigationId) { mutableStateOf<String?>(null) }
    var quoteFlashText by remember(state.chatNavigationId) { mutableStateOf("") }
    var quoteFlashToken by remember(state.chatNavigationId) { mutableLongStateOf(0L) }
    var mathStepJumpRow by remember(state.chatNavigationId) { mutableStateOf<String?>(null) }
    var mathStepJumpIndex by remember(state.chatNavigationId) { mutableIntStateOf(-1) }
    var mathStepJumpToken by remember(state.chatNavigationId) { mutableLongStateOf(0L) }
    // The token whose quoted range was already aligned under the top bar; later layout reports are ignored.
    var quoteAlignedToken by remember(state.chatNavigationId) { mutableLongStateOf(-1L) }
    var quoteScrollSettledToken by remember(state.chatNavigationId) { mutableLongStateOf(0L) }
    var quotePendingToken by remember(state.chatNavigationId) { mutableLongStateOf(0L) }
    var quotePendingWindowY by remember(state.chatNavigationId) { mutableFloatStateOf(Float.NaN) }
    var listTopWindow by remember(state.chatNavigationId) { mutableFloatStateOf(0f) }
    val quoteTopMarginPx = with(LocalDensity.current) { QUOTE_JUMP_TOP_MARGIN_DP.dp.toPx() }
    fun markQuoteFlash(row: Int, quote: String?): Long {
        if (quote.isNullOrBlank()) return 0L
        quoteFlashRow = state.messages.getOrNull(row)?.let { keys.keyAt(row, it) } ?: keys.liveKey
        quoteFlashText = quote.trim()
        quoteFlashToken += 1
        quotePendingToken = 0L
        quotePendingWindowY = Float.NaN
        return quoteFlashToken
    }
    /**
     * Web has no quote jump. Android first lands on the message row, then moves its quoted range to just
     * under the token bar (and below any sticky math-step header); landing on the row alone can leave a
     * selection from a long answer below the composer, where its flash cannot be seen.
     */
    fun alignQuoteUnderTopBar(windowY: Float) {
        val token = quoteFlashToken
        if (token == 0L || token == quoteAlignedToken) return
        quotePendingToken = token
        quotePendingWindowY = windowY
    }
    LaunchedEffect(quoteScrollSettledToken, quotePendingToken, quotePendingWindowY) {
        val token = quoteScrollSettledToken
        if (token == 0L || token != quotePendingToken || token == quoteAlignedToken) return@LaunchedEffect
        val reportedY = quotePendingWindowY
        if (reportedY.isNaN()) return@LaunchedEffect
        // Wait one frame so step switching / inline math layout settles before computing the final delta.
        withFrameNanos { }
        if (quoteFlashToken != token || quoteAlignedToken == token) return@LaunchedEffect
        val latestY = quotePendingWindowY
        if (latestY.isNaN()) return@LaunchedEffect
        quoteAlignedToken = token
        val delta = quoteScrollDelta(latestY, listTopWindow, quoteTopMarginPx)
        if (abs(delta) < 2f) return@LaunchedEffect
        try {
            if (reduce) scroll.scrollBy(delta)
            else scroll.animateScrollBy(delta, tween(220, easing = PlaygroundMotion.WebEaseOut))
        }
        catch (e: CancellationException) { throw e }
        catch (_: Exception) {}
    }
    val pathTotals = remember(state.messages) { buildTokenTotals(state.messages) }
    val costContext = LocalContext.current
    val costPricing = remember(costContext) {
        com.minashin1120.aiplayground.data.ModelCostEstimator(costContext.assets.open("model-pricing.json").bufferedReader().use { it.readText() })
    }
    val pathCost = remember(state.messages, state.allMessages, costPricing) {
        if (state.messages.any { it.role == "assistant" && (it.content.isNotEmpty() || (it.tokensOut ?: 0) > 0) })
            costPricing.estimate(state.messages, state.allMessages.ifEmpty { state.messages }) else null
    }
    val messageCosts = remember(state.messages, state.allMessages, costPricing) {
        val context = state.allMessages.ifEmpty { state.messages }
        state.messages.filter { it.role == "assistant" && (it.content.isNotEmpty() || (it.tokensOut ?: 0) > 0 || it.thought.isNotBlank()) }
            .associate { it.id to costPricing.estimate(listOf(it), context) }
    }
    // Precompute segmented assistant rows so LazyColumn item counts, quote jumps, and sticky controls stay aligned.
    val messageEntries = remember(state.messages, state.allMessages, state.canvasMode, state.mathStepsMode, messageCosts, keys.liveKey) {
        state.messages.mapIndexed { row, message ->
            val rowKey = keys.keyAt(row, message)
            val siblings = siblingGroup(state.allMessages, message)
            val index = siblings.indexOfFirst { it.id == message.id }
            val branchCount = if (numericId(message) != null) siblings.size else 0
            val parentMathSteps = message.parentId?.let { parentId ->
                state.allMessages.firstOrNull { it.id.toIntOrNull() == parentId }
                    ?.promptOptions?.optBoolean("math_steps") == true
            } == true
            val hasMathStepHeadings = message.role == "assistant" &&
                com.minashin1120.aiplayground.data.parseMathSteps(message.content).isNotEmpty()
            val mathSteps = message.role == "assistant" &&
                (hasMathStepHeadings ||
                    message.promptOptions?.optBoolean("math_steps") == true ||
                    parentMathSteps ||
                    message.mathStepsState != null ||
                    (keys.isLiveReply(message) && state.mathStepsMode))
            val segments = if (!keys.isLiveReply(message)) {
                prepareAssistantBubbleSegments(
                    message = message,
                    mathSteps = mathSteps,
                    canvasMode = state.canvasMode,
                    branchCount = branchCount,
                    hasCost = messageCosts[message.id] != null,
                )
            } else emptyList()
            Triple(rowKey, mathSteps, Triple(siblings, if (index < 0) 0 else index, segments))
        }
    }
    fun messageStartItemIndex(row: Int, quote: String? = null): Int {
        var idx = (if (loadingThread) 1 else 0) + (if (state.hasOlder) 1 else 0)
        for (i in 0 until row.coerceAtMost(messageEntries.size)) {
            val segs = messageEntries[i].third.third
            idx += if (segs.isNotEmpty()) segs.size else 1
        }
        val targetSegs = messageEntries.getOrNull(row)?.third?.third.orEmpty()
        if (targetSegs.isNotEmpty() && !quote.isNullOrBlank()) {
            val needle = quote.trim()
            val segOffset = targetSegs.indexOfFirst { seg -> seg.blocks.any { markdownBlockContainsText(it, needle) } }
            if (segOffset > 0) idx += segOffset
        }
        return idx
    }
    /** Shared by the composer quote bar and a sent message's quote strip. Moves in one pass to the quoted line. */
    suspend fun scrollToQuoteRow(row: Int, quote: String? = null, token: Long = 0L) {
        quoteFocusManager.clearFocus()
        follow.pause()
        val index = messageStartItemIndex(row, quote)
        if (quote.isNullOrBlank() || token == 0L) {
            if (reduce) scroll.scrollToItem(index) else scroll.animateScrollToItem(index)
            return
        }
        val alreadyVisible = scroll.layoutInfo.visibleItemsInfo.any { it.index == index }
        if (!alreadyVisible) {
            // Mount the target row immediately so its quoted text range can be measured before moving once.
            scroll.scrollToItem(index)
        }
        // Wait briefly for InlineRichText to report the quoted range position.
        repeat(4) {
            if (quotePendingToken == token && quotePendingWindowY.isFinite()) return@repeat
            withFrameNanos { }
        }
        if (quoteFlashToken != token) return
        val reportedY = quotePendingWindowY
        if (quotePendingToken == token && reportedY.isFinite()) {
            quoteAlignedToken = token
            val delta = quoteScrollDelta(reportedY, listTopWindow, quoteTopMarginPx)
            if (abs(delta) >= 2f) {
                if (reduce || !alreadyVisible) scroll.scrollBy(delta)
                else scroll.animateScrollBy(delta, tween(220, easing = PlaygroundMotion.WebEaseOut))
            }
        } else if (alreadyVisible) {
            if (reduce) scroll.scrollToItem(index) else scroll.animateScrollToItem(index)
        }
    }
    fun requestQuoteRow(row: Int, quote: String? = null) {
        val op = UUID.randomUUID().toString()
        fun trace(phase: String) = ActivityLog.log("ui.interaction",
            "op" to op, "ui_element" to "message", "interaction_stage" to "scroll", "phase" to phase)
        trace("start")
        val token = markQuoteFlash(row, quote)
        scope.launch {
            try {
                scrollToQuoteRow(row, quote, token)
                trace("done")
                if (token != 0L) quoteScrollSettledToken = token
            }
            catch (e: CancellationException) { trace("cancelled"); throw e }
            catch (e: Exception) { trace("error") }
        }
    }
    LaunchedEffect(state.quoteNavigationRequest) {
        if (state.quoteNavigationRequest == 0L) return@LaunchedEffect
        val target = resolveQuoteTarget(state.messages, state.quoteSourceId, state.quoteMessageId,
            keys.liveKey, live) { keys.keyOf(it) }
        // A draft edit restores the message's quote without its source id; place it by the quote text,
        // searching the messages before the edited one (or the whole chat for a selection quote).
        val resolved = if (target is QuoteTarget.Missing) {
            val before = state.editingMessageId
                ?.let { id -> state.messages.indexOfFirst { it.id == id } }
                ?.takeIf { it >= 0 }
                ?: state.messages.size
            findQuoteTextIndex(state.messages, before, state.quote)?.let { QuoteTarget.Message(it) }
                ?: QuoteTarget.Missing
        } else target
        val op = UUID.randomUUID().toString()
        fun trace(phase: String) = ActivityLog.log("ui.interaction",
            "op" to op, "ui_element" to "message", "interaction_stage" to "scroll", "phase" to phase)
        trace("start")
        val row = when (resolved) {
            is QuoteTarget.Message -> resolved.index
            // The streamed answer is not in `messages` yet; it is the row after them.
            QuoteTarget.Live -> state.messages.size
            QuoteTarget.Missing -> { trace("error"); return@LaunchedEffect }
        }
        val token = markQuoteFlash(row, state.quote)
        try {
            scrollToQuoteRow(row, state.quote, token)
            trace("done")
            if (token != 0L) quoteScrollSettledToken = token
        } catch (e: CancellationException) { trace("cancelled"); throw e }
        catch (e: Exception) { trace("error") }
    }
    val showScrollToBottom by remember(follow) { derivedStateOf { follow.showsJumpButton(distanceToBottom()) } }
    val followConnection = remember(follow) {
        object : NestedScrollConnection {
            override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
                if (source == NestedScrollSource.UserInput && available.y != 0f) {
                    sendMotion?.finish()
                    follow.onUserScroll(towardTop = available.y > 0f, canScrollBackward = scroll.canScrollBackward)
                }
                return Offset.Zero
            }
        }
    }
    val temporary = state.selected?.isTemporary == true || (state.selected == null && state.newThreadTemporary)
    val loadFailed = !loadingThread && state.threadLoadFailedId != null && state.threadLoadFailedId == state.selected?.id &&
        state.messages.isEmpty() && !live
    // Web shows the hover controls of the bubble the user last tapped.
    var activeMessageId by remember { mutableStateOf<String?>(null) }
    var deletingMessage by remember { mutableStateOf<Pair<ChatMessage, Boolean>?>(null) }
    var tokenDetail by remember { mutableStateOf<TokenDetail?>(null) }
    var processingDetail by remember { mutableStateOf<com.minashin1120.aiplayground.data.ProcessingTime?>(null) }
    var pythonRuns by remember { mutableStateOf<List<com.minashin1120.aiplayground.data.PythonExecution>?>(null) }
    var encryptionState by remember { mutableStateOf<Boolean?>(null) }
    // Admin decrypt / re-encrypt from the lock modal: the pending confirm, the request and a re-auth retry.
    var encryptionConfirm by remember { mutableStateOf<Boolean?>(null) }
    var encryptionBusy by remember { mutableStateOf(false) }
    var encryptionReauth by remember { mutableStateOf<(() -> Unit)?>(null) }
    // Choosing a quick-access model hides the welcome screen until the next chat, as on Web.
    var welcomeDismissed by remember(state.chatTransitionId) { mutableStateOf(false) }
    var showPresetManager by remember(state.chatTransitionId) { mutableStateOf(false) }
    var branchingMessage by remember { mutableStateOf<ChatMessage?>(null) }
    val actions = MessageActions(
        onEdit = { model.beginEdit(it) },
        onRegenerate = { model.regenerate(it) },
        onDelete = { deletingMessage = it to true },
        onDeleteFollowing = { deletingMessage = it to false },
        onBranch = { if (state.selected?.isTemporary == true) branchingMessage = it else model.branchChat(it) },
        onTokenDetail = { tokenDetail = it },
        onProcessingTime = { processingDetail = it },
        onEncryption = { encryptionState = it },
        onPython = { runs -> if (runs.isEmpty()) model.notify("Python実行結果がありません") else pythonRuns = runs },
    )
    val backdropBlur = LocalBackdropBlurEnabled.current
    val floatTopChrome = backdropBlur || topOverlay > 0.dp
    var topChromeHeightPx by remember { mutableIntStateOf(0) }
    val effectiveTopOverlay = if (floatTopChrome) {
        topOverlay + with(LocalDensity.current) { topChromeHeightPx.toDp() }
    } else topOverlay
    val topChrome: @Composable () -> Unit = {
        state.branchOrigin?.let { origin ->
            val palette = LocalWebPalette.current
            Column(
                Modifier.fillMaxWidth().backdropGlassSurface(
                    web = palette,
                    fallbackColor = Color.Transparent,
                    glassTint = if (palette.isLight) Color.White.copy(alpha = 0.56f) else Color(8, 14, 28).copy(alpha = 0.48f),
                    blurRadius = 18.dp,
                    useClipFallback = false,
                ),
            ) {
                Text(if (origin.optBoolean("available")) "分岐元のチャットを開く" else "分岐元のチャットは利用できません",
                    fontSize = 12.sp, lineHeight = 16.sp,
                    color = if (origin.optBoolean("available")) palette.twText(Tw.blue400) else palette.twText(Tw.gray400),
                    modifier = Modifier.fillMaxWidth().clickable(enabled = origin.optBoolean("available")) { model.openBranchOrigin() }
                        .padding(horizontal = 16.dp, vertical = 8.dp))
                Box(Modifier.fillMaxWidth().height(1.dp).background(if (palette.isLight) Color(15, 23, 42).copy(alpha = 0.10f) else Tw.gray700))
            }
        }
        CompositionLocalProvider(LocalComposerEstimator provides model::estimatePromptTokens,
            LocalComposerDetailsEstimator provides model::estimatePromptTokenDetails) {
            val hasDraft = state.editingAttachment == null && (state.draft.isNotBlank() || state.quote.isNotBlank() || state.attachments.isNotEmpty())
            TotalTokenBar(pathTotals, showEstimate = hasDraft,
                pathCost = pathCost, pricing = costPricing,
                estimate = { PromptTokenEstimate(state) }) { tokenDetail = it }
        }
        state.batchBanner?.let { (text, _) ->
            BatchCompletionBanner(text, onOpen = { model.dismissBatchBanner(open = true) }, onClose = { model.dismissBatchBanner(open = false) })
        }
    }
    val screenWidth = LocalConfiguration.current.screenWidthDp.dp
    val sideCanvas = state.canvasMode && screenWidth >= CANVAS_SIDE_PANEL_MIN_WIDTH
    val conversationBody: @Composable (Modifier) -> Unit = { bodyModifier ->
        Row(bodyModifier.fillMaxWidth()) {
        val focusManager = LocalFocusManager.current
        var viewportBounds by remember { mutableStateOf<ConversationViewportBounds?>(null) }
        var listWindowBounds by remember { mutableStateOf<Rect?>(null) }
        var listRootTop by remember { mutableFloatStateOf(Float.NaN) }
        var listRootHeight by remember { mutableFloatStateOf(0f) }
        val topOverlayPx = with(LocalDensity.current) { effectiveTopOverlay.toPx() }
        val bottomOverlayPx = with(LocalDensity.current) { bottomOverlay.toPx() }
        val topOverlayPxState = rememberUpdatedState(topOverlayPx.roundToInt())
        fun updateSendViewport(bounds: Rect) {
            val adjusted = promptSendViewport(bounds, topOverlayPx, bottomOverlayPx)
            val old = sendMotion?.viewport
            if (old != null && old.width != adjusted.width) sendMotion?.finish()
            sendMotion?.viewport = adjusted
        }
        fun updateViewportBounds(rootY: Float, height: Float) {
            val rootTop = rootY + topOverlayPx
            val rootBottom = (rootY + height - bottomOverlayPx).coerceAtLeast(rootTop)
            val updatedBounds = ConversationViewportBounds(topRootY = rootTop, bottomRootY = rootBottom)
            if (viewportBounds != updatedBounds) viewportBounds = updatedBounds
        }
        SideEffect {
            listWindowBounds?.let { bounds ->
                updateSendViewport(bounds)
                listTopWindow = bounds.top + topOverlayPx
            }
            if (!listRootTop.isNaN()) {
                updateViewportBounds(listRootTop, listRootHeight)
            }
        }
        Box(Modifier.weight(1f).fillMaxHeight().onBackgroundTap(onTap = { focusManager.clearFocus() }, onUnhandledTap = { activeMessageId = null },
            listPosition = { scroll.firstVisibleItemIndex to scroll.firstVisibleItemScrollOffset })) {
            val mathStepsLiveProgress = remember(state.chatNavigationId) { MathStepsLiveProgressStore() }
            CompositionLocalProvider(
                LocalConversationViewportBounds provides viewportBounds,
                LocalMathStepsLiveProgressStore provides mathStepsLiveProgress,
            ) {
            LazyColumn(
                state = scroll,
                modifier = Modifier.fillMaxSize().widthIn(max = 832.dp).align(Alignment.TopCenter).nestedScroll(followConnection)
                    .onGloballyPositioned { coordinates ->
                        val next = coordinates.boundsInWindow()
                        listWindowBounds = next
                        updateSendViewport(next)
                        // Quote jumps align the flashed range under this viewport's top edge (below any frosted header).
                        listTopWindow = coordinates.positionInWindow().y + topOverlayPx
                        listRootTop = coordinates.positionInRoot().y
                        listRootHeight = coordinates.size.height.toFloat()
                        updateViewportBounds(listRootTop, listRootHeight)
                    },
                // `#chat-container`: 12px padding on phones, 20px between message groups.
                contentPadding = PaddingValues(start = 12.dp, end = 12.dp, top = 12.dp + effectiveTopOverlay, bottom = 12.dp + bottomOverlay),
            ) {
            var hasPreviousItem = false
            if (loadingThread) {
                hasPreviousItem = true
                item(key = CHAT_LOAD_SKELETON_KEY) { ChatLoadingSkeleton() }
            }
            if (state.hasOlder) {
                val topGap = if (hasPreviousItem) 20.dp else 0.dp
                hasPreviousItem = true
                item(key = "older") {
                Box(Modifier.fillMaxWidth().padding(top = topGap, bottom = 12.dp), contentAlignment = Alignment.Center) {
                    val web = LocalWebPalette.current
                    val enabled = !state.busy && !state.offline
                    Row(
                        Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .border(1.dp, web.twBorder(Tw.gray600), RoundedCornerShape(4.dp))
                            .clickable(enabled = enabled, onClick = model::olderMessages)
                            .graphicsLayer { alpha = if (enabled) 1f else 0.5f }
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        FaIcon(R.drawable.fa_solid_clock_rotate_left, null, size = 12.dp,
                            tint = web.twText(Tw.gray200), modifier = Modifier.padding(end = 4.dp))
                        Text(if (state.busy) "読み込み中..." else "過去メッセージを読み込む", color = web.twText(Tw.gray200), fontSize = 12.sp, lineHeight = 16.sp)
                    }
                }
            }
            }
            messageEntries.forEachIndexed { row, entry ->
                val message = state.messages[row]
                val rowKey = entry.first
                val mathSteps = entry.second
                val (siblings, branchIndex, segments) = entry.third
                val branchCount = if (numericId(message) != null) siblings.size else 0
                val groupTopGap = if (hasPreviousItem) 20.dp else 0.dp
                hasPreviousItem = true
                val quoteJump: (() -> Unit)? = if (message.quote.isBlank()) null else {
                    {
                        val target = findQuotedMessageIndex(state.messages, row, message.quote)
                        if (target == null) {
                            val op = UUID.randomUUID().toString()
                            fun trace(phase: String) = ActivityLog.log("ui.interaction",
                                "op" to op, "ui_element" to "message", "interaction_stage" to "scroll", "phase" to phase)
                            trace("start")
                            trace("error")
                        } else requestQuoteRow(target, quote = message.quote)
                    }
                }
                val attachedMathStep = if (message.role == "user") message.mathStepsState?.attachedStep else null
                val mathStepJump: (() -> Unit)? = if (attachedMathStep == null) null else {
                    {
                        val targetById = attachedMathStep.messageId?.let { targetId ->
                            state.messages.indexOfFirst { numericId(it) == targetId }
                        }?.takeIf { it >= 0 }
                        val targetRow = targetById ?: (row - 1 downTo 0).firstOrNull { idx ->
                            val candidate = state.messages[idx]
                            candidate.role == "assistant" &&
                                com.minashin1120.aiplayground.data.parseMathSteps(candidate.content).isNotEmpty()
                        }
                        val op = UUID.randomUUID().toString()
                        fun trace(phase: String) = ActivityLog.log("ui.interaction",
                            "op" to op, "ui_element" to "math_step", "interaction_stage" to "scroll", "phase" to phase)
                        if (targetRow == null) {
                            trace("start")
                            trace("error")
                        } else {
                            val targetRowKey = messageEntries.getOrNull(targetRow)?.first
                            val targetItemIndex = messageStartItemIndex(targetRow)
                            mathStepJumpRow = targetRowKey
                            mathStepJumpIndex = attachedMathStep.stepIndex
                            mathStepJumpToken += 1L
                            trace("start")
                            follow.pause()
                            scope.launch {
                                try {
                                    if (reduce) scroll.scrollToItem(targetItemIndex)
                                    else scroll.animateScrollToItem(targetItemIndex)
                                    trace("done")
                                } catch (e: CancellationException) {
                                    trace("cancelled")
                                    throw e
                                } catch (_: Exception) {
                                    trace("error")
                                }
                            }
                        }
                    }
                }
                val rowActions = MessageActions(
                    onEdit = actions.onEdit, onRegenerate = actions.onRegenerate, onDelete = actions.onDelete, onDeleteFollowing = actions.onDeleteFollowing, onBranch = actions.onBranch,
                    canBranch = !state.busy && !state.streaming && !state.branchBusy,
                    onSwitchBranch = { target -> model.switchBranchByIndex(siblings, target) },
                    onTokenDetail = actions.onTokenDetail, onProcessingTime = actions.onProcessingTime,
                    onEncryption = actions.onEncryption,
                    onPython = actions.onPython,
                )
                if (segments.isEmpty()) {
                    item(key = rowKey) {
                        val entering = remember { keys.consumeFresh(rowKey) }
                        val itemCoordsRef = remember(rowKey) { MessageItemCoordsRef() }
                        Box(
                            Modifier
                                .onGloballyPositioned { itemCoordsRef.coords = it }
                                .padding(top = groupTopGap)
                        ) {
                            CompositionLocalProvider(LocalMessageItemCoordsRef provides itemCoordsRef) {
                            ConversationMessageEntry(rowKey, answer = message.role == "assistant",
                                animate = entering && message.id != state.promptSendMotionId, answers = answerMotions) {
                                // Web sends `quote_message_id`: a selection inside this bubble remembers which message it came from.
                                val hasMathStepsBubble = remember(message.content, mathSteps) {
                                    mathSteps && com.minashin1120.aiplayground.data.parseMathSteps(message.content).isNotEmpty()
                                }
                                ProvideQuoteSelection(
                                    onQuote = { quoted ->
                                        model.quoteMessage(quoted, numericId(message), rowKey)
                                    },
                                    onMathExplain = if (hasMathStepsBubble) {
                                        { quoted -> model.askMathStepsExplain(quoted, numericId(message), rowKey) }
                                    } else {
                                        null
                                    },
                                    onMathWhy = if (hasMathStepsBubble) {
                                        { quoted -> model.askMathStepsWhy(quoted, numericId(message), rowKey) }
                                    } else {
                                        null
                                    },
                                ) {
                                    val itemTopGapPx = with(LocalDensity.current) { groupTopGap.roundToPx() }
                                    androidx.compose.runtime.CompositionLocalProvider(
                                        LocalMessageTaskToggle provides { msg, idx, chk -> model.toggleMessageTask(msg, idx, chk) },
                                    ) {
                                    MessageBubble(
                                    message = message,
                                    cost = messageCosts[message.id],
                                    pricing = costPricing,
                                    sendMotion = promptSendBubbleModifier(message.id),
                                    onFile = onFile,
                                    loader = loader,
                                    onQuoteJump = quoteJump,
                                    onMathStepJump = mathStepJump,
                                    mathStepJumpIndex = if (mathStepJumpRow == rowKey && mathStepJumpIndex >= 0) mathStepJumpIndex else null,
                                    mathStepJumpToken = if (mathStepJumpRow == rowKey) mathStepJumpToken else 0L,
                                    flashToken = if (quoteFlashRow == rowKey && quoteScrollSettledToken == quoteFlashToken) quoteFlashToken else 0L,
                                    flashQuote = if (quoteFlashRow == rowKey) quoteFlashText else null,
                                    onQuoteFlashLocated = if (quoteFlashRow == rowKey) { y -> alignQuoteUnderTopBar(y) } else null,
                                    actions = rowActions,
                                    controlsVisible = activeMessageId == message.id,
                                    controlsTopOffsetPx = {
                                        val info = scroll.layoutInfo
                                        val item = info.visibleItemsInfo.firstOrNull { it.key == rowKey }
                                        if (item == null) null else {
                                            visibleItemTopFromVisibleViewport(
                                                itemOffset = item.offset,
                                                viewportStartOffset = info.viewportStartOffset,
                                                topOverlayPx = topOverlayPxState.value,
                                            ) to item.size
                                        }
                                    },
                                    promptCollapsedOverride = promptCollapsedOverrides[message.id],
                                    onTogglePromptCollapsed = { nextCollapsed -> promptCollapsedOverrides[message.id] = nextCollapsed },
                                    preserveLiveLayout = keys.isLiveReply(message),
                                    thoughtCollapsed = keys.isLiveReply(message),
                                    // Web's tap-to-hover: tapping the bubble again keeps its controls; a tap elsewhere hides them.
                                    onToggleControls = { activeMessageId = message.id },
                                    branchIndex = branchIndex,
                                    branchCount = branchCount,
                                    mathSteps = mathSteps,
                                    mathStepsActions = MathStepsActions(
                                        onProgress = { target, step, max -> model.saveMathStepProgress(target, step, max) },
                                        onSimplify = { target, step, part, mode, done -> model.simplifyMathStep(target, step, part, mode, done) },
                                        onSimplifyAll = { target, focusIdx, mode, done -> model.simplifyAllMathSteps(target, focusIdx, mode, done) },
                                        onRestoreOriginal = { target, step, current -> model.clearMathStepSimplified(target, step, current) },
                                        onRestoreBranch = { target, done -> model.restoreMathStepBranch(target, done) },
                                        hasBranchDescendants = { target ->
                                            numericId(target)?.let { tid -> state.allMessages.any { it.parentId == tid } } == true
                                        },
                                        onRepairDiagram = { target, step, part, diagramIdx, done ->
                                            model.repairMathStepDiagram(target, step, part, diagramIdx, done)
                                        },
                                        onActiveStepChange = { ctx -> model.setActiveMathStepContext(ctx) },
                                        onActiveStepVisibility = { key, ctx, visiblePx ->
                                            model.reportMathStepVisibility(key, ctx, visiblePx)
                                        },
                                        onScrollByPx = { deltaPx ->
                                            follow.pause()
                                            scope.launch {
                                                try {
                                                    if (reduce) scroll.scrollBy(deltaPx)
                                                    else scroll.animateScrollBy(deltaPx, tween(320, easing = PlaygroundMotion.WebEaseOut))
                                                } catch (e: CancellationException) {
                                                    throw e
                                                } catch (_: Exception) {
                                                }
                                            }
                                        },
                                        onScrollToTop = {
                                            follow.pause()
                                            val itemIndex = messageStartItemIndex(row)
                                            scope.launch {
                                                try {
                                                    if (reduce) scroll.scrollToItem(itemIndex, itemTopGapPx)
                                                    else scroll.animateScrollToItem(itemIndex, itemTopGapPx)
                                                } catch (e: CancellationException) {
                                                    throw e
                                                } catch (_: Exception) {
                                                }
                                            }
                                        },
                                    ),
                                    mathStepsConfig = state.preferences?.mathStepsConfig ?: MathStepsConfig(),
                                    mathStepsSimplifying = message.id.toIntOrNull()?.let { state.mathStepsSimplifying[it] },
                                    mathStepsSimplifyStream = message.id.toIntOrNull()?.let { state.mathStepsSimplifyStream[it] },
                                    mathStepsStateKey = rowKey,
                                )
                                    }
                                }
                            }
                            }
                        }
                    }
                } else {
                    segments.forEachIndexed { segIdx, segment ->
                        val segKey = "$rowKey#${segment.keySuffix}"
                        val segTopGap = if (segIdx == 0) groupTopGap else 0.dp
                        item(key = segKey) {
                            val entering = remember { keys.consumeFresh(rowKey) }
                            Box(Modifier.padding(top = segTopGap)) {
                                ConversationMessageEntry(rowKey, answer = true,
                                    animate = segIdx == 0 && entering && message.id != state.promptSendMotionId, answers = answerMotions) {
                                    ProvideQuoteSelection({ quoted ->
                                        model.quoteMessage(quoted, numericId(message), rowKey)
                                    }) {
                                        AssistantMessageSegmentBubble(
                                            message = message,
                                            segment = segment,
                                            cost = messageCosts[message.id],
                                            pricing = costPricing,
                                            onFile = onFile,
                                            loader = loader,
                                            actions = rowActions,
                                            onToggleControls = { activeMessageId = message.id },
                                            onQuoteJump = quoteJump,
                                            flashToken = if (quoteFlashRow == rowKey && quoteScrollSettledToken == quoteFlashToken) quoteFlashToken else 0L,
                                            flashQuote = if (quoteFlashRow == rowKey) quoteFlashText else null,
                                            onQuoteFlashLocated = if (quoteFlashRow == rowKey) { y -> alignQuoteUnderTopBar(y) } else null,
                                            thoughtCollapsed = keys.isLiveReply(message),
                                            preserveLiveLayout = keys.isLiveReply(message),
                                            branchIndex = branchIndex,
                                            branchCount = branchCount,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
                if (live) {
                    val topGap = if (hasPreviousItem) 20.dp else 0.dp
                    hasPreviousItem = true
                    item(key = keys.liveKey) {
                    val entering = remember { keys.consumeFresh(keys.liveKey) }
                    Box(Modifier.padding(top = topGap)) {
                        ConversationMessageEntry(keys.liveKey, answer = true, animate = entering, answers = answerMotions) {
                            LiveMessage(state, onFile, { quoted -> model.quoteMessage(quoted, null, keys.liveKey) }, loader, model::resolveMcpDecision, liveKey = keys.liveKey)
                        }
                    }
                }
                }
                if (state.realtime.turns.isNotEmpty()) {
                    val firstTopGap = if (hasPreviousItem) 20.dp else 0.dp
                    hasPreviousItem = true
                    itemsIndexed(state.realtime.turns, key = { _, turn -> "live-turn-${turn.id}" }) { idx, turn ->
                        Box(Modifier.padding(top = if (idx == 0) firstTopGap else 12.dp)) {
                            LiveRealtimeTurnBubble(turn, isLatest = idx == state.realtime.turns.lastIndex && state.realtime.active)
                        }
                    }
                } else if (state.realtime.active || state.realtime.userText.isNotBlank() || state.realtime.assistantText.isNotBlank()) {
                    val topGap = if (hasPreviousItem) 20.dp else 0.dp
                    hasPreviousItem = true
                    item(key = "live-realtime-transcript") {
                        Box(Modifier.padding(top = topGap)) {
                            LiveRealtimeBubbles(state.realtime)
                        }
                    }
                }
                if (state.settingsBubbles.isNotEmpty()) {
                    val firstTopGap = if (hasPreviousItem) 20.dp else 0.dp
                    hasPreviousItem = true
                    itemsIndexed(state.settingsBubbles, key = { _, it -> it.id }) { idx, bubble ->
                        Box(Modifier.padding(top = if (idx == 0) firstTopGap else 20.dp)) {
                            SettingsBubbleView(bubble, state.model, onFile, loader, onSettingJump)
                        }
                    }
                }
            }
            val activeSegmented = activeMessageId?.let { activeId ->
                val row = state.messages.indexOfFirst { it.id == activeId }
                if (row < 0) null else messageEntries.getOrNull(row)?.takeIf { it.third.third.isNotEmpty() }?.let { row to it }
            }
            if (activeSegmented != null) {
                val (activeRow, activeEntry) = activeSegmented
                val activeMessage = state.messages[activeRow]
                val activeRowKey = activeEntry.first
                val activeSiblings = activeEntry.third.first
                val activeActions = MessageActions(
                    onEdit = actions.onEdit, onRegenerate = actions.onRegenerate, onDelete = actions.onDelete, onDeleteFollowing = actions.onDeleteFollowing, onBranch = actions.onBranch,
                    canBranch = !state.busy && !state.streaming && !state.branchBusy,
                    onSwitchBranch = { target -> model.switchBranchByIndex(activeSiblings, target) },
                    onTokenDetail = actions.onTokenDetail, onProcessingTime = actions.onProcessingTime,
                    onEncryption = actions.onEncryption,
                    onPython = actions.onPython,
                )
                val prefix = "$activeRowKey#"
                val anySegmentVisible by remember(activeRowKey, scroll) {
                    derivedStateOf {
                        scroll.layoutInfo.visibleItemsInfo.any { (it.key as? String)?.startsWith(prefix) == true }
                    }
                }
                if (anySegmentVisible) {
                    BoxWithConstraints(
                        Modifier.fillMaxSize().widthIn(max = 832.dp).align(Alignment.TopCenter)
                            .padding(start = 12.dp, end = 12.dp, top = 12.dp + effectiveTopOverlay, bottom = 12.dp + bottomOverlay),
                        contentAlignment = Alignment.TopStart,
                    ) {
                        val maxBubble = maxWidth * (if (maxWidth >= PlaygroundDimens.breakpoint) 0.8f else 0.9f)
                        Box(Modifier.fillMaxWidth().widthIn(max = maxBubble)) {
                            MessageControlsOverlay(
                                controlsVisible = true,
                                controlsTopOffsetPx = {
                                    val info = scroll.layoutInfo
                                    val visible = info.visibleItemsInfo.filter { (it.key as? String)?.startsWith(prefix) == true }
                                    if (visible.isEmpty()) null else {
                                        val top = visibleItemTopFromVisibleViewport(
                                            itemOffset = visible.first().offset,
                                            viewportStartOffset = info.viewportStartOffset,
                                            topOverlayPx = topOverlayPxState.value,
                                        )
                                        val bottom = visibleItemTopFromVisibleViewport(
                                            itemOffset = visible.last().let { it.offset + it.size },
                                            viewportStartOffset = info.viewportStartOffset,
                                            topOverlayPx = topOverlayPxState.value,
                                        )
                                        top to (bottom - top)
                                    }
                                },
                                message = activeMessage,
                                user = false,
                                persisted = numericId(activeMessage) != null,
                                streaming = false,
                                actions = activeActions,
                                modifier = Modifier.align(Alignment.TopEnd),
                            )
                        }
                    }
                }
            }
            if (loadFailed) ChatLoadError(onRetry = model::retryOpenThread, modifier = Modifier.align(Alignment.TopCenter).padding(top = effectiveTopOverlay))
            val showWelcome = state.messages.isEmpty() && !state.busy && !loadingThread && !loadFailed && !live && !state.realtime.active && !welcomeDismissed
            androidx.compose.animation.AnimatedVisibility(
                visible = showWelcome,
                enter = fadeIn(motionTween(reduce)),
                exit = fadeOut(motionTween(reduce, PlaygroundMotion.SHORT)),
                label = "welcome",
            ) {
                if (temporary) Box(Modifier.padding(top = effectiveTopOverlay, bottom = bottomOverlay)) {
                    TemporaryChatWelcome(state.preferences?.tempChatTimeoutSeconds ?: 90,
                        onSettings = { model.requestSettings(SettingsTab.General.id, "temp-chat") })
                }
                else WelcomeScreen(
                    recentWebModels(state.account?.models.orEmpty()).map { info -> info.id to "${info.emoji} ${info.name}".trim() },
                    onChoose = { id -> model.chooseModelByUser(id); welcomeDismissed = true },
                    presets = state.preferences?.promptPresets.orEmpty().map { it.id to it.name },
                    onPreset = { id -> model.applyPromptPreset(id) },
                    onManagePresets = { showPresetManager = true },
                    topOverlay = effectiveTopOverlay,
                    bottomOverlay = bottomOverlay,
                )
            }
            ModalHost(showPresetManager) {
                val modelsById = remember(state.account?.models) {
                    state.account?.models.orEmpty().associateBy({ it.id }, { it.name })
                }
                PromptPresetDialog(
                    presets = state.preferences?.promptPresets.orEmpty(),
                    currentModelName = modelsById[state.model] ?: state.model,
                    resolveModelName = { id -> modelsById[id] ?: id },
                    onDismiss = { showPresetManager = false },
                    onApply = model::applyPromptPreset,
                    onCreate = model::saveCurrentPromptPreset,
                    onUpdate = model::updatePromptPreset,
                    onMove = model::movePromptPreset,
                    onDelete = model::deletePromptPreset,
                )
            }
            // Qualified so the outer Column's scoped overload is not picked inside this Box.
            androidx.compose.animation.AnimatedVisibility(
                visible = showScrollToBottom && !showWelcome,
                modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 16.dp + bottomOverlay),
                enter = popIn(reduce),
                exit = popOut(reduce),
                label = "scroll to bottom",
            ) {
                // Web `scrollToBottom(true)`: back to the very bottom, following again.
                ScrollToBottomPill(onClick = { follow.resume(); scope.launch { jumpToBottom() } })
            }
            }
        }
        if (sideCanvas) CanvasPanel(canvasSourceText(state), fullScreen = false, notify = model::notify, onClose = model::toggleCanvas,
            modifier = Modifier.width(canvasSidePanelWidth(screenWidth)).fillMaxHeight().padding(top = effectiveTopOverlay, bottom = bottomOverlay))
        }
    }
    if (floatTopChrome) {
        Box(Modifier.fillMaxSize()) {
            conversationBody(Modifier.fillMaxSize())
            Column(
                Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .padding(top = topOverlay)
                    .onSizeChanged { topChromeHeightPx = it.height },
            ) {
                topChrome()
            }
        }
    } else {
        Column(Modifier.fillMaxSize()) {
            topChrome()
            conversationBody(Modifier.weight(1f))
        }
    }
    branchingMessage?.let { message ->
        NoticeAlertDialog(onDismissRequest = { branchingMessage = null },
            title = { Text("新しいチャットに分岐") },
            text = { Text(com.minashin1120.aiplayground.data.BRANCH_SAVE_WARNING) },
            confirmButton = { TextButton(onClick = { branchingMessage = null; model.branchChat(message, confirmed = true) }) { Text("保存して分岐") } },
            dismissButton = { TextButton(onClick = { branchingMessage = null }) { Text("キャンセル") } })
    }
    deletingMessage?.let { (message, singleOnly) ->
        val prompt = if (singleOnly) "このメッセージを削除しますか？" else "このメッセージとそれ以降のすべてのメッセージを削除しますか？"
        BrowserConfirmDialog(prompt) { ok ->
            if (ok) model.deleteMessage(message, singleOnly = singleOnly)
            deletingMessage = null
        }
    }
    ModalValueHost(tokenDetail) { detail -> TokenDetailDialog(detail, onDismiss = { tokenDetail = null }) }
    ModalValueHost(processingDetail) { detail -> ProcessingTimeDialog(detail, onDismiss = { processingDetail = null }) }
    ModalValueHost(pythonRuns) { runs -> PythonExecutionDialog(runs, onDismiss = { pythonRuns = null }, loader = loader, onFile = onFile) }
    ModalValueHost(encryptionState) { encrypted ->
        EncryptionStatusDialog(
            encrypted,
            admin = state.preferences?.isAdmin == true,
            canToggle = state.preferences?.isAdmin == true && state.selected != null && !state.offline,
            busy = encryptionBusy,
            onToggle = { encryptionConfirm = !encrypted },
            // Web `goToEncryptionSettings`: the security tab, scrolled to the E2EE card.
            onSettings = { encryptionState = null; model.requestSettings(SettingsTab.Security.id, "e2ee") },
            onDismiss = { encryptionState = null },
        )
    }
    encryptionConfirm?.let { enable ->
        BrowserConfirmDialog("このチャットを${if (enable) "再暗号化" else "復号化"}しますか？") { ok ->
            encryptionConfirm = null
            if (ok) {
                encryptionBusy = true
                model.setThreadEncryption(enable,
                    onReauth = { retry -> encryptionReauth = { encryptionBusy = true; retry() } },
                    onDone = { done -> encryptionBusy = false; if (done) encryptionState = null })
            }
        }
    }
    ModalValueHost(encryptionReauth) { retry ->
        ReauthDialog(model::accountApi, onDismiss = { encryptionReauth = null }) {
            encryptionReauth = null
            retry()
        }
    }
}
// endregion

// region: Temporary chat welcome
/** `#welcome-temporary-content`: amber card that replaces the welcome screen in a temporary chat. */
@Composable
private fun TemporaryChatWelcome(timeoutSeconds: Int, onSettings: () -> Unit) {
    val web = LocalWebPalette.current
    val seconds = timeoutSeconds.coerceIn(10, 3600)
    Box(Modifier.fillMaxSize().padding(horizontal = 8.dp, vertical = 24.dp), contentAlignment = Alignment.Center) {
        Column(
            Modifier
                .widthIn(max = 448.dp)
                .padding(horizontal = 16.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(web.twBg(Tw.amber900, 0.2f))
                .border(1.dp, Tw.amber500.copy(alpha = 0.5f), RoundedCornerShape(12.dp))
                .padding(16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                FaIcon(R.drawable.fa_solid_user_secret, null, size = 14.dp, tint = web.twText(Tw.amber300),
                    modifier = Modifier.padding(end = 8.dp))
                Text("一時チャットモード", color = web.twText(Tw.amber300), fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.Bold)
            }
            Text(
                "このページが非表示/切断の状態で $seconds 秒経過すると、この一時チャットとこのチャットでアップロードした添付を自動削除します（ライブラリ添付は除外）。",
                color = if (web.isLight) Color(0xFF92400E) else Color(0xFFFEF3C7).copy(alpha = 0.9f), fontSize = 12.sp, lineHeight = 19.5.sp,
                modifier = Modifier.padding(top = 8.dp),
            )
            // `openTemporaryChatSettings()` button: `border-amber-400/50 bg-amber-950/30 text-amber-200 text-[11px] font-bold`.
            Row(Modifier.fillMaxWidth().padding(top = 12.dp), horizontalArrangement = Arrangement.End) {
                val shape = RoundedCornerShape(4.dp)
                Row(
                    Modifier.clip(shape).background(Color(69, 26, 3).copy(alpha = 0.3f)).border(1.dp, Tw.amber400.copy(alpha = 0.5f), shape)
                        .clickable(role = Role.Button, onClick = onSettings).padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FaIcon(R.drawable.fa_solid_cog, null, size = 11.dp, tint = web.twText(Tw.amber200),
                        modifier = Modifier.padding(end = 4.dp))
                    Text("一時チャット設定", color = web.twText(Tw.amber200), fontSize = 11.sp, lineHeight = 16.sp, fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}
// endregion

// region: Background tap handling
/**
 * Web on a phone: a tap outside the textarea blurs it (closing the keyboard and the `/`・`@` palettes) and a
 * tap that no control handles drops the bubble's tap-hover. Scrolling is not a tap.
 *
 * With ログの収集を強化, a press held for a long press (or cancelled) is recorded as `ui.press`: how far the
 * finger moved, whether another handler consumed the pointer, whether the list scrolled under it, whether a
 * text selection started and how often a handle drag changed the selection since the last entry. When the press
 * touched the selection, `ui.selection_windows` follows with the windows shown shortly after release (the
 * selection handles and the toolbar are windows of their own). It records no text.
 */
private fun Modifier.onBackgroundTap(onTap: () -> Unit, onUnhandledTap: () -> Unit, listPosition: () -> Pair<Int, Int>): Modifier = pointerInput(Unit) {
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
        val startList = listPosition()
        val startSelection = SelectionSignals.snapshot()
        var moved = false
        var maxDistance = 0f
        var downConsumed: Boolean? = null
        var firstConsumedMs: Long? = null
        var up: PointerInputChange? = null
        SelectionSignals.pressStarted()
        try {
            while (true) {
                val change = awaitPointerEvent(PointerEventPass.Final).changes.firstOrNull { it.id == down.id } ?: break
                val distance = (change.position - down.position).getDistance()
                maxDistance = maxOf(maxDistance, distance)
                if (distance > viewConfiguration.touchSlop) moved = true
                if (downConsumed == null) downConsumed = change.isConsumed
                else if (change.isConsumed && firstConsumedMs == null) firstConsumedMs = change.uptimeMillis - down.uptimeMillis
                if (!change.pressed) { up = change; break }
            }
        } finally {
            SelectionSignals.pressEnded()
        }
        val held = (up?.uptimeMillis ?: currentEvent.changes.firstOrNull()?.uptimeMillis ?: down.uptimeMillis) - down.uptimeMillis
        if (ActivityLog.enabled && (up == null || held >= viewConfiguration.longPressTimeoutMillis)) {
            val endList = listPosition()
            val selection = SelectionSignals.snapshot()
            ActivityLog.log(
                "ui.press",
                "x" to down.position.x.toDp().value.toInt(), "y" to down.position.y.toDp().value.toInt(),
                "ms" to held, "cancelled" to (up == null),
                "moved_dp" to maxDistance.toDp().value.toInt(), "slop_dp" to viewConfiguration.touchSlop.toDp().value.toInt(),
                "long_press_ms" to viewConfiguration.longPressTimeoutMillis,
                "down_consumed" to downConsumed, "consumed_after_ms" to firstConsumedMs,
                "scrolled_px" to (if (endList.first == startList.first) endList.second - startList.second else null),
                "item_changed" to (endList.first != startList.first),
                "selection_changes" to selection.first - startSelection.first,
                "selection_menus" to selection.second - startSelection.second,
                "handle_changes" to SelectionSignals.takeHandleChanges(),
            )
            if (selection != startSelection) {
                val density = 1.dp.toPx()
                android.os.Handler(android.os.Looper.getMainLooper()).postDelayed({
                    ActivityLog.log("ui.selection_windows", "after_ms" to SELECTION_WINDOWS_DELAY_MS,
                        "windows" to com.minashin1120.aiplayground.data.LogPolicy.windows(visibleWindows(density)))
                }, SELECTION_WINDOWS_DELAY_MS)
            }
        }
        val released = up ?: return@awaitEachGesture
        // A selection long press also ends with an unmoved pointer-up. Treating that as a
        // background tap clears focus and dismisses the selection as soon as the finger lifts.
        if (moved || released.uptimeMillis - down.uptimeMillis >= viewConfiguration.longPressTimeoutMillis) return@awaitEachGesture
        onTap()
        if (!released.isConsumed) onUnhandledTap()
    }
}

/** Long enough after release for Compose to show the selection toolbar, which follows the handles. */
private const val SELECTION_WINDOWS_DELAY_MS = 400L

/**
 * Converts a [LazyColumn] item's `offset` into pixels from the top of the visible conversation
 * viewport (immediately below any floating frosted-glass header/chrome of height [topOverlayPx]).
 */
internal fun visibleItemTopFromVisibleViewport(
    itemOffset: Int,
    viewportStartOffset: Int,
    topOverlayPx: Int,
): Int = itemOffset - viewportStartOffset - topOverlayPx.coerceAtLeast(0)
// endregion
