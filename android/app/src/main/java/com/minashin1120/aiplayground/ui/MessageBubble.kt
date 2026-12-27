package com.minashin1120.aiplayground.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import com.minashin1120.aiplayground.MathStepsSimplifyStreamState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.MathStepAttachment
import com.minashin1120.aiplayground.data.MathStepsConfig
import com.minashin1120.aiplayground.data.ProcessingTime
import com.minashin1120.aiplayground.data.isAudioPath
import com.minashin1120.aiplayground.data.isDenoisableStaticImageReference
import com.minashin1120.aiplayground.data.isGptGeneratedImageMessage
import com.minashin1120.aiplayground.data.isImageReference
import com.minashin1120.aiplayground.data.isVideoPath
import com.minashin1120.aiplayground.data.messageTokenLabel
import com.minashin1120.aiplayground.data.numericId
import kotlinx.coroutines.delay

/** Callbacks of the controls above a bubble (`.msg-controls`) and its footer. */
internal class MessageActions(
    val onEdit: (ChatMessage) -> Unit = {},
    val onRegenerate: (ChatMessage) -> Unit = {},
    val onDelete: (ChatMessage) -> Unit = {},
    val onDeleteFollowing: (ChatMessage) -> Unit = {},
    val onBranch: (ChatMessage) -> Unit = {},
    val canBranch: Boolean = true,
    val onSwitchBranch: (Int) -> Unit = {},
    val onTokenDetail: (TokenDetail) -> Unit = {},
    val onProcessingTime: (ProcessingTime) -> Unit = {},
    val onEncryption: (Boolean) -> Unit = {},
    /** Web `openPythonExecDetail`: the footer's "Python" button. */
    val onPython: (List<com.minashin1120.aiplayground.data.PythonExecution>) -> Unit = {},
)

/** Web thought text: stored as JSON `{"text": …}` or as plain text. */
internal fun thoughtText(raw: String): String =
    com.minashin1120.aiplayground.data.reasoningText(raw)

/**
 * Selection colors for user prompt bubbles: their background is [WebThemeRamp.t600], which matches
 * Material3's default primary-tinted selection highlight and hides the selection range. Use the
 * bubble's inverse text color for handles and a luminance-contrasting tint for the highlight.
 */
internal fun userBubbleSelectionColors(web: WebPalette): TextSelectionColors {
    val bg = web.theme.t600
    val y = 0.299f * bg.red + 0.587f * bg.green + 0.114f * bg.blue
    val highlight = if (web.textInverse == Color.White) {
        if (y < 0.25f) Color.White.copy(alpha = 0.34f) else Color.Black.copy(alpha = 0.36f)
    } else {
        if (y >= 0.72f) web.textInverse.copy(alpha = 0.26f) else Color.White.copy(alpha = 0.42f)
    }
    return TextSelectionColors(handleColor = web.textInverse, backgroundColor = highlight)
}

/**
 * `.message-group` + `.message-bubble` (chat_core part14 `renderMessage`): right-aligned theme
 * gradient for the user, dark glass for the assistant, max 90% wide (80% from 768px). Tapping the
 * bubble shows the hover controls like a tap does in the mobile browser.
 */
private const val PROMPT_COLLAPSE_THRESHOLD_LINES = 10
private const val PROMPT_COLLAPSE_MAX_LINES = 8

@OptIn(ExperimentalLayoutApi::class)
internal val LocalMessageTaskToggle = staticCompositionLocalOf<((ChatMessage, Int, Boolean) -> Unit)?> { null }

@Composable
internal fun MessageBubble(
    message: ChatMessage,
    onFile: (String) -> Unit,
    loader: FileBytesLoader?,
    actions: MessageActions,
    controlsVisible: Boolean,
    onToggleControls: () -> Unit,
    controlsTopOffsetPx: (() -> Pair<Int, Int>?)? = null,
    promptCollapsedOverride: Boolean? = null,
    onTogglePromptCollapsed: ((Boolean) -> Unit)? = null,
    branchIndex: Int = 0,
    branchCount: Int = 0,
    streaming: Boolean = false,
    /** Streaming answer parts the Web inserts into the bubble: boxes above the thought, the skeleton, and rows below. */
    liveTop: (@Composable () -> Unit)? = null,
    liveSkeleton: (@Composable () -> Unit)? = null,
    liveBottom: (@Composable () -> Unit)? = null,
    /** Tapping the quote strip at the top of the bubble returns to the quoted message. */
    onQuoteJump: (() -> Unit)? = null,
    /** A rising token starts the post-jump flash of [flashQuote] inside this bubble. */
    flashToken: Long = 0L,
    flashQuote: String? = null,
    cost: com.minashin1120.aiplayground.data.CostEstimate? = null,
    pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null,
    /** Window Y of the flashed quote range once laid out, so the jump can align it under the top bar. */
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
    /** The reasoning placeholder is shown collapsed (`.thought-content.collapsed`). */
    thoughtCollapsed: Boolean = false,
    preserveLiveLayout: Boolean = false,
    sendMotion: Modifier = Modifier,
    /** The answer was requested with 数学ステップ: split it on the step headings. */
    mathSteps: Boolean = false,
    mathStepsActions: MathStepsActions = MathStepsActions(),
    mathStepsConfig: MathStepsConfig = MathStepsConfig(),
    /** Non-null while `/api/math_steps/simplify` is running for this message (`true` for all steps). */
    mathStepsSimplifying: Boolean? = null,
    mathStepsExpected: Boolean = false,
    mathStepsSimplifyStream: MathStepsSimplifyStreamState? = null,
    mathStepsStateKey: String? = null,
    /** Tapping the attached math step preview jumps to the source answer bubble and switches to that step. */
    onMathStepJump: (() -> Unit)? = null,
    /** Step jump target applied when [mathStepJumpToken] increments. */
    mathStepJumpIndex: Int? = null,
    mathStepJumpToken: Long = 0L,
) {
    val web = LocalWebPalette.current
    val user = message.role == "user"
    val persisted = numericId(message) != null
    // Web `renderMessage`: Python runs leave the answer (footer button) and MCP notices move after the prose.
    val (display, pythonRuns) = remember(message.content, user) {
        if (user) message.content to emptyList()
        else com.minashin1120.aiplayground.data.extractPythonExecutions(message.content)
            .let { (text, runs) -> com.minashin1120.aiplayground.data.moveMcpNotesToEnd(text) to runs }
    }
    val flight = LocalPromptSendMotion.current?.takeIf { it.id == message.id }
    val morph = flight?.let { PlaygroundMotion.WebEaseOut.transform(it.progress.value) } ?: 1f
    val corner = (12f + 8f * morph).dp
    val smallCorner = (12f - 4f * morph).dp
    val shape = if (user) RoundedCornerShape(corner, corner, smallCorner, corner) else RoundedCornerShape(20.dp, 20.dp, 20.dp, 8.dp)
    val background = when {
        user -> SolidColor(if (flight == null) web.theme.t600 else lerp(if (web.isLight) Color.White else Color(0xFF151F37), web.theme.t600, morph))
        web.isLight -> Brush.verticalGradient(listOf(Color.White, Color(0xFFF4F7FB)))
        else -> Brush.verticalGradient(listOf(Color(16, 22, 40).copy(alpha = 0.82f), Color(10, 14, 26).copy(alpha = 0.86f)))
    }
    val border = when {
        user -> web.theme.bubbleBorder
        web.isLight -> Color(15, 23, 42).copy(alpha = 0.08f)
        else -> Color.White.copy(alpha = 0.06f)
    }
    val textColor = if (user) web.textInverse else if (web.isLight) web.text else Color.White
    // After a quote jump the quoted text flashes twice (once with reduced motion) so the reader sees
    // where the selection landed. The bubble tints faintly as a fallback for quotes inside code or
    // spanning several Markdown blocks, where the text range cannot be highlighted.
    val flash = remember { Animatable(0f) }
    val reduceQuoteFlash = LocalReduceMotion.current
    LaunchedEffect(flashToken) {
        if (flashToken == 0L || flashQuote.isNullOrBlank()) return@LaunchedEffect
        flash.snapTo(0f)
        val pulses = if (reduceQuoteFlash) 1 else 2
        repeat(pulses) { index ->
            flash.animateTo(1f, tween(if (reduceQuoteFlash) 280 else 180, easing = LinearEasing))
            flash.animateTo(0f, tween(if (reduceQuoteFlash) 380 else 280, easing = LinearEasing))
            if (!reduceQuoteFlash && index == 0) delay(100)
        }
    }
    val mathStickyMetrics = remember(message.id, mathSteps) { if (mathSteps) MathStickyHeaderMetrics() else null }
    val itemCoordsRef = LocalMessageItemCoordsRef.current
    BubbleWidthBox(alignEnd = user) {
        Box(
            Modifier.onGloballyPositioned { coords ->
                if (mathStickyMetrics != null) {
                    val itemCoords = itemCoordsRef?.coords
                    if (itemCoords != null && itemCoords.isAttached && coords.isAttached) {
                        mathStickyMetrics.bubbleOffsetInItemPx = itemCoords.localPositionOf(coords, Offset.Zero).y
                    }
                }
            }
        ) {
            Column(
                sendMotion
                    .then(if (user) Modifier else Modifier.shadow(14.dp, shape,
                        ambientColor = Color.Black.copy(alpha = 0.18f),
                        spotColor = Color.Black.copy(alpha = 0.18f)))
                    .clip(shape)
                    .background(background)
                    .background(QuoteFlashColor.copy(alpha = 0.24f * flash.value))
                    .border(1.dp, border, shape)
                    .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null, onClick = onToggleControls)
                    .padding(16.dp),
            ) {
              // Each message body has its own selection so "Select All" stays within the answer text
              // and excludes the thinking bar, footer metadata, and other bubble chrome.
              val selectionColors = if (user) remember(web) { userBubbleSelectionColors(web) } else LocalTextSelectionColors.current
              CompositionLocalProvider(LocalTextSelectionColors provides selectionColors) {
              Column {
                if (user) message.mathStepsState?.attachedStep?.let { MathStepAttachmentStrip(it, onMathStepJump) }
                if (message.quote.isNotBlank()) QuoteStrip(message.quote, onQuoteJump)
                if (message.skillName.isNotBlank()) SkillNotice(message.skillName)
                liveTop?.invoke()
                if (!user && liveTop == null) {
                    val searched = remember(message.thought) { com.minashin1120.aiplayground.data.reasoningSearchUsed(message.thought) }
                    if (searched) LiveSearchBox("done")
                }
                if (!user && message.thought.isNotBlank()) {
                    val thought = remember(message.thought) { thoughtText(message.thought) }
                    if (thought.isNotBlank()) ThoughtContainer(thought,
                        openInitially = (streaming || preserveLiveLayout) && !thoughtCollapsed,
                        preparing = streaming && thoughtCollapsed)
                }
                if (user) {
                    // User messages are shown as raw text (`whitespace-pre-wrap font-sans text-sm`), auto-collapsed when tall.
                    var promptCollapsible by remember(message.id, message.content) { mutableStateOf(false) }
                    var localPromptCollapsed by remember(message.id, message.content) { mutableStateOf(true) }
                    val promptCollapsed = promptCollapsible && (promptCollapsedOverride ?: localPromptCollapsed)
                    LaunchedEffect(flashToken) {
                        if (flashToken != 0L && !flashQuote.isNullOrBlank() && promptCollapsible) {
                            localPromptCollapsed = false
                            onTogglePromptCollapsed?.invoke(false)
                        }
                    }
                    MessageSelection {
                        val body = remember(message.content, flashQuote, flash.value) {
                            if (flashQuote == null || flash.value <= 0f) AnnotatedString(message.content)
                            else quoteFlashText(message.content, flashQuote, flash.value)
                        }
                        val shown = remember(body) { body.withSelectionBreaks() }
                        val textModifier = if (promptCollapsed) {
                            Modifier
                                .graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)
                                .drawWithContent {
                                    drawContent()
                                    drawRect(
                                        brush = Brush.verticalGradient(
                                            0f to Color.Black,
                                            0.68f to Color.Black,
                                            1f to Color.Transparent,
                                        ),
                                        blendMode = BlendMode.DstIn,
                                    )
                                }
                        } else {
                            Modifier
                        }
                        Text(
                            shown,
                            modifier = textModifier,
                            color = textColor,
                            fontSize = 14.sp,
                            lineHeight = 20.sp,
                            fontFamily = FontFamily.Default,
                            maxLines = if (promptCollapsed) PROMPT_COLLAPSE_MAX_LINES else Int.MAX_VALUE,
                            overflow = TextOverflow.Clip,
                            onTextLayout = { layout ->
                                if (!promptCollapsed) {
                                    val shouldCollapse = layout.lineCount > PROMPT_COLLAPSE_THRESHOLD_LINES
                                    if (shouldCollapse != promptCollapsible) promptCollapsible = shouldCollapse
                                }
                            },
                        )
                    }
                    if (promptCollapsible) {
                        Spacer(Modifier.height(8.dp))
                        val toggleShape = RoundedCornerShape(999.dp)
                        val toggleLabel = if (promptCollapsed) "すべて表示" else "折りたたむ"
                        Row(
                            Modifier
                                .clip(toggleShape)
                                .background(Color.Black.copy(alpha = 0.18f))
                                .border(1.dp, textColor.copy(alpha = 0.24f), toggleShape)
                                .clickable(role = Role.Button, onClickLabel = toggleLabel) {
                                    val nextCollapsed = !promptCollapsed
                                    localPromptCollapsed = nextCollapsed
                                    onTogglePromptCollapsed?.invoke(nextCollapsed)
                                    ActivityLog.log(
                                        "ui.interaction",
                                        "ui_element" to "prompt_bubble_collapse",
                                        "collapsed" to nextCollapsed.toString(),
                                    )
                                }
                                .padding(horizontal = 10.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp),
                        ) {
                            FaIcon(
                                if (promptCollapsed) R.drawable.fa_solid_chevron_down else R.drawable.fa_solid_chevron_up,
                                null,
                                size = 10.dp,
                                tint = textColor,
                            )
                            Text(toggleLabel, color = textColor, fontSize = 11.sp, fontWeight = FontWeight.SemiBold, lineHeight = 14.sp)
                        }
                    }
                } else if (liveSkeleton != null) {
                    liveSkeleton()
                } else {
                    message.batch?.let { BatchStatusCard(it) }
                    if (display.isNotEmpty()) {
                        val markup = com.minashin1120.aiplayground.data.missingFileMarkup(display, message.missingFiles)
                        CompositionLocalProvider(LocalShowGptImageDenoise provides isGptGeneratedImageMessage(message.model)) {
                            if (mathSteps) {
                                val mathHeaderMarginPx = with(LocalDensity.current) { 10.dp.toPx() }
                                val fallbackHeaderPx = with(LocalDensity.current) { 52.dp.toPx() }
                                val adjustedQuoteLocated: ((Float) -> Unit)? = onQuoteFlashLocated?.let { callback ->
                                    { y ->
                                        val headerPx = mathStickyMetrics?.headerHeightPx
                                            ?.takeIf { it > 0 }?.toFloat() ?: fallbackHeaderPx
                                        callback(y - headerPx - mathHeaderMarginPx)
                                    }
                                }
                                MathStepsContent(
                                    text = markup, message = message, actions = mathStepsActions, config = mathStepsConfig,
                                    externalSimplifyingAll = mathStepsSimplifying,
                                    streaming = streaming,
                                    expectedMathSteps = mathStepsExpected,
                                    simplifyStream = mathStepsSimplifyStream,
                                    stateKeyOverride = mathStepsStateKey,
                                    loader = loader, onOpen = onFile, startCollapsed = true,
                                    canvasMode = LocalCanvasMode.current,
                                    flashToken = flashToken,
                                    flashQuote = flashQuote, flashAlpha = flash.value,
                                    onQuoteFlashLocated = adjustedQuoteLocated,
                                    stickyControlsTopOffsetPx = controlsTopOffsetPx,
                                    stickyMetrics = mathStickyMetrics,
                                    jumpStepIndex = mathStepJumpIndex,
                                    jumpStepToken = mathStepJumpToken,
                                )
                            } else {
                                val toggleTask = LocalMessageTaskToggle.current
                                MarkdownText(markup, loader, onFile,
                                    startCollapsed = true, canvasMode = LocalCanvasMode.current,
                                    flashQuote = flashQuote, flashAlpha = flash.value,
                                    onQuoteFlashLocated = onQuoteFlashLocated,
                                    onToggleTask = toggleTask?.let { fn -> { idx, chk -> fn(message, idx, chk) } })
                            }
                        }
                    }
                }
                liveBottom?.invoke()
                val files = message.files.filterNot { !user && message.content.contains(it) }
                val maskImage = if (user) message.promptOptions?.optString("image_mask").orEmpty() else ""
                // Non-video audio attachments play in place on both user and assistant bubbles; `.webm` stays a card.
                val (audio, others) = files.partition { isAudioPath(it) && !isVideoPath(it) && it !in message.missingFiles }
                audio.forEach { InlineAudioPlayer(it, onFile) }
                val (videos, cards) = if (user) emptyList<String>() to others
                    else others.partition { isVideoPath(it) && it !in message.missingFiles }
                videos.forEach { InlineVideoPlayer(it, onFile) }
                if (cards.isNotEmpty()) {
                    CompositionLocalProvider(LocalShowGptImageDenoise provides (!user && isGptGeneratedImageMessage(message.model))) {
                        AttachmentGrid(cards, loader, onFile, message.missingFiles)
                    }
                }
                if (maskImage.isNotBlank()) MaskAttachmentPreview(maskImage, loader, onFile)
                if (branchCount > 1) VersionSwitcher(branchIndex, branchCount, actions.onSwitchBranch)
                MessageFooter(message, user, actions, pythonRuns, cost, pricing)
              }
              }
            }
            MessageControlsOverlay(
                controlsVisible = controlsVisible,
                controlsTopOffsetPx = controlsTopOffsetPx,
                message = message,
                user = user,
                persisted = persisted,
                streaming = streaming,
                actions = actions,
                mathStickyMetrics = mathStickyMetrics,
                modifier = Modifier.align(Alignment.TopEnd),
            )
        }
    }
}

/**
 * Sizes a message bubble to at most 80% of the viewport width on tablet+ or 90% on phones
 * without introducing a SubcomposeLayout ([BoxWithConstraints]) inside [LazyColumn] items.
 */
@Composable
internal fun BubbleWidthBox(
    alignEnd: Boolean,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val density = LocalDensity.current
    val breakpointPx = with(density) { PlaygroundDimens.breakpoint.roundToPx() }
    Layout(
        content = content,
        modifier = modifier.fillMaxWidth(),
    ) { measurables, constraints ->
        val maxW = constraints.maxWidth
        val childMaxW = if (maxW == Constraints.Infinity) {
            Constraints.Infinity
        } else {
            val ratio = if (maxW >= breakpointPx) 0.8f else 0.9f
            (maxW * ratio).toInt().coerceAtLeast(0)
        }
        val childConstraints = constraints.copy(minWidth = 0, maxWidth = childMaxW)
        val placeables = measurables.map { it.measure(childConstraints) }
        val width = if (constraints.hasBoundedWidth) constraints.maxWidth else (placeables.maxOfOrNull { it.width } ?: 0)
        val height = (placeables.maxOfOrNull { it.height } ?: 0).coerceIn(constraints.minHeight, constraints.maxHeight)
        layout(width, height) {
            placeables.forEach { placeable ->
                val x = if (alignEnd) (width - placeable.width).coerceAtLeast(0) else 0
                placeable.placeRelative(x, 0)
            }
        }
    }
}

@Composable
internal fun MessageControlsOverlay(
    controlsVisible: Boolean,
    controlsTopOffsetPx: (() -> Pair<Int, Int>?)?,
    message: ChatMessage,
    user: Boolean,
    persisted: Boolean,
    streaming: Boolean,
    actions: MessageActions,
    modifier: Modifier = Modifier,
    mathStickyMetrics: MathStickyHeaderMetrics? = null,
) {
    // `.msg-controls`: 12dp above top-right when visible, sticky 8dp below the viewport top while scrolled inside a tall bubble.
    val controlsAlpha by animateFloatAsState(if (controlsVisible) 1f else 0f, motionTween(LocalReduceMotion.current, 220), label = "msg controls")
    if (controlsAlpha > 0f) {
        val density = LocalDensity.current
        val naturalY = with(density) { (-12).dp.roundToPx() }
        val pinnedTopMargin = with(density) { 8.dp.roundToPx() }
        val gapBelowHeader = with(density) { 6.dp.roundToPx() }
        val controlsHeight = with(density) { 26.dp.roundToPx() }
        val slideOffset = with(density) { (2.dp * (1f - controlsAlpha)).roundToPx() }
        Row(
            modifier
                .offset {
                    val metrics = controlsTopOffsetPx?.invoke()
                    val baseY = if (metrics != null) {
                        val (itemTopFromViewportTop, itemHeight) = metrics
                        val bubbleOffsetInItem = mathStickyMetrics?.bubbleOffsetInItemPx?.takeIf { !it.isNaN() } ?: 0f
                        val bubbleTopFromViewportTop = itemTopFromViewportTop + bubbleOffsetInItem
                        val bubbleHeight = (itemHeight - bubbleOffsetInItem).toInt().coerceAtLeast(0)
                        val maxY = (bubbleHeight - controlsHeight - pinnedTopMargin).coerceAtLeast(naturalY)
                        val effectivePinnedTop = if (mathStickyMetrics != null) {
                            val headerH = mathStickyMetrics.headerHeightPx
                            val mathOffsetInItem = mathStickyMetrics.containerOffsetInItemPx
                            val mathHeight = mathStickyMetrics.containerHeightPx
                            if (headerH > 0 && !mathOffsetInItem.isNaN() && mathHeight > headerH) {
                                val mathTopFromViewportTop = itemTopFromViewportTop + mathOffsetInItem
                                val headerShift = (-mathTopFromViewportTop).toInt().coerceIn(0, (mathHeight - headerH).coerceAtLeast(0))
                                val headerBottomFromViewportTop = mathTopFromViewportTop + headerShift + headerH
                                if (headerShift > 0) {
                                    maxOf(pinnedTopMargin, headerBottomFromViewportTop.toInt() + gapBelowHeader)
                                } else {
                                    pinnedTopMargin
                                }
                            } else {
                                pinnedTopMargin
                            }
                        } else {
                            pinnedTopMargin
                        }
                        (effectivePinnedTop - bubbleTopFromViewportTop.toInt()).coerceIn(naturalY, maxY)
                    } else {
                        naturalY
                    }
                    IntOffset(0, baseY + slideOffset)
                }
                .zIndex(2f)
                .graphicsLayer { alpha = controlsAlpha },
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            var copied by remember { mutableStateOf<Boolean?>(null) }
            LaunchedEffect(copied) { if (copied != null) { delay(2000); copied = null } }
            val clipboard = LocalClipboardManager.current
            ControlButton(when (copied) { true -> R.drawable.fa_solid_check; false -> R.drawable.fa_solid_times; null -> R.drawable.fa_solid_copy }, "コピー") {
                copied = runCatching { clipboard.setText(AnnotatedString(if (user) message.content else com.minashin1120.aiplayground.data.mathStepsCopyText(message.content))) }.isSuccess
            }
            if (user && persisted) ControlButton(R.drawable.fa_solid_pen, "編集") { actions.onEdit(message) }
            if (!user) ControlButton(R.drawable.fa_solid_rotate_right, "再生成") { actions.onRegenerate(message) }
            if (persisted && !streaming && actions.canBranch) ControlButton(R.drawable.fa_solid_code_branch, "新しいチャットに分岐") { actions.onBranch(message) }
            if (persisted) ControlButton(
                R.drawable.fa_solid_trash,
                "削除",
                onLongClick = { actions.onDeleteFollowing(message) },
                onLongClickLabel = "このメッセージ以降をすべて削除",
            ) { actions.onDelete(message) }
        }
    }
}

@Composable
internal fun MaskAttachmentPreview(file: String, loader: FileBytesLoader?, onFile: (String) -> Unit) {
    val web = LocalWebPalette.current
    Column(Modifier.padding(top = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            FaIcon(R.drawable.fa_solid_mask, null, size = 11.dp, tint = web.twText(Tw.amber200))
            Text("マスク画像（削除範囲）", fontSize = 10.sp, fontWeight = FontWeight.SemiBold, color = web.twText(Tw.amber200))
        }
        AttachmentGrid(listOf(file), loader, onFile)
    }
}

/** `.ctrl-btn`: 26px (24 + border), 10px corners, dark glass, 10px glyph. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun ControlButton(
    @androidx.annotation.DrawableRes icon: Int,
    label: String,
    onLongClick: (() -> Unit)? = null,
    onLongClickLabel: String? = null,
    onClick: () -> Unit,
) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(10.dp)
    Box(
        Modifier
            .size(26.dp)
            .backdropGlassSurface(
                web = web,
                fallbackColor = if (web.isLight) Color.White.copy(alpha = 0.94f) else Color(8, 12, 22).copy(alpha = 0.88f),
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.62f) else Color(8, 12, 22).copy(alpha = 0.54f),
                shape = shape,
                cornerRadius = 10.dp,
                blurRadius = 16.dp,
            )
            .clip(shape)
            .border(1.dp, if (LocalBackdropBlurEnabled.current) Color.White.copy(alpha = if (web.isLight) 0.65f else 0.18f) else Color(148, 163, 184).copy(alpha = 0.14f), shape)
            .then(
                if (onLongClick != null) Modifier.combinedClickable(onClickLabel = label, onLongClickLabel = onLongClickLabel, role = Role.Button, onLongClick = onLongClick, onClick = onClick)
                else Modifier.clickable(onClickLabel = label, role = Role.Button, onClick = onClick)
            ),
        contentAlignment = Alignment.Center,
    ) { FaIcon(icon, label, size = 10.dp, tint = if (web.isLight) web.muted else Color(0xFF9AA3B2)) }
}

/** Compact badge at the top of a user bubble showing the displayed Math Step auto-attached on send. */
@Composable
internal fun MathStepAttachmentStrip(attachment: MathStepAttachment, onJump: (() -> Unit)? = null) {
    val web = LocalWebPalette.current
    val accent = if (web.isLight) Color(0xFF0284C7) else Color(0xFF38BDF8)
    Row(
        Modifier
            .fillMaxWidth()
            .padding(bottom = 8.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(Color.Black.copy(alpha = if (web.isLight) 0.08f else 0.22f))
            .border(1.dp, accent.copy(alpha = 0.35f), RoundedCornerShape(8.dp))
            .then(
                if (onJump != null) Modifier.clickable(role = Role.Button, onClickLabel = "該当のステップへ移動", onClick = onJump)
                else Modifier
            )
            .padding(horizontal = 10.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        FaIcon(R.drawable.fa_solid_graduation_cap, null, size = 11.dp, tint = accent)
        Text(
            attachment.label(),
            fontSize = 11.sp,
            lineHeight = 15.sp,
            color = if (web.isLight) web.text else Color(0xFFE0F2FE),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
        )
    }
}

/** Quote strip at the top of a bubble (`bg-black/20 border-l-4 … italic truncate`). */
@Composable
internal fun QuoteStrip(quote: String, onJump: (() -> Unit)?) {
    val web = LocalWebPalette.current
    val color = web.twText(Tw.gray300)
    Row(
        Modifier
            .fillMaxWidth()
            .padding(bottom = 8.dp)
            .clip(RoundedCornerShape(4.dp))
            .background(Color.Black.copy(alpha = 0.2f))
            .then(if (onJump != null) Modifier.clickable(role = Role.Button, onClickLabel = "引用元へ移動", onClick = onJump) else Modifier)
            .drawBehind { drawRect(web.theme.t500, size = androidx.compose.ui.geometry.Size(4.dp.toPx(), size.height)) }
            .padding(start = 12.dp, end = 8.dp, top = 8.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FaIcon(R.drawable.fa_solid_quote_left, null, size = 12.dp, tint = color.copy(alpha = color.alpha * 0.5f),
            modifier = Modifier.padding(end = 4.dp))
        Text(remember(quote) { quote.withSelectionBreaks() }, color = color, fontSize = 12.sp, lineHeight = 16.sp, fontStyle = FontStyle.Italic,
            maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
    }
}

/** `.thought-container`: "Thinking Process" header that toggles the monospace reasoning text. */
@Composable
internal fun ThoughtContainer(thought: String, openInitially: Boolean, preparing: Boolean) {
    val web = LocalWebPalette.current
    var open by remember { mutableStateOf(openInitially) }
    LaunchedEffect(openInitially) { if (!openInitially) open = false }
    val shape = RoundedCornerShape(16.dp)
    Column(
        Modifier
            .fillMaxWidth()
            .padding(bottom = 16.dp)
            .clip(shape)
            .background(if (web.isLight) Color(15, 23, 42).copy(alpha = 0.035f) else Color(10, 16, 40).copy(alpha = 0.6f))
            .border(1.dp, if (web.isLight) Color(15, 23, 42).copy(alpha = 0.08f) else Color(148, 163, 184).copy(alpha = 0.14f), shape),
    ) {
        Row(
            Modifier
                .fillMaxWidth()
                .background(web.theme.rgb(0.10f))
                .then(thinkingShimmer(preparing))
                .clickable(onClickLabel = "Thinking Process", role = Role.Button) { open = !open }
                .padding(horizontal = 13.6.dp, vertical = 8.8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FaIcon(R.drawable.fa_solid_brain, null, size = 12.dp, tint = Tw.purple400)
            Text("Thinking Process", color = if (web.isLight) web.theme.t600 else web.theme200, fontSize = 12.sp, lineHeight = 20.sp,
                fontWeight = FontWeight.SemiBold)
        }
        AnimatedVisibility(open, enter = expandFadeIn(LocalReduceMotion.current), exit = shrinkFadeOut(LocalReduceMotion.current)) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .heightIn(max = 400.dp)
                    .background(if (web.isLight) Color(15, 23, 42).copy(alpha = 0.04f) else Color(6, 10, 24).copy(alpha = 0.8f))
                    .drawBehind { drawRect(Color(148, 163, 184).copy(alpha = 0.16f), size = androidx.compose.ui.geometry.Size(size.width, 1.dp.toPx())) }
                    .verticalScroll(rememberScrollState())
                    .padding(13.6.dp),
            ) {
                // Its full text extends beyond the clipped 400dp viewport. Registering it with
                // the bubble makes that hidden text overlap the answer in selection hit testing.
                MessageSelection(independent = true) {
                    val shown = remember(thought) { thought.withSelectionBreaks() }
                    Text(shown, color = if (web.isLight) Color(0xFF334155) else Color(0xFFCBD5F5), fontSize = 13.6.sp, lineHeight = 20.sp,
                        fontFamily = FontFamily.Monospace)
                }
            }
        }
    }
}

/** Web `.thinking-shimmer`: only the reasoning placeholder sweeps; received thoughts are static. */
@Composable
private fun thinkingShimmer(preparing: Boolean): Modifier {
    if (!preparing || LocalReduceMotion.current) return Modifier
    val highlight = LocalWebPalette.current.theme.rgb(0.15f)
    val sweep = rememberInfiniteTransition(label = "thinking shimmer").animateFloat(
        initialValue = -1.2f,
        targetValue = 1.2f,
        animationSpec = infiniteRepeatable(tween(1900, easing = CubicBezierEasing(0.45f, 0f, 0.15f, 1f))),
        label = "thinking shimmer sweep",
    )
    return Modifier.drawWithContent {
        drawContent()
        val left = size.width * sweep.value
        val width = size.width * 0.6f
        if (width > 0f) clipRect {
            drawRect(
                brush = Brush.horizontalGradient(
                    0f to Color.Transparent,
                    0.3f to Color.White.copy(alpha = 0.01f),
                    0.5f to highlight,
                    0.7f to Color.White.copy(alpha = 0.01f),
                    1f to Color.Transparent,
                    startX = left, endX = left + width,
                ),
                topLeft = Offset(left, 0f),
                size = androidx.compose.ui.geometry.Size(width, size.height),
            )
        }
    }
}

/** `.image-grid` (grid-1 … grid-4, grid-multi) with file thumbnails for non-images. */
@Composable
internal fun AttachmentGrid(files: List<String>, loader: FileBytesLoader?, onFile: (String) -> Unit, missing: Set<String> = emptySet()) {
    val count = files.size
    val shape = RoundedCornerShape(14.dp)
    Box(
        Modifier
            .padding(top = 8.dp)
            .widthIn(max = 400.dp)
            .fillMaxWidth()
            .clip(shape)
            .background(if (count in 2..4) Color.Black else Color.Transparent),
    ) {
        when {
            count == 1 -> AttachmentCell(files[0], loader, onFile, Modifier.fillMaxWidth(), single = true, missing = files[0] in missing)
            count == 2 -> Row(Modifier.fillMaxWidth().aspectRatio(2f), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                AttachmentCell(files[0], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(topStart = 14.dp, bottomStart = 14.dp), missing = files[0] in missing)
                AttachmentCell(files[1], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(topEnd = 14.dp, bottomEnd = 14.dp), missing = files[1] in missing)
            }
            count == 3 -> Row(Modifier.fillMaxWidth().aspectRatio(1f), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                AttachmentCell(files[0], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(topStart = 14.dp, bottomStart = 14.dp), missing = files[0] in missing)
                Column(Modifier.weight(1f).fillMaxHeight(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    AttachmentCell(files[1], loader, onFile, Modifier.weight(1f).fillMaxWidth(), cellShape = RoundedCornerShape(topEnd = 14.dp), missing = files[1] in missing)
                    AttachmentCell(files[2], loader, onFile, Modifier.weight(1f).fillMaxWidth(), cellShape = RoundedCornerShape(bottomEnd = 14.dp), missing = files[2] in missing)
                }
            }
            count == 4 -> Column(Modifier.fillMaxWidth().aspectRatio(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(Modifier.weight(1f).fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    AttachmentCell(files[0], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(topStart = 14.dp), missing = files[0] in missing)
                    AttachmentCell(files[1], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(topEnd = 14.dp), missing = files[1] in missing)
                }
                Row(Modifier.weight(1f).fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    AttachmentCell(files[2], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(bottomStart = 14.dp), missing = files[2] in missing)
                    AttachmentCell(files[3], loader, onFile, Modifier.weight(1f).fillMaxHeight(), cellShape = RoundedCornerShape(bottomEnd = 14.dp), missing = files[3] in missing)
                }
            }
            else -> BoxWithConstraints(Modifier.fillMaxWidth()) {
                // `repeat(auto-fill, minmax(80px, 1fr))` with 4px gaps and 8px rounded squares.
                val columns = maxOf(1, ((maxWidth + 4.dp) / (80.dp + 4.dp)).toInt())
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    files.chunked(columns).forEach { row ->
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            row.forEach { AttachmentCell(it, loader, onFile, Modifier.weight(1f).aspectRatio(1f), corner = 8, missing = it in missing) }
                            repeat(columns - row.size) { Spacer(Modifier.weight(1f)) }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun AttachmentCell(
    file: String,
    loader: FileBytesLoader?,
    onFile: (String) -> Unit,
    modifier: Modifier,
    single: Boolean = false,
    corner: Int = 0,
    cellShape: Shape? = null,
    missing: Boolean = false,
) {
    if (missing) {
        val palette = LocalWebPalette.current
        Box(modifier.background(palette.twBg(Tw.gray800)).padding(12.dp), contentAlignment = Alignment.Center) { Text("ファイルがありません", fontSize = 12.sp, color = palette.twText(Tw.gray400)) }
        return
    }
    val web = LocalWebPalette.current
    val shape = if (corner > 0) RoundedCornerShape(corner.dp) else RectangleShape
    if (isImageReference(file)) {
        // A single image is narrower than the grid, so it carries the grid's 14px corners itself.
        val imageShape = cellShape ?: if (single) RoundedCornerShape(14.dp) else shape
        if (single) {
            DenoisableChatImageBlock(
                reference = file,
                alt = file.substringAfterLast('/'),
                loader = loader,
                onOpen = onFile,
                showButton = (LocalShowGptImageDenoise.current || isGptGeneratedImageMessage("", file)) && isDenoisableStaticImageReference(file),
                modifier = modifier,
                fitMaxHeight = 400.dp,
                shape = imageShape,
                background = Color.Transparent,
                fitAlignment = Alignment.TopCenter,
            )
        } else {
            // A multi-image cell is exactly the image, so the whole cell opens the viewer. Keeping the
            // click on the cell (not only on the decoded bitmap) also covers the loading placeholder.
            Box(
                modifier.clip(imageShape)
                    .clickable(role = Role.Button, onClickLabel = file.substringAfterLast('/')) { onFile(file) },
            ) {
                ProtectedImage(
                    file, loader, null, modifier = Modifier.fillMaxSize(), thumbnail = true, compact = false,
                    contentDescription = file.substringAfterLast('/'), shape = imageShape,
                    contentScale = ContentScale.Crop, background = Color(0xFF111111),
                )
            }
        }
    } else {
        // `.file-thumb`: file glyph and a truncated name on a gray tile.
        Column(
            modifier
                .clip(if (single) RoundedCornerShape(4.dp) else shape)
                .background(web.twBg(Tw.gray800))
                .border(1.dp, web.twBorder(Tw.gray600), if (single) RoundedCornerShape(4.dp) else shape)
                .clickable(onClickLabel = file.substringAfterLast('/'), role = Role.Button) { onFile(file) }
                .padding(vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            FaIcon(R.drawable.fa_solid_file, null, size = 24.dp, tint = web.twText(Tw.gray400), modifier = Modifier.padding(bottom = 4.dp))
            Text(file.substringAfterLast('/'), color = web.twText(Tw.white), fontSize = 9.sp, lineHeight = 12.sp, maxLines = 1,
                overflow = TextOverflow.Ellipsis, modifier = Modifier.width(80.dp), textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        }
    }
}

/** `.skill-notice`: the Skill shown above the message content, like the search box. */
@Composable
internal fun SkillNotice(name: String) {
    val web = LocalWebPalette.current
    val color = if (web.isLight) Color(126, 34, 206) else Tw.purple300
    val shape = RoundedCornerShape(11.2.dp)
    Row(
        Modifier.padding(bottom = 8.dp).fillMaxWidth().clip(shape)
            .background(if (web.isLight) Color.White else Color(8, 14, 28).copy(alpha = 0.8f))
            .border(1.dp, Tw.purple500.copy(alpha = 0.38f), shape)
            .padding(horizontal = 12.8.dp, vertical = 8.8.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 12.dp, tint = color, fixedWidth = true)
        Text("Skill: ", fontSize = 12.sp, lineHeight = 16.sp, color = color)
        Text(name, fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Bold, color = color,
            maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f, fill = false))
    }
}

/** Branch switcher under the content: `‹ 1 / 2 ›` (10px, gray-400, disabled at the ends). */
@Composable
internal fun VersionSwitcher(index: Int, count: Int, onSwitch: (Int) -> Unit) {
    val web = LocalWebPalette.current
    val color = web.twText(Tw.gray400)
    Row(Modifier.padding(top = 4.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        val hasPrevious = index > 0
        val hasNext = index < count - 1
        Box(Modifier.alpha(if (hasPrevious) 1f else 0.3f).clickable(enabled = hasPrevious, onClickLabel = "前の分岐", role = Role.Button) { onSwitch(index - 1) }) {
            FaIcon(R.drawable.fa_solid_chevron_left, "前の分岐", size = 10.dp, tint = color)
        }
        Text("${index + 1} / $count", color = color, fontSize = 10.sp, lineHeight = 14.sp)
        Box(Modifier.alpha(if (hasNext) 1f else 0.3f).clickable(enabled = hasNext, onClickLabel = "次の分岐", role = Role.Button) { onSwitch(index + 1) }) {
            FaIcon(R.drawable.fa_solid_chevron_right, "次の分岐", size = 10.dp, tint = color)
        }
    }
}

/** `.message-footer-meta` + processing time: right-aligned `FlowRow` that wraps only when needed. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun MessageFooter(message: ChatMessage, user: Boolean, actions: MessageActions,
                          pythonRuns: List<com.minashin1120.aiplayground.data.PythonExecution> = emptyList(),
                          cost: com.minashin1120.aiplayground.data.CostEstimate? = null,
                          pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null) {
    val web = LocalWebPalette.current
    val color = if (web.isLight) Color(0xFF3F4A5C) else Color(203, 213, 225).copy(alpha = 0.9f)
    val style = TextStyle(color = color, fontSize = 10.sp, lineHeight = 18.sp, fontFamily = FontFamily.Monospace)
    val parts = mutableListOf<@Composable () -> Unit>()
    if (!user && message.model.isNotBlank()) parts += { Text(message.model, style = style) }
    messageTokenLabel(message)?.let { label ->
        parts += {
            Text(
                label, style = style.copy(color = if (web.isLight) web.text else color),
                modifier = Modifier
                    .dottedUnderline(if (web.isLight) web.text else color)
                    .clickable(onClickLabel = "トークンの詳細", role = Role.Button) { actions.onTokenDetail(message.tokenDetail(cost, pricing)) },
            )
        }
    }
    if (!user && cost != null) {
        parts += {
            Text(
                cost.label() + cost.cacheSavingBadge(), style = style.copy(color = if (web.isLight) web.text else color),
                modifier = Modifier
                    .dottedUnderline(if (web.isLight) web.text else color)
                    .clickable(onClickLabel = "費用の詳細", role = Role.Button) { actions.onTokenDetail(message.tokenDetail(cost, pricing)) },
            )
        }
    }
    message.encrypted?.let { encrypted ->
        parts += {
            Box(
                Modifier.clickable(onClickLabel = if (encrypted) "Encrypted" else "Plain", role = Role.Button) { actions.onEncryption(encrypted) },
            ) {
                FaIcon(if (encrypted) R.drawable.fa_solid_lock else R.drawable.fa_solid_lock_open, if (encrypted) "Encrypted" else "Plain",
                    size = 10.dp, tint = if (web.isLight) (if (user) Color.White else web.text) else Color(203, 213, 225).copy(alpha = 0.8f))
            }
        }
    }
    if (!user && pythonRuns.isNotEmpty()) parts += {
        // `.python-exec-btn`
        Row(
            Modifier.padding(start = 2.4.dp).clip(CircleShape).background(Color(245, 158, 11).copy(alpha = 0.12f))
                .border(1.dp, Color(245, 158, 11).copy(alpha = 0.35f), CircleShape)
                .clickable(onClickLabel = "Python実行結果を表示", role = Role.Button) { actions.onPython(pythonRuns) }
                .padding(horizontal = 7.2.dp, vertical = 2.4.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.8.dp),
        ) {
            FaIcon(R.drawable.fa_solid_terminal, null, size = 8.5.dp, tint = Color(0xFFFDE68A))
            Text(if (pythonRuns.size > 1) "Python ×${pythonRuns.size}" else "Python",
                style = style.copy(color = Color(0xFFFDE68A), lineHeight = 12.sp))
        }
    }
    if (!user) {
        message.processing?.let { processing ->
            val processingColor = if (web.isLight) Color(0xFF3F4A5C).copy(alpha = 0.8f) else Color(148, 163, 184).copy(alpha = 0.8f)
            parts += {
                Text(
                    "処理時間 ${formatProcessingDuration(processing.totalMs)}",
                    style = style.copy(color = processingColor),
                    modifier = Modifier
                        .dottedUnderline(processingColor)
                        .clickable(onClickLabel = "回答処理時間の内訳", role = Role.Button) { actions.onProcessingTime(processing) },
                )
            }
        }
    }
    if (parts.isEmpty()) return
    FlowRow(
        Modifier.fillMaxWidth().padding(top = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.End),
        verticalArrangement = Arrangement.spacedBy(2.dp, Alignment.CenterVertically),
    ) {
        parts.forEachIndexed { index, part ->
            Row(
                Modifier.heightIn(min = 18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                if (index > 0) Text("•", style = style)
                part()
            }
        }
    }
}

/** Web `.batch-status-card`: Batch state above the answer (violet while running, green done, red failed). */
@Composable
internal fun BatchStatusCard(info: com.minashin1120.aiplayground.data.BatchInfo) {
    val web = LocalWebPalette.current
    val (border, background, text) = when (info.state) {
        "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED" ->
            Triple(Tw.red400.copy(alpha = 0.4f), Color(69, 10, 10).copy(alpha = 0.3f), web.twText(Tw.red100))
        "JOB_STATE_SUCCEEDED" -> Triple(Tw.emerald400.copy(alpha = 0.4f), Tw.emerald950.copy(alpha = 0.3f), web.twText(Tw.emerald100))
        else -> Triple(Tw.violet400.copy(alpha = 0.4f), Color(46, 16, 101).copy(alpha = 0.3f), web.twText(Color(0xFFEDE9FE)))
    }
    val shape = RoundedCornerShape(8.dp)
    Column(
        Modifier.padding(bottom = 12.dp).fillMaxWidth().clip(shape).background(background).border(1.dp, border, shape)
            .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            FaIcon(R.drawable.fa_solid_layer_group, null, size = 11.dp, tint = text, modifier = Modifier.padding(end = 4.dp))
            Text("Batch", fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.SemiBold, color = text)
        }
        Text(com.minashin1120.aiplayground.data.batchStatusText(info), fontSize = 12.sp, lineHeight = 16.sp,
            color = text.copy(alpha = 0.9f), modifier = Modifier.padding(top = 4.dp))
    }
}
