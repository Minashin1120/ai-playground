package com.minashin1120.aiplayground.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawOutline
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.unit.dp
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.CostEstimate
import com.minashin1120.aiplayground.data.ModelCostEstimator
import com.minashin1120.aiplayground.data.extractPythonExecutions
import com.minashin1120.aiplayground.data.isAudioPath
import com.minashin1120.aiplayground.data.isVideoPath
import com.minashin1120.aiplayground.data.moveMcpNotesToEnd
import com.minashin1120.aiplayground.data.parseCanvasMarkdown
import com.minashin1120.aiplayground.data.parseMathSteps
import com.minashin1120.aiplayground.data.reasoningSearchUsed
import kotlinx.coroutines.delay

/**
 * Splits tall assistant bubbles into bounded LazyColumn segments so no single Compose layout
 * or graphics layer grows past ~8192px, keeping text selection, image taps, and footer taps
 * responsive throughout long answers.
 */
internal enum class SegmentRole {
    Top,
    Middle,
    Bottom,
}

internal data class MessageBubbleSegment(
    val keySuffix: String,
    val role: SegmentRole,
    val blocks: List<MarkdownBlock>,
    val includeHeader: Boolean,
    val includeFooter: Boolean,
    val footnotes: Map<String, Int> = emptyMap(),
)

internal const val MESSAGE_SPLIT_WEIGHT_THRESHOLD = 3500
internal const val MESSAGE_SPLIT_BLOCK_THRESHOLD = 24
internal const val MESSAGE_CHUNK_MAX_WEIGHT = 2500

internal fun estimateMarkdownBlockWeight(block: MarkdownBlock): Int = when (block) {
    is MarkdownBlock.Paragraph -> block.text.length.coerceAtLeast(80)
    is MarkdownBlock.Heading -> (block.text.length * 2).coerceAtLeast(100)
    is MarkdownBlock.Quote -> block.blocks.sumOf(::estimateMarkdownBlockWeight) + 80
    is MarkdownBlock.ListBlock -> block.items.sumOf { item ->
        item.blocks.sumOf(::estimateMarkdownBlockWeight) + 40
    }.coerceAtLeast(80)
    is MarkdownBlock.Code -> block.text.length + 120
    is MarkdownBlock.Math -> 180
    is MarkdownBlock.Table -> block.rows.size * 120 +
        block.headers.sumOf { it.length } +
        block.rows.sumOf { row -> row.sumOf { it.length } }
    is MarkdownBlock.Image -> 600
    is MarkdownBlock.Svg -> 400
    is MarkdownBlock.Details -> 240
    is MarkdownBlock.ChatError, is MarkdownBlock.Audio, is MarkdownBlock.FileCard -> 150
    is MarkdownBlock.Footnotes -> block.items.sumOf { it.text.length + 40 }.coerceAtLeast(80)
    MarkdownBlock.Rule, MarkdownBlock.CanvasPlaceholder -> 60
}

internal fun splitMarkdownBlocksIntoChunks(
    blocks: List<MarkdownBlock>,
    maxWeight: Int = MESSAGE_CHUNK_MAX_WEIGHT,
): List<List<MarkdownBlock>> {
    if (blocks.isEmpty()) return emptyList()
    val chunks = mutableListOf<List<MarkdownBlock>>()
    var current = mutableListOf<MarkdownBlock>()
    var currentWeight = 0
    for (block in blocks) {
        val weight = estimateMarkdownBlockWeight(block)
        if (current.isNotEmpty() && currentWeight + weight > maxWeight) {
            chunks += current
            current = mutableListOf()
            currentWeight = 0
        }
        current += block
        currentWeight += weight
    }
    if (current.isNotEmpty()) chunks += current
    return chunks
}

internal fun buildMessageBubbleSegments(
    blocks: List<MarkdownBlock>,
    hasHeaderExtras: Boolean,
    hasFooterExtras: Boolean,
): List<MessageBubbleSegment> {
    if (blocks.isEmpty()) return emptyList()
    val totalWeight = blocks.sumOf(::estimateMarkdownBlockWeight)
    if (totalWeight <= MESSAGE_SPLIT_WEIGHT_THRESHOLD && blocks.size <= MESSAGE_SPLIT_BLOCK_THRESHOLD) {
        return emptyList()
    }
    val chunks = splitMarkdownBlocksIntoChunks(blocks)
    if (chunks.size <= 1 && !hasFooterExtras) return emptyList()

    val segments = mutableListOf<MessageBubbleSegment>()
    val footnotes = blocks.filterIsInstance<MarkdownBlock.Footnotes>().flatMap { it.items }.associate { it.id to it.number }
    val separateFooter = hasFooterExtras && (chunks.isEmpty() || chunks.last().sumOf(::estimateMarkdownBlockWeight) > 1200)
    val lastTextIndex = chunks.lastIndex
    chunks.forEachIndexed { index, chunk ->
        val isFirst = index == 0
        val isLast = !separateFooter && index == lastTextIndex
        val role = when {
            isFirst -> SegmentRole.Top
            isLast -> SegmentRole.Bottom
            else -> SegmentRole.Middle
        }
        segments += MessageBubbleSegment(
            keySuffix = index.toString(),
            role = role,
            blocks = chunk,
            includeHeader = isFirst,
            includeFooter = isLast,
            footnotes = footnotes,
        )
    }
    if (separateFooter) {
        segments += MessageBubbleSegment(
            keySuffix = "footer",
            role = SegmentRole.Bottom,
            blocks = emptyList(),
            includeHeader = false,
            includeFooter = true,
        )
    }
    if (segments.size <= 1) return emptyList()
    return segments
}

internal fun markdownBlockContainsText(block: MarkdownBlock, needle: String): Boolean {
    if (needle.isBlank()) return false
    return when (block) {
        is MarkdownBlock.Paragraph -> block.text.contains(needle)
        is MarkdownBlock.Heading -> block.text.contains(needle)
        is MarkdownBlock.Quote -> block.blocks.any { markdownBlockContainsText(it, needle) }
        is MarkdownBlock.ListBlock -> block.items.any { item -> item.blocks.any { markdownBlockContainsText(it, needle) } }
        is MarkdownBlock.Code -> block.text.contains(needle)
        is MarkdownBlock.Math -> block.tex.contains(needle)
        is MarkdownBlock.Table -> block.headers.any { it.contains(needle) } ||
            block.rows.any { row -> row.any { it.contains(needle) } }
        is MarkdownBlock.ChatError -> block.text.contains(needle)
        is MarkdownBlock.Details -> block.summary.contains(needle) ||
            block.blocks.any { markdownBlockContainsText(it, needle) }
        is MarkdownBlock.Image -> block.alt.contains(needle)
        is MarkdownBlock.FileCard -> block.displayName.contains(needle) || block.label.contains(needle)
        is MarkdownBlock.Footnotes -> block.items.any { it.text.contains(needle) }
        is MarkdownBlock.Svg, is MarkdownBlock.Audio, MarkdownBlock.Rule, MarkdownBlock.CanvasPlaceholder -> false
    }
}

internal fun prepareAssistantBubbleSegments(
    message: ChatMessage,
    mathSteps: Boolean,
    canvasMode: Boolean,
    branchCount: Int,
    hasCost: Boolean,
): List<MessageBubbleSegment> {
    if (message.role != "assistant" || mathSteps) return emptyList()
    val (display, pythonRuns) = extractPythonExecutions(message.content)
        .let { (text, runs) -> moveMcpNotesToEnd(text) to runs }
    if (display.isEmpty()) return emptyList()
    if (parseMathSteps(display).isNotEmpty()) return emptyList()
    val markup = com.minashin1120.aiplayground.data.missingFileMarkup(display, message.missingFiles)
    val renderText = if (canvasMode) parseCanvasMarkdown(markup).renderText else markup
    val blocks = parseMarkdownBlocks(renderText)
    val hasHeaderExtras = message.quote.isNotBlank() ||
        message.skillName.isNotBlank() ||
        reasoningSearchUsed(message.thought) ||
        thoughtText(message.thought).isNotBlank() ||
        message.batch != null
    val files = message.files.filterNot { message.content.contains(it) }
    val hasFooterExtras = files.isNotEmpty() ||
        branchCount > 1 ||
        message.model.isNotBlank() ||
        message.tokens != null ||
        message.tokensIn != null ||
        message.tokensOut != null ||
        hasCost ||
        message.encrypted != null ||
        pythonRuns.isNotEmpty() ||
        message.processing != null
    return buildMessageBubbleSegments(blocks, hasHeaderExtras, hasFooterExtras)
}

@Composable
internal fun AssistantMessageSegmentBubble(
    message: ChatMessage,
    segment: MessageBubbleSegment,
    cost: CostEstimate?,
    pricing: ModelCostEstimator?,
    onFile: (String) -> Unit,
    loader: FileBytesLoader?,
    actions: MessageActions,
    onToggleControls: () -> Unit,
    onQuoteJump: (() -> Unit)?,
    flashToken: Long,
    flashQuote: String?,
    onQuoteFlashLocated: ((Float) -> Unit)?,
    thoughtCollapsed: Boolean,
    preserveLiveLayout: Boolean,
    branchIndex: Int,
    branchCount: Int,
) {
    val web = LocalWebPalette.current
    val pythonRuns = remember(message.content) {
        extractPythonExecutions(message.content).second
    }
    val shape: Shape = when (segment.role) {
        SegmentRole.Top -> RoundedCornerShape(topStart = 20.dp, topEnd = 20.dp)
        SegmentRole.Middle -> RectangleShape
        SegmentRole.Bottom -> RoundedCornerShape(bottomStart = 8.dp, bottomEnd = 20.dp)
    }
    val backgroundColor = when {
        web.isLight -> Color(0xFFFAFBFD)
        else -> Color(13, 18, 33).copy(alpha = 0.84f)
    }
    val borderColor = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.08f) else Color.White.copy(alpha = 0.06f)

    val flash = remember { Animatable(0f) }
    val reduceQuoteFlash = LocalReduceMotion.current
    LaunchedEffect(flashToken) {
        if (flashToken == 0L || flashQuote.isNullOrBlank()) return@LaunchedEffect
        flash.snapTo(0f)
        val pulses = if (reduceQuoteFlash) 1 else 2
        repeat(pulses) { index ->
            flash.animateTo(1f, tween(if (reduceQuoteFlash) 260 else 120, easing = LinearEasing))
            flash.animateTo(0f, tween(if (reduceQuoteFlash) 360 else 200, easing = LinearEasing))
            if (!reduceQuoteFlash && index == 0) delay(100)
        }
    }

    BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.TopStart) {
        val maxBubble = maxWidth * (if (maxWidth >= PlaygroundDimens.breakpoint) 0.8f else 0.9f)
        Box(Modifier.widthIn(max = maxBubble)) {
            Column(
                Modifier
                    .clip(shape)
                    .background(backgroundColor)
                    .background(QuoteFlashColor.copy(alpha = 0.10f * flash.value))
                    .segmentBorder(segment.role, borderColor)
                    .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null, onClick = onToggleControls)
                    .padding(
                        start = 16.dp,
                        end = 16.dp,
                        top = if (segment.role == SegmentRole.Top) 16.dp else 0.dp,
                        bottom = if (segment.role == SegmentRole.Bottom) 16.dp else 0.dp,
                    ),
            ) {
                Column {
                    if (segment.includeHeader) {
                        if (message.quote.isNotBlank()) QuoteStrip(message.quote, onQuoteJump)
                        if (message.skillName.isNotBlank()) SkillNotice(message.skillName)
                        val searched = remember(message.thought) { reasoningSearchUsed(message.thought) }
                        if (searched) LiveSearchBox("done")
                        if (message.thought.isNotBlank()) {
                            val thought = remember(message.thought) { thoughtText(message.thought) }
                            if (thought.isNotBlank()) {
                                ThoughtContainer(thought, openInitially = preserveLiveLayout && !thoughtCollapsed, preparing = false)
                            }
                        }
                        message.batch?.let { BatchStatusCard(it) }
                    }
                    if (segment.blocks.isNotEmpty()) {
                        MarkdownBlocksContent(
                            blocks = segment.blocks,
                            loader = loader,
                            onOpen = onFile,
                            startCollapsed = true,
                            flashQuote = flashQuote,
                            flashAlpha = flash.value,
                            onQuoteFlashLocated = onQuoteFlashLocated,
                            footnotes = segment.footnotes,
                        )
                    }
                    if (segment.includeFooter) {
                        val files = message.files.filterNot { message.content.contains(it) }
                        val (audio, others) = files.partition { isAudioPath(it) && !isVideoPath(it) && it !in message.missingFiles }
                        audio.forEach { InlineAudioPlayer(it, onFile) }
                        val (videos, cards) = others.partition { isVideoPath(it) && it !in message.missingFiles }
                        videos.forEach { InlineVideoPlayer(it, onFile) }
                        if (cards.isNotEmpty()) AttachmentGrid(cards, loader, onFile, message.missingFiles)
                        if (branchCount > 1) VersionSwitcher(branchIndex, branchCount, actions.onSwitchBranch)
                        MessageFooter(message, false, actions, pythonRuns, cost, pricing)
                    }
                }
            }
        }
    }
}

private fun Modifier.segmentBorder(role: SegmentRole, color: Color): Modifier = drawBehind {
    val stroke = 1.dp.toPx()
    val halfStroke = stroke / 2f
    when (role) {
        SegmentRole.Middle -> {
            drawLine(color, Offset(halfStroke, 0f), Offset(halfStroke, size.height), strokeWidth = stroke)
            drawLine(color, Offset(size.width - halfStroke, 0f), Offset(size.width - halfStroke, size.height), strokeWidth = stroke)
        }
        SegmentRole.Top -> {
            val extra = 40.dp.toPx()
            val shape = RoundedCornerShape(topStart = 20.dp, topEnd = 20.dp)
            clipRect(left = 0f, top = 0f, right = size.width, bottom = size.height) {
                val outline = shape.createOutline(Size(size.width, size.height + extra), layoutDirection, this)
                drawOutline(outline, color = color, style = Stroke(width = stroke))
            }
        }
        SegmentRole.Bottom -> {
            val extra = 40.dp.toPx()
            val shape = RoundedCornerShape(bottomStart = 8.dp, bottomEnd = 20.dp)
            clipRect(left = 0f, top = 0f, right = size.width, bottom = size.height) {
                translate(top = -extra) {
                    val outline = shape.createOutline(Size(size.width, size.height + extra), layoutDirection, this)
                    drawOutline(outline, color = color, style = Stroke(width = stroke))
                }
            }
        }
    }
}
