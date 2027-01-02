package com.minashin1120.aiplayground.ui

import android.os.Build
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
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
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.BlurredEdgeTreatment
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.MathStepsSimplifyStreamState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.MathStepsSimplifyPreview
import com.minashin1120.aiplayground.data.extractMathStepsSimplifyPreview
import kotlinx.coroutines.delay

/** Small inline indicator shown while a diagram, mathcalc, equation, or table is still streaming. */
@Composable
internal fun MathStepsStreamPendingBadge(pendingKind: String) {
    val label = when (pendingKind) {
        "mathsvg" -> "図を描いています…"
        "mathcalc" -> "筆算を組み立てています…"
        "math" -> "数式を整えています…"
        "table" -> "表を整えています…"
        "code" -> "ブロックを作成しています…"
        "step" -> "ステップ 1 を組み立てています…"
        else -> return
    }
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    val accent = if (web.isLight) web.theme.t700 else web.theme200
    val dotAlpha = if (reduce) 0.85f else {
        val pulse = rememberInfiniteTransition(label = "math step pending pulse")
        pulse.animateFloat(
            initialValue = 0.35f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(550, easing = FastOutSlowInEasing),
                repeatMode = RepeatMode.Reverse,
            ),
            label = "pending dot alpha",
        ).value
    }
    Row(
        Modifier
            .padding(top = 6.dp)
            .clip(RoundedCornerShape(999.dp))
            .border(1.dp, web.theme.rgb(if (web.isLight) 0.28f else 0.34f), RoundedCornerShape(999.dp))
            .background(web.theme.rgb(0.09f))
            .padding(horizontal = 11.dp, vertical = 5.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(7.dp),
    ) {
        Box(
            Modifier
                .size(7.dp)
                .graphicsLayer { alpha = dotAlpha }
                .clip(CircleShape)
                .background(web.theme.rgb(0.95f)),
        )
        Text(
            label,
            fontSize = 11.sp,
            lineHeight = 15.sp,
            fontWeight = FontWeight.Bold,
            color = accent,
        )
    }
}

/**
 * Waiting card shown during the first chunks of a streaming Math Steps answer before the first
 * `## ステップ 1` heading completes, keeping the Math Steps UI intact from the start.
 */
@Composable
internal fun MathStepsStreamWaitingView() {
    val web = LocalWebPalette.current
    val accentColor = if (web.isLight) web.theme.t700 else web.theme200
    Column(
        Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp)),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(web.theme.rgb(if (web.isLight) 0.06f else 0.10f))
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                FaIcon(R.drawable.fa_solid_lightbulb, null, size = 12.dp, tint = web.theme300)
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        "ステップ 1 / 1+",
                        fontSize = 12.sp,
                        lineHeight = 17.sp,
                        fontWeight = FontWeight.Bold,
                        color = accentColor,
                    )
                    Text(
                        "準備しています…",
                        fontSize = 11.sp,
                        lineHeight = 16.sp,
                        color = web.muted,
                    )
                }
            }
            Box(
                Modifier
                    .fillMaxWidth()
                    .height(3.dp)
                    .clip(RoundedCornerShape(999.dp))
                    .background(if (web.isLight) Color(0x140F172A) else Color(0x2994A3B8)),
            ) {
                Box(
                    Modifier
                        .fillMaxWidth(0.2f)
                        .height(3.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .background(if (web.isLight) web.theme.t700 else web.theme300),
                )
            }
        }
        Box(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(10.dp))
                .border(1.dp, web.lineSoft, RoundedCornerShape(10.dp))
                .background(if (web.isLight) Color(0x060F172A) else Color(0x0A94A3B8))
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            MathStepsStreamPendingBadge("step")
        }
    }
}

private val SIMPLIFY_NEW_MASK_COLORS = listOf(
    Color.Black,
    Color.Black.copy(alpha = 0.86f),
    Color.Black.copy(alpha = 0.50f),
    Color.Black.copy(alpha = 0.14f),
    Color.Transparent,
)

private val SIMPLIFY_OLD_MASK_COLORS = listOf(
    Color.Transparent,
    Color.Black.copy(alpha = 0.14f),
    Color.Black.copy(alpha = 0.50f),
    Color.Black.copy(alpha = 0.86f),
    Color.Black,
)

/**
 * Stable host for a step's body that keeps [MathStepsSectionBody] mounted at slot 0 across
 * normal display, 「もっとやさしく」 streaming reveal, finishing sweep, and stream teardown —
 * eliminating any post-stream remount, MathJax blink, or sudden height collapse.
 */
@Composable
internal fun MathStepsSimplifyRevealHost(
    body: String,
    oldBody: String,
    stream: MathStepsSimplifyStreamState?,
    streamPendingKind: String,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    canvasMode: Boolean,
    flashQuote: String?,
    flashAlpha: Float,
    onQuoteFlashLocated: ((Float) -> Unit)?,
) {
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    val density = LocalDensity.current
    val streamActive = stream != null
    val focusMatches = stream?.focusMatchesCurrent ?: true
    val finishing = stream?.finishing == true
    val preview = remember(stream?.rawText, focusMatches) {
        if (stream != null && focusMatches) extractMathStepsSimplifyPreview(stream.rawText)
        else MathStepsSimplifyPreview("", "", 0, "")
    }
    val activeNewBody = when {
        stream == null -> body
        finishing -> stream.finalBody.ifBlank { body }
        !focusMatches -> body
        else -> preview.body
    }
    val hasNewContent = stream != null && (finishing || (focusMatches && activeNewBody.isNotBlank()))
    val activePendingKind = when {
        stream == null -> streamPendingKind
        !finishing && focusMatches -> preview.pendingKind
        else -> ""
    }

    var oldHeightPx by remember { mutableIntStateOf(0) }
    var newHeightPx by remember { mutableIntStateOf(0) }
    var finishStartP by remember { mutableFloatStateOf(0f) }

    val blurProgress = remember { Animatable(0f) }
    val pillEnter = remember { Animatable(0f) }
    val newFocusProgress = remember { Animatable(0f) }
    val reveal = remember { Animatable(0f) }

    // 1. Slow, smooth blur fade-in when a simplify stream starts; cleanly reset when idle.
    LaunchedEffect(streamActive, reduce) {
        if (!streamActive) {
            blurProgress.snapTo(0f)
            pillEnter.snapTo(0f)
            newFocusProgress.snapTo(0f)
            reveal.snapTo(0f)
            oldHeightPx = 0
            newHeightPx = 0
            finishStartP = 0f
            return@LaunchedEffect
        }
        blurProgress.snapTo(0f)
        pillEnter.snapTo(0f)
        newFocusProgress.snapTo(0f)
        reveal.snapTo(0f)
        finishStartP = 0f
        if (reduce) {
            blurProgress.snapTo(1f)
        } else {
            blurProgress.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 680, easing = PlaygroundMotion.WebEaseOut),
            )
        }
    }

    // 2. Gentle delayed fade-in for the lightweight floating status pill.
    LaunchedEffect(streamActive, reduce) {
        if (!streamActive) return@LaunchedEffect
        if (reduce) {
            pillEnter.snapTo(1f)
        } else {
            delay(90L)
            pillEnter.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 480, easing = PlaygroundMotion.WebEaseOut),
            )
        }
    }

    // 3. Soft focus-in for the newly streamed content as it first emerges from the blur.
    LaunchedEffect(streamActive, hasNewContent, reduce) {
        if (!streamActive || !hasNewContent) return@LaunchedEffect
        if (reduce) {
            newFocusProgress.snapTo(1f)
        } else if (newFocusProgress.value < 1f) {
            newFocusProgress.animateTo(
                targetValue = 1f,
                animationSpec = tween(durationMillis = 420, easing = PlaygroundMotion.WebEaseOut),
            )
        }
    }

    val minStagePx = with(density) { 76.dp.toPx() }
    val minFeatherPx = with(density) { 64.dp.toPx() }
    val maxFeatherPx = with(density) { 128.dp.toPx() }
    val minPillTopPx = with(density) { 12.dp.toPx() }
    val maxIdlePillTopPx = with(density) { 92.dp.toPx() }
    val pillLeadOffsetPx = with(density) { 18.dp.toPx() }
    val pillBottomGuardPx = with(density) { 44.dp.toPx() }
    val pillHideSpacePx = with(density) { 52.dp.toPx() }
    val pillEntryLiftPx = with(density) { 6.dp.toPx() }
    val newSlidePx = with(density) { 5.dp.toPx() }

    val stageHeightPx = maxOf(oldHeightPx.toFloat(), newHeightPx.toFloat(), minStagePx)
    val featherPx = (stageHeightPx * 0.34f).coerceIn(minFeatherPx, maxFeatherPx)

    val targetReveal = when {
        !streamActive -> 0f
        finishing -> 1f
        !hasNewContent -> 0f
        else -> {
            val raw = (newHeightPx.toFloat() + featherPx * 0.55f) / (stageHeightPx + featherPx * 1.10f)
            raw.coerceIn(0.14f, 0.92f)
        }
    }

    LaunchedEffect(streamActive, finishing) {
        if (streamActive && finishing) {
            finishStartP = reveal.value
        }
    }

    LaunchedEffect(streamActive, targetReveal, finishing, reduce) {
        if (!streamActive) return@LaunchedEffect
        val next = if (finishing) 1f else maxOf(reveal.value, targetReveal)
        if (reduce) {
            reveal.snapTo(next)
        } else {
            reveal.animateTo(
                targetValue = next,
                animationSpec = tween(
                    durationMillis = if (finishing) 460 else 400,
                    easing = PlaygroundMotion.WebEaseOut,
                ),
            )
        }
    }

    val b = if (streamActive) blurProgress.value.coerceIn(0f, 1f) else 0f
    val p = if (streamActive) reveal.value.coerceIn(0f, 1f) else 1f
    val nf = if (streamActive) newFocusProgress.value.coerceIn(0f, 1f) else 1f
    val waveY = -featherPx * 0.55f + p * (stageHeightPx + featherPx * 1.10f)
    val isRevealing = streamActive && p > 0.001f
    val showOldLayer = streamActive && focusMatches && p < 0.996f
    val newMaskActive = streamActive && focusMatches && p < 0.996f

    val canNativeBlur = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !reduce
    val oldBlurDp = if (canNativeBlur) 6.5f * b else 0f
    val oldAlpha = if (canNativeBlur) 1f - 0.62f * b else 1f - 0.74f * b
    val oldScale = if (reduce) 1f else 1f - 0.006f * b
    val newBlurDp = when {
        !streamActive -> 0f
        !focusMatches && !finishing -> if (canNativeBlur) 3.5f * b else 0f
        canNativeBlur && hasNewContent && p < 0.996f -> 4.5f * (1f - nf)
        else -> 0f
    }
    val newLayerAlpha = when {
        !streamActive -> 1f
        !focusMatches && !finishing -> if (canNativeBlur) 1f - 0.35f * b else 1f - 0.45f * b
        !hasNewContent -> 0f
        newMaskActive && !isRevealing -> 0f
        else -> 1f
    }
    val newTranslateY = if (streamActive && focusMatches && hasNewContent && !reduce && p < 0.996f) {
        -newSlidePx * (1f - nf)
    } else 0f

    val remainingBelow = stageHeightPx - waveY
    val pillVisibleTarget = when {
        !streamActive || finishing -> 0f
        stream?.allSteps != true && hasNewContent && (p > 0.70f || remainingBelow < pillHideSpacePx) -> 0f
        else -> 1f
    }
    val pillVisibleAlpha by animateFloatAsState(
        targetValue = pillVisibleTarget,
        animationSpec = if (reduce) snap() else tween(durationMillis = 240, easing = FastOutSlowInEasing),
        label = "simplify pill visibility",
    )
    val targetPillY = if (!hasNewContent || !focusMatches) {
        (stageHeightPx * 0.34f).coerceIn(minPillTopPx, maxIdlePillTopPx)
    } else {
        (waveY + pillLeadOffsetPx).coerceIn(
            minPillTopPx,
            (stageHeightPx - pillBottomGuardPx).coerceAtLeast(minPillTopPx),
        )
    }
    val animatedPillY by animateFloatAsState(
        targetValue = targetPillY,
        animationSpec = if (reduce) snap() else tween(durationMillis = 360, easing = PlaygroundMotion.WebEaseOut),
        label = "simplify pill vertical tracking",
    )
    val pillAlpha = if (streamActive) (pillEnter.value * pillVisibleAlpha).coerceIn(0f, 1f) else 0f

    // Smoothly interpolate stage height from oldHeightPx to newHeightPx during finishing when the
    // new split step is shorter than the old step, avoiding a sudden height collapse at p >= 0.996f.
    val finishingHeightModifier = if (streamActive && finishing && p < 0.996f && oldHeightPx > newHeightPx && newHeightPx > 0) {
        val fromH = oldHeightPx.toFloat()
        val toH = newHeightPx.toFloat()
        val t = ((p - finishStartP) / (1f - finishStartP).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
        val ease = t * t * (3f - 2f * t)
        val curH = fromH + (toH - fromH) * ease
        Modifier.height(with(density) { curH.toDp() }).clipToBounds()
    } else if (streamActive && showOldLayer) {
        Modifier.heightIn(min = 76.dp)
    } else {
        Modifier
    }

    Box(
        Modifier
            .fillMaxWidth()
            .then(finishingHeightModifier),
    ) {
        // Slot 0 (ALWAYS mounted): primary step body. Keeping this at a constant slot position
        // across stream -> finishing -> idle avoids remounting MathStepsSectionBody & MathJax.
        Column(
            Modifier
                .fillMaxWidth()
                .onSizeChanged { if (streamActive) newHeightPx = it.height }
                .graphicsLayer {
                    compositingStrategy = if (newMaskActive) CompositingStrategy.Offscreen else CompositingStrategy.Auto
                    alpha = newLayerAlpha
                    translationY = newTranslateY
                }
                .drawWithContent {
                    drawContent()
                    if (newMaskActive && isRevealing) {
                        drawRect(
                            brush = Brush.verticalGradient(
                                colors = SIMPLIFY_NEW_MASK_COLORS,
                                startY = waveY - featherPx * 0.5f,
                                endY = waveY + featherPx * 0.5f,
                            ),
                            blendMode = BlendMode.DstIn,
                        )
                    }
                }
                .then(
                    if (newBlurDp > 0.05f) {
                        Modifier.blur(newBlurDp.dp, edgeTreatment = BlurredEdgeTreatment.Unbounded)
                    } else Modifier
                ),
        ) {
            if (activeNewBody.isNotBlank()) {
                MathStepsSectionBody(
                    activeNewBody, loader, onOpen, startCollapsed, canvasMode,
                    flashQuote = if (!streamActive) flashQuote else null,
                    flashAlpha = if (!streamActive) flashAlpha else 0f,
                    onQuoteFlashLocated = if (!streamActive) onQuoteFlashLocated else null,
                )
            }
            if (activePendingKind.isNotEmpty()) {
                MathStepsStreamPendingBadge(activePendingKind)
            }
        }

        // Slot 1: Original step text gently fading into soft out-of-focus blur, then dissolving
        // downward with a wide feathered alpha gradient as the new text emerges from above.
        if (showOldLayer) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .onSizeChanged { oldHeightPx = it.height }
                    .graphicsLayer {
                        compositingStrategy = if (isRevealing) CompositingStrategy.Offscreen else CompositingStrategy.Auto
                    }
                    .drawWithContent {
                        drawContent()
                        if (isRevealing) {
                            drawRect(
                                brush = Brush.verticalGradient(
                                    colors = SIMPLIFY_OLD_MASK_COLORS,
                                    startY = waveY - featherPx * 0.5f,
                                    endY = waveY + featherPx * 0.5f,
                                ),
                                blendMode = BlendMode.DstIn,
                            )
                        }
                    },
            ) {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .then(
                            if (oldBlurDp > 0.05f) {
                                Modifier.blur(oldBlurDp.dp, edgeTreatment = BlurredEdgeTreatment.Unbounded)
                            } else Modifier
                        )
                        .graphicsLayer {
                            alpha = oldAlpha
                            scaleX = oldScale
                            scaleY = oldScale
                            transformOrigin = TransformOrigin(0.5f, 0f)
                        },
                ) {
                    MathStepsSectionBody(
                        oldBody, loader, onOpen, startCollapsed, canvasMode,
                        flashQuote = null, flashAlpha = 0f, onQuoteFlashLocated = null,
                    )
                }
            }
        }

        // Slot 2: Lightweight translucent status pill floating gently over the blurred region.
        if (pillAlpha > 0.01f && stream != null) {
            val isWhyStream = stream.mode == "why"
            val accentRgb = when {
                isWhyStream && stream.allSteps -> Color(0xFFF97316)
                isWhyStream -> Color(0xFFF59E0B)
                stream.allSteps -> Color(0xFFA855F7)
                else -> web.theme.rgb(1f)
            }
            val pillText = when {
                isWhyStream && stream.allSteps && stream.totalSteps > 0 && stream.completedSteps > 0 ->
                    "全ステップに理由を追加しています… (${stream.completedSteps}/${stream.totalSteps})"
                isWhyStream && stream.allSteps -> "全ステップに理由を追加しています…"
                isWhyStream -> "理由を追加しています…"
                stream.allSteps && stream.totalSteps > 0 && stream.completedSteps > 0 ->
                    "全ステップをやさしくしています… (${stream.completedSteps}/${stream.totalSteps})"
                stream.allSteps -> "全ステップをやさしくしています…"
                else -> "やさしくしています…"
            }
            val pillBg = if (web.isLight) Color(0xDBFFFFFF) else Color(0xBD0F172A)
            val pillBorder = accentRgb.copy(alpha = if (web.isLight) 0.34f else 0.36f)
            val pillFg = when {
                isWhyStream -> if (web.isLight) Color(0xFF92400E) else Color(0xFFFDE68A)
                stream.allSteps -> if (web.isLight) Color(0xFF6B21A8) else Color(0xFFF3E8FF)
                else -> if (web.isLight) web.theme.t700 else web.theme200
            }
            val shimmerPhase = if (reduce) {
                -1f
            } else {
                val shimmerTransition = rememberInfiniteTransition(label = "simplify pill shimmer")
                shimmerTransition.animateFloat(
                    initialValue = -0.5f,
                    targetValue = 1.5f,
                    animationSpec = infiniteRepeatable(
                        animation = tween(durationMillis = 1800, easing = LinearEasing),
                        repeatMode = RepeatMode.Restart,
                    ),
                    label = "simplify pill shimmer phase",
                ).value
            }
            val shimmerColor = Color.White.copy(alpha = if (web.isLight) 0.28f else 0.14f)
            Box(
                Modifier
                    .matchParentSize()
                    .padding(horizontal = 12.dp),
                contentAlignment = Alignment.TopCenter,
            ) {
                val enterScale = if (reduce) 1f else 0.95f + 0.05f * pillEnter.value
                val enterLift = if (reduce) 0f else pillEntryLiftPx * (1f - pillEnter.value)
                Row(
                    Modifier
                        .graphicsLayer {
                            alpha = pillAlpha
                            scaleX = enterScale
                            scaleY = enterScale
                            translationY = animatedPillY + enterLift
                        }
                        .clip(RoundedCornerShape(999.dp))
                        .border(1.dp, pillBorder, RoundedCornerShape(999.dp))
                        .background(pillBg)
                        .drawWithContent {
                            drawContent()
                            if (shimmerPhase >= -0.49f && size.width > 1f) {
                                val band = size.width * 0.45f
                                val cx = size.width * shimmerPhase
                                drawRect(
                                    brush = Brush.linearGradient(
                                        colors = listOf(Color.Transparent, shimmerColor, Color.Transparent),
                                        start = Offset(cx - band, 0f),
                                        end = Offset(cx + band, size.height),
                                    ),
                                )
                            }
                        }
                        .padding(horizontal = 14.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp),
                ) {
                    FaIcon(
                        if (isWhyStream) R.drawable.fa_solid_circle_question else R.drawable.fa_solid_wand_magic_sparkles,
                        null,
                        size = 12.dp,
                        tint = pillFg,
                    )
                    Text(
                        pillText,
                        fontSize = 12.sp,
                        lineHeight = 16.sp,
                        fontWeight = FontWeight.Bold,
                        color = pillFg,
                    )
                }
            }
        }
    }
}

/**
 * 「元の説明に戻す」 bar rendered outside the step reveal container so toggling it never remounts
 * the step body. Handles both branch deletion (with confirmation when descendants exist) and
 * legacy in-place restore.
 */
@Composable
internal fun MathStepsRestoreBar(
    visible: Boolean,
    isSimplifiedBranch: Boolean,
    busy: Boolean,
    hasDescendants: Boolean,
    onRestoreBranch: () -> Unit,
    onRestoreLegacy: () -> Unit,
) {
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    var confirmDialog by remember { mutableStateOf(false) }

    AnimatedVisibility(
        visible = visible,
        enter = if (reduce) EnterTransition.None else fadeIn(tween(220)) + expandVertically(tween(220)),
        exit = if (reduce) ExitTransition.None else fadeOut(tween(150)) + shrinkVertically(tween(150)),
    ) {
        Text(
            "元の説明に戻す",
            fontSize = 11.sp,
            color = if (busy) web.muted else web.theme300,
            modifier = Modifier
                .clip(RoundedCornerShape(6.dp))
                .clickable(enabled = !busy, role = Role.Button) {
                    if (isSimplifiedBranch) {
                        if (hasDescendants) confirmDialog = true else onRestoreBranch()
                    } else {
                        onRestoreLegacy()
                    }
                }
                .padding(vertical = 6.dp, horizontal = 4.dp),
        )
    }

    if (confirmDialog) {
        NoticeAlertDialog(
            onDismissRequest = { confirmDialog = false },
            title = { Text("元の説明に戻す") },
            text = { Text("このやさしい説明のブランチとその続きのメッセージを削除して元の説明に戻しますか？") },
            confirmButton = {
                TextButton(onClick = {
                    confirmDialog = false
                    onRestoreBranch()
                }) { Text("削除して戻す") }
            },
            dismissButton = {
                TextButton(onClick = { confirmDialog = false }) { Text("キャンセル") }
            },
        )
    }
}

/** Bottom navigation, 「なぜか」, and 「もっとやさしく」 action rows for single-step mode. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun MathStepsBottomActions(
    current: Int,
    lastIndex: Int,
    streaming: Boolean,
    isSimplifying: Boolean,
    isSimplifyingAll: Boolean,
    simplifyingMode: String = "simplify",
    canSimplify: Boolean,
    simplifyBtnScale: Float,
    whyBtnScale: Float = 1f,
    simplifyError: String?,
    simplifyStatus: String?,
    onNext: () -> Unit,
    onPrev: () -> Unit,
    onRestart: () -> Unit,
    onSimplify: () -> Unit,
    onSimplifyAll: () -> Unit,
    onWhy: () -> Unit = {},
    onWhyAll: () -> Unit = {},
) {
    val web = LocalWebPalette.current
    val isWhyBusy = isSimplifying && simplifyingMode == "why"
    val isSimplifyBusy = isSimplifying && simplifyingMode != "why"
    simplifyError?.let { errText ->
        Text(errText, fontSize = 11.sp, lineHeight = 16.sp, color = Tw.rose300)
    }
    simplifyStatus?.takeIf { simplifyError == null }?.let { statusText ->
        Text(statusText, fontSize = 11.sp, lineHeight = 16.sp, color = web.muted)
    }
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val pendingNext = streaming && current >= lastIndex
        WebButton(
            onClick = onNext,
            modifier = Modifier.fillMaxWidth().heightIn(min = 44.dp),
            variant = if (current < lastIndex) WebButtonVariant.Primary else WebButtonVariant.Gray,
            enabled = current < lastIndex,
            contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 22.dp, vertical = 12.dp),
            fontSize = 14.sp,
        ) { Text(if (current < lastIndex) "わかった、次へ" else if (pendingNext) "次のステップを準備中…" else "完了") }
    }
    FlowRow(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalArrangement = Arrangement.spacedBy(6.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            WebButton(
                onClick = onPrev,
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
                    .clickable(enabled = current > 0, role = Role.Button) { onRestart() }
                    .padding(vertical = 10.dp, horizontal = 6.dp),
            )
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            WebButton(
                onClick = onWhy,
                onLongClick = onWhyAll,
                modifier = Modifier.graphicsLayer {
                    scaleX = whyBtnScale
                    scaleY = whyBtnScale
                },
                variant = WebButtonVariant.Gray,
                enabled = canSimplify,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                fontSize = 12.sp,
            ) {
                FaIcon(R.drawable.fa_solid_circle_question, null, size = 12.dp)
                Text(
                    when {
                        isWhyBusy && isSimplifyingAll -> "全ステップに理由を追加しています…"
                        isWhyBusy -> "理由を追加しています…"
                        else -> "なぜか"
                    }
                )
            }
            WebButton(
                onClick = onSimplify,
                onLongClick = onSimplifyAll,
                modifier = Modifier.graphicsLayer {
                    scaleX = simplifyBtnScale
                    scaleY = simplifyBtnScale
                },
                variant = WebButtonVariant.Gray,
                enabled = canSimplify,
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 8.dp),
                fontSize = 12.sp,
            ) {
                FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 12.dp)
                Text(
                    when {
                        isSimplifyBusy && isSimplifyingAll -> "全ステップをやさしくしています…"
                        isSimplifyBusy -> "やさしくしています…"
                        else -> "もっとやさしく"
                    }
                )
            }
        }
    }
}
