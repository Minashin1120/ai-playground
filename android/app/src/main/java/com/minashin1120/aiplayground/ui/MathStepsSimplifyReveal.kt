package com.minashin1120.aiplayground.ui

import android.os.Build
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.MathStepsSimplifyStreamState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.extractMathStepsSimplifyPreview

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

/**
 * Blur + top-to-bottom streaming reveal overlay for 「もっとやさしく」:
 * 1. Immediately blurs the target step text and shows the 「やさしくしています…」 pill.
 * 2. As streamed chunks arrive, arranges the new Math Steps UI from the top underneath while
 *    sweeping the blur curtain downward in lockstep.
 * 3. On completion (`stream.finishing`), sweeps the curtain smoothly down to 100%.
 */
@Composable
internal fun MathStepsSimplifyRevealBox(
    oldBody: String,
    finalBody: String,
    stream: MathStepsSimplifyStreamState,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    canvasMode: Boolean,
) {
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    val preview = remember(stream.rawText) { extractMathStepsSimplifyPreview(stream.rawText) }
    val activeNewBody = if (stream.finishing && finalBody.isNotBlank()) finalBody else preview.body
    val hasNewContent = activeNewBody.isNotBlank()

    var oldHeightPx by remember { mutableIntStateOf(0) }
    var newHeightPx by remember { mutableIntStateOf(0) }
    val reveal = remember { Animatable(0f) }

    val targetReveal = when {
        stream.finishing -> 1f
        !hasNewContent -> 0f
        else -> {
            val baseOld = oldHeightPx.coerceAtLeast(120).toFloat()
            val ratio = (newHeightPx.toFloat() / baseOld).coerceIn(0f, 1f)
            val bonus = if (preview.partCount > 1) 0.14f else 0.06f
            (ratio * 0.78f + bonus).coerceIn(0.18f, 0.86f)
        }
    }

    LaunchedEffect(targetReveal, stream.finishing, reduce) {
        val next = if (stream.finishing) 1f else maxOf(reveal.value, targetReveal)
        if (reduce) {
            reveal.snapTo(next)
        } else {
            reveal.animateTo(
                targetValue = next,
                animationSpec = tween(
                    durationMillis = if (stream.finishing) 280 else 260,
                    easing = PlaygroundMotion.WebEaseOut,
                ),
            )
        }
    }

    val p = reveal.value.coerceIn(0f, 1f)
    val accentRgb = if (stream.allSteps) Color(0xFFA855F7) else web.theme.rgb(1f)
    val pillText = when {
        stream.allSteps && stream.totalSteps > 0 && stream.completedSteps > 0 ->
            "全ステップをやさしくしています… (${stream.completedSteps}/${stream.totalSteps})"
        stream.allSteps -> "全ステップをやさしくしています…"
        else -> "やさしくしています…"
    }
    val veilTopColor = if (web.isLight) Color(0x66F8FAFC) else Color(0x520F172A)
    val veilMidColor = if (web.isLight) Color(0xB3F8FAFC) else Color(0x940F172A)
    val veilBottomColor = if (web.isLight) Color(0xCCF8FAFC) else Color(0xA80F172A)
    val pillBg = if (web.isLight) Color(0xF0FFFFFF) else Color(0xE00F172A)
    val pillFg = if (stream.allSteps) {
        if (web.isLight) Color(0xFF6B21A8) else Color(0xFFF3E8FF)
    } else {
        if (web.isLight) web.theme.t700 else web.theme200
    }
    val canNativeBlur = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !reduce

    Box(
        Modifier
            .fillMaxWidth()
            .heightIn(min = 76.dp)
            .clip(RoundedCornerShape(12.dp))
            .clipToBounds(),
    ) {
        // Layer 1: Original step text blurred below the reveal line.
        if (p < 0.995f) {
            Box(
                Modifier
                    .fillMaxWidth()
                    .onSizeChanged { oldHeightPx = it.height }
                    .drawWithContent {
                        val cutY = size.height * p
                        clipRect(left = 0f, top = cutY, right = size.width, bottom = size.height) {
                            this@drawWithContent.drawContent()
                        }
                    }
                    .then(if (canNativeBlur) Modifier.blur(7.dp) else Modifier)
                    .graphicsLayer { alpha = if (canNativeBlur) 0.54f else 0.36f },
            ) {
                MathStepsSectionBody(
                    oldBody, loader, onOpen, startCollapsed, canvasMode,
                    flashQuote = null, flashAlpha = 0f, onQuoteFlashLocated = null,
                )
            }
        }

        // Layer 2: New streamed Math Steps UI arranged top-down underneath, clipped down to reveal line.
        if (hasNewContent) {
            val slideOffsetPx = if (reduce) 0f else (1f - p).coerceIn(0f, 1f) * -8f
            Box(
                Modifier
                    .fillMaxWidth()
                    .onSizeChanged { newHeightPx = it.height }
                    .drawWithContent {
                        val cutY = size.height * p
                        clipRect(left = 0f, top = 0f, right = size.width, bottom = cutY) {
                            this@drawWithContent.drawContent()
                        }
                    }
                    .graphicsLayer { translationY = slideOffsetPx },
            ) {
                Column(Modifier.fillMaxWidth()) {
                    MathStepsSectionBody(
                        activeNewBody, loader, onOpen, startCollapsed, canvasMode,
                        flashQuote = null, flashAlpha = 0f, onQuoteFlashLocated = null,
                    )
                    if (!stream.finishing && preview.pendingKind.isNotEmpty()) {
                        MathStepsStreamPendingBadge(preview.pendingKind)
                    }
                }
            }
        }

        // Layer 3: Downward sweeping blur curtain with luminous front edge + status pill.
        if (p < 0.995f) {
            val curtainAlpha = ((1f - p) / 0.18f).coerceIn(0f, 1f)
            Box(
                Modifier
                    .matchParentSize()
                    .graphicsLayer { alpha = curtainAlpha }
                    .drawWithContent {
                        val cutY = size.height * p
                        clipRect(left = 0f, top = cutY, right = size.width, bottom = size.height) {
                            drawRect(
                                brush = Brush.verticalGradient(
                                    colors = listOf(veilTopColor, veilMidColor, veilBottomColor),
                                    startY = cutY,
                                    endY = size.height.coerceAtLeast(cutY + 1f),
                                ),
                                topLeft = Offset(0f, cutY),
                                size = androidx.compose.ui.geometry.Size(size.width, (size.height - cutY).coerceAtLeast(0f)),
                            )
                            if (p > 0.01f) {
                                val edgeH = 22.dp.toPx()
                                drawRect(
                                    brush = Brush.verticalGradient(
                                        colors = listOf(accentRgb.copy(alpha = 0.28f), accentRgb.copy(alpha = 0f)),
                                        startY = cutY,
                                        endY = cutY + edgeH,
                                    ),
                                    topLeft = Offset(0f, cutY),
                                    size = androidx.compose.ui.geometry.Size(size.width, edgeH),
                                )
                                drawLine(
                                    color = accentRgb.copy(alpha = 0.78f),
                                    start = Offset(0f, cutY + 1.dp.toPx()),
                                    end = Offset(size.width, cutY + 1.dp.toPx()),
                                    strokeWidth = 2.dp.toPx(),
                                )
                            }
                            this@drawWithContent.drawContent()
                        }
                    },
            ) {
                val pillTopFraction = if (hasNewContent) p.coerceIn(0.05f, 0.78f) else 0.35f
                Box(
                    Modifier
                        .matchParentSize()
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    contentAlignment = Alignment.TopCenter,
                ) {
                    Row(
                        Modifier
                            .graphicsLayer {
                                val stageH = maxOf(oldHeightPx, newHeightPx).coerceAtLeast(80)
                                translationY = (stageH * pillTopFraction).coerceIn(0f, (stageH - 44).coerceAtLeast(0).toFloat())
                            }
                            .clip(RoundedCornerShape(999.dp))
                            .border(1.dp, accentRgb.copy(alpha = 0.58f), RoundedCornerShape(999.dp))
                            .background(pillBg)
                            .padding(horizontal = 14.dp, vertical = 7.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp),
                    ) {
                        FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 12.dp, tint = pillFg)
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
}
