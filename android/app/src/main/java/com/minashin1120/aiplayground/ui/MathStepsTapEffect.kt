package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin

private fun fluidEaseOut(t: Float): Float {
    val x = t.coerceIn(0f, 1f)
    return 1f - (1f - x).pow(3.4f)
}

/**
 * Fluid visual feedback overlay when 「もっとやさしく」 is triggered via double-tap
 * (single step) or triple-tap (all steps) on a math-steps card body.
 */
@Composable
internal fun BoxScope.MathStepsTapEffectOverlay(
    token: Long,
    tapPos: Offset,
    allSteps: Boolean,
    mode: String = "simplify",
    rippleProgress: Float,
    badgeProgress: Float,
    reduce: Boolean,
    accentColor: Color,
) {
    if (token <= 0L) return
    val web = LocalWebPalette.current
    val density = LocalDensity.current
    val isWhy = mode == "why"
    val primaryColor = when {
        isWhy && allSteps -> Color(0xFFF97316)
        isWhy -> Color(0xFFF59E0B)
        allSteps -> Color(0xFFA855F7)
        else -> web.theme.rgb(1f)
    }
    val secondaryColor = when {
        isWhy && allSteps -> Color(0xFFF43F5E)
        isWhy -> Color(0xFFFB923C)
        allSteps -> Color(0xFFEC4899)
        else -> Color(0xFF2DD4BF)
    }
    val tertiaryColor = when {
        isWhy && allSteps -> Color(0xFFFBBF24)
        isWhy -> primaryColor
        allSteps -> Color(0xFF38BDF8)
        else -> primaryColor
    }
    var overlaySize by remember { mutableStateOf(IntSize.Zero) }

    if (!reduce && rippleProgress < 1f && tapPos != Offset.Unspecified) {
        Canvas(
            Modifier
                .matchParentSize()
                .clipToBounds()
                .onSizeChanged { overlaySize = it },
        ) {
            val origin = Offset(
                x = tapPos.x.coerceIn(12f, max(12f, size.width - 12f)),
                y = tapPos.y.coerceIn(12f, max(12f, size.height - 12f)),
            )
            val farthestX = max(origin.x, size.width - origin.x)
            val farthestY = max(origin.y, size.height - origin.y)
            val maxRadius = hypot(farthestX, farthestY) * 1.15f
            val p = rippleProgress.coerceIn(0f, 1f)

            // 1. Soft aurora flood expanding from the exact tap point across the whole card.
            val floodEased = fluidEaseOut(p)
            val floodRadius = max(24f, maxRadius * (0.06f + 1.06f * floodEased))
            val floodAlpha = when {
                p < 0.16f -> p / 0.16f
                else -> (1f - ((p - 0.16f) / 0.84f)).pow(1.25f)
            }.coerceIn(0f, 1f)
            val floodStrength = if (web.isLight) 0.22f else (if (allSteps) 0.36f else 0.30f)
            drawCircle(
                brush = Brush.radialGradient(
                    colorStops = if (allSteps) {
                        arrayOf(
                            0.0f to primaryColor.copy(alpha = floodStrength * floodAlpha),
                            0.32f to secondaryColor.copy(alpha = floodStrength * 0.62f * floodAlpha),
                            0.60f to tertiaryColor.copy(alpha = floodStrength * 0.32f * floodAlpha),
                            0.82f to primaryColor.copy(alpha = 0f),
                        )
                    } else {
                        arrayOf(
                            0.0f to primaryColor.copy(alpha = floodStrength * floodAlpha),
                            0.36f to secondaryColor.copy(alpha = floodStrength * 0.58f * floodAlpha),
                            0.66f to primaryColor.copy(alpha = floodStrength * 0.22f * floodAlpha),
                            0.86f to primaryColor.copy(alpha = 0f),
                        )
                    },
                    center = origin,
                    radius = floodRadius,
                ),
                radius = floodRadius,
                center = origin,
            )

            // 2. Bright core bloom at the tap point.
            val bloomP = (p / 0.52f).coerceIn(0f, 1f)
            if (bloomP < 1f) {
                val bloomEased = fluidEaseOut(bloomP)
                val bloomRadius = with(density) { (18.dp + 76.dp * bloomEased).toPx() }
                val bloomAlpha = (1f - bloomP).pow(1.5f)
                val coreColor = if (web.isLight) Color.White else Color.White.copy(alpha = 0.72f)
                drawCircle(
                    brush = Brush.radialGradient(
                        colorStops = arrayOf(
                            0.0f to coreColor.copy(alpha = 0.65f * bloomAlpha),
                            0.38f to primaryColor.copy(alpha = 0.38f * bloomAlpha),
                            0.78f to secondaryColor.copy(alpha = 0f),
                        ),
                        center = origin,
                        radius = bloomRadius,
                    ),
                    radius = bloomRadius,
                    center = origin,
                )
            }

            // 3. Staggered organic wave rings sweeping outward with gentle rotation.
            val waveCount = if (allSteps) 3 else 2
            for (i in 0 until waveCount) {
                val delay = i * 0.11f
                val span = 0.72f
                val wp = ((p - delay) / span).coerceIn(0f, 1f)
                if (wp <= 0f || wp >= 1f) continue
                val we = fluidEaseOut(wp)
                val rx = maxRadius * (0.04f + (0.98f - i * 0.06f) * we)
                val ry = rx * (if (i % 2 == 0) 0.90f else 1.08f)
                val alpha = ((1f - wp).pow(1.35f) * (0.85f - i * 0.14f)).coerceIn(0f, 1f)
                val waveColor = when (i) {
                    0 -> primaryColor
                    1 -> secondaryColor
                    else -> tertiaryColor
                }
                val strokeWidth = with(density) { (2.6.dp - 0.8.dp * wp).toPx() }.coerceAtLeast(1f)
                val angle = (if (i % 2 == 0) -10f else 14f) + wp * (if (i % 2 == 0) 28f else -22f)
                rotate(degrees = angle, pivot = origin) {
                    drawOval(
                        color = waveColor.copy(alpha = alpha * 0.32f),
                        topLeft = Offset(origin.x - rx, origin.y - ry),
                        size = Size(rx * 2f, ry * 2f),
                        style = Stroke(width = strokeWidth * 2.8f),
                    )
                    drawOval(
                        color = waveColor.copy(alpha = alpha),
                        topLeft = Offset(origin.x - rx, origin.y - ry),
                        size = Size(rx * 2f, ry * 2f),
                        style = Stroke(width = strokeWidth),
                    )
                }
            }

            // 4. Soft glowing sparkle particles drifting outward from the tap point.
            val sparkCount = if (allSteps) 12 else 8
            val baseAngle = if (allSteps) -0.35 else 0.15
            val maxDistCap = with(density) { (if (allSteps) 155.dp else 118.dp).toPx() }
            val distBase = min(maxRadius * (if (allSteps) 0.56f else 0.44f), maxDistCap)
            for (i in 0 until sparkCount) {
                val sDelay = (i % 4) * 0.032f
                val sp = ((p - sDelay) / 0.72f).coerceIn(0f, 1f)
                if (sp <= 0f || sp >= 1f) continue
                val se = fluidEaseOut(sp)
                val angle = baseAngle + (Math.PI * 2.0 * i) / sparkCount + (sin(i * 2.1) * 0.22)
                val dist = distBase * (0.58f + 0.42f * abs(cos(i * 1.7 + 0.4)).toFloat())
                val dx = (cos(angle) * dist * se).toFloat()
                val dy = (sin(angle) * dist * se).toFloat() - with(density) { (if (allSteps) 8.dp else 4.dp).toPx() } * se
                val sparkCenter = Offset(origin.x + dx, origin.y + dy)
                val sparkAlpha = when {
                    sp < 0.18f -> sp / 0.18f
                    else -> (1f - ((sp - 0.18f) / 0.82f)).pow(1.2f)
                }.coerceIn(0f, 1f)
                val baseR = with(density) { (if (i % 3 == 0) 4.2.dp else 2.8.dp).toPx() }
                val sparkR = baseR * (0.45f + 0.75f * (1f - sp * 0.55f))
                val sparkColor = if (i % 2 == 0) primaryColor else secondaryColor
                drawCircle(
                    color = sparkColor.copy(alpha = 0.42f * sparkAlpha),
                    radius = sparkR * 2.2f,
                    center = sparkCenter,
                )
                drawCircle(
                    color = Color.White.copy(alpha = 0.92f * sparkAlpha),
                    radius = sparkR,
                    center = sparkCenter,
                )
            }
        }
    }

    if (badgeProgress < 1f) {
        val bp = badgeProgress.coerceIn(0f, 1f)
        val badgeAlpha = when {
            bp < 0.16f -> bp / 0.16f
            bp > 0.78f -> (1f - bp) / 0.22f
            else -> 1f
        }.coerceIn(0f, 1f)
        val badgeScale = when {
            reduce -> 1f
            bp < 0.14f -> 0.84f + 0.20f * (bp / 0.14f)
            bp < 0.26f -> 1.04f - 0.04f * ((bp - 0.14f) / 0.12f)
            else -> 1f - 0.05f * ((bp - 0.26f) / 0.74f)
        }
        val floatY = if (reduce) 0f else with(density) { (-26.dp.toPx()) * fluidEaseOut(bp) }
        val badgeBg = if (web.isLight) Color(0xF5FFFFFF) else Color(0xEB0F172A)
        val badgeFg = when {
            isWhy -> if (web.isLight) Color(0xFF92400E) else Color(0xFFFDE68A)
            allSteps -> if (web.isLight) Color(0xFF6B21A8) else Color(0xFFF3E8FF)
            else -> accentColor
        }
        val targetTopPx = if (tapPos != Offset.Unspecified) {
            val minTop = with(density) { 10.dp.toPx() }
            val maxTop = if (overlaySize.height > 0) max(minTop, overlaySize.height - with(density) { 44.dp.toPx() }) else tapPos.y
            (tapPos.y - with(density) { 44.dp.toPx() }).coerceIn(minTop, maxTop)
        } else {
            with(density) { 14.dp.toPx() }
        }
        Row(
            Modifier
                .align(Alignment.TopCenter)
                .offset { IntOffset(0, targetTopPx.roundToInt()) }
                .graphicsLayer {
                    alpha = badgeAlpha
                    translationY = floatY
                    scaleX = badgeScale
                    scaleY = badgeScale
                }
                .backdropGlassSurface(
                    web = web,
                    fallbackColor = badgeBg,
                    glassTint = if (web.isLight) Color(0xA6FFFFFF) else Color(0x8C0F172A),
                    shape = RoundedCornerShape(999.dp),
                    cornerRadius = 999.dp,
                    blurRadius = 16.dp,
                )
                .clip(RoundedCornerShape(999.dp))
                .border(1.dp, primaryColor.copy(alpha = 0.65f), RoundedCornerShape(999.dp))
                .padding(horizontal = 11.dp, vertical = 5.5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            FaIcon(
                if (isWhy) R.drawable.fa_solid_circle_question else R.drawable.fa_solid_wand_magic_sparkles,
                null,
                size = 11.dp,
                tint = badgeFg,
            )
            Text(
                when {
                    isWhy && allSteps -> "全ステップに理由を追加…"
                    isWhy -> "なぜか…"
                    allSteps -> "全ステップをやさしく…"
                    else -> "もっとやさしく…"
                },
                fontSize = 11.sp,
                lineHeight = 14.sp,
                fontWeight = FontWeight.Bold,
                color = badgeFg,
            )
        }
    }
}
