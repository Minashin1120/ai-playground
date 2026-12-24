package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R

/**
 * Visual feedback overlay when 「もっとやさしく」 is triggered via double-tap (single step)
 * or triple-tap (all steps) on a math-steps card body.
 */
@Composable
internal fun BoxScope.MathStepsTapEffectOverlay(
    token: Long,
    tapPos: Offset,
    allSteps: Boolean,
    rippleProgress: Float,
    badgeProgress: Float,
    reduce: Boolean,
    accentColor: Color,
) {
    if (token <= 0L) return
    val web = LocalWebPalette.current
    val density = LocalDensity.current
    val effectColor = if (allSteps) Color(0xFFA855F7) else web.theme.rgb(1f)
    if (!reduce && rippleProgress < 1f && tapPos != Offset.Unspecified) {
        Canvas(Modifier.matchParentSize()) {
            val minRadius = 12.dp.toPx()
            val maxRadius = 72.dp.toPx()
            val radius = minRadius + (maxRadius - minRadius) * rippleProgress
            val alpha = (1f - rippleProgress).coerceIn(0f, 1f)
            drawCircle(
                color = effectColor.copy(alpha = 0.22f * alpha),
                radius = radius,
                center = tapPos,
            )
            drawCircle(
                color = effectColor.copy(alpha = 0.80f * alpha),
                radius = radius,
                center = tapPos,
                style = Stroke(width = 2.dp.toPx()),
            )
        }
    }
    if (badgeProgress < 1f) {
        val badgeAlpha = when {
            badgeProgress < 0.18f -> badgeProgress / 0.18f
            badgeProgress > 0.78f -> (1f - badgeProgress) / 0.22f
            else -> 1f
        }.coerceIn(0f, 1f)
        val floatY = if (reduce) 0f else with(density) { (-20.dp.toPx()) * badgeProgress }
        val badgeBg = if (web.isLight) Color(0xF5FFFFFF) else Color(0xE80F172A)
        val badgeFg = if (allSteps) {
            if (web.isLight) Color(0xFF6B21A8) else Color(0xFFE9D5FF)
        } else {
            accentColor
        }
        Row(
            Modifier
                .align(Alignment.TopCenter)
                .padding(top = 14.dp)
                .graphicsLayer {
                    alpha = badgeAlpha
                    translationY = floatY
                }
                .clip(RoundedCornerShape(999.dp))
                .border(1.dp, effectColor.copy(alpha = 0.6f), RoundedCornerShape(999.dp))
                .background(badgeBg)
                .padding(horizontal = 10.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 11.dp, tint = badgeFg)
            Text(
                if (allSteps) "全ステップをやさしく…" else "もっとやさしく…",
                fontSize = 11.sp,
                lineHeight = 14.sp,
                fontWeight = FontWeight.Bold,
                color = badgeFg,
            )
        }
    }
}
