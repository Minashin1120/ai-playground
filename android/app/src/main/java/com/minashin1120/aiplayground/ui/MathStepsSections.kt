package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.MathStepSectionKind
import com.minashin1120.aiplayground.data.normalizeMathStepSlashFractions
import com.minashin1120.aiplayground.data.parseMathStepSections

@Composable
internal fun MathStepProblemBadge(text: String) {
    val web = LocalWebPalette.current
    val fg = if (web.isLight) Color(0xFF92400E) else Color(0xFFFDE68A)
    val border = if (web.isLight) Color(0x59D97706) else Color(0x66FBBF24)
    val bg = if (web.isLight) Color(0x1FF59E0B) else Color(0x24F59E0B)
    Text(
        text,
        fontSize = 10.sp,
        lineHeight = 13.sp,
        fontWeight = FontWeight.Bold,
        color = fg,
        maxLines = 1,
        softWrap = false,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .border(1.dp, border, RoundedCornerShape(999.dp))
            .background(bg)
            .padding(horizontal = 7.dp, vertical = 2.dp),
    )
}

/** `#math-steps-gear` in the prompt bar: a cog inside the 数学ステップ chip. */
@Composable
internal fun MathStepBadge(text: String, accentColor: Color) {
    val web = LocalWebPalette.current
    Text(
        text,
        fontSize = 10.sp,
        lineHeight = 13.sp,
        fontWeight = FontWeight.Bold,
        color = accentColor,
        maxLines = 1,
        softWrap = false,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .border(1.dp, web.theme.rgb(if (web.isLight) 0.30f else 0.35f), RoundedCornerShape(999.dp))
            .background(web.theme.rgb(if (web.isLight) 0.10f else 0.14f))
            .padding(horizontal = 7.dp, vertical = 2.dp),
    )
}

/**
 * Renders one step body split into visual cards (`説明` / `ノートに書く式` / `答え`) matching Web CSS.
 * Legacy steps without section headings render inside a subtle bordered container.
 */
@Composable
internal fun MathStepsSectionBody(
    markdown: String,
    loader: FileBytesLoader?,
    onOpen: (String) -> Unit,
    startCollapsed: Boolean,
    canvasMode: Boolean,
    flashQuote: String? = null,
    flashAlpha: Float = 0f,
    onQuoteFlashLocated: ((Float) -> Unit)? = null,
    stickyControlsTopOffsetPx: (() -> Pair<Int, Int>?)? = null,
    stickyMetrics: MathStickyHeaderMetrics? = null,
) {
    val web = LocalWebPalette.current
    val normalized = remember(markdown) { normalizeMathStepSlashFractions(markdown) }
    val sections = remember(normalized) { parseMathStepSections(normalized) }
    val shape = RoundedCornerShape(10.dp)
    if (sections.isEmpty()) {
        Box(
            Modifier.fillMaxWidth()
                .clip(shape)
                .border(1.dp, web.lineSoft, shape)
                .background(if (web.isLight) Color(0x060F172A) else Color(0x0A94A3B8))
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            MarkdownText(
                normalized, loader, onOpen, startCollapsed, canvasMode,
                flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
            )
        }
        return
    }
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        sections.forEach { sec ->
            val iconRes = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> R.drawable.fa_solid_comment_dots
                MathStepSectionKind.CALC -> R.drawable.fa_solid_pen
                MathStepSectionKind.ANSWER -> R.drawable.fa_solid_check_circle
            }
            val borderColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> web.lineSoft
                MathStepSectionKind.CALC -> web.theme.rgb(if (web.isLight) 0.28f else 0.34f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Color(0x52059669) else Color(0x6B10B981)
            }
            val barColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Tw.slate500 else Color(0x9994A3B8)
                MathStepSectionKind.CALC -> if (web.isLight) web.theme.t700 else web.theme.rgb(0.90f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Tw.emerald600 else Tw.emerald500
            }
            val bgColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Color(0x080F172A) else Color(0x0F94A3B8)
                MathStepSectionKind.CALC -> web.theme.rgb(if (web.isLight) 0.06f else 0.08f)
                MathStepSectionKind.ANSWER -> if (web.isLight) Color(0x1410B981) else Color(0x1710B981)
            }
            val headColor = when (sec.kind) {
                MathStepSectionKind.EXPLAIN -> if (web.isLight) Tw.slate600 else web.muted
                MathStepSectionKind.CALC -> if (web.isLight) web.theme.t700 else web.theme200
                MathStepSectionKind.ANSWER -> if (web.isLight) Tw.emerald700 else Tw.emerald300
            }
            Column(
                Modifier.fillMaxWidth()
                    .clip(shape)
                    .background(bgColor)
                    .drawBehind {
                        drawRect(barColor, topLeft = Offset.Zero, size = Size(3.dp.toPx(), size.height))
                    }
                    .border(1.dp, borderColor, shape)
                    .padding(start = 13.dp, end = 11.dp, top = 9.dp, bottom = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    FaIcon(iconRes, null, size = 11.dp, tint = headColor)
                    Text(
                        sec.label,
                        fontSize = 11.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.Bold,
                        color = headColor,
                    )
                }
                MarkdownText(
                    sec.body, loader, onOpen, startCollapsed, canvasMode,
                    flashQuote = flashQuote, flashAlpha = flashAlpha, onQuoteFlashLocated = onQuoteFlashLocated,
                )
            }
        }
    }
}
