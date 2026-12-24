package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R

/** `#math-step-context-bar`: shown while Math Steps mode is ON and a single step is displayed. */
@Composable
internal fun MathStepContextBar(label: String, onClear: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(12.dp)
    Row(
        Modifier
            .fillMaxWidth()
            .backdropGlassSurface(
                web = web,
                fallbackColor = if (web.isLight) Color(0xF5F8FAFC) else Color(0xC70F172A),
                glassTint = if (web.isLight) Color(0x99F8FAFC) else Color(0x880F172A),
                shape = shape,
                cornerRadius = 12.dp,
                blurRadius = 18.dp,
            )
            .clip(shape)
            .border(1.dp, web.lineSoft, shape)
            .padding(horizontal = 11.dp, vertical = 6.5.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        FaIcon(R.drawable.fa_solid_graduation_cap, null, size = 12.dp, tint = if (web.isLight) Color(0xFF0284C7) else Color(0xFF38BDF8))
        Text(
            label,
            fontSize = 11.sp,
            color = web.text,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f),
        )
        Box(
            Modifier
                .size(22.dp)
                .clip(CircleShape)
                .clickable(role = Role.Button, onClick = onClear)
                .semantics { contentDescription = "表示中ステップの自動付与を解除" },
            contentAlignment = Alignment.Center,
        ) {
            FaIcon(R.drawable.fa_solid_times, null, size = 11.dp, tint = web.muted)
        }
    }
}

/** `#quote-bar`: the quoted text with its left rule, and × to drop it. */
@Composable
internal fun QuoteBar(text: String, canNavigate: Boolean, onNavigate: () -> Unit, onClear: () -> Unit) {
    val web = LocalWebPalette.current
    ComposerBar(
        background = if (web.isLight) Color.White.copy(alpha = 0.9f) else Color(8, 14, 28).copy(alpha = 0.9f),
        border = web.lineSoft,
    ) {
        // The whole preview (icon and text) is the tap target; the left rule used to belong to the text only.
        Row(
            Modifier.weight(1f)
                .clip(RoundedCornerShape(4.dp))
                .clickable(enabled = canNavigate, role = Role.Button, onClickLabel = "引用元へ移動", onClick = onNavigate)
                .drawBehind { drawRect(web.theme.t500, size = Size(3.dp.toPx(), size.height)) }
                .padding(start = 8.dp, top = 2.dp, bottom = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FaIcon(R.drawable.fa_solid_quote_left, null, size = 11.dp, tint = web.theme300)
            // Web renders the quote bar's Markdown (emphasis, inline code) and math,
            // so the same text is parsed inline here instead of being shown literally.
            val colors = markdownColors()
            InlineRichText(
                parseInlineMarkdown(text.replace('\n', ' '), colors),
                TextStyle(
                    fontSize = 12.sp, fontStyle = FontStyle.Italic,
                    color = if (web.isLight) web.text else Color(0xFFCBD5F5),
                ),
                colors.inlineCodeBackground,
                Modifier.weight(1f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                selectable = false,
            )
        }
        BarClose("引用を解除", onClear)
    }
}

/** `#coding-target-bar`. */
@Composable
internal fun CodingTargetBar(text: String, showClear: Boolean, onClear: () -> Unit) {
    val web = LocalWebPalette.current
    ComposerBar(
        background = if (web.isLight) Color.White.copy(alpha = 0.9f) else Color(2, 44, 34).copy(alpha = 0.88f),
        border = web.lineSoft,
    ) {
        FaIcon(R.drawable.fa_solid_code, null, size = 11.dp, tint = if (web.isLight) Color(4, 120, 87) else Color(110, 231, 183))
        Text(text, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
            color = if (web.isLight) web.text else Color(209, 250, 229), modifier = Modifier.weight(1f))
        if (showClear) BarClose("明示的な選択を解除して最新コードを使う", onClear)
    }
}

/** `#edit-bar`. */
@Composable
internal fun EditBar(onCancel: () -> Unit) {
    val web = LocalWebPalette.current
    ComposerBar(
        background = if (web.isLight) Color.White.copy(alpha = 0.9f) else Color(10, 16, 30).copy(alpha = 0.85f),
        border = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.10f) else web.line,
    ) {
        FaIcon(R.drawable.fa_solid_pen, null, size = 11.dp, tint = if (web.isLight) Color(29, 78, 216) else web.theme300)
        Text("編集中: このメッセージを編集しています", fontSize = 11.sp, lineHeight = 16.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
            color = if (web.isLight) web.text else Color(209, 213, 219), modifier = Modifier.weight(1f))
        Text("キャンセル", fontSize = 11.sp, lineHeight = 16.sp,
            color = if (web.isLight) Color(91, 102, 117) else Color(156, 163, 175),
            modifier = Modifier.clickable(role = Role.Button, onClick = onCancel))
    }
}

@Composable
private fun ComposerBar(background: Color, border: Color, content: @Composable RowScope.() -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(12.dp)
    Row(
        Modifier.fillMaxWidth()
            .backdropGlassSurface(
                web = web,
                fallbackColor = background,
                glassTint = background.copy(alpha = if (web.isLight) 0.62f else 0.58f),
                shape = shape,
                cornerRadius = 12.dp,
                blurRadius = 18.dp,
            )
            .clip(shape)
            .border(1.dp, border, shape)
            .padding(horizontal = 11.2.dp, vertical = 6.4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        content = content,
    )
}

@Composable
private fun BarClose(label: String, onClick: () -> Unit) {
    val web = LocalWebPalette.current
    Box(Modifier.clickable(role = Role.Button, onClick = onClick).semantics { contentDescription = label }.padding(start = 8.dp)) {
        FaIcon(R.drawable.fa_solid_times, null, size = 11.dp, tint = if (web.isLight) Color(91, 102, 117) else Color(156, 163, 175))
    }
}
