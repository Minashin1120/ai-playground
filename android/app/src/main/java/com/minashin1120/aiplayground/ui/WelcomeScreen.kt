package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R

/**
 * `#welcome-screen`: skill heading with gradient text, subtitle and the quick-access model buttons
 * (one column, two from 640px), over the theme radial glow.
 */
@Composable
internal fun WelcomeScreen(
    models: List<Pair<String, String>>,
    onChoose: (String) -> Unit,
    modifier: Modifier = Modifier,
    presets: List<Pair<String, String>> = emptyList(),
    onPreset: (String) -> Unit = {},
    onManagePresets: () -> Unit = {},
    topOverlay: Dp = 0.dp,
    bottomOverlay: Dp = 0.dp,
) {
    val web = LocalWebPalette.current
    BoxWithConstraints(
        modifier
            .fillMaxSize()
            .drawBehind {
                drawRect(Brush.radialGradient(listOf(web.theme.rgb(0.12f), Color.Transparent),
                    center = Offset(size.width / 2f, size.height * 0.18f), radius = 640.dp.toPx() * 0.66f / 2f * 1.4f))
                drawRect(Brush.radialGradient(listOf(Color(99, 102, 241).copy(alpha = 0.06f), Color.Transparent),
                    center = Offset(size.width / 2f, size.height), radius = 420.dp.toPx() * 0.62f / 2f * 1.4f))
            }
            .padding(top = topOverlay, bottom = bottomOverlay)
            .padding(horizontal = 8.dp, vertical = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        val twoColumns = maxWidth >= 640.dp
        val remainingModels = (5 - presets.size).coerceAtLeast(0)
        val quickItems: List<Pair<String, () -> Unit>> = presets.map { (id, label) ->
            "⚙ $label" to { onPreset(id) }
        } + models.take(remainingModels).map { (id, label) ->
            label to { onChoose(id) }
        }
        Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.verticalScroll(rememberScrollState())) {
            StaggerIn(0) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    FaIcon(R.drawable.fa_solid_wand_magic_sparkles, null, size = 22.4.dp, tint = web.theme.t300)
                    val gradient = if (web.isLight) listOf(Color(0xFF0F766E), web.theme.t600, Color(0xFFB45309))
                        else listOf(Color(0xFFF8FAFC), web.theme.t200, Tw.amber200)
                    Text("AI Skills & Chat", fontSize = 22.4.sp, lineHeight = 32.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.035).em,
                        style = TextStyle(brush = Brush.linearGradient(gradient)))
                }
            }
            StaggerIn(1) {
                Text("使いたいモデルを選んで、すぐに会話を始められます",
                    color = if (web.isLight) web.muted else Color(203, 213, 225).copy(alpha = 0.78f),
                    fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.01.em,
                    textAlign = androidx.compose.ui.text.style.TextAlign.Center, modifier = Modifier.padding(top = 20.dp))
            }
            Column(
                Modifier.padding(top = 20.dp).widthIn(max = 576.dp).fillMaxWidth().padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                quickItems.chunked(if (twoColumns) 2 else 1).forEachIndexed { rowIndex, row ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        row.forEachIndexed { columnIndex, (label, action) ->
                            Box(Modifier.weight(1f)) {
                                StaggerIn(2 + rowIndex * row.size + columnIndex) { WelcomeModelButton(label, action) }
                            }
                        }
                        if (twoColumns && row.size == 1) Spacer(Modifier.weight(1f))
                    }
                }
                Box(Modifier.fillMaxWidth().padding(top = 4.dp), contentAlignment = Alignment.Center) {
                    Text(
                        if (presets.isNotEmpty()) "プリセットを管理" else "設定プリセットを作成",
                        fontSize = 12.sp,
                        color = web.muted,
                        modifier = Modifier.clip(RoundedCornerShape(8.dp))
                            .clickable(onClick = onManagePresets)
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun WelcomeModelButton(label: String, onClick: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(16.dp)
    val fallbackBrush = if (web.isLight) {
        Brush.verticalGradient(listOf(Color.White.copy(alpha = 0.86f), Color.White.copy(alpha = 0.86f)))
    } else {
        Brush.verticalGradient(listOf(Color(16, 22, 40).copy(alpha = 0.78f), Color(10, 14, 26).copy(alpha = 0.8f)))
    }
    Box(
        Modifier
            .fillMaxWidth()
            .backdropGlassSurface(
                web = web,
                fallbackColor = if (web.isLight) Color.White else Color(16, 22, 40),
                fallbackBrush = fallbackBrush,
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.56f) else Color(16, 22, 40).copy(alpha = 0.52f),
                shape = shape,
                cornerRadius = 16.dp,
                blurRadius = 18.dp,
            )
            .clip(shape)
            .border(1.dp, if (LocalBackdropBlurEnabled.current) Color.White.copy(alpha = if (web.isLight) 0.65f else 0.14f) else Color.White.copy(alpha = 0.08f), shape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 14.4.dp, vertical = 11.2.dp),
    ) {
        Text(label, color = if (web.isLight) Color(0xFF697588) else Tw.gray500, fontSize = 14.sp, lineHeight = 20.sp,
            fontWeight = FontWeight.SemiBold, letterSpacing = 0.01.em, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

/** `.chat-scroll-to-bottom`: centered pill "一番下へ" with a down arrow. */
@Composable
internal fun ScrollToBottomPill(onClick: () -> Unit, modifier: Modifier = Modifier) {
    val web = LocalWebPalette.current
    val backdropBlur = LocalBackdropBlurEnabled.current
    val pillShape = RoundedCornerShape(999.dp)
    Row(
        modifier
            .heightIn(min = 37.6.dp)
            .then(
                if (backdropBlur) Modifier
                else Modifier.shadow(20.dp, pillShape, ambientColor = Color(2, 6, 23).copy(alpha = 0.42f), spotColor = Color(2, 6, 23).copy(alpha = 0.42f))
            )
            .backdropGlass(
                fallbackColor = Color(10, 16, 32).copy(alpha = 0.94f),
                glassTint = Color(10, 16, 32).copy(alpha = 0.60f),
                shape = pillShape,
                cornerRadius = 999.dp,
                blurRadius = 18.dp,
                saturation = 1.45f,
                highlightAlpha = 0.14f,
            )
            .clip(pillShape)
            .border(1.dp, web.theme.rgb(0.42f), pillShape)
            .clickable(onClickLabel = "一番下まで移動して自動スクロールを再開", role = Role.Button, onClick = onClick)
            .padding(horizontal = 14.4.dp, vertical = 8.8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(7.2.dp),
    ) {
        FaIcon(R.drawable.fa_solid_arrow_down, null, size = 12.dp, tint = Color(0xFFF8FAFC))
        Text("一番下へ", color = Color(0xFFF8FAFC), fontSize = 12.sp, lineHeight = 12.sp, fontWeight = FontWeight.Bold)
    }
}
