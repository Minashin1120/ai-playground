package com.minashin1120.aiplayground.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.attachmentItemsForSend
import com.minashin1120.aiplayground.data.tokenEstimateLine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import org.json.JSONObject

/** Input estimate in the conversation token bar, refreshed 700 ms after the input settles. */
@Composable
internal fun PromptTokenEstimate(state: ChatState) {
    val web = LocalWebPalette.current
    val model = state.model
    val message = state.draft
    val quote = state.quote
    val files = attachmentItemsForSend(state.attachments).map { it.reference }
    val hasInput = message.isNotBlank() || quote.isNotBlank() || files.isNotEmpty()
    val inputKey = listOf(model, message, quote, files.joinToString("\n"))
    var estimatedInput by remember { mutableStateOf<List<String>?>(null) }
    var snapshot by remember { mutableStateOf<PromptTokenEstimateSnapshot?>(null) }
    ModalValueHost(snapshot) { PromptTokenEstimateDialog(it) { snapshot = null } }
    var pending by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<JSONObject?>(null) }
    val viewModel = LocalComposerEstimator.current
    LaunchedEffect(model, message, quote, files, state.editingAttachment) {
        if (!hasInput || viewModel == null) { pending = false; result = null; return@LaunchedEffect }
        if (state.editingAttachment != null) {
            pending = false
            result = null
            return@LaunchedEffect
        }
        pending = true
        delay(700)
        result = try { viewModel(model, message, quote, files) }
            catch (e: CancellationException) { throw e }
            catch (e: Exception) { null }
        estimatedInput = inputKey
        pending = false
    }
    val line = tokenEstimateLine(hasInput && viewModel != null, pending, result) ?: return
    val color = when (line.tone) {
        "error" -> Tw.red300
        "count" -> if (web.isLight) Color(14, 116, 144) else Tw.cyan300
        else -> if (web.isLight) Color(105, 117, 136) else Tw.gray500
    }
    val canOpen = !pending && result?.optBoolean("countable") == true && estimatedInput == inputKey
    Text(line.text, fontSize = 12.sp, lineHeight = 16.sp, color = color, maxLines = 1, overflow = TextOverflow.Ellipsis,
        modifier = Modifier.clickable(enabled = canOpen,
            role = Role.Button, onClickLabel = "入力トークン見積の詳細") {
            result?.let { snapshot = PromptTokenEstimateSnapshot(model, message, quote, files.toList(), it) }
        }.alpha(0.85f))
}

/** Supplies the token-estimate request so previews and tests can render the composer without a network. */
internal val LocalComposerEstimator = staticCompositionLocalOf<(suspend (String, String, String, List<String>) -> JSONObject)?> { null }

/** Web slash-command icons (`fa-*`). */
@DrawableRes
internal fun slashIcon(name: String): Int? = when (name) {
    "cog" -> R.drawable.fa_solid_cog
    "plus" -> R.drawable.fa_solid_plus
    "paperclip" -> R.drawable.fa_solid_paperclip
    "microphone" -> R.drawable.fa_solid_microphone
    "paste" -> R.drawable.fa_solid_paste
    "window-restore" -> R.drawable.fa_solid_window_restore
    "code-branch" -> R.drawable.fa_solid_code_branch
    "search" -> R.drawable.fa_solid_search
    "link" -> R.drawable.fa_solid_link
    "map-location-dot" -> R.drawable.fa_solid_map_location_dot
    "code" -> R.drawable.fa_solid_code
    "terminal" -> R.drawable.fa_solid_terminal
    "brain" -> R.drawable.fa_solid_brain
    "sliders-h" -> R.drawable.fa_solid_sliders_h
    "shield-halved" -> R.drawable.fa_solid_shield_halved
    "database" -> R.drawable.fa_solid_database
    "compress-alt" -> R.drawable.fa_solid_compress_alt
    "hourglass-half" -> R.drawable.fa_solid_hourglass_half
    "file-lines" -> R.drawable.fa_solid_file_lines
    "plug" -> R.drawable.fa_solid_plug
    "tag" -> R.drawable.fa_solid_tag
    else -> null
}

/** `#slash-command-indicator`: コマンドモード: /x with the × cancel. */
@Composable
internal fun SlashCommandIndicator(label: String, onCancel: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(8.dp)
    Row(
        Modifier.fillMaxWidth().padding(bottom = 8.dp)
            .backdropGlassSurface(
                web = web,
                fallbackColor = web.twBg(Tw.purple900, 0.4f),
                glassTint = if (web.isLight) Color(245, 243, 255).copy(alpha = 0.68f) else Color(59, 7, 100).copy(alpha = 0.52f),
                shape = shape,
                cornerRadius = 8.dp,
                blurRadius = 18.dp,
            )
            .clip(shape)
            .border(1.dp, web.twBorder(Tw.purple700, 0.5f), shape).padding(6.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val color = web.twText(Tw.purple200)
        FaIcon(R.drawable.fa_solid_terminal, null, size = 12.dp, tint = color)
        Text("コマンドモード:", fontSize = 12.sp, lineHeight = 16.sp, color = color)
        Text(label, fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace, color = color,
            modifier = Modifier.weight(1f))
        Text("×", fontSize = 12.sp, color = web.twText(Tw.purple300),
            modifier = Modifier.clip(RoundedCornerShape(4.dp)).clickable(onClickLabel = "キャンセル", role = Role.Button, onClick = onCancel)
                .padding(horizontal = 8.dp))
    }
}

/** `#auto-search-banner`: X link detected; continue with search or answer without it. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun XLinkBanner(onResolve: (Boolean, Boolean) -> Unit) {
    val web = LocalWebPalette.current
    var remember by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(4.dp)
    val text = web.twText(Tw.yellow200)
    Column(
        Modifier.fillMaxWidth().padding(bottom = 8.dp)
            .backdropGlassSurface(
                web = web,
                fallbackColor = web.twBg(Tw.yellow900, 0.3f),
                glassTint = if (web.isLight) Color(254, 252, 232).copy(alpha = 0.72f) else Color(66, 32, 6).copy(alpha = 0.56f),
                shape = shape,
                cornerRadius = 4.dp,
                blurRadius = 18.dp,
            )
            .clip(shape)
            .border(1.dp, web.twBorder(Tw.yellow600, 0.6f), shape).padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FaIcon(R.drawable.fa_solid_bolt, null, size = 12.dp, tint = text)
            Text("Xリンクを検出しました。検索ON＋Grok 4 Fast Reasoningに切替します。", fontSize = 12.sp, lineHeight = 16.sp, color = text)
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp),
            itemVerticalAlignment = Alignment.CenterVertically) {
            Row(
                Modifier.toggleable(remember, role = Role.Checkbox) { remember = it },
                verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                WebCheckbox(remember, null, size = 12.dp)
                Text("次回から尋ねない", fontSize = 10.sp, color = web.twText(Tw.yellow100).copy(alpha = 0.9f))
            }
            Text("検索ONで続行", fontSize = 11.sp, fontWeight = FontWeight.Bold, color = Color.Black,
                modifier = Modifier.clip(shape).background(Tw.yellow600).clickable(role = Role.Button) { onResolve(true, remember) }
                    .padding(horizontal = 8.dp, vertical = 4.dp))
            Text("検索OFFで回答", fontSize = 11.sp, color = Color.White,
                modifier = Modifier.clip(shape).background(web.twBg(Tw.gray700)).clickable(role = Role.Button) { onResolve(false, false) }
                    .padding(horizontal = 8.dp, vertical = 4.dp))
        }
    }
}

/** `#mic-recording-indicator`: 録音準備中… / 録音中… with the 24-bar `#mic-waveform`. */
@Composable
internal fun MicRecordingIndicator(mode: String, levels: List<Float>, phone: Boolean) {
    val color = if (mode == "recording") Color(252, 165, 165) else Color(253, 224, 71)
    Row(Modifier.padding(start = 4.dp, end = 4.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(if (mode == "recording") "録音中…" else "録音準備中…", fontSize = 11.sp, lineHeight = 16.sp, color = color)
        val shape = RoundedCornerShape(4.dp)
        Row(
            Modifier.height(16.dp).width(if (phone) 112.dp else 144.dp).clip(shape).background(Color(69, 10, 10).copy(alpha = 0.25f))
                .border(1.dp, Color(185, 28, 28).copy(alpha = 0.3f), shape).padding(horizontal = 4.dp, vertical = 2.dp),
            verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            val padded = List(24 - levels.size.coerceAtMost(24)) { 0f } + levels.takeLast(24)
            padded.forEach { level ->
                Box(Modifier.width(2.dp).height((2 + level * 10).dp).alpha(0.35f + level * 0.65f).clip(CircleShape)
                    .background(Color(252, 165, 165).copy(alpha = 0.92f)))
            }
        }
    }
}

/** `#file-preview` row showing "Transcribing...". */
@Composable
internal fun TranscribingRow() {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    Text("Transcribing...", fontSize = 12.sp, lineHeight = 16.sp, color = web.twText(Tw.blue300), maxLines = 1,
        modifier = Modifier.fillMaxWidth()
            .backdropGlassSurface(
                web = web,
                fallbackColor = web.twBg(Tw.gray700, 0.5f),
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.60f) else Color(17, 24, 39).copy(alpha = 0.54f),
                shape = shape,
                cornerRadius = 4.dp,
                blurRadius = 16.dp,
            )
            .clip(shape)
            .padding(horizontal = 12.dp, vertical = 8.dp))
}
