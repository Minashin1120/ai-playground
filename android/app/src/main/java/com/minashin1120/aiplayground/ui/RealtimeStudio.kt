package com.minashin1120.aiplayground.ui

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateDp
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.tween
import androidx.compose.animation.core.updateTransition
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import com.minashin1120.aiplayground.R
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.data.GenPanel
import com.minashin1120.aiplayground.data.ModelInfo
import com.minashin1120.aiplayground.data.RealtimeState
import com.minashin1120.aiplayground.data.RealtimeTurn
import org.json.JSONObject

private const val REALTIME_AUDIO_MODE = "realtime_audio"

/** Non-live Grok Voice Transcribe 2.0: a recorded clip is transcribed through the batch STT endpoint. */
internal const val GROK_FILE_TRANSCRIBE_MODEL = "grok-voice-transcribe-2.0-file"

/** Web STS models that are not realtime sessions: recorded, then sent to `/sts` in one request. */
internal val ONE_SHOT_STS_MODELS = setOf("gpt-transcribe", "gpt-live-transcribe", "gpt-realtime-whisper", GROK_FILE_TRANSCRIBE_MODEL)

internal enum class AudioUiMode {
    NONE,
    LIVE_HYBRID,
    VOICE_ONLY,
    TTS,
    ASR,
    LYRIA,
    LYRIA_REALTIME,
}

internal fun supportsLiveTextInput(modelId: String): Boolean {
    val m = modelId.trim()
    if (m.isEmpty()) return false
    if (isRealtimeTranslation(m) || m == "gemini-3.5-transcribe-live" || isGrokLiveTranscribe(m)) return false
    if (m in ONE_SHOT_STS_MODELS) return false
    return true
}

internal fun audioUiMode(selectedModel: ModelInfo?, modelId: String): AudioUiMode {
    val m = modelId.trim()
    if (m.isEmpty()) return AudioUiMode.NONE
    if (isRealtimeAudioModel(selectedModel)) {
        return if (supportsLiveTextInput(m)) AudioUiMode.LIVE_HYBRID else AudioUiMode.VOICE_ONLY
    }
    val lower = m.lowercase()
    if (lower.contains("tts")) return AudioUiMode.TTS
    if (lower == "sarashina3.2-asr") return AudioUiMode.ASR
    if (m == "lyria-realtime-exp") return AudioUiMode.LYRIA_REALTIME
    if (m == "lyria-3.5" || m == "lyria-3-pro-preview" || m == "lyria-3-clip-preview") return AudioUiMode.LYRIA
    return AudioUiMode.NONE
}

internal fun startRealtimeTextWith(model: ChatViewModel, modelId: String, options: RealtimeOptions, text: String) {
    val clean = text.trim()
    if (clean.isEmpty()) return
    if (model.state.value.realtime.active) {
        model.sendRealtimeText(clean)
        return
    }
    val voice = resolvedRealtimeVoice(modelId, options)
    val thinking = resolvedRealtimeThinking(modelId, options)
    val reasoning = if (modelId in OPENAI_REASONING_REALTIME_MODELS) options.reasoningEffort.ifBlank { "low" } else null
    model.startRealtime(
        modelId = modelId,
        voice = voice,
        targetLanguage = options.targetLanguage,
        thinkingLevel = thinking,
        transcriptionMode = options.transcriptionMode,
        customVocabulary = options.customVocabulary,
        includeThoughts = options.includeThoughts,
        speed = options.speed,
        rateIn = options.rateIn,
        rateOut = options.rateOut,
        autoPlay = options.autoPlay,
        reasoningEffort = reasoning,
        liveMode = options.liveMode,
        textOnly = true,
        initialText = clean,
    )
}

/** Web `#sts-panel` replacement: inline bar above the prompt row with a circle settings button. */
@Composable
internal fun AudioComposerBar(
    state: ChatState,
    model: ChatViewModel,
    mode: AudioUiMode,
    options: RealtimeOptions,
    popoverOpen: Boolean,
    onTogglePopover: () -> Unit,
    modelPanels: List<GenPanel> = emptyList(),
) {
    val web = LocalWebPalette.current
    val realtime = state.realtime
    val lyria = state.lyria
    val modelId = if (realtime.active) realtime.model else state.model
    val badge = when (mode) {
        AudioUiMode.LIVE_HYBRID -> if (isOpenAiLiveTranslate(modelId, options)) "TRANSLATE" else "LIVE"
        AudioUiMode.VOICE_ONLY -> if (isRealtimeTranslation(modelId)) "TRANSLATE" else "STT"
        AudioUiMode.TTS -> "TTS"
        AudioUiMode.ASR -> "ASR"
        AudioUiMode.LYRIA -> "MUSIC"
        AudioUiMode.LYRIA_REALTIME -> "LYRIA LIVE"
        AudioUiMode.NONE -> modelSettingsBadge(modelPanels)
    }
    val summary = when (mode) {
        AudioUiMode.LIVE_HYBRID, AudioUiMode.VOICE_ONLY -> {
            val targetLangLabel = REALTIME_TARGET_LANGUAGES.firstOrNull { it.first == options.targetLanguage }?.second ?: options.targetLanguage
            when {
                isRealtimeTranslation(modelId) -> "→ $targetLangLabel"
                isRealtimeTranscription(modelId) -> if (modelId == "gemini-3.5-transcribe-live") options.transcriptionMode else "音声入力"
                isOpenAiLiveTranslate(modelId, options) -> "${resolvedRealtimeVoice(modelId, options)} · → $targetLangLabel · 同時通訳"
                isOpenAiLive(modelId) -> "${resolvedRealtimeVoice(modelId, options)} · 同時発話"
                modelId.contains("gpt-realtime") -> "${resolvedRealtimeVoice(modelId, options)} · ${"%.2fx".format(options.speed)}"
                else -> resolvedRealtimeVoice(modelId, options)
            }
        }
        AudioUiMode.TTS -> state.generationValues["tts_voice"].orEmpty().ifBlank { "設定" }
        AudioUiMode.ASR -> state.generationValues["sarashina_asr_format"].orEmpty().ifBlank { "verbose_json" }
        AudioUiMode.LYRIA -> if (state.generationValues["music_instrumental"] == "true") "インストゥルメンタル" else "ボーカルあり"
        AudioUiMode.LYRIA_REALTIME -> "音楽設定"
        AudioUiMode.NONE -> modelSettingsSummary(modelPanels, state.generationValues)
    }
    val triggerRotation by androidx.compose.animation.core.animateFloatAsState(
        targetValue = if (popoverOpen) 35f else 0f,
        animationSpec = tween(220, easing = FastOutSlowInEasing),
        label = "audio settings icon rotation",
    )
    Column(
        Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 2.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(
                Modifier.size(32.dp).clip(CircleShape)
                    .background(if (popoverOpen) web.theme.rgb(0.24f) else Color.White.copy(alpha = 0.06f))
                    .border(1.dp, if (popoverOpen) web.theme.rgb(0.7f) else web.lineStrong, CircleShape)
                    .clickable(role = Role.Button, onClick = onTogglePopover)
                    .semantics { contentDescription = if (mode == AudioUiMode.NONE) "モデル設定を開く" else "音声・音楽設定を開く" },
                contentAlignment = Alignment.Center,
            ) {
                FaIcon(R.drawable.fa_solid_sliders_h, null, size = 13.dp, tint = web.text, modifier = Modifier.rotate(triggerRotation))
            }
            Row(
                Modifier.weight(1f, fill = false).clip(CircleShape)
                    .background(Color.White.copy(alpha = 0.04f))
                    .border(1.dp, web.lineSoft, CircleShape)
                    .clickable(role = Role.Button, onClick = onTogglePopover)
                    .padding(horizontal = 10.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(badge, fontSize = 10.sp, fontWeight = FontWeight.Bold, color = Tw.cyan300, maxLines = 1, softWrap = false)
                Text(summary, fontSize = 11.sp, color = web.twText(Tw.gray300), maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            if (mode == AudioUiMode.LYRIA_REALTIME) {
                Spacer(Modifier.weight(1f))
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(lyria.status.ifBlank { "準備完了" }, fontSize = 11.sp, color = web.twText(Tw.gray300), maxLines = 1)
                    if (lyria.active) {
                        Text(
                            if (lyria.kind == "paused") "再開" else "一時停止", fontSize = 10.sp, color = Color.White,
                            maxLines = 1, softWrap = false,
                            modifier = Modifier.clip(CircleShape).background(web.twBg(Tw.gray700))
                                .clickable(role = Role.Button) { model.lyriaControl(if (lyria.kind == "paused") "PLAY" else "PAUSE") }
                                .padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                        Text(
                            "停止", fontSize = 10.sp, color = Color.White,
                            maxLines = 1, softWrap = false,
                            modifier = Modifier.clip(CircleShape).background(web.twBg(Tw.gray700))
                                .clickable(role = Role.Button) { model.lyriaControl("STOP") }
                                .padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                        Text(
                            "保存", fontSize = 10.sp, fontWeight = FontWeight.SemiBold, color = Color.White,
                            maxLines = 1, softWrap = false,
                            modifier = Modifier.clip(CircleShape).background(Color(0xFF9333EA))
                                .clickable(role = Role.Button) { model.lyriaSave {} }
                                .padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                    }
                }
            }
        }
        if ((mode == AudioUiMode.LIVE_HYBRID || mode == AudioUiMode.VOICE_ONLY) && realtime.active) {
            val statusShape = RoundedCornerShape(12.dp)
            Row(
                Modifier.fillMaxWidth()
                    .backdropGlassSurface(
                        web = web,
                        fallbackColor = web.twBg(Tw.gray900, 0.92f),
                        glassTint = if (web.isLight) Color.White.copy(alpha = 0.66f) else Color(10, 16, 32).copy(alpha = 0.62f),
                        shape = statusShape,
                        cornerRadius = 12.dp,
                        blurRadius = 18.dp,
                    )
                    .clip(statusShape)
                    .border(1.dp, if (realtime.fullDuplex) Tw.cyan300.copy(alpha = 0.35f) else web.lineStrong, statusShape)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Box(Modifier.size(8.dp).clip(CircleShape).background(if (realtime.micMuted) Tw.gray500 else Tw.red600))
                Text(
                    realtime.status.ifBlank { "接続中..." },
                    fontSize = 11.sp,
                    color = web.twText(Tw.gray200),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                if (mode == AudioUiMode.LIVE_HYBRID) {
                    Row(
                        Modifier.clip(CircleShape)
                            .background(if (realtime.micMuted) Tw.red600.copy(alpha = 0.28f) else web.twBg(Tw.gray800))
                            .border(1.dp, if (realtime.micMuted) Tw.red600.copy(alpha = 0.7f) else web.twBorder(Tw.gray700), CircleShape)
                            .clickable(role = Role.Button) { model.toggleRealtimeMicMute() }
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        FaIcon(R.drawable.fa_solid_microphone, null, size = 10.dp, tint = if (realtime.micMuted) Color(0xFFFCA5A5) else Tw.cyan300)
                        Text(
                            if (realtime.micMuted) "解除" else "ミュート",
                            fontSize = 10.sp,
                            color = if (realtime.micMuted) Color(0xFFFCA5A5) else web.twText(Tw.gray200),
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                    Text(
                        "停止・保存", fontSize = 10.sp, fontWeight = FontWeight.SemiBold, color = Color.White,
                        maxLines = 1, softWrap = false,
                        modifier = Modifier.clip(CircleShape).background(Tw.red600)
                            .clickable(role = Role.Button) { model.stopRealtime(save = true) }
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                }
                Text(
                    "Cancel", fontSize = 10.sp, color = web.twText(Tw.gray300),
                    maxLines = 1, softWrap = false,
                    modifier = Modifier.clip(CircleShape).background(web.twBg(Tw.gray800))
                        .border(1.dp, web.twBorder(Tw.gray700), CircleShape)
                        .clickable(role = Role.Button) { model.stopRealtime(save = false) }
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                )
            }
        }
    }
}

/** Morphing circle -> rounded-rectangle settings popover above the prompt bar. */
@Composable
internal fun AudioSettingsPopover(
    visible: Boolean,
    state: ChatState,
    model: ChatViewModel,
    mode: AudioUiMode,
    options: RealtimeOptions,
    onOptions: (RealtimeOptions) -> Unit,
    onDismiss: () -> Unit,
    modelPanels: List<GenPanel> = emptyList(),
) {
    val web = LocalWebPalette.current
    val reduce = LocalReduceMotion.current
    val transition = updateTransition(targetState = visible, label = "audio settings morph")
    val progress by transition.animateFloat(
        transitionSpec = { tween(if (reduce) 100 else if (targetState) 300 else 220, easing = FastOutSlowInEasing) },
        label = "morph progress",
    ) { if (it) 1f else 0f }
    val corner by transition.animateDp(
        transitionSpec = { tween(if (reduce) 100 else 280, easing = FastOutSlowInEasing) },
        label = "morph corner",
    ) { if (it) 16.dp else 999.dp }
    if (!visible && progress <= 0.01f) return
    val scale = if (reduce) 1f else 0.25f + 0.75f * progress
    val shape = RoundedCornerShape(corner)
    val modelId = if (state.realtime.active) state.realtime.model else state.model
    val title = when (mode) {
        AudioUiMode.LIVE_HYBRID -> "ライブ音声設定"
        AudioUiMode.VOICE_ONLY -> if (isRealtimeTranslation(modelId)) "リアルタイム翻訳設定" else "音声文字起こし設定"
        AudioUiMode.TTS -> "音声合成 (TTS) 設定"
        AudioUiMode.ASR -> "音声文字起こし (ASR) 設定"
        AudioUiMode.LYRIA -> "音楽生成設定"
        AudioUiMode.LYRIA_REALTIME -> "Lyria RealTime 音楽設定"
        AudioUiMode.NONE -> modelSettingsTitle(modelPanels)
    }
    var lyriaBpm by remember { mutableFloatStateOf(120f) }
    var lyriaDensity by remember { mutableFloatStateOf(0.5f) }
    var lyriaBrightness by remember { mutableFloatStateOf(0.5f) }
    Box(
        Modifier
            .fillMaxWidth()
            .widthIn(max = 370.dp)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
                alpha = progress
                transformOrigin = TransformOrigin(0.06f, 1f)
            }
            .backdropGlassSurface(
                web = web,
                fallbackColor = web.twBg(Tw.gray900, 0.96f),
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.72f) else Color(10, 16, 32).copy(alpha = 0.66f),
                shape = shape,
                cornerRadius = corner,
                blurRadius = 22.dp,
            )
            .clip(shape)
            .border(1.dp, Color.White.copy(alpha = 0.14f), shape)
            .padding(12.dp),
    ) {
        Column(
            Modifier.alpha(if (reduce) 1f else ((progress - 0.25f) / 0.75f).coerceIn(0f, 1f))
                .heightIn(max = 320.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(title, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = web.text, modifier = Modifier.weight(1f))
                Box(
                    Modifier.size(24.dp).clip(CircleShape).clickable(role = Role.Button, onClick = onDismiss)
                        .semantics { contentDescription = "閉じる" },
                    contentAlignment = Alignment.Center,
                ) { FaIcon(R.drawable.fa_solid_times, null, size = 11.dp, tint = web.muted) }
            }
            when (mode) {
                AudioUiMode.LIVE_HYBRID, AudioUiMode.VOICE_ONLY -> VoiceSettings(modelId, options, onOptions, dock = true)
                AudioUiMode.TTS, AudioUiMode.ASR, AudioUiMode.LYRIA -> AudioPopoverGenerationOptions(
                    modelId = state.model,
                    values = state.generationValues,
                    enabled = !state.streaming,
                    onChange = model::generationOption,
                )
                AudioUiMode.LYRIA_REALTIME -> {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("BPM: ${lyriaBpm.toInt()}", fontSize = 11.sp, color = web.twText(Tw.gray300))
                        Slider(value = lyriaBpm, onValueChange = { lyriaBpm = it }, valueRange = 60f..200f)
                        Text("密度: ${"%.2f".format(lyriaDensity)}", fontSize = 11.sp, color = web.twText(Tw.gray300))
                        Slider(value = lyriaDensity, onValueChange = { lyriaDensity = it }, valueRange = 0f..1f)
                        Text("明るさ: ${"%.2f".format(lyriaBrightness)}", fontSize = 11.sp, color = web.twText(Tw.gray300))
                        Slider(value = lyriaBrightness, onValueChange = { lyriaBrightness = it }, valueRange = 0f..1f)
                        Text(
                            "設定を適用", fontSize = 11.sp, fontWeight = FontWeight.Bold, color = Color.White,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                                .background(Color(0xFF9333EA))
                                .clickable(role = Role.Button) {
                                    val cfg = JSONObject()
                                        .put("bpm", lyriaBpm.toInt())
                                        .put("density", lyriaDensity.toDouble())
                                        .put("brightness", lyriaBrightness.toDouble())
                                    if (state.lyria.active) model.lyriaApplyConfig(cfg, resetContext = true)
                                    else model.sendLyriaPromptFromChat(state.lyria.prompt.ifBlank { "ambient electronic" }, cfg)
                                    onDismiss()
                                }
                                .padding(vertical = 8.dp),
                        )
                    }
                }
                AudioUiMode.NONE -> Unit
            }
            if (modelPanels.isNotEmpty()) {
                ModelPopoverGenerationOptions(
                    panels = modelPanels,
                    values = state.generationValues,
                    enabled = !state.streaming,
                    onChange = model::generationOption,
                )
            }
        }
    }
}

/** Compact voice-only bar rendered inside the standard composer frame for audio-only models. */
@Composable
internal fun VoiceOnlyInputBar(
    state: ChatState,
    model: ChatViewModel,
    onStart: () -> Unit,
) {
    val web = LocalWebPalette.current
    val realtime = state.realtime
    val recording = realtime.active
    val shape = RoundedCornerShape(18.dp)
    Row(
        Modifier.fillMaxWidth()
            .backdropGlassSurface(
                web = web,
                fallbackColor = if (web.isLight) Color.White.copy(alpha = 0.94f) else Color(15, 23, 42).copy(alpha = 0.72f),
                glassTint = if (web.isLight) Color.White.copy(alpha = 0.62f) else Color(15, 23, 42).copy(alpha = 0.56f),
                shape = shape,
                cornerRadius = 18.dp,
                blurRadius = 22.dp,
            )
            .clip(shape)
            .border(1.dp, if (recording) Tw.red600.copy(alpha = 0.6f) else web.lineStrong, shape)
            .padding(horizontal = 10.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            Modifier.size(40.dp).clip(CircleShape).background(if (recording) Tw.red600 else Tw.cyan600)
                .clickable(role = Role.Button) { if (recording) model.stopRealtime(save = true) else onStart() }
                .semantics { contentDescription = "録音を開始/停止" },
            contentAlignment = Alignment.Center,
        ) { FaIcon(R.drawable.fa_solid_microphone, null, size = 16.dp, tint = Color.White) }
        Column(Modifier.weight(1f)) {
            Text(
                realtime.status.ifBlank { "マイクをタップして開始" },
                fontSize = 13.sp, color = web.text, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
            Text(
                "停止するとチャットに保存されます",
                fontSize = 10.sp, color = web.muted, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
        }
        if (recording) {
            Text(
                "Cancel", fontSize = 11.sp, color = web.twText(Tw.gray300),
                modifier = Modifier.clip(CircleShape).background(web.twBg(Tw.gray800))
                    .border(1.dp, web.twBorder(Tw.gray700), CircleShape)
                    .clickable(role = Role.Button) { model.stopRealtime(save = false) }
                    .padding(horizontal = 10.dp, vertical = 5.dp),
            )
        }
    }
}

/** Single live transcript bubble matching native chat bubbles for per-turn rendering. */
@Composable
internal fun LiveRealtimeTurnBubble(turn: RealtimeTurn, isLatest: Boolean) {
    val web = LocalWebPalette.current
    val isUser = turn.role == "user"
    if (isUser) {
        if (turn.text.isBlank()) return
        Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), horizontalArrangement = Arrangement.End) {
            Column(
                Modifier.widthIn(max = 320.dp).clip(RoundedCornerShape(18.dp))
                    .background(web.theme.t600.copy(alpha = 0.9f))
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    if (isLatest) Box(Modifier.size(6.dp).clip(CircleShape).background(Tw.cyan300))
                    Text(
                        "LIVE 発話",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (isLatest) Tw.cyan300 else Color.White.copy(alpha = 0.72f),
                    )
                }
                Text(turn.text, fontSize = 14.sp, color = Color.White)
            }
        }
    } else {
        if (turn.text.isBlank() && turn.thought.isBlank()) return
        Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), horizontalArrangement = Arrangement.Start) {
            Column(
                Modifier.widthIn(max = 340.dp).clip(RoundedCornerShape(18.dp))
                    .background(web.twBg(Tw.gray800, 0.92f))
                    .border(1.dp, web.twBorder(Tw.gray700), RoundedCornerShape(18.dp))
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    if (isLatest) Box(Modifier.size(6.dp).clip(CircleShape).background(Tw.cyan300))
                    Text(
                        "LIVE 応答",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (isLatest) Tw.cyan300 else web.muted,
                    )
                }
                if (turn.thought.isNotBlank()) {
                    Text(
                        turn.thought,
                        fontSize = 11.sp,
                        color = Color(0xFFD8B4FE),
                        modifier = Modifier.clip(RoundedCornerShape(8.dp))
                            .background(Color(0xFF581C87).copy(alpha = 0.25f))
                            .padding(horizontal = 8.dp, vertical = 6.dp),
                    )
                }
                if (turn.text.isNotBlank()) {
                    Text(turn.text, fontSize = 14.sp, color = web.text)
                }
            }
        }
    }
}

/** Inline live transcript bubbles rendered directly at the bottom of the chat message list. */
@Composable
internal fun LiveRealtimeBubbles(realtime: RealtimeState) {
    if (!realtime.active && realtime.turns.isEmpty() && realtime.userText.isBlank() && realtime.assistantText.isBlank() && realtime.thoughtText.isBlank()) return
    Column(
        Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (realtime.turns.isNotEmpty()) {
            realtime.turns.forEachIndexed { idx, turn ->
                LiveRealtimeTurnBubble(turn, isLatest = idx == realtime.turns.lastIndex && realtime.active)
            }
        } else {
            if (realtime.userText.isNotBlank()) {
                LiveRealtimeTurnBubble(RealtimeTurn("legacy-user", "user", realtime.userText), isLatest = realtime.active && realtime.assistantText.isBlank())
            }
            if (realtime.assistantText.isNotBlank() || realtime.thoughtText.isNotBlank()) {
                LiveRealtimeTurnBubble(RealtimeTurn("legacy-assistant", "assistant", realtime.assistantText, realtime.thoughtText), isLatest = realtime.active)
            }
        }
    }
}

/** Web `isStsModel`: the voice dock replaces the text row for these models. */
internal fun isRealtimeAudioModel(model: ModelInfo?): Boolean =
    model != null && model.selectable && (model.mode == REALTIME_AUDIO_MODE || model.id in ONE_SHOT_STS_MODELS)

private fun isGeminiLive(model: String): Boolean = model == "gemini-2.5-flash-native-audio-preview-12-2025" ||
    model.startsWith("gemini-3.1-flash-live") ||
    model == "gemini-3.8-live" || model == "gemini-3.8-live-extended-thinking" ||
    model == "gemini-3.5-live-translate-preview" || model == "gemini-3.5-transcribe-live"

private fun isGeminiExtendedThinking(model: String): Boolean = model == "gemini-3.8-live-extended-thinking"

private fun isGrokLiveTranscribe(model: String): Boolean = model == "grok-voice-transcribe-2.0"

/** Realtime translation models: Target Lang instead of Voice (Web `#sts-lang-wrap`). */
internal fun isRealtimeTranslation(model: String): Boolean =
    model == "gemini-3.5-live-translate-preview" || model == "gpt-realtime-translate"

// Same voice lists as the Web STS panel (chat_core part06: *_STS_VOICES).
internal val OPENAI_REALTIME_VOICES = listOf("alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar")
/** Web `OPENAI_LIVE_VOICES`: GPT-Live adds regional voices (default marin). */
internal val OPENAI_LIVE_VOICES = OPENAI_REALTIME_VOICES + listOf(
    "pearl", "quartz", "ripple", "halo", "vesper", "willow", "stone", "gleam", "meridian", "bossa", "tempo",
    "beacon", "delta", "cinder", "calandria", "compas", "hornero", "luciernaga", "destello", "nuri", "juni",
    "flitz", "brise", "sillage", "nira", "harema", "shida", "noeul",
    "tanyang", "bailin", "senda", "lino", "yaz", "orkun", "sandeul", "aabha", "yomna", "nader",
)
/** Web `OPENAI_REASONING_STS_MODELS` and the `#sts-reasoning-effort` choices. */
internal val OPENAI_REASONING_REALTIME_MODELS = setOf("gpt-realtime-2", "gpt-realtime-2.1", "gpt-realtime-2.1-mini")
internal val REALTIME_REASONING_EFFORTS = listOf("minimal", "low", "medium", "high", "xhigh")

internal val OPENAI_LIVE_MODELS = setOf("gpt-live-1", "gpt-live-1.1", "gpt-live-1.2")
internal val OPENAI_LIVE_EAGERNESS_MODELS = setOf("gpt-live-1.1", "gpt-live-1.2")
internal fun isOpenAiLive(model: String): Boolean = model in OPENAI_LIVE_MODELS

internal val OPENAI_LIVE_MODES = listOf(
    "conversation" to "通常会話（全二重）",
    "translate" to "同時通訳（話しながら翻訳）",
)

internal fun isOpenAiLiveTranslate(model: String, options: RealtimeOptions): Boolean =
    isOpenAiLive(model) && options.liveMode == "translate"
internal val GROK_REALTIME_VOICES = listOf("Ara", "Rex", "Sal", "Eve", "Leo")
internal val GEMINI_REALTIME_VOICES = listOf(
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede", "Callirrhoe", "Autonoe",
    "Enceladus", "Iapetus", "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)
internal val REALTIME_TARGET_LANGUAGES = listOf(
    "ja" to "日本語", "en" to "English", "ko" to "한국어", "zh-CN" to "中文（簡体）", "zh-TW" to "中文（繁体）",
    "fr" to "Français", "de" to "Deutsch", "es" to "Español", "it" to "Italiano", "pt" to "Português",
    "ru" to "Русский", "hi" to "हिन्दी", "th" to "ไทย", "vi" to "Tiếng Việt", "id" to "Bahasa Indonesia", "ar" to "العربية",
)

/** Settings shared by the composer voice dock and the enlarged studio dialog (Web `#sts-settings`). */
data class RealtimeOptions(
    val voice: String = "",
    val targetLanguage: String = "ja",
    val thinkingLevel: String = "",
    val transcriptionMode: String = "VERBATIM",
    val customVocabulary: String = "",
    /** Web `#sts-include-thoughts` (Thoughts). */
    val includeThoughts: Boolean = false,
    /** `#sts-auto-play`: play the reply audio. */
    val autoPlay: Boolean = true,
    /** `#sts-auto-restart` / `#sts-auto-send` / `#sts-silence-sec` (turn-by-turn recording on the Web). */
    val autoRestart: Boolean = true,
    val autoSend: Boolean = false,
    val silenceSeconds: String = "2.5",
    /** `#sts-speed` (OpenAI Realtime, 0.25–1.5). */
    val speed: Float = 1f,
    /** `#sts-rate-in` / `#sts-rate-out` (xAI PCM sample rates). */
    val rateIn: Int = 24000,
    val rateOut: Int = 24000,
    /** `#sts-reasoning-effort` (reasoning OpenAI Realtime models). */
    val reasoningEffort: String = "low",
    /** `#sts-live-mode` (GPT-Live: conversation or simultaneous translate). */
    val liveMode: String = "conversation",
)

/** Web `GROK_PCM_RATES`. */
internal val GROK_PCM_RATES = listOf(8000, 16000, 22050, 24000, 32000, 44100, 48000)

internal fun isRealtimeTranscription(model: String): Boolean =
    model == "gemini-3.5-transcribe-live" || isGrokLiveTranscribe(model) || model.contains("transcribe") ||
        model == "gpt-realtime-whisper"

/** Web `getStsProvider`. */
internal fun realtimeProvider(model: String): String = when {
    model.contains("gpt-realtime") || model.startsWith("gpt-") -> "openai"
    model.contains("grok") -> "xai"
    else -> "gemini"
}

internal fun realtimeVoices(model: String): List<String> = when {
    isRealtimeTranscription(model) || isRealtimeTranslation(model) -> emptyList()
    isOpenAiLive(model) -> OPENAI_LIVE_VOICES
    model.contains("gpt-realtime") -> OPENAI_REALTIME_VOICES
    model.contains("grok-voice") -> GROK_REALTIME_VOICES
    isGeminiLive(model) || model.startsWith("gemini-") -> GEMINI_REALTIME_VOICES
    else -> emptyList()
}

/** Thinking levels the Web panel offers for this model; empty when it has no Thinking control. */
internal fun realtimeThinkingLevels(model: String): List<String> = when {
    isGeminiExtendedThinking(model) -> listOf("low", "medium", "high")
    model == "gemini-3.8-live" || model == "gemini-2.5-flash-native-audio-preview-12-2025" ||
        model == "gemini-3.5-live-translate-preview" || isRealtimeTranscription(model) -> emptyList()
    model.startsWith("gemini-") -> listOf("minimal", "low", "medium", "high")
    else -> emptyList()
}

/** Web `setSelectOptions(voiceSel, …, value || default)`: alloy, Ara or Kore until a voice is chosen. */
internal fun resolvedRealtimeVoice(model: String, options: RealtimeOptions): String {
    val voices = realtimeVoices(model)
    val fallback = when {
        isOpenAiLive(model) -> "marin"
        else -> when (realtimeProvider(model)) { "openai" -> "alloy"; "xai" -> "Ara"; else -> "Kore" }
    }
    return voices.firstOrNull { it == options.voice } ?: fallback.takeIf { it in voices } ?: voices.firstOrNull() ?: "Kore"
}

internal fun resolvedRealtimeThinking(model: String, options: RealtimeOptions): String {
    val levels = realtimeThinkingLevels(model)
    return when {
        options.thinkingLevel in levels -> options.thinkingLevel
        isGeminiExtendedThinking(model) -> "medium"
        else -> levels.firstOrNull() ?: "minimal"
    }
}

/** Reasoning effort sent for reasoning OpenAI Realtime models; null for the others. */
internal fun resolvedRealtimeReasoning(model: String, options: RealtimeOptions): String? = when {
    model !in OPENAI_REASONING_REALTIME_MODELS -> null
    options.reasoningEffort in REALTIME_REASONING_EFFORTS -> options.reasoningEffort
    else -> "low"
}

internal fun startRealtimeWith(model: ChatViewModel, modelId: String, options: RealtimeOptions) {
    val provider = realtimeProvider(modelId)
    if (modelId in ONE_SHOT_STS_MODELS) {
        // Web sends the dock's current values with every `/sts` clip.
        model.startOneShotSts(modelId, mapOf(
            "sts_voice" to resolvedRealtimeVoice(modelId, options),
            "sts_speed" to options.speed.toString(),
            "sts_rate_in" to options.rateIn.toString(),
            "sts_rate_out" to options.rateOut.toString(),
            "sts_thinking_level" to resolvedRealtimeThinking(modelId, options),
            "sts_include_thoughts" to if (options.includeThoughts) "true" else "",
            "sts_reasoning_effort" to (resolvedRealtimeReasoning(modelId, options) ?: ""),
        ), autoPlay = options.autoPlay, autoRestart = options.autoRestart)
        return
    }
    model.startRealtime(modelId, resolvedRealtimeVoice(modelId, options), options.targetLanguage,
        resolvedRealtimeThinking(modelId, options), options.transcriptionMode, options.customVocabulary,
        includeThoughts = realtimeThinkingLevels(modelId).isNotEmpty() && options.includeThoughts,
        speed = if (provider == "openai" && !isRealtimeTranscription(modelId) && !isRealtimeTranslation(modelId) && !isOpenAiLive(modelId)) options.speed else null,
        rateIn = if (provider == "xai" && !isRealtimeTranscription(modelId)) options.rateIn else null,
        rateOut = if (provider == "xai" && !isRealtimeTranscription(modelId)) options.rateOut else null,
        autoPlay = options.autoPlay,
        reasoningEffort = resolvedRealtimeReasoning(modelId, options),
        liveMode = options.liveMode)
}

/** Web `#sts-mode-label`. */
internal fun realtimeModeLabel(model: String, liveMode: String = "conversation"): String = when {
    isRealtimeTranscription(model) -> "Realtime Speech-to-Text"
    isRealtimeTranslation(model) -> "Realtime Translation"
    isOpenAiLive(model) && liveMode == "translate" -> "Simultaneous Translation"
    else -> "Speech-to-Speech Live"
}

/** Web `#sts-note`. */
internal fun realtimeNote(model: String, liveMode: String = "conversation"): String = when {
    model == "gemini-3.5-transcribe-live" -> "リアルタイム低遅延文字起こし（16kHz PCM / 最大10分）"
    isGrokLiveTranscribe(model) -> "xAI ストリーミング文字起こし（16kHz PCM）"
    model == GROK_FILE_TRANSCRIBE_MODEL -> "xAI 音声ファイル文字起こし（録音単位）"
    model == "gpt-live-transcribe" -> "低遅延ライブ文字起こし（24kHz PCM）"
    model == "gpt-realtime-whisper" -> "ストリーミング音声認識モデルによる文字起こし（24kHz PCM）"
    isRealtimeTranscription(model) -> "高精度なコミット単位の文字起こし（24kHz PCM）"
    model == "gemini-3.5-live-translate-preview" -> "70以上の言語に対応するリアルタイム音声翻訳（Think非対応・音声選択不可）"
    model == "gemini-3.8-live" -> "Gemini 3.8 Flash Liveは固定レイテンシのLive APIモデル（Thinking level非対応）"
    isGeminiExtendedThinking(model) -> "Gemini 3.8 Live Extended Thinkingはlow / medium / highのバックグラウンド推論に対応"
    model == "gpt-realtime-translate" -> "話した内容を選択した言語へリアルタイムで音声翻訳（24kHz PCM・音声選択不可）"
    isOpenAiLive(model) && liveMode == "translate" -> "GPT-Live 同時通訳モード（話しながら選択言語へリアルタイム翻訳・24kHz PCM・音声選択可）"
    isOpenAiLive(model) -> "GPT-Liveは全二重の音声会話（24kHz PCM・速度変更非対応・推論はgpt-5.6-lunaに委任・Modeで同時通訳に切替可）"
    model in OPENAI_REASONING_REALTIME_MODELS -> "OpenAI Realtimeは24kHz PCM固定（Reasoningで推論の強さを指定）"
    realtimeProvider(model) == "openai" -> "OpenAI Realtimeは24kHz PCM固定"
    realtimeProvider(model) == "xai" -> "xAIはPCMサンプルレート変更可"
    else -> "Gemini Liveは音声速度変更非対応"
}

/** Web voice studio title (`updateTitle`). */
private fun voiceStudioTitle(model: String): String = when (model) {
    "gpt-transcribe", "gpt-live-transcribe", GROK_FILE_TRANSCRIBE_MODEL -> "音声文字起こしスタジオ"
    "gemini-3.5-live-translate-preview" -> "リアルタイム音声翻訳スタジオ"
    else -> "音声スタジオ"
}

private const val DOCK_SETTINGS_OPEN_PREF = "voice_dock_settings_open"

/**
 * Web `#sts-panel`: mic button, mode label, status and hint, Cancel, and in studio mode (`voice-dock`)
 * the 設定 toggle, the expand button and the live transcript. With the studio UI off the settings are
 * always shown and the studio-only controls are hidden.
 */
@Composable
fun RealtimeVoiceDock(
    state: ChatState,
    model: ChatViewModel,
    options: RealtimeOptions,
    onOptions: (RealtimeOptions) -> Unit,
    onStart: () -> Unit,
    onExpand: () -> Unit,
    inStudio: Boolean = false,
) {
    val web = LocalWebPalette.current
    val context = androidx.compose.ui.platform.LocalContext.current
    val prefs = remember { context.getSharedPreferences("settings_local", 0) }
    val studioMode = state.preferences?.voiceStudioUi != false
    var settingsOpen by remember { mutableStateOf(prefs.getBoolean(DOCK_SETTINGS_OPEN_PREF, false)) }
    val realtime = state.realtime
    val modelId = if (realtime.active) realtime.model else state.model
    val phone = androidx.compose.ui.platform.LocalConfiguration.current.screenWidthDp <= 640
    val shape = RoundedCornerShape(8.dp)
    Column(
        Modifier.fillMaxWidth().clip(shape)
            .background(Brush.radialGradient(listOf(web.theme.rgb(0.15f), Color(8, 14, 28).copy(alpha = 0.7f))))
            .border(1.dp, web.theme.rgb(0.2f), shape).padding(horizontal = 16.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(if (phone) 9.6.dp else 13.6.dp)) {
            val recording = realtime.active
            Box(
                Modifier.size(56.dp).clip(CircleShape).background(if (recording) Tw.red600 else Tw.cyan600)
                    .clickable(role = Role.Button) { if (recording) model.stopRealtime(save = true) else onStart() }
                    .semantics { contentDescription = "録音を開始/停止" },
                contentAlignment = Alignment.Center,
            ) { FaIcon(R.drawable.fa_solid_microphone, null, size = 20.dp, tint = Color.White) }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.4.dp)) {
                Text(realtimeModeLabel(modelId, options.liveMode).uppercase(), fontSize = 10.sp, letterSpacing = 1.sp, color = Tw.cyan300.copy(alpha = 0.8f),
                    maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(realtime.status.ifBlank { "Tap to speak" }, fontSize = 14.sp, lineHeight = 20.sp, color = web.twText(Tw.gray200),
                    maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (!phone) Text("マイクをタップして開始/停止。停止するとチャットに保存されます", fontSize = 10.sp, lineHeight = 15.sp,
                    color = web.twText(Tw.gray400))
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.4.dp)) {
                Text("Cancel", fontSize = 10.sp, color = web.twText(Tw.gray300),
                    modifier = Modifier.clip(RoundedCornerShape(4.dp)).background(web.twBg(Tw.gray800)).border(1.dp, web.twBorder(Tw.gray700), RoundedCornerShape(4.dp))
                        .clickable(role = Role.Button) { model.stopRealtime(save = false) }.padding(horizontal = 8.dp, vertical = 4.dp))
                if (studioMode) {
                    DockIconButton(R.drawable.fa_solid_sliders_h, "設定", showLabel = !phone, active = settingsOpen) {
                        settingsOpen = !settingsOpen
                        prefs.edit().putBoolean(DOCK_SETTINGS_OPEN_PREF, settingsOpen).apply()
                    }
                    if (!inStudio) DockIconButton(R.drawable.fa_solid_up_right_from_square, "音声スタジオで拡大表示", showLabel = false, active = false, onClick = onExpand)
                }
            }
        }
        if (studioMode && !inStudio) VoiceTranscript(realtime, dock = true)
        if (!studioMode || settingsOpen) {
            val rule = if (studioMode) web.lineSoft else Color.Transparent
            Box(Modifier.padding(top = 12.dp).fillMaxWidth().drawBehind { drawLine(rule, Offset.Zero, Offset(size.width, 0f), 1.dp.toPx()) }
                .padding(top = if (studioMode) 12.dp else 0.dp)) {
                VoiceSettings(modelId, options, onOptions, studioMode)
            }
        }
    }
}

@Composable
private fun DockIconButton(@androidx.annotation.DrawableRes icon: Int, label: String, showLabel: Boolean, active: Boolean, onClick: () -> Unit) {
    val web = LocalWebPalette.current
    Row(
        Modifier.heightIn(min = 36.dp).widthIn(min = 36.dp).clip(CircleShape)
            .background(if (active) web.theme.rgb(0.14f) else Color.White.copy(alpha = 0.04f))
            .border(1.dp, if (active) web.theme.rgb(0.45f) else web.lineStrong, CircleShape)
            .clickable(role = Role.Button, onClick = onClick).semantics { contentDescription = label }
            .padding(horizontal = 10.4.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.6.dp, Alignment.CenterHorizontally),
    ) {
        FaIcon(icon, null, size = 12.dp, tint = web.text)
        if (showLabel) Text(label, fontSize = 12.sp, color = web.text)
    }
}

/** `#sts-live-transcript` (dock) or `#voice-studio-transcript` (studio): あなた: … / AI: … */
@Composable
private fun VoiceTranscript(realtime: RealtimeState, dock: Boolean) {
    val web = LocalWebPalette.current
    val lines = listOfNotNull(
        realtime.userText.takeIf { it.isNotBlank() }?.let { true to it },
        realtime.assistantText.takeIf { it.isNotBlank() }?.let { false to it },
    )
    if (dock && lines.isEmpty()) return
    val shape = RoundedCornerShape(if (dock) 10.dp else 8.dp)
    Column(
        Modifier.padding(top = if (dock) 10.4.dp else 0.dp).fillMaxWidth().heightIn(min = if (dock) 0.dp else 160.dp, max = if (dock) 104.dp else 360.dp)
            .clip(shape).background(if (dock) Color.Black.copy(alpha = 0.18f) else web.twBg(Tw.gray900, 0.4f))
            .border(1.dp, if (dock) web.lineSoft else web.twBorder(Tw.gray700, 0.5f), shape)
            .verticalScroll(rememberScrollState(), reverseScrolling = true)
            .padding(horizontal = if (dock) 10.4.dp else 12.dp, vertical = if (dock) 8.dp else 12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (lines.isEmpty()) Text("会話の文字起こしがここに表示されます。", fontSize = 10.sp, color = web.twText(Tw.gray500))
        lines.forEach { (user, text) ->
            Text(buildAnnotatedString {
                withStyle(SpanStyle(color = if (user) web.twText(Tw.cyan300) else web.twText(Tw.gray100), fontWeight = FontWeight.Bold)) {
                    append(if (user) "あなた:" else "AI:")
                }
                append(" ")
                withStyle(SpanStyle(color = web.twText(Tw.gray200))) { append(text) }
            }, fontSize = 12.sp, lineHeight = 18.sp)
        }
    }
}

/** `#sts-settings`: Auto Play / Auto Restart / Auto Send / Silence and the provider-specific options. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun VoiceSettings(modelId: String, options: RealtimeOptions, onChange: (RealtimeOptions) -> Unit, dock: Boolean) {
    val web = LocalWebPalette.current
    val size = if (dock) 12.sp else 10.sp
    val transcription = isRealtimeTranscription(modelId)
    val provider = realtimeProvider(modelId)
    val labelColor = web.twText(Tw.gray300)
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp),
            itemVerticalAlignment = Alignment.CenterVertically) {
            if (!transcription) VoiceCheck("Auto Play", options.autoPlay, size) { onChange(options.copy(autoPlay = it)) }
            VoiceCheck("Auto Restart", options.autoRestart, size) { onChange(options.copy(autoRestart = it)) }
            VoiceCheck("Auto Send", options.autoSend, size) { onChange(options.copy(autoSend = it)) }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Silence", fontSize = size, color = labelColor)
                TwInput(options.silenceSeconds, { value -> onChange(options.copy(silenceSeconds = value.filter { c -> c.isDigit() || c == '.' }.take(4))) },
                    "2.5", modifier = Modifier.width(48.dp), fontSize = size, padding = 4.dp, background = Tw.gray800, borderColor = Tw.gray700)
                Text("s", fontSize = size, color = labelColor)
            }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(16.dp), verticalArrangement = Arrangement.spacedBy(9.6.dp),
            itemVerticalAlignment = Alignment.CenterVertically) {
            val voices = realtimeVoices(modelId)
            if (voices.isNotEmpty()) VoiceSelect("Voice", resolvedRealtimeVoice(modelId, options), voices.map { WebOption(it, it) }, size) {
                onChange(options.copy(voice = it))
            }
            if (isOpenAiLive(modelId)) VoiceSelect("Mode", options.liveMode,
                OPENAI_LIVE_MODES.map { WebOption(it.first, it.second) }, size) { onChange(options.copy(liveMode = it)) }
            if (isRealtimeTranslation(modelId) || isOpenAiLiveTranslate(modelId, options)) VoiceSelect("Target Lang", options.targetLanguage,
                REALTIME_TARGET_LANGUAGES.map { WebOption(it.first, it.second) }, size) { onChange(options.copy(targetLanguage = it)) }
            if (modelId == "gemini-3.5-transcribe-live") VoiceSelect("Mode", options.transcriptionMode,
                webOptions("VERBATIM" to "Verbatim", "SMART" to "Smart"), size) { onChange(options.copy(transcriptionMode = it)) }
            if (modelId == "gemini-3.5-transcribe-live" || isGrokLiveTranscribe(modelId)) Row(verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Custom Vocab", fontSize = size, color = labelColor)
                TwInput(options.customVocabulary, { onChange(options.copy(customVocabulary = it.take(4000))) }, "Gemini, Kubernetes, BigQuery",
                    modifier = Modifier.width(176.dp), fontSize = size, padding = 4.dp, background = Tw.gray800, borderColor = Tw.gray700)
            }
            if (!transcription && provider == "openai" && !isRealtimeTranslation(modelId) && !isOpenAiLive(modelId)) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Speed", fontSize = size, color = labelColor)
                Slider(options.speed.coerceIn(0.25f, 1.5f), { onChange(options.copy(speed = (Math.round(it * 20) / 20f))) }, valueRange = 0.25f..1.5f,
                    colors = SliderDefaults.colors(thumbColor = Tw.cyan400, activeTrackColor = Tw.cyan400, inactiveTrackColor = web.twBg(Tw.gray600)),
                    modifier = Modifier.width(120.dp).height(24.dp))
                Text(String.format(java.util.Locale.ROOT, "%.2fx", options.speed), fontSize = size, fontFamily = FontFamily.Monospace, color = web.twText(Tw.gray200))
            }
            if (!transcription && provider == "xai") Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                val rates = GROK_PCM_RATES.map { WebOption(it.toString(), it.toString()) }
                VoiceSelect("Rate In", options.rateIn.toString(), rates, size) { onChange(options.copy(rateIn = it.toInt())) }
                VoiceSelect("Out", options.rateOut.toString(), rates, size) { onChange(options.copy(rateOut = it.toInt())) }
            }
            val levels = realtimeThinkingLevels(modelId)
            if (levels.isNotEmpty()) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Thinking", fontSize = size, color = web.twText(Tw.purple300))
                WebSelect(resolvedRealtimeThinking(modelId, options),
                    webOptions("minimal" to "Min", "low" to "Low", "medium" to "Mid", "high" to "High"),
                    { onChange(options.copy(thinkingLevel = it)) }, fontSize = size, background = web.twBg(Tw.gray800), borderColor = web.twBorder(Tw.gray700),
                    disabledValues = setOf("minimal", "low", "medium", "high") - levels.toSet())
                VoiceCheck("Thoughts", options.includeThoughts, size) { onChange(options.copy(includeThoughts = it)) }
            }
            resolvedRealtimeReasoning(modelId, options)?.let { effort ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Reasoning", fontSize = size, color = web.twText(Tw.purple300))
                    WebSelect(effort,
                        webOptions("minimal" to "Minimal", "low" to "Low", "medium" to "Medium", "high" to "High", "xhigh" to "XHigh"),
                        { onChange(options.copy(reasoningEffort = it)) }, fontSize = size, background = web.twBg(Tw.gray800), borderColor = web.twBorder(Tw.gray700))
                }
            }
            Text(realtimeNote(modelId, options.liveMode), fontSize = size, color = web.twText(Tw.gray500))
        }
    }
}

@Composable
private fun VoiceCheck(label: String, checked: Boolean, size: androidx.compose.ui.unit.TextUnit, onChange: (Boolean) -> Unit) {
    Row(
        Modifier.toggleable(checked, role = Role.Checkbox, onValueChange = onChange),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        WebCheckbox(checked, null, size = 12.dp)
        Text(label, fontSize = size, color = LocalWebPalette.current.twText(Tw.gray300))
    }
}

@Composable
private fun VoiceSelect(label: String, value: String, options: List<WebOption>, size: androidx.compose.ui.unit.TextUnit, onChange: (String) -> Unit) {
    val web = LocalWebPalette.current
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label, fontSize = size, color = web.twText(Tw.gray300))
        WebSelect(value, options, onChange, fontSize = size, background = web.twBg(Tw.gray800), borderColor = web.twBorder(Tw.gray700),
            contentDescription = label)
    }
}

/**
 * `#voice-studio-modal`: the enlarged view with the transcript above the same dock controls. The session
 * keeps running when it is closed.
 */
@Composable
fun RealtimeStudioDialog(
    state: ChatState,
    model: ChatViewModel,
    options: RealtimeOptions,
    onOptions: (RealtimeOptions) -> Unit,
    onDismiss: () -> Unit,
    onStart: () -> Unit = { startRealtimeWith(model, state.model, options) },
) {
    val web = LocalWebPalette.current
    val modelId = if (state.realtime.active) state.realtime.model else state.model
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text(voiceStudioTitle(modelId)) },
        text = {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                VoiceTranscript(state.realtime, dock = false)
                RealtimeVoiceDock(state, model, options, onOptions, onStart = onStart, onExpand = {}, inStudio = true)
                val rule = web.twBorder(Tw.gray700, 0.5f)
                Text("マイクをタップして話し始め / もう一度タップで停止。停止後はチャットへ自動保存されます。", fontSize = 10.sp, lineHeight = 15.sp,
                    color = web.twText(Tw.gray500), textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth().drawBehind { drawLine(rule, Offset.Zero, Offset(size.width, 0f), 1.dp.toPx()) }.padding(top = 8.dp))
            }
        },
        confirmButton = {},
        showFooter = false,
        icon = R.drawable.fa_solid_microphone,
        subtitle = "音声モデルとのリアルタイム会話",
        tone = WebModalTone.Cyan,
        fillHeight = true,
        panelMaxWidth = 760.dp,
    )
}
