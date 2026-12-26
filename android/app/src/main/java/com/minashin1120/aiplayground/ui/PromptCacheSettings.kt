package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.PromptCacheConfig
import com.minashin1120.aiplayground.data.promptCacheTtlSpec

private val QUICK_THRESHOLD_PRESETS = listOf(10_000, 20_000, 50_000, 100_000)

/** `#prompt-cache-modal`: PromptCache TTL / Retention and total-token auto-enable settings. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun PromptCacheSettingsDialog(
    modelId: String,
    promptCacheEnabled: Boolean,
    promptCacheSupported: Boolean,
    geminiFreeTier: Boolean,
    currentTtl: String,
    config: PromptCacheConfig,
    onDismiss: () -> Unit,
    onSave: (ttl: String?, config: PromptCacheConfig, configChanged: Boolean) -> Unit,
) {
    val web = LocalWebPalette.current
    val ttlSpec = remember(modelId, geminiFreeTier, promptCacheSupported) {
        if (promptCacheSupported) promptCacheTtlSpec(modelId, geminiFreeTier) else null
    }
    val initialTtl = remember(ttlSpec, currentTtl) {
        if (ttlSpec != null) {
            ttlSpec.options.firstOrNull { it.value == currentTtl }?.value ?: ttlSpec.defaultValue
        } else ""
    }
    var selectedTtl by remember(initialTtl) { mutableStateOf(initialTtl) }
    var autoEnabled by remember(config) { mutableStateOf(config.autoEnableEnabled) }
    var thresholdText by remember(config) { mutableStateOf(config.autoEnableThreshold.toString()) }
    var validationError by remember { mutableStateOf<String?>(null) }

    val sectionHeadingColor = if (web.isLight) Color(15, 118, 110) else Color(94, 234, 212)
    val dividerColor = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.12f) else Color(55, 65, 81)

    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("PromptCache 設定") },
        text = {
            Column(
                Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "キャッシュ保持期間（TTL / Retention）",
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            color = sectionHeadingColor,
                            modifier = Modifier.weight(1f, fill = false),
                        )
                        Text(
                            modelId.ifBlank { "未選択" },
                            fontSize = 11.sp,
                            color = if (web.isLight) Color(92, 103, 121) else Color(156, 163, 175),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(start = 8.dp),
                        )
                    }
                    if (ttlSpec != null && ttlSpec.options.isNotEmpty()) {
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            SettingsFieldLabel("保持期間")
                            SettingsSelect(
                                value = selectedTtl,
                                options = ttlSpec.options.map { WebOption(it.value, it.label) },
                                onSelect = { selectedTtl = it },
                            )
                            SettingsDesc(
                                if (promptCacheEnabled) {
                                    "※ 選択した保持期間は次回の送信から適用されます。"
                                } else {
                                    "※ PromptCache をオンにすると、選択した保持期間が次回の送信から適用されます。"
                                },
                            )
                        }
                    } else {
                        val unavailableText = remember(modelId, promptCacheSupported, geminiFreeTier) {
                            val m = modelId.trim().lowercase()
                            val isGeminiExplicit = (m.startsWith("gemini-3") || m.startsWith("gemini-2.5")) &&
                                !m.startsWith("gemini-4") &&
                                listOf("image", "tts", "transcribe", "live", "audio", "embedding", "nano-banana").none { m.contains(it) }
                            when {
                                !promptCacheSupported -> "現在のモデル（${modelId.ifBlank { "未選択" }}）は PromptCache に対応していません。"
                                isGeminiExplicit && geminiFreeTier -> "Gemini 無料枠では明示的な保持期間（TTL）を選択できません（有料枠にすると選択可能になります）。"
                                else -> "現在のモデル（${modelId.ifBlank { "未選択" }}）は保持期間の個別指定に対応していません（モデルの既定値が適用されます）。"
                            }
                        }
                        val boxShape = RoundedCornerShape(10.dp)
                        Text(
                            unavailableText,
                            fontSize = 12.sp,
                            lineHeight = 18.sp,
                            color = if (web.isLight) Color(92, 103, 121) else Color(156, 163, 175),
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(boxShape)
                                .background(if (web.isLight) Color(15, 23, 42).copy(alpha = 0.04f) else Color(17, 24, 39).copy(alpha = 0.6f))
                                .border(1.dp, dividerColor, boxShape)
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                        )
                    }
                }

                Column(
                    Modifier
                        .fillMaxWidth()
                        .padding(top = 4.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "トータルトークンによる自動有効化",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        color = sectionHeadingColor,
                    )
                    Column {
                        SettingsCheck(
                            label = "トータルトークンがしきい値に達したら自動でオンにする",
                            checked = autoEnabled,
                            onChange = {
                                autoEnabled = it
                                validationError = null
                            },
                            boxSize = 18.dp,
                        )
                        SettingsDesc(
                            "現在のチャットのトータルトークンが指定した値に達すると、対応モデル使用時に PromptCache を自動でオンにします。",
                            Modifier.padding(start = 28.dp, top = 2.dp),
                        )
                    }
                    Column(
                        Modifier.alpha(if (autoEnabled) 1f else 0.6f),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        SettingsFieldLabel("しきい値（tokens）")
                        SettingsTextField(
                            value = thresholdText,
                            onChange = { input ->
                                thresholdText = input.filter { it.isDigit() }.take(8)
                                validationError = null
                            },
                            modifier = Modifier.fillMaxWidth(),
                            placeholder = "10000",
                            number = true,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            QUICK_THRESHOLD_PRESETS.forEach { preset ->
                                SettingsSmallButton(
                                    text = "%,d".format(preset),
                                    onClick = {
                                        thresholdText = preset.toString()
                                        autoEnabled = true
                                        validationError = null
                                    },
                                    fontSize = 11.sp,
                                )
                            }
                        }
                        SettingsDesc("※ 同じチャットで手動で PromptCache をオフにした場合は、そのチャットでは自動有効化しません。")
                    }
                    validationError?.let { err ->
                        Text(err, fontSize = 11.sp, color = Color(248, 113, 113))
                    }
                }
            }
        },
        confirmButton = {
            WebButton(
                onClick = {
                    val trimmed = thresholdText.trim()
                    val parsed = trimmed.toIntOrNull()
                    if (autoEnabled && (parsed == null || parsed < PromptCacheConfig.MIN_AUTO_THRESHOLD)) {
                        validationError = "しきい値は 1 以上の数値で入力してください。"
                        return@WebButton
                    }
                    val nextConfig = PromptCacheConfig(
                        autoEnableEnabled = autoEnabled,
                        autoEnableThreshold = parsed ?: config.autoEnableThreshold,
                    ).normalized()
                    val prevSafe = config.normalized()
                    val changed = prevSafe != nextConfig
                    onSave(if (ttlSpec != null) selectedTtl else null, nextConfig, changed)
                    onDismiss()
                },
                variant = WebButtonVariant.Primary,
            ) { Text("保存") }
        },
        dismissButton = {
            WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") }
        },
        icon = R.drawable.fa_solid_database,
        subtitle = "キャッシュ保持期間と自動有効化を設定",
        tone = WebModalTone.Info,
        panelMaxWidth = 560.dp,
    )
}
