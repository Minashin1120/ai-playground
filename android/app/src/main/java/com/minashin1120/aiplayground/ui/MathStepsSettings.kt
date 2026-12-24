package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.MathStepsConfig

/** The five gear options, shared by the settings card and the prompt-bar gear modal. */
@Composable
internal fun MathStepsConfigFields(config: MathStepsConfig, onChange: (MathStepsConfig) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Column {
            SettingsCheck("基礎から説明する", config.basics, { onChange(config.copy(basics = it)) }, boxSize = 18.dp)
            SettingsDesc("式を立てる直前に、必要な用語や公式のおさらいをやさしく入れます。引用への追加質問では入りません。", Modifier.padding(start = 28.dp, top = 2.dp))
        }
        Column {
            SettingsFieldLabel("説明の詳しさ", Modifier.padding(bottom = 4.dp))
            SettingsSelect(
                value = config.level,
                options = webOptions(
                    "easy" to "やさしい（ことば中心）",
                    "normal" to "ふつう",
                    "detailed" to "くわしい（式変形も丁寧に）",
                ),
                onSelect = { onChange(config.copy(level = it)) },
            )
        }
        Column {
            SettingsFieldLabel("1ステップの大きさ", Modifier.padding(bottom = 4.dp))
            SettingsSelect(
                value = config.stepSize,
                options = webOptions(
                    "small" to "小さめ（多いステップ）",
                    "normal" to "ふつう",
                    "large" to "大きめ（少ないステップ）",
                ),
                onSelect = { onChange(config.copy(stepSize = it)) },
            )
        }
        Column {
            SettingsFieldLabel("図の使用", Modifier.padding(bottom = 4.dp))
            SettingsSelect(
                value = config.diagrams,
                options = webOptions("auto" to "必要なら使う（おすすめ）", "off" to "使わない"),
                onSelect = { onChange(config.copy(diagrams = it)) },
            )
        }
        Column {
            SettingsCheck("図のアニメーションを使う", config.animation, { onChange(config.copy(animation = it)) }, boxSize = 18.dp)
            SettingsDesc("端末が「視差効果を減らす」設定なら自動で静止します。", Modifier.padding(start = 28.dp, top = 2.dp))
        }
    }
}

/** `#math-steps-modal`: the prompt-bar gear. */
@Composable
internal fun MathStepsSettingsDialog(
    config: MathStepsConfig,
    onDismiss: () -> Unit,
    onSave: (MathStepsConfig) -> Unit,
) {
    var draft by remember { mutableStateOf(config) }
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("数学ステップの設定") },
        text = {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                MathStepsConfigFields(draft, onChange = { draft = it })
            }
        },
        confirmButton = {
            WebButton(onClick = { onSave(draft); onDismiss() }, variant = WebButtonVariant.Primary) { Text("保存") }
        },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("キャンセル") } },
        icon = R.drawable.fa_solid_lightbulb,
        subtitle = "説明の詳しさと進め方を選びます",
        tone = WebModalTone.Info,
        panelMaxWidth = 560.dp,
    )
}

@Composable
internal fun MathStepsGear(onClick: () -> Unit) {
    val web = LocalWebPalette.current
    Box(
        Modifier.size(22.dp).clip(CircleShape)
            .clickable(role = Role.Button, onClick = onClick)
            .semantics { contentDescription = "数学ステップの設定" },
        contentAlignment = Alignment.Center,
    ) {
        FaIcon(R.drawable.fa_solid_cog, null, size = 10.dp,
            tint = if (web.isLight) Color(3, 105, 161) else Color(125, 211, 252))
    }
}

/** Only the sizes and names the server accepts are sent; the gear never writes free text. */
internal fun MathStepsConfig.withAllowedValues(): MathStepsConfig = copy(
    level = level.takeIf { it in MathStepsConfig.LEVELS } ?: "easy",
    stepSize = stepSize.takeIf { it in MathStepsConfig.STEP_SIZES } ?: "normal",
    diagrams = diagrams.takeIf { it in MathStepsConfig.DIAGRAMS } ?: "auto",
)
