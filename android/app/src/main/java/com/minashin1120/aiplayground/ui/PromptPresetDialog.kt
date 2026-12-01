package com.minashin1120.aiplayground.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.PromptPreset

private const val PROMPT_PRESET_MAX_COUNT = 24
private const val PROMPT_PRESET_NAME_MAX_LEN = 40

/**
 * `#prompt-preset-modal`: Web-parity modal for creating, applying, reordering, editing and deleting
 * prompt presets with button controls.
 */
@Composable
internal fun PromptPresetDialog(
    presets: List<PromptPreset>,
    currentModelName: String,
    resolveModelName: (String) -> String,
    onDismiss: () -> Unit,
    onApply: (String) -> Unit,
    onCreate: (String) -> Unit,
    onUpdate: (id: String, name: String, overwriteSettings: Boolean) -> Unit,
    onMove: (id: String, delta: Int) -> Unit,
    onDelete: (String) -> Unit,
) {
    val web = LocalWebPalette.current
    var newName by remember { mutableStateOf("") }
    var editingId by remember { mutableStateOf<String?>(null) }
    var editName by remember { mutableStateOf("") }
    var editOverwrite by remember { mutableStateOf(false) }
    var confirmingDeleteId by remember { mutableStateOf<String?>(null) }
    var validationError by remember { mutableStateOf<String?>(null) }
    val atLimit = presets.size >= PROMPT_PRESET_MAX_COUNT

    PlaygroundDialog(
        onDismissRequest = onDismiss,
        icon = R.drawable.fa_solid_sliders_h,
        tone = WebModalTone.Info,
        title = { Text("設定プリセットを管理") },
        subtitle = "現在のモデルとオプションを保存・並び替え・編集できます",
        panelMaxWidth = 640.dp,
        text = {
            Column(
                Modifier.fillMaxWidth().verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                val cardShape = RoundedCornerShape(12.dp)
                val cardBg = if (web.isLight) Color(0xFFF8FAFC) else Tw.gray900.copy(alpha = 0.65f)
                val cardBorder = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.10f) else Tw.gray700.copy(alpha = 0.7f)

                Column(
                    Modifier.fillMaxWidth().clip(cardShape).background(cardBg).border(1.dp, cardBorder, cardShape).padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("現在の設定を新しく保存", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = web.text)
                        if (currentModelName.isNotBlank()) {
                            Text(
                                "現在のモデル: $currentModelName",
                                fontSize = 11.sp,
                                color = web.muted,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        TwInput(
                            value = newName,
                            onChange = { newName = it.take(PROMPT_PRESET_NAME_MAX_LEN); validationError = null },
                            placeholder = "プリセット名（例: 検索＋推論）",
                            modifier = Modifier.weight(1f),
                            readOnly = atLimit,
                        )
                        WebButton(
                            onClick = {
                                val trimmed = newName.trim()
                                if (trimmed.isEmpty()) {
                                    validationError = "プリセット名を入力してください"
                                } else {
                                    onCreate(trimmed)
                                    newName = ""
                                    validationError = null
                                }
                            },
                            variant = WebButtonVariant.Primary,
                            enabled = !atLimit,
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 9.dp),
                        ) {
                            FaIcon(R.drawable.fa_solid_plus, null, size = 11.dp, tint = web.textInverse)
                            Text("保存", fontSize = 12.sp)
                        }
                    }
                    if (atLimit) {
                        Text("プリセットは最大${PROMPT_PRESET_MAX_COUNT}件まで保存できます。", fontSize = 11.sp, color = Tw.amber300)
                    }
                }

                Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("保存済みプリセット", fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = web.muted)
                        Text("${presets.size} / $PROMPT_PRESET_MAX_COUNT", fontSize = 11.sp, color = web.muted)
                    }

                    if (presets.isEmpty()) {
                        Box(
                            Modifier.fillMaxWidth().clip(cardShape).background(cardBg)
                                .border(1.dp, cardBorder, cardShape).padding(16.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                "保存されたプリセットはまだありません。上の入力欄から現在の設定を保存できます。",
                                fontSize = 12.sp,
                                color = web.muted,
                            )
                        }
                    } else {
                        presets.forEachIndexed { index, preset ->
                            when {
                                editingId == preset.id -> {
                                    Column(
                                        Modifier.fillMaxWidth().clip(cardShape)
                                            .background(if (web.isLight) Color(0xFFF0F9FF) else Tw.gray900.copy(alpha = 0.85f))
                                            .border(1.dp, Tw.sky500.copy(alpha = 0.55f), cardShape)
                                            .padding(12.dp),
                                        verticalArrangement = Arrangement.spacedBy(10.dp),
                                    ) {
                                        TwInput(
                                            value = editName,
                                            onChange = { editName = it.take(PROMPT_PRESET_NAME_MAX_LEN); validationError = null },
                                            placeholder = "プリセット名",
                                        )
                                        Row(
                                            Modifier.fillMaxWidth().clickable(role = Role.Checkbox) { editOverwrite = !editOverwrite },
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            WebCheckbox(checked = editOverwrite, onCheckedChange = { editOverwrite = it })
                                            Text("現在のモデル・オプションで上書きする", fontSize = 12.sp, color = web.text)
                                        }
                                        Row(
                                            Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                                        ) {
                                            WebButton(
                                                onClick = { editingId = null; validationError = null },
                                                variant = WebButtonVariant.Ghost,
                                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
                                                fontSize = 12.sp,
                                            ) { Text("キャンセル") }
                                            WebButton(
                                                onClick = {
                                                    val trimmed = editName.trim()
                                                    if (trimmed.isEmpty()) {
                                                        validationError = "プリセット名を入力してください"
                                                    } else {
                                                        onUpdate(preset.id, trimmed, editOverwrite)
                                                        editingId = null
                                                        validationError = null
                                                    }
                                                },
                                                variant = WebButtonVariant.Primary,
                                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
                                                fontSize = 12.sp,
                                            ) { Text("保存") }
                                        }
                                    }
                                }
                                confirmingDeleteId == preset.id -> {
                                    Row(
                                        Modifier.fillMaxWidth().clip(cardShape)
                                            .background(if (web.isLight) Tw.red100.copy(alpha = 0.55f) else Tw.red900.copy(alpha = 0.30f))
                                            .border(1.dp, Tw.red500.copy(alpha = 0.45f), cardShape)
                                            .padding(12.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                    ) {
                                        Text(
                                            "「${preset.name}」を削除しますか？",
                                            fontSize = 12.sp,
                                            color = if (web.isLight) Tw.red800 else Tw.red200,
                                            modifier = Modifier.weight(1f).padding(end = 8.dp),
                                        )
                                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                            WebButton(
                                                onClick = { confirmingDeleteId = null },
                                                variant = WebButtonVariant.Ghost,
                                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 7.dp),
                                                fontSize = 12.sp,
                                            ) { Text("キャンセル") }
                                            WebButton(
                                                onClick = {
                                                    onDelete(preset.id)
                                                    confirmingDeleteId = null
                                                },
                                                variant = WebButtonVariant.Danger,
                                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 7.dp),
                                                fontSize = 12.sp,
                                            ) { Text("削除する") }
                                        }
                                    }
                                }
                                else -> {
                                    Column(
                                        Modifier.fillMaxWidth().clip(cardShape).background(cardBg)
                                            .border(1.dp, cardBorder, cardShape).padding(12.dp),
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Column(Modifier.fillMaxWidth()) {
                                            Text(
                                                "⚙ ${preset.name}",
                                                fontSize = 14.sp,
                                                fontWeight = FontWeight.Medium,
                                                color = web.text,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                            )
                                            Text(
                                                resolveModelName(preset.model),
                                                fontSize = 11.sp,
                                                color = web.muted,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                            )
                                        }
                                        Row(
                                            Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.End),
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            PresetApplyPill(onClick = { onApply(preset.id); onDismiss() })
                                            PresetIconButton(
                                                icon = R.drawable.fa_solid_arrow_up,
                                                description = "上へ移動",
                                                enabled = index > 0,
                                                onClick = { onMove(preset.id, -1) },
                                            )
                                            PresetIconButton(
                                                icon = R.drawable.fa_solid_arrow_down,
                                                description = "下へ移動",
                                                enabled = index < presets.lastIndex,
                                                onClick = { onMove(preset.id, 1) },
                                            )
                                            PresetIconButton(
                                                icon = R.drawable.fa_solid_pen,
                                                description = "編集",
                                                enabled = true,
                                                onClick = {
                                                    editingId = preset.id
                                                    editName = preset.name
                                                    editOverwrite = false
                                                    confirmingDeleteId = null
                                                    validationError = null
                                                },
                                            )
                                            PresetIconButton(
                                                icon = R.drawable.fa_solid_trash,
                                                description = "削除",
                                                enabled = true,
                                                danger = true,
                                                onClick = {
                                                    confirmingDeleteId = preset.id
                                                    editingId = null
                                                    validationError = null
                                                },
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                validationError?.let { errorText ->
                    Text(errorText, fontSize = 11.sp, color = Tw.red400)
                }
            }
        },
        confirmButton = {
            WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("閉じる") }
        },
    )
}

@Composable
private fun PresetApplyPill(onClick: () -> Unit) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(8.dp)
    val bg = if (web.isLight) Tw.sky500.copy(alpha = 0.14f) else Tw.sky600.copy(alpha = 0.22f)
    val border = Tw.sky500.copy(alpha = 0.35f)
    val fg = if (web.isLight) Tw.sky700 else Tw.sky300
    Row(
        Modifier.clip(shape).background(bg).border(1.dp, border, shape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        FaIcon(R.drawable.fa_solid_play, null, size = 10.dp, tint = fg)
        Text("適用", fontSize = 12.sp, fontWeight = FontWeight.Medium, color = fg)
    }
}

@Composable
private fun PresetIconButton(
    @DrawableRes icon: Int,
    description: String,
    enabled: Boolean,
    danger: Boolean = false,
    onClick: () -> Unit,
) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(8.dp)
    val bg = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.05f) else Tw.gray800
    val border = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.12f) else Tw.gray700
    val fg = when {
        danger -> if (web.isLight) Tw.red600 else Tw.red300
        else -> web.text
    }
    Box(
        Modifier.size(32.dp).alpha(if (enabled) 1f else 0.4f).clip(shape).background(bg)
            .border(1.dp, border, shape)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .semantics { contentDescription = description },
        contentAlignment = Alignment.Center,
    ) {
        FaIcon(icon, null, size = 12.dp, tint = fg)
    }
}
