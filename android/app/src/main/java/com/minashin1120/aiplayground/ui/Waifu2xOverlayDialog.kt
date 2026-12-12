package com.minashin1120.aiplayground.ui

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.Waifu2xOverlayJobState
import com.minashin1120.aiplayground.data.Waifu2xCatalog
import com.minashin1120.aiplayground.data.Waifu2xOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale

@Composable
internal fun Waifu2xOverlayDialog(
    state: Waifu2xOverlayJobState,
    onOptionsChange: (Waifu2xOptions) -> Unit,
    onStart: (Waifu2xOptions) -> Unit,
    onRunInBackground: () -> Unit,
    onCancelRun: () -> Unit,
    onSave: () -> Unit,
    onShare: () -> Unit,
    onClearCache: () -> Unit,
    onDismiss: () -> Unit,
) {
    val web = LocalWebPalette.current
    var selectedIdx by remember(state.items.size) { mutableIntStateOf(0) }
    val activeItem = state.items.getOrNull(selectedIdx.coerceIn(0, (state.items.size - 1).coerceAtLeast(0)))
    var showOriginal by remember(activeItem?.resultBytes) { mutableStateOf(false) }
    var holdingOriginal by remember { mutableStateOf(false) }
    var showLicense by remember { mutableStateOf(false) }

    val opts = Waifu2xCatalog.normalizeOptions(state.options)
    val hasResult = activeItem?.resultBytes != null && !state.running
    val showingOrig = !hasResult || showOriginal || holdingOriginal
    val displayBytes = if (showingOrig) activeItem?.originalBytes else activeItem?.resultBytes

    var previewBitmap by remember(displayBytes) { mutableStateOf<androidx.compose.ui.graphics.ImageBitmap?>(null) }
    LaunchedEffect(displayBytes) {
        previewBitmap = if (displayBytes != null) {
            withContext(Dispatchers.Default) {
                runCatching { decodeWaifu2xPreviewBitmap(displayBytes, maxSide = 2048) }.getOrNull()
            }
        } else null
    }

    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("Waifu2x (Local)") },
        subtitle = "端末内でローカル高画質化・ノイズ除去（サーバーへ送信されません）",
        icon = R.drawable.fa_solid_wand_magic_sparkles,
        tone = WebModalTone.Info,
        panelMaxWidth = 640.dp,
        fillHeight = true,
        text = {
            Column(
                Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // Option selectors (Arch / Style / Scale / Noise)
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(web.twBg(Tw.gray900, 0.55f))
                        .border(1.dp, Tw.gray700, RoundedCornerShape(8.dp))
                        .padding(10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Waifu2xChipRow(
                        label = "Arch",
                        options = listOf(
                            "swin_unet" to "SwinUNet (高品質)",
                            "cunet" to "CUNet (軽量)",
                            Waifu2xCatalog.ARCH_UP_CONV7 to "UpConv7 (高速)",
                        ),
                        selected = opts.arch,
                        enabled = !state.running,
                        onSelect = { onOptionsChange(Waifu2xCatalog.normalizeOptions(opts.copy(arch = it))) },
                    )
                    Waifu2xChipRow(
                        label = "Style",
                        options = listOf("art" to "イラスト", "art_scan" to "スキャン", "photo" to "写真"),
                        selected = opts.style,
                        enabled = !state.running,
                        disabledValues = when (opts.arch) {
                            "cunet" -> setOf("art_scan", "photo")
                            Waifu2xCatalog.ARCH_UP_CONV7 -> setOf("art_scan")
                            else -> emptySet()
                        },
                        onSelect = { onOptionsChange(Waifu2xCatalog.normalizeOptions(opts.copy(style = it))) },
                    )
                    Waifu2xChipRow(
                        label = "Scale",
                        options = listOf("2" to "2x", "4" to "4x", "1" to "1x"),
                        selected = opts.scale.toString(),
                        enabled = !state.running,
                        disabledValues = when (opts.arch) {
                            "cunet" -> setOf("4")
                            Waifu2xCatalog.ARCH_UP_CONV7 -> setOf("1", "4")
                            else -> emptySet()
                        },
                        onSelect = { onOptionsChange(Waifu2xCatalog.normalizeOptions(opts.copy(scale = it.toInt()))) },
                    )
                    Waifu2xChipRow(
                        label = "Noise",
                        options = listOf("-1" to "なし", "0" to "0", "1" to "1", "2" to "2", "3" to "3"),
                        selected = opts.noise.toString(),
                        enabled = !state.running,
                        disabledValues = if (opts.scale == 1) setOf("-1") else emptySet(),
                        onSelect = { onOptionsChange(Waifu2xCatalog.normalizeOptions(opts.copy(noise = it.toInt()))) },
                    )
                    Waifu2xChipRow(
                        label = "Mode",
                        options = listOf(
                            Waifu2xCatalog.COMPUTE_GPU_MAX to "GPU最大 (Vulkan/NNAPI)",
                            Waifu2xCatalog.COMPUTE_STANDARD to "標準 (CPU)",
                        ),
                        selected = opts.computeMode,
                        enabled = !state.running,
                        disabledValues = if (opts.arch == Waifu2xCatalog.ARCH_UP_CONV7) {
                            setOf(Waifu2xCatalog.COMPUTE_STANDARD)
                        } else {
                            emptySet()
                        },
                        onSelect = { onOptionsChange(Waifu2xCatalog.normalizeOptions(opts.copy(computeMode = it))) },
                    )
                }

                if (state.running) {
                    Column(
                        Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color(0xB30F172A))
                            .border(1.dp, Color(0x4D38BDF8), RoundedCornerShape(8.dp))
                            .padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Row(
                            Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Text(
                                text = state.progressLabel.ifBlank { "処理中..." },
                                fontSize = 12.sp,
                                color = Color(0xFFE0F2FE),
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                text = "バックグラウンド",
                                fontSize = 11.sp,
                                color = Color(0xFF7DD3FC),
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .border(1.dp, Color(0x8038BDF8), RoundedCornerShape(4.dp))
                                    .clickable(role = Role.Button, onClick = onRunInBackground)
                                    .padding(horizontal = 8.dp, vertical = 3.dp),
                            )
                            Text(
                                text = "キャンセル",
                                fontSize = 11.sp,
                                color = Tw.gray300,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(4.dp))
                                    .border(1.dp, Tw.gray600, RoundedCornerShape(4.dp))
                                    .clickable(role = Role.Button, onClick = onCancelRun)
                                    .padding(horizontal = 8.dp, vertical = 3.dp),
                            )
                        }
                        LinearProgressIndicator(
                            progress = { state.progress.coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                            color = Color(0xFF0EA5E9),
                            trackColor = Tw.gray800,
                        )
                    }
                }

                state.error?.let { err ->
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color(0x59450A0A))
                            .border(1.dp, Color(0x66F87171), RoundedCornerShape(8.dp))
                            .padding(12.dp),
                    ) {
                        Text(err, fontSize = 12.sp, color = Color(0xFFFEE2E2))
                    }
                }

                if (state.items.size > 1) {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        state.items.indices.forEach { idx ->
                            val sel = idx == selectedIdx
                            Text(
                                text = "画像 ${idx + 1}",
                                fontSize = 11.sp,
                                color = if (sel) Color.White else Tw.gray300,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(if (sel) Color(0xFF0284C7) else Tw.gray800)
                                    .clickable { selectedIdx = idx }
                                    .padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }
                }

                if (hasResult) {
                    Row(
                        Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(
                            Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(web.twBg(Tw.gray900, 0.8f))
                                .border(1.dp, Tw.gray700, RoundedCornerShape(8.dp))
                                .padding(2.dp),
                        ) {
                            Waifu2xTabPill("処理後", !showingOrig) { showOriginal = false }
                            Waifu2xTabPill("元画像", showingOrig) { showOriginal = true }
                        }
                        Text("画像長押しで元画像と比較", fontSize = 11.sp, color = Tw.gray400)
                    }
                }

                Box(
                    Modifier
                        .fillMaxWidth()
                        .heightIn(min = 180.dp, max = 300.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .background(Tw.gray950)
                        .border(1.dp, Tw.gray700, RoundedCornerShape(8.dp))
                        .pointerInput(hasResult) {
                            if (hasResult) {
                                detectTapGestures(
                                    onPress = {
                                        holdingOriginal = true
                                        tryAwaitRelease()
                                        holdingOriginal = false
                                    },
                                )
                            }
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    val bmp = previewBitmap
                    if (bmp != null) {
                        Image(
                            bitmap = bmp,
                            contentDescription = "Waifu2x プレビュー",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxWidth().heightIn(max = 300.dp),
                        )
                    } else {
                        Text("画像を読み込み中...", fontSize = 12.sp, color = Tw.gray400)
                    }
                    Text(
                        text = if (hasResult) (if (showingOrig) "元画像" else "処理後") else "元画像",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = Color.White,
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(8.dp)
                            .clip(RoundedCornerShape(4.dp))
                            .background(Color(0xB3000000))
                            .padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }

                if (activeItem != null && activeItem.resultBytes != null && activeItem.elapsedMs != null) {
                    val secs = String.format(Locale.US, "%.1f", activeItem.elapsedMs / 1000.0)
                    val backendText = activeItem.backendLabel?.takeIf { it.isNotBlank() }?.let { " • $it" }.orEmpty()
                    Text(
                        text = "${activeItem.inputWidth}×${activeItem.inputHeight} → ${activeItem.width}×${activeItem.height} • ${secs}秒$backendText • ${Waifu2xCatalog.formatSummary(opts)}",
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        color = Tw.gray400,
                    )
                }

                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = if (showLicense) "▼ ライセンスを閉じる" else "▶ waifu2x / nunif (MIT) ライセンス",
                        fontSize = 11.sp,
                        color = Tw.gray400,
                        modifier = Modifier.clickable { showLicense = !showLicense }.padding(vertical = 4.dp),
                    )
                    Text(
                        text = "キャッシュ削除",
                        fontSize = 11.sp,
                        color = Tw.gray300,
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .border(1.dp, Tw.gray600, RoundedCornerShape(4.dp))
                            .clickable(enabled = !state.running, onClick = onClearCache)
                            .padding(horizontal = 8.dp, vertical = 3.dp),
                    )
                }
                if (showLicense) {
                    Text(
                        text = Waifu2xCatalog.LICENSE_TEXT,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        color = Tw.gray300,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(6.dp))
                            .background(Tw.gray950)
                            .border(1.dp, Tw.gray800, RoundedCornerShape(6.dp))
                            .padding(8.dp),
                    )
                }
            }
        },
        confirmButton = {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.hasResults) {
                    WebButton(onClick = onShare, variant = WebButtonVariant.Primary) { Text("共有") }
                } else {
                    WebButton(
                        onClick = { onStart(opts) },
                        variant = WebButtonVariant.Primary,
                        enabled = !state.running && state.items.isNotEmpty(),
                    ) { Text(if (state.running) "処理中..." else "実行") }
                }
            }
        },
        dismissButton = {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.hasResults) {
                    WebButton(onClick = onSave, variant = WebButtonVariant.Gray) { Text("保存") }
                    WebButton(onClick = { onStart(opts) }, variant = WebButtonVariant.Gray) { Text("再実行") }
                }
                WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) {
                    Text(if (state.running) "バックグラウンド" else "閉じる")
                }
            }
        },
    )
}

@Composable
private fun Waifu2xChipRow(
    label: String,
    options: List<Pair<String, String>>,
    selected: String,
    enabled: Boolean,
    disabledValues: Set<String> = emptySet(),
    onSelect: (String) -> Unit,
) {
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(label, fontSize = 11.sp, color = Tw.gray400, modifier = Modifier.width(38.dp))
        Row(
            Modifier.weight(1f),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            options.forEach { (value, text) ->
                val isSelected = selected == value
                val isDisabled = !enabled || value in disabledValues
                Text(
                    text = text,
                    fontSize = 11.sp,
                    color = when {
                        isDisabled -> Tw.gray500
                        isSelected -> Color.White
                        else -> Tw.gray200
                    },
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(if (isSelected && !isDisabled) Color(0xFF0284C7) else Tw.gray800)
                        .border(1.dp, if (isSelected && !isDisabled) Color(0xFF38BDF8) else Tw.gray700, RoundedCornerShape(6.dp))
                        .clickable(enabled = !isDisabled, role = Role.RadioButton) { onSelect(value) }
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                )
            }
        }
    }
}

@Composable
private fun Waifu2xTabPill(text: String, active: Boolean, onClick: () -> Unit) {
    Text(
        text = text,
        fontSize = 12.sp,
        fontWeight = FontWeight.Medium,
        color = if (active) Color.White else Tw.gray400,
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(if (active) Color(0xFF0284C7) else Color.Transparent)
            .clickable(role = Role.Tab, onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 5.dp),
    )
}

private fun decodeWaifu2xPreviewBitmap(
    bytes: ByteArray,
    maxSide: Int,
): androidx.compose.ui.graphics.ImageBitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    val longest = maxOf(bounds.outWidth, bounds.outHeight)
    var sample = 1
    while (longest > 0 && longest / sample > maxSide) {
        sample *= 2
    }
    val opts = BitmapFactory.Options().apply { inSampleSize = sample }
    return BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)?.asImageBitmap()
}
