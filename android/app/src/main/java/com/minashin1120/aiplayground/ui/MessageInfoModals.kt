package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ChatMessage
import com.minashin1120.aiplayground.data.ProcessingTime
import com.minashin1120.aiplayground.data.TokenTotals

/** What the token-detail modal (`#token-detail-modal`) shows for a message or a conversation total. */
internal data class TokenDetail(
    val title: String,
    val total: Int?,
    val tokensIn: Int?,
    val tokensOut: Int?,
    val tokensContent: Int?,
    val tokensThought: Int?,
    val encrypted: Boolean?,
    val cost: com.minashin1120.aiplayground.data.CostEstimate? = null,
    val pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null,
    val cacheRead: Int? = null,
    val cacheWrite: Int? = null,
    val cacheWriteTtls: Map<String, Int> = emptyMap(),
    val context: Int? = null,
)

internal fun ChatMessage.tokenDetail(
    cost: com.minashin1120.aiplayground.data.CostEstimate? = null,
    pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null,
): TokenDetail {
    val total = tokens ?: if (tokensIn != null || tokensOut != null) (tokensIn ?: 0) + (tokensOut ?: 0) else null
    val cache = com.minashin1120.aiplayground.data.cacheUsage(thought)
    return TokenDetail(if (model.isNotBlank()) "$model ($role)" else role, total, tokensIn, tokensOut, tokensContent, tokensThought, encrypted,
        cost = cost, pricing = pricing, cacheRead = cache?.read, cacheWrite = cache?.write, cacheWriteTtls = cache?.ttls ?: emptyMap())
}

internal fun TokenTotals.detail(allBranches: Boolean, cost: com.minashin1120.aiplayground.data.CostEstimate? = null,
                               pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null): TokenDetail = TokenDetail(
    if (allBranches) "Conversation (All branches) (total)" else "Conversation (total)",
    total, tokensIn, tokensOut, tokensContent, tokensThought, null, cost, pricing,
    cacheRead, cacheWrite, cacheWriteTtls, context = context,
)

internal fun formatProcessingDuration(ms: Long): String {
    if (ms < 0) return "-"
    if (ms < 60_000) return String.format(java.util.Locale.US, "%.2f秒", ms / 1000.0)
    val seconds = ms / 1000.0
    val minutes = (seconds / 60).toInt()
    return String.format(java.util.Locale.US, "%d分%.1f秒", minutes, seconds - minutes * 60)
}

private val PROCESSING_PHASE_LABELS = mapOf(
    "send" to "送信〜受付",
    "queue" to "待ち行列",
    "provider" to "初回応答まで",
    "generation" to "生成",
    "receive" to "受信・表示",
)

/** `#processing-time-modal`. */
@Composable
internal fun ProcessingTimeDialog(processing: ProcessingTime, onDismiss: () -> Unit) {
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text("回答処理時間") },
        text = {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                InfoRow("合計", formatProcessingDuration(processing.totalMs))
                processing.firstResponseMs?.let { InfoRow("最初の応答", formatProcessingDuration(it)) }
                if (processing.phases.isNotEmpty()) {
                    Box(Modifier.fillMaxWidth().height(1.dp).background(LocalWebPalette.current.lineSoft))
                    processing.phases.forEach { phase ->
                        InfoRow(PROCESSING_PHASE_LABELS[phase.key] ?: phase.key, formatProcessingDuration(phase.ms))
                    }
                }
                Text(
                    when {
                        processing.source == "client" -> "回答完了時に端末で記録した時間です。詳細な内訳は履歴の再読み込み後に表示されます。"
                        processing.phases.isNotEmpty() -> "記録できた処理区間の内訳です。"
                        else -> "この回答では合計時間だけを記録しています。"
                    },
                    color = LocalWebPalette.current.twText(Tw.gray400), fontSize = 11.sp, lineHeight = 16.sp,
                )
            }
        },
        confirmButton = {},
        showFooter = false,
        icon = R.drawable.fa_solid_clock_rotate_left,
        subtitle = "回答にかかった時間の内訳",
        tone = WebModalTone.Info,
        panelMaxWidth = 440.dp,
    )
}

/** `underline decoration-dotted` for a single-line label. */
internal fun Modifier.dottedUnderline(color: Color): Modifier = drawBehind {
    val y = size.height - 3.dp.toPx()
    drawLine(color, Offset(0f, y), Offset(size.width, y), strokeWidth = 1.dp.toPx(),
        pathEffect = PathEffect.dashPathEffect(floatArrayOf(1.dp.toPx(), 2.dp.toPx())))
}

/** `#total-token-bar`: confirmed totals and the current input estimate, each opening its own details. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun TotalTokenBar(path: TokenTotals, showEstimate: Boolean = false, estimate: @Composable () -> Unit = {},
                          pathCost: com.minashin1120.aiplayground.data.CostEstimate? = null,
                          pricing: com.minashin1120.aiplayground.data.ModelCostEstimator? = null, onDetail: (TokenDetail) -> Unit) {
    val web = LocalWebPalette.current
    if (path.context <= 0 && path.total <= 0 && !showEstimate) return
    val text = if (web.isLight) web.text else Tw.slate200
    Column(
        Modifier.fillMaxWidth().backdropGlassSurface(
            web = web,
            fallbackColor = if (web.isLight) Color.White.copy(alpha = 0.9f) else Color(8, 14, 28).copy(alpha = 0.55f),
            glassTint = if (web.isLight) Color.White.copy(alpha = 0.56f) else Color(8, 14, 28).copy(alpha = 0.44f),
            blurRadius = 18.dp,
            highlightAlpha = if (web.isLight) 0.14f else 0.06f,
            useClipFallback = false,
        ),
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            FaIcon(R.drawable.fa_solid_coins, null, size = 12.dp, tint = web.twText(Tw.amber300))
            Spacer(Modifier.width(8.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                val style = TextStyle(color = text, fontSize = 12.sp, lineHeight = 16.sp, fontFamily = WebFonts.sans)
                Text("Context: ${path.context} tokens", style = style,
                    modifier = Modifier.dottedUnderline(text).clickable(role = Role.Button) { onDetail(path.detail(false, pathCost, pricing)) })
                pathCost?.let { cost -> Text(cost.label() + cost.cacheSavingBadge(), style = style,
                    modifier = Modifier.dottedUnderline(text).clickable(role = Role.Button) { onDetail(path.detail(false, cost, pricing)) }) }
                if (showEstimate) estimate()
            }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(if (web.isLight) Color(15, 23, 42).copy(alpha = 0.10f) else web.lineSoft))
    }
}

/** `#token-detail-modal`. */
@Composable
internal fun TokenDetailDialog(detail: TokenDetail, onDismiss: () -> Unit) {
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text(detail.title) },
        text = {
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            fun value(v: Int?) = v?.toString() ?: "-"
            detail.context?.let { InfoRow("Context", it.toString()) }
            listOf(
                "Total" to value(detail.total), "In" to value(detail.tokensIn), "Out" to value(detail.tokensOut),
                "Content" to value(detail.tokensContent), "Thought" to value(detail.tokensThought),
                "Encryption" to when (detail.encrypted) { null -> "-"; true -> "Encrypted"; false -> "Plain" },
            ).forEach { (label, v) -> InfoRow(label, v) }
            if (detail.cacheRead != null || detail.cacheWrite != null) {
                InfoRow("Cache read", value(detail.cacheRead))
                InfoRow("Cache write", value(detail.cacheWrite))
                val ttls = listOf("5m", "1h", "30m", "12h").mapNotNull { ttl ->
                    detail.cacheWriteTtls[ttl]?.takeIf { it > 0 }?.let { "$ttl: $it" }
                }
                if (ttls.isNotEmpty()) {
                    Text("TTL ${ttls.joinToString(" · ")}", color = LocalWebPalette.current.twText(Tw.slate200),
                        fontSize = 11.sp, fontFamily = WebFonts.sans)
                }
            }
            detail.cost?.let { cost ->
                val jpyContext = androidx.compose.ui.platform.LocalContext.current
                var jpyRate by remember(cost) { mutableStateOf<com.minashin1120.aiplayground.data.JpyExchangeRate?>(null) }
                var jpyLoaded by remember(cost) { mutableStateOf(false) }
                LaunchedEffect(cost) {
                    jpyRate = com.minashin1120.aiplayground.data.JpyExchangeRates.load(jpyContext)
                    jpyLoaded = true
                }
                Text(cost.label(), color = LocalWebPalette.current.twText(Tw.slate200), fontSize = 12.sp)
                Text(
                    when {
                        jpyRate != null -> com.minashin1120.aiplayground.data.jpyCostLabel(cost, jpyRate!!)
                        jpyLoaded -> "日本円換算: 為替レートを取得できませんでした"
                        else -> "日本円換算: 換算中…"
                    },
                    color = LocalWebPalette.current.twText(Tw.slate200), fontSize = 12.sp
                )
                if (cost.priced > 0 && cost.cacheSaving.active) {
                    val web = LocalWebPalette.current
                    val csColor = when {
                        cost.cacheSaving.low > 1e-12 -> web.twText(Tw.emerald300)
                        cost.cacheSaving.high < -1e-12 -> web.twText(Tw.amber300)
                        else -> web.twText(Tw.slate200)
                    }
                    Text(cost.cacheSavingLabel(jpyRate), color = csColor, fontSize = 12.sp)
                }
                Text("集計したAPI呼び出し: ${cost.requests}回", color = LocalWebPalette.current.twText(Tw.slate200), fontSize = 12.sp)
                val breakdownRows = cost.breakdown.rows()
                if (breakdownRows.isNotEmpty()) {
                    val web = LocalWebPalette.current
                    Column(
                        Modifier.fillMaxWidth().padding(top = 4.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        Text("費用の内訳", color = web.twText(Tw.slate200), fontSize = 11.sp, fontWeight = FontWeight.Bold)
                        breakdownRows.forEach { (label, part) ->
                            val partItem = com.minashin1120.aiplayground.data.CostItem(
                                low = part.low, high = part.high, priced = true
                            )
                            val jpyText = jpyRate?.let { com.minashin1120.aiplayground.data.jpyItemLabel(partItem, it) } ?: ""
                            val amountText = if (jpyText.isNotEmpty()) "${partItem.amountText()} ($jpyText)" else partItem.amountText()
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(label, color = web.twText(Tw.slate200), fontSize = 11.sp)
                                Text(amountText, color = web.twText(Tw.slate200), fontSize = 11.sp, fontFamily = WebFonts.mono)
                            }
                        }
                    }
                }
                if (cost.items.isNotEmpty()) {
                    val web = LocalWebPalette.current
                    var expanded by remember(cost) { mutableStateOf(false) }
                    Text("リクエスト内訳（${cost.items.size}件）", color = web.twText(Tw.slate200), fontSize = 12.sp,
                        modifier = Modifier.clickable(role = Role.Button) { expanded = !expanded })
                    if (expanded) {
                        Column(Modifier.fillMaxWidth().heightIn(max = 256.dp).verticalScroll(rememberScrollState())) {
                            cost.items.forEachIndexed { index, item ->
                                if (index > 0) Box(Modifier.fillMaxWidth().height(1.dp).background(web.lineSoft))
                                Column(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                        Text("${index + 1}. ${item.model.ifBlank { "モデル不明" }}",
                                            color = web.twText(Tw.slate200), fontSize = 11.sp, fontFamily = WebFonts.mono)
                                        Text(item.amountText(), color = web.twText(Tw.slate200), fontSize = 11.sp, fontFamily = WebFonts.mono)
                                    }
                                    val parts = listOf(item.tokenText(), item.breakdownInlineText(), item.cacheSavingInlineText(), item.date, item.flagsText(),
                                        jpyRate?.let { com.minashin1120.aiplayground.data.jpyItemLabel(item, it) } ?: "")
                                        .filter { it.isNotEmpty() }
                                    if (parts.isNotEmpty()) Text(parts.joinToString(" · "),
                                        color = web.twText(Tw.gray400), fontSize = 11.sp, fontFamily = WebFonts.mono)
                                }
                            }
                        }
                    }
                }
                Text(com.minashin1120.aiplayground.data.COST_ESTIMATE_NOTE, color = LocalWebPalette.current.twText(Tw.slate200), fontSize = 12.sp)
                Text("公式料金確認日: ${detail.pricing?.checkedAt ?: "取得できませんでした"}", color = LocalWebPalette.current.twText(Tw.slate200), fontSize = 12.sp)
                val uriHandler = androidx.compose.ui.platform.LocalUriHandler.current
                detail.pricing?.sources?.forEach { (provider, url) ->
                    Text("$provider 公式料金", color = Tw.blue400, fontSize = 12.sp,
                        modifier = Modifier.clickable(role = Role.Button) { uriHandler.openUri(url) })
                }
            }
        }
        },
        confirmButton = {},
        showFooter = false,
        icon = R.drawable.fa_solid_coins,
        subtitle = "使用量と費用の内訳",
        tone = WebModalTone.Info,
        panelMaxWidth = 440.dp,
    )
}

/**
 * `#encryption-status-modal`. For an admin with an open chat it adds Web's `#encryption-status-admin-actions`
 * button that decrypts (encrypted message) or re-encrypts (plain message) the whole chat; [busy] shows 処理中....
 */
@Composable
internal fun EncryptionStatusDialog(
    encrypted: Boolean,
    admin: Boolean,
    canToggle: Boolean,
    busy: Boolean,
    onToggle: () -> Unit,
    onSettings: () -> Unit,
    onDismiss: () -> Unit,
) {
    val web = LocalWebPalette.current
    PlaygroundDialog(
        onDismissRequest = onDismiss,
        title = { Text(if (encrypted) "暗号化されています" else "暗号化されていません") },
        text = {
        Column {
        Text(
            when {
                encrypted && admin -> "このメッセージは保存時に暗号化されています。管理者は下のボタンでこのチャット全体を復号化できます。"
                encrypted -> "このメッセージは保存時に暗号化されています。"
                admin -> "このメッセージは暗号化されていません。管理者は下のボタンでこのチャット全体を再暗号化できます。"
                else -> "このメッセージは暗号化されていません。"
            },
            color = web.twText(Tw.gray300), fontSize = 12.sp, lineHeight = 16.sp, modifier = Modifier.padding(top = 12.dp),
        )
        if (canToggle) Column(Modifier.padding(top = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("管理者: このチャット全体のメッセージを変換できます。", color = web.twText(Tw.cyan200).copy(alpha = 0.8f),
                fontSize = 10.sp, lineHeight = 14.sp)
            Box(
                Modifier.fillMaxWidth().clip(RoundedCornerShape(4.dp)).background(if (encrypted) Tw.amber600 else Tw.cyan700)
                    .clickable(enabled = !busy, role = Role.Button, onClick = onToggle).padding(horizontal = 12.dp, vertical = 8.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(if (busy) "処理中..." else if (encrypted) "このチャットを復号化" else "このチャットを再暗号化",
                    color = web.twText(Tw.white), fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Bold)
            }
        }
        }
        },
        confirmButton = { WebButton(onClick = onSettings, variant = WebButtonVariant.Primary) { Text("設定へ") } },
        dismissButton = { WebButton(onClick = onDismiss, variant = WebButtonVariant.Ghost) { Text("閉じる") } },
        icon = R.drawable.fa_solid_lock,
        subtitle = "メッセージの暗号化状態",
        tone = WebModalTone.Info,
        panelMaxWidth = 440.dp,
    )
}

@Composable
private fun InfoRow(label: String, value: String) {
    val web = LocalWebPalette.current
    val color = web.twText(Tw.gray300)
    Row(Modifier.fillMaxWidth()) {
        Text(label, color = color, fontSize = 12.sp, lineHeight = 16.sp, modifier = Modifier.weight(1f))
        Text(value, color = color, fontSize = 12.sp, lineHeight = 16.sp, fontFamily = FontFamily.Monospace)
    }
}
