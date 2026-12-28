@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import android.Manifest
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.ui.platform.LocalContext
import com.minashin1120.aiplayground.AppUpdatePhase
import com.minashin1120.aiplayground.AppUpdateUiState
import com.minashin1120.aiplayground.BuildConfig
import com.minashin1120.aiplayground.ChatState
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.R
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.AppEdition
import com.minashin1120.aiplayground.data.CacheCategory
import com.minashin1120.aiplayground.data.HistoryCacheMode
import com.minashin1120.aiplayground.data.currentAppEdition
import com.minashin1120.aiplayground.data.formatByteSize
import com.minashin1120.aiplayground.isToolbarNotificationEnabled
import com.minashin1120.aiplayground.isVibrationEnabled
import com.minashin1120.aiplayground.setVibrationEnabled
import com.minashin1120.aiplayground.isBackdropBlurSupported
import com.minashin1120.aiplayground.observeBackdropBlurEnabled
import com.minashin1120.aiplayground.setBackdropBlurEnabled
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.minashin1120.aiplayground.DEFAULT_TRANSLATION_LANGUAGE
import com.minashin1120.aiplayground.loadTranslationSetting
import com.minashin1120.aiplayground.setTranslationLanguage
import com.minashin1120.aiplayground.setTranslationModel
import com.minashin1120.aiplayground.setTranslationCompression
import com.minashin1120.aiplayground.setTranslationOption
import com.minashin1120.aiplayground.setTranslationThinking
import com.minashin1120.aiplayground.TranslationSetting
import com.minashin1120.aiplayground.data.COMPOSER_SELECT_DEFAULTS
import com.minashin1120.aiplayground.data.JpyExchangeRate
import com.minashin1120.aiplayground.data.JpyExchangeRates
import com.minashin1120.aiplayground.data.USAGE_COST_PERIODS
import com.minashin1120.aiplayground.data.jpyCostLabel
import com.minashin1120.aiplayground.data.SelectionTranslator
import com.minashin1120.aiplayground.data.THINKING_LEVELS
import com.minashin1120.aiplayground.data.EFFORT_LEVELS
import com.minashin1120.aiplayground.data.composerRules
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import com.minashin1120.aiplayground.setToolbarNotificationEnabled

/** Android-only cards and the tabs whose native implementation follows in a later release. */
internal class SettingsExtras(
    val appUpdate: AppUpdateUiState,
    val onCheckForUpdate: () -> Unit,
    val onSwitchEdition: (AppEdition) -> Unit = {},
    val onBubble: () -> Unit,
    val onWeb: (String) -> Unit,
    val onNotify: (String) -> Unit,
    val onConfirmCacheClear: (CacheCategory) -> Unit,
)

/** ANDROID_ONLY.md: the "Android" card at the end of the General tab (account, app update, bubble). */
internal fun androidCard(state: ChatState, extras: SettingsExtras): SettingsCardSpec =
    SettingsCardSpec(SettingsTab.General, "android", "Android", "Android アカウント アプリ更新 更新を確認 組み込みPython 標準版 エディション 切り替え バブル ツールバー通知 通知パネル 画像を分割 バイブレーション 振動 背景ぼかし すりガラス フロストガラス backdrop blur 翻訳 AIで翻訳 テキスト選択 共有 画像 圧縮 画像・圧縮詳細設定 翻訳先の言語 Thinking Level Thinking Budget Reasoning Effort") {
        val update = extras.appUpdate
        val edition = currentAppEdition()
        val targetEdition = edition.opposite()
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsFieldLabel("アカウント")
            Text(state.account?.name.orEmpty(), fontSize = 12.sp, color = settingsLabelColor())
            SettingsFieldLabel("アプリ更新", Modifier.padding(top = 4.dp))
            SettingsDesc("現在のバージョン: ${BuildConfig.VERSION_NAME}（${edition.displayLabel}）")
            when (update.phase) {
                AppUpdatePhase.Checking -> SettingsDesc("更新を確認中…")
                AppUpdatePhase.UpToDate -> SettingsDesc("最新のAndroid版（${edition.displayLabel}）を使用しています。")
                AppUpdatePhase.PendingEdition -> SettingsDesc(
                    "新しいバージョン ${update.pendingEditionVersion.orEmpty()} の組み込みPython版を準備中です。しばらくしてから再度確認してください。"
                )
                AppUpdatePhase.Available -> update.update?.let { SettingsDesc("Android版 ${it.versionName}（${it.edition.displayLabel}）が利用できます。") }
                AppUpdatePhase.Downloading -> SettingsDesc("更新ファイルをダウンロード中: ${formatUpdateProgress(update.downloadedBytes, update.totalBytes)}")
                AppUpdatePhase.Ready -> update.update?.let { SettingsDesc("Android版 ${it.versionName}（${it.edition.displayLabel}）の更新ファイルの準備ができています。") }
                AppUpdatePhase.Error -> SettingsDesc(update.errorMessage ?: "更新を確認できませんでした。", color = Tw.red300)
                else -> Unit
            }
            val busy = update.phase in setOf(AppUpdatePhase.Checking, AppUpdatePhase.Downloading,
                AppUpdatePhase.AwaitingInstallPermission, AppUpdatePhase.Installing)
            // A downloaded APK is kept after closing the dialog; this button reopens it instead of checking again.
            val ready = update.phase == AppUpdatePhase.Ready
            SettingsSmallButton(
                when { ready -> "インストールを開く"; update.phase == AppUpdatePhase.Checking -> "確認中…"; else -> "更新を確認" },
                extras.onCheckForUpdate, enabled = !busy, fill = true)
            SettingsSmallButton(
                "${targetEdition.displayLabel}へ切り替える",
                { extras.onSwitchEdition(targetEdition) },
                enabled = !busy && !ready,
                fill = true,
            )
            SettingsDesc(
                if (edition == AppEdition.PYTHON) "端末内にPython実行環境（Pillow / NumPy / Matplotlib / SymPy を含む）を組み込んでいます。アプリサイズを小さくしたい場合は標準版へ切り替えられます。"
                else "サーバー停止時やサーバー不使用モードでも端末内でPythonを実行したい場合は、組み込みPython版へ切り替えられます（データは保持されます）。"
            )
            SettingsFieldLabel("バブル", Modifier.padding(top = 4.dp))
            SettingsSmallButton(
                if (android.os.Build.VERSION.SDK_INT >= com.minashin1120.aiplayground.ANDROID_17_APP_BUBBLE_API) "バブルに追加する方法" else "バブルで開く",
                extras.onBubble, fill = true,
            )
            ToolbarNotificationSetting(extras.onNotify)
            VibrationSetting()
            BackdropBlurSetting()
            TranslationSettingFields(state, extras.onNotify)
        }
    }

/** ANDROID_ONLY.md: the notification-shade toolbar switch (needs the notification permission on Android 13+). */
@Composable
private fun ToolbarNotificationSetting(onNotify: (String) -> Unit) {
    val context = LocalContext.current
    var enabled by remember { mutableStateOf(isToolbarNotificationEnabled(context)) }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted && setToolbarNotificationEnabled(context, true)) enabled = true
        else onNotify("ツールバー通知を使うには通知権限が必要です。")
    }
    SettingsFieldLabel("ツールバー通知", Modifier.padding(top = 4.dp))
    SettingsCheck("通知パネルにツールバーを表示", enabled, { on ->
        if (!on) {
            setToolbarNotificationEnabled(context, false)
            enabled = false
        } else if (setToolbarNotificationEnabled(context, true)) {
            enabled = true
        } else permission.launch(Manifest.permission.POST_NOTIFICATIONS)
    })
    SettingsDesc("通知パネルに常駐する通知から「画像を分割」を開きます。クイック設定の「画像を分割」タイルと同じ機能です。")
}

/** ANDROID_ONLY.md: the vibration switch (send and answer-complete pulses; saved on the device at once). */
@Composable
private fun VibrationSetting() {
    val context = LocalContext.current
    var enabled by remember { mutableStateOf(isVibrationEnabled(context)) }
    SettingsFieldLabel("バイブレーション", Modifier.padding(top = 4.dp))
    SettingsCheck("送信時と回答完了時に振動する", enabled, { on ->
        setVibrationEnabled(context, on)
        enabled = on
    })
    SettingsDesc("オフにすると、メッセージの送信時と回答の完了時に端末を振動させません。")
}

/** ANDROID_ONLY.md: opt-in frosted-glass backdrop blur using RenderNode.setBackdropRenderEffect (SDK 37.2+ only). */
@Composable
private fun BackdropBlurSetting() {
    if (!isBackdropBlurSupported()) return
    val context = LocalContext.current
    val enabled by remember(context) { observeBackdropBlurEnabled(context) }.collectAsStateWithLifecycle()
    SettingsFieldLabel("背景ぼかし（すりガラス効果）", Modifier.padding(top = 4.dp))
    SettingsCheck("背景のぼかし・すりガラス効果を有効にする", enabled, { on ->
        setBackdropBlurEnabled(context, on)
    })
    SettingsDesc("Android 17 QPR2（API 37.2）以降でのみ表示されます。ヘッダー、トークン帯・バナー、プロンプトバーと補助バー、サイドバー、モーダル・ボトムシート、画像・SVG・ファイルビューアー、カメラ操作、通知や操作ボタンなどの背後をすりガラス調にぼかして表示します（既定はオフ）。")
}

/**
 * ANDROID_ONLY.md: model, target language and reasoning options of 「AIで翻訳」 (saved on the device at
 * once). The model is chosen in the same Select Model modal as the chat, limited to text chat models.
 */
@Composable
private fun TranslationSettingFields(state: ChatState, onNotify: (String) -> Unit) {
    val context = LocalContext.current
    var setting by remember { mutableStateOf(loadTranslationSetting(context)) }
    var picking by remember { mutableStateOf(false) }
    var language by remember { mutableStateOf(setting.language) }
    val chatModels = state.account?.models.orEmpty().filter { it.mode == "chat" }
    val current = chatModels.firstOrNull { it.id == setting.model }
    SettingsFieldLabel("AIで翻訳", Modifier.padding(top = 4.dp))
    SettingsDesc("他のアプリで文字を選択してメニューの「AIで翻訳」を選ぶか、共有メニューで文字や画像を「AIで翻訳」に共有すると、開いているアプリの上に翻訳を表示します。画像は写っている文字を翻訳します。")
    SettingsFieldLabel("翻訳に使うモデル")
    SettingsSmallButton(
        when {
            setting.model.isBlank() -> "モデルを選択"
            else -> current?.name ?: setting.modelName.ifBlank { setting.model }
        },
        { picking = true }, icon = R.drawable.fa_solid_robot, fill = true, enabled = chatModels.isNotEmpty(),
    )
    if (setting.model.isNotBlank() && chatModels.isNotEmpty() && current?.selectable != true) {
        SettingsDesc("選択中のモデルは現在使えません。別のモデルを選択してください。", color = Tw.red300)
    }
    SettingsFieldLabel("翻訳先の言語")
    SettingsTextField(language, { value ->
        language = value.take(40)
        setTranslationLanguage(context, language)
        setting = setting.copy(language = language.trim().ifBlank { DEFAULT_TRANSLATION_LANGUAGE })
    }, Modifier.fillMaxWidth(), placeholder = DEFAULT_TRANSLATION_LANGUAGE)
    if (setting.model.isNotBlank()) TranslationReasoningFields(setting) { setting = it }
    // The prompt bar's Compress chip and 画像・圧縮詳細設定 modal, with the translation's own values.
    var compressionOpen by remember { mutableStateOf(false) }
    SettingsFieldLabel("共有した画像の圧縮")
    SettingsCheck("圧縮する", setting.compression.enabled, { on ->
        val next = setting.compression.copy(enabled = on)
        setTranslationCompression(context, next)
        setting = setting.copy(compression = next)
    })
    SettingsSmallButton("画像・圧縮詳細設定", { compressionOpen = true }, icon = R.drawable.fa_solid_compress_alt, fill = true)
    ModalHost(compressionOpen) {
        CompressionModal(setting.compression, "共有した画像のクライアント側圧縮", { compressionOpen = false }, onSave = { next ->
            setTranslationCompression(context, next)
            setting = setting.copy(compression = next)
            onNotify("設定を保存しました")
        })
    }
    ModalHost(picking) {
        val account = state.account
        ModelPicker(
            if (account == null) state else state.copy(account = account.copy(models = chatModels)),
            onDismiss = { picking = false },
            onSelect = { id ->
                val name = chatModels.firstOrNull { it.id == id }?.name.orEmpty()
                setTranslationModel(context, id, name)
                setting = setting.copy(model = id, modelName = name)
                picking = false
            },
            selectedId = setting.model, lockToPromptCache = false,
        )
    }
}

/** Thinking, Thinking Level / Budget and Reasoning Effort of the translation, shown as the composer shows them for the model. */
@Composable
private fun TranslationReasoningFields(setting: TranslationSetting, onChange: (TranslationSetting) -> Unit) {
    val context = LocalContext.current
    val rules = remember(setting.model) { composerRules(setting.model, false) }
    // The values the translation sends: a level or effort the model lacks shows its fallback.
    val sent = SelectionTranslator.requestOptions(setting)
    var budget by remember(setting.model) { mutableStateOf(setting.thinkingBudget) }
    if (rules.thinking.visible) {
        val thinkingKey = if (rules.effortAsThinking) "reasoning_effort" else "thinking_level"
        val thinkingOptions = if (rules.effortAsThinking) EFFORT_LEVELS else THINKING_LEVELS
        val thinkingLabels = if (rules.effortAsThinking) EFFORT_LABELS else THINKING_LABELS
        val levels = thinkingOptions.filter { it in rules.thinkingLevels }
        val thinkingValue = sent.optString(thinkingKey)
        val thinkingChecked = if (rules.effortAsThinking) thinkingValue != "none" else sent.optBoolean("enable_thinking")
        SettingsCheck("Thinking", thinkingChecked, { on ->
            if (rules.effortAsThinking) {
                val next = if (on) levels.firstOrNull { it != "none" } ?: rules.effortFallback else "none"
                setTranslationOption(context, "reasoning_effort", next)
                onChange(setting.copy(reasoningEffort = next))
            } else {
                setTranslationThinking(context, on)
                onChange(setting.copy(thinking = on))
            }
        }, enabled = rules.thinking.forced == null && !rules.thinking.disabled)
        if (levels.isNotEmpty()) {
            SettingsFieldLabel("Thinking Level")
            SettingsSelect(thinkingValue, levels.map { WebOption(it, thinkingLabels.getValue(it)) }, { level ->
                if (rules.effortAsThinking) {
                    setTranslationOption(context, "reasoning_effort", level)
                    onChange(setting.copy(reasoningEffort = level))
                } else {
                    setTranslationOption(context, "thinking_level", level)
                    onChange(setting.copy(thinkingLevel = level))
                }
            })
        }
        if (rules.budgetEnabled) {
            SettingsFieldLabel("Thinking Budget")
            SettingsTextField(budget, { next ->
                if (next.length <= 5 && next.all(Char::isDigit)) {
                    budget = next
                    setTranslationOption(context, "thinking_budget", next)
                    onChange(setting.copy(thinkingBudget = next))
                }
            }, Modifier.fillMaxWidth(), placeholder = COMPOSER_SELECT_DEFAULTS.getValue("thinking_budget"), number = true)
        }
    }
}

private data class UsageModelRow(
    val model: String, val low: Double, val high: Double, val priced: Int, val unpriced: Int, val inferred: Int = 0,
)

private fun usageMoney(value: Double): String =
    if (value > 0 && value < 0.000001) "<\$0.000001" else String.format(java.util.Locale.US, "\$%.6f", value)

private fun usageAmountText(row: UsageModelRow): String = when {
    row.priced == 0 -> "算出不可"
    row.high - row.low > 1e-12 -> "${usageMoney(row.low)}〜${usageMoney(row.high)}"
    else -> usageMoney(row.low)
}

/** Settings > 費用: one estimate across every chat for the selected period (same wording as Web). */
internal fun usageCards(state: ChatState, model: ChatViewModel): List<SettingsCardSpec> = listOf(
    SettingsCardSpec(
        SettingsTab.Usage, "all-chats", "全チャットの費用予想",
        "全チャットの費用予想 1日以内 7日以内 2週間以内 1か月以内 3か月以内 1年間 合計 キャッシュ効果 節約 APIキー別 モデル別 API呼び出し 一部未算入 使用量未取得",
    ) {
        val web = LocalWebPalette.current
        val context = LocalContext.current
        val summary = state.usageCostSummary?.takeIf { it.period == state.usageCostPeriod }
        val cost = summary?.estimate
        var jpyRate by remember(cost) { mutableStateOf<JpyExchangeRate?>(null) }
        LaunchedEffect(cost) {
            if (cost != null && cost.priced > 0) jpyRate = JpyExchangeRates.load(context)
        }
        LaunchedEffect(Unit) {
            if (state.usageCostSummary == null && !state.usageCostBusy) model.loadUsageCostSummary(state.usageCostPeriod)
        }
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsDesc("期間を選ぶと、すべてのチャットで使った有料APIの概算費用をまとめて表示します。回答ごとの保存済みモデルと使用量から計算し、請求額を再現するものではありません。")
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                USAGE_COST_PERIODS.forEach { (id, label) ->
                    val selected = state.usageCostPeriod == id
                    SettingsSmallButton(
                        label, { model.loadUsageCostSummary(id) },
                        fontSize = 10.sp,
                        tone = if (selected) SettingsButtonTone.Blue else SettingsButtonTone.Gray,
                    )
                }
            }
            Column(Modifier.fillMaxWidth().padding(top = 4.dp)) {
                SettingsDesc("合計（USD）")
                Text(
                    when {
                        cost != null -> cost.label("合計").removePrefix("合計: ")
                        state.usageCostBusy -> "集計中…"
                        else -> "-"
                    },
                    fontSize = 18.sp, lineHeight = 26.sp, fontFamily = FontFamily.Monospace,
                    color = if (web.isLight) web.text else Tw.amber200,
                )
                if (cost != null) {
                    Text(
                        when {
                            jpyRate != null -> jpyCostLabel(cost, jpyRate!!)
                            cost.priced == 0 -> "日本円換算: 算出不可"
                            else -> "日本円換算: 換算中…"
                        },
                        fontSize = 11.sp, color = if (web.isLight) web.muted else Tw.gray400,
                    )
                    if (cost.priced > 0 && cost.cacheSaving.active) {
                        val csColor = when {
                            cost.cacheSaving.low > 1e-12 -> web.twText(Tw.emerald300)
                            cost.cacheSaving.high < -1e-12 -> web.twText(Tw.amber300)
                            else -> if (web.isLight) web.muted else Tw.gray400
                        }
                        Text(
                            cost.cacheSavingLabel(jpyRate),
                            fontSize = 11.sp, color = csColor,
                            modifier = Modifier.padding(top = 2.dp),
                        )
                    }
                }
                val parts = buildList {
                    if (summary != null) {
                        add("回答 ${summary.answers}件")
                        add("API呼び出し ${cost?.requests ?: 0}回")
                        if ((cost?.inferred ?: 0) > 0) add("履歴から推定 ${cost!!.inferred}件")
                        if ((cost?.unpriced ?: 0) > 0) add("一部未算入 ${cost!!.unpriced}件")
                        if (summary.unreadable > 0) add("使用量未取得 ${summary.unreadable}件")
                        if (summary.truncated) add("件数が多いため直近分のみ")
                    }
                }
                if (parts.isNotEmpty()) {
                    Text(parts.joinToString(" · "), fontSize = 10.sp, color = if (web.isLight) web.muted else Tw.gray400,
                        modifier = Modifier.padding(top = 4.dp))
                }
                if (state.usageCostBusy && summary != null) {
                    Text("更新中…", fontSize = 10.sp, color = if (web.isLight) web.muted else Tw.gray400)
                }
            }
            val keyRows = cost?.items?.groupBy { it.apiKeyId.ifBlank { "unknown" } }?.map { (_, items) ->
                UsageModelRow(
                    items.firstOrNull()?.apiKeyLabel?.ifBlank { "未記録（キー未設定）" } ?: "未記録（キー未設定）",
                    items.sumOf { it.low }, items.sumOf { it.high },
                    items.count { it.priced }, items.count { !it.priced }, items.count { it.apiKeyInferred },
                )
            }?.sortedByDescending { it.high } ?: emptyList()
            val modelRows = cost?.items?.groupBy { it.model.ifBlank { "モデル不明" } }?.map { (name, items) ->
                UsageModelRow(name, items.sumOf { it.low }, items.sumOf { it.high },
                    items.count { it.priced }, items.count { !it.priced })
            }?.sortedByDescending { it.high } ?: emptyList()
            val categoryRows = cost?.breakdown?.rows()?.map { (label, part) ->
                UsageModelRow(label, part.low, part.high, 1, 0)
            } ?: emptyList()
            listOf("項目別" to categoryRows, "APIキー別" to keyRows, "モデル別" to modelRows).forEach { (heading, rows) ->
                if (rows.isNotEmpty()) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(heading, fontSize = 11.sp, fontWeight = FontWeight.Bold,
                            color = if (web.isLight) web.muted else Tw.gray400)
                        rows.forEach { row ->
                            Column(Modifier.fillMaxWidth().border(1.dp, web.line, RoundedCornerShape(8.dp)).padding(8.dp)) {
                                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Text(row.model, fontSize = 11.sp, fontFamily = FontFamily.Monospace,
                                        color = if (web.isLight) web.text else Tw.gray300, modifier = Modifier.weight(1f))
                                    Text(usageAmountText(row) + if (row.unpriced > 0) "（一部未算入）" else "",
                                        fontSize = 11.sp, fontFamily = FontFamily.Monospace,
                                        color = if (web.isLight) web.text else Tw.gray300)
                                }
                                val detailText = if (heading == "項目別") {
                                    val partItem = com.minashin1120.aiplayground.data.CostItem(
                                        low = row.low, high = row.high, priced = true
                                    )
                                    val jpy = jpyRate?.let { com.minashin1120.aiplayground.data.jpyItemLabel(partItem, it) } ?: ""
                                    jpy.ifEmpty { "費用内訳" }
                                } else {
                                    "API ${row.priced + row.unpriced}回 · 算定 ${row.priced}回" +
                                        (if (row.unpriced > 0) " · 未算入 ${row.unpriced}回" else "") +
                                        if (row.inferred > 0) " · 一部現在の設定から推定" else ""
                                }
                                Text(
                                    detailText,
                                    fontSize = 10.sp, color = if (web.isLight) web.muted else Tw.gray400,
                                )
                            }
                        }
                    }
                }
            }
            SettingsDesc(
                "保存済みの使用量がない古い回答は、会話履歴から入力トークンを推定します。単価未登録・使用量未取得の呼び出しは「一部未算入」として表示し、0円とは扱いません。税・無料枠・個別契約・画像や音声など取得できない課金情報は含みません。",
                color = if (web.isLight) web.muted else Tw.gray500,
            )
            SettingsSmallButton("更新", { model.loadUsageCostSummary(state.usageCostPeriod, force = true) }, fontSize = 10.sp)
        }
    },
)

internal fun dataCards(state: ChatState, model: ChatViewModel, form: SettingsForm, extras: SettingsExtras): List<SettingsCardSpec> = listOf(
    // ANDROID_ONLY.md: the device cache card replaces the Web Service Worker cache card.
    SettingsCardSpec(SettingsTab.Data, "device-cache", "端末キャッシュ", "端末キャッシュ 履歴の保存範囲 表示済み部分のみ 全件同期 モバイルデータ通信 削除 プロンプトキャッシュ 操作ログ ログを削除") {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsDesc("表示済みのチャット履歴とファイルは、Androidのシステムキャッシュとは別の暗号化領域に保存されます。")
            SettingsFieldLabel("履歴の保存範囲")
            SettingsSelect(
                if (state.historyCacheMode == HistoryCacheMode.FULL) "full" else "viewed",
                webOptions("viewed" to "表示済み部分のみ", "full" to "全件同期"),
                { model.saveCacheSettings(if (it == "full") HistoryCacheMode.FULL else HistoryCacheMode.VIEWED, state.cacheMobileDataAllowed) },
            )
            SettingsCheck("モバイルデータ通信でもキャッシュを同期", state.cacheMobileDataAllowed,
                { model.saveCacheSettings(state.historyCacheMode, it) })
            val stats = state.offlineCacheStats
            SettingsDesc("チャット履歴: ${formatByteSize(stats.historyBytes)} / ファイル: ${formatByteSize(stats.fileBytes)}")
            if (state.cacheSyncing) {
                val fraction = if (state.cacheSyncTotal > 0) (state.cacheSyncProgress.toFloat() / state.cacheSyncTotal).coerceIn(0f, 1f) else 0f
                UsageBar(fraction)
                SettingsSmallButton("同期をキャンセル", model::cancelCacheSync, fill = true)
            } else SettingsSmallButton("今すぐ全件同期", model::syncOfflineCache, fill = true)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SettingsSmallButton("履歴を削除", { extras.onConfirmCacheClear(CacheCategory.CHAT_HISTORY) }, Modifier.weight(1f), tone = SettingsButtonTone.Orange)
                SettingsSmallButton("ファイルを削除", { extras.onConfirmCacheClear(CacheCategory.FILES) }, Modifier.weight(1f), tone = SettingsButtonTone.Orange)
            }
            SettingsSmallButton("プロンプトキャッシュを解除", model::clearPromptCache, fill = true, tone = SettingsButtonTone.Orange)
            SettingsDesc("開いているチャットのPromptCacheをオフにし、保存済みのキャッシュを次回から使いません。")
            ActivityLogDeleteBox(extras.onNotify)
        }
    },
    SettingsCardSpec(SettingsTab.Data, "storage", "ストレージ", "ストレージ 更新 アップロード済みファイルの使用量を表示します。") {
        val web = LocalWebPalette.current
        val storage = state.storage
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                when {
                    storage == null -> "読み込み中..."
                    storage.unlimited -> "${storage.usedMb} MB / 無制限"
                    else -> "${storage.usedMb} MB / ${storage.limitMb} MB"
                },
                fontSize = 12.sp, color = if (web.isLight) web.text else Tw.gray300,
            )
            UsageBar(if (storage == null || storage.unlimited || storage.limitBytes <= 0) 0f else (storage.usedBytes.toFloat() / storage.limitBytes).coerceIn(0f, 1f))
            Row(verticalAlignment = Alignment.CenterVertically) {
                SettingsDesc("アップロード済みファイルの使用量を表示します。", Modifier.weight(1f))
                SettingsSmallButton("更新", { model.loadStorageUsage() }, fontSize = 10.sp)
            }
        }
    },
    SettingsCardSpec(SettingsTab.Data, "debug", "デバッグ設定",
        "デバッグ設定 レスポンス速度の計測 プロンプト送信から初回トークンまでの待機時間を計測し、サーバーへ記録します。 デバッグログの拡張送信") {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            SettingsSwitchRow("レスポンス速度の計測", "プロンプト送信から初回トークンまでの待機時間を計測し、サーバーへ記録します。",
                form.latencyMetrics, { form.latencyMetrics = it })
            SettingsSwitchRow("デバッグログの拡張送信", "ブラウザのコンソールログをサーバーへ送信します（トラブルシューティング用）。",
                form.clientDebugLog, { form.clientDebugLog = it }, accent = Tw.amber600)
        }
    },
    SettingsCardSpec(SettingsTab.Data, "developer", "デベロッパー設定",
        "デベロッパー設定 ヘッダーにフィードバックボタンを表示 ヘッダーにフィードバックボタンを追加し、設定のフィードバックタブだけを直接開けるようにします。") {
        SettingsSwitchRow(
            "ヘッダーにフィードバックボタンを表示",
            "ヘッダーにフィードバックボタンを追加し、設定のフィードバックタブだけを直接開けるようにします。",
            form.headerFeedbackButton,
            { form.headerFeedbackButton = it },
            accent = Tw.amber600,
        )
    },
)

internal const val ACTIVITY_LOG_DESCRIPTION = "この端末での操作（画面の操作、通信の結果、エラーなど）を記録し、フィードバック・返信でログの添付を選択した場合に、保存期間内のログを送信します。設定した保存時間を過ぎたログは自動削除します（アプリ・ブラウザーの停止中は次回起動時）。チャットの本文・回答・タイトル、ファイル名・中身、入力欄の文字、認証情報は記録しません。送信済みのログは調査用に保持します。"

/** Web `refreshActivityLogUi`: the switch state and `操作ログ: N件 (x.xMB)`, read again after each change. */
internal class ActivityLogInfo(val enabled: Boolean, val usage: String, val setEnabled: (Boolean) -> Unit, val clear: () -> Unit)

@Composable
internal fun rememberActivityLogInfo(): ActivityLogInfo {
    var enabled by remember { mutableStateOf(ActivityLog.enabled) }
    var revision by remember { mutableIntStateOf(0) }
    var usage by remember { mutableStateOf("操作ログ: 0件 (0.0MB)") }
    LaunchedEffect(enabled, revision) {
        val (count, bytes) = withContext(Dispatchers.IO) { ActivityLog.stats() }
        usage = "操作ログ: ${count}件 (${String.format(java.util.Locale.US, "%.1fMB", bytes / (1024.0 * 1024.0))})"
    }
    return ActivityLogInfo(enabled, usage,
        setEnabled = { value -> ActivityLog.setEnabled(value); enabled = ActivityLog.enabled; revision++ },
        clear = { ActivityLog.clear(); revision++ })
}

/** Web `#clear-activity-log-btn` box in the cache card: the log is data, so clearing the cache keeps it. */
@Composable
private fun ActivityLogDeleteBox(onNotify: (String) -> Unit) {
    val web = LocalWebPalette.current
    val log = rememberActivityLogInfo()
    var confirm by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(4.dp)
    Column(
        Modifier.fillMaxWidth().clip(shape).background(web.twBg(Tw.gray950).copy(alpha = 0.4f))
            .border(1.dp, web.twBorder(Tw.gray700), shape).padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(log.usage, fontSize = 11.sp, fontWeight = FontWeight.Bold, color = if (web.isLight) web.text else Tw.gray200,
                modifier = Modifier.weight(1f))
            SettingsSmallButton("ログを削除", { confirm = true }, tone = SettingsButtonTone.Orange)
        }
        SettingsDesc("「ログの収集を強化」で記録した操作ログを削除します。キャッシュの削除では消えません。")
    }
    if (confirm) BrowserConfirmDialog("操作ログを削除しますか？") { ok ->
        confirm = false
        if (ok) {
            log.clear()
            onNotify("操作ログを削除しました")
        }
    }
}

@Composable
private fun UsageBar(fraction: Float) {
    val web = LocalWebPalette.current
    val shape = RoundedCornerShape(4.dp)
    Box(Modifier.fillMaxWidth().height(8.dp).clip(shape).background(web.twBg(Tw.gray800)).border(1.dp, web.twBorder(Tw.gray700), shape)) {
        Box(Modifier.fillMaxHeight().fillMaxWidth(fraction).background(Tw.blue500.copy(alpha = 0.8f)))
    }
}

internal fun mcpCards(state: ChatState, model: ChatViewModel, extras: SettingsExtras, ops: AccountOps): List<SettingsCardSpec> {
    return listOf(
        SettingsCardSpec(SettingsTab.Mcp, "servers", "外部MCPサーバー連携",
            "外部MCPサーバー連携 MCP（Model Context Protocol）で、チャット中に Gmail や Google Drive などの外部ツールをモデルから利用できるようになります。 Google Workspace 連携（OAuthクライアント情報） 登録済みサーバー 接続テスト ツール一覧",
            titleIcon = R.drawable.fa_solid_plug, titleIconTint = Tw.cyan300) {
            val web = LocalWebPalette.current
            val status = remember { McpStatus() }
            SettingsDesc("MCP（Model Context Protocol）で、チャット中に Gmail や Google Drive などの外部ツールをモデルから利用できるようになります。サーバーごとに「有効」にすると、そのツールがチャットで使えるようになります（変更を伴う操作は実行前に確認されます）。",
                Modifier.padding(bottom = 12.dp))
            // ANDROID_ONLY.md: OAuth client credentials are registered on Web.
            SettingsSubBox(Modifier.padding(bottom = 12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FaIcon(R.drawable.fa_brands_google, null, size = 12.dp, tint = Tw.cyan300)
                    Text("Google Workspace 連携（OAuthクライアント情報）", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Tw.cyan300)
                }
                SettingsDesc("OAuthクライアント情報の登録と、認証が必要なサーバーの認証はWeb版で行います。")
                SettingsSmallButton("WebでMCP秘密設定を開く", { extras.onWeb("/settings") }, fill = true)
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FaIcon(R.drawable.fa_solid_server, null, size = 12.dp, tint = Tw.gray400)
                Text("登録済みサーバー", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = if (web.isLight) web.text else Color.White,
                    modifier = Modifier.weight(1f))
                Text("${state.mcpServers.size}件", fontSize = 10.sp, color = Tw.gray500)
            }
            Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                if (state.mcpServers.isEmpty() && !state.mcpBusy) Text("まだサーバーがありません。上のカスタム追加フォームから登録するか、Google Workspace の認証をしてください。",
                    fontSize = 11.sp, color = Tw.gray600, modifier = Modifier.padding(vertical = 8.dp))
                state.mcpServers.forEach { server -> McpServerRow(server, model, ops, status) }
            }
            val loadingText = if (state.mcpBusy && state.mcpServers.isEmpty()) "読み込み中..." else null
            (loadingText ?: status.message)?.let { Text(it, fontSize = 11.sp, color = if (status.error) Color(0xFFF87171) else Tw.gray400, modifier = Modifier.padding(top = 8.dp)) }
        },
        SettingsCardSpec(SettingsTab.Mcp, "custom", "カスタムMCPサーバーを追加",
            "カスタムMCPサーバーを追加 表示名 MCP URL（Streamable HTTP） 認証方式 認証なし 説明（任意） 接続テストして追加",
            titleIcon = R.drawable.fa_solid_plus_circle, titleIconTint = Tw.emerald400) {
            McpCustomForm(model, ops)
        },
    )
}

/** `#mcp-status-msg` for the whole list. */
@Stable
private class McpStatus {
    var message by mutableStateOf<String?>(null)
    var error by mutableStateOf(false)
    fun set(text: String?, isError: Boolean) { message = text; error = isError }
}

@Composable
private fun McpServerRow(server: com.minashin1120.aiplayground.data.McpServerInfo, model: ChatViewModel, ops: AccountOps, status: McpStatus) {
    val web = LocalWebPalette.current
    var toolsOpen by remember(server.id) { mutableStateOf(false) }
    var tools by remember(server.id) { mutableStateOf<List<com.minashin1120.aiplayground.data.McpTool>?>(null) }
    var toolsError by remember(server.id) { mutableStateOf<String?>(null) }
    var confirmDelete by remember { mutableStateOf(false) }
    SettingsSubBox {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            FaIcon(R.drawable.fa_solid_plug, null, size = 12.dp, tint = if (server.enabled) Tw.cyan300 else Tw.gray600,
                modifier = Modifier.align(Alignment.CenterVertically))
            Text(server.name, fontSize = 12.sp, fontWeight = FontWeight.Bold, color = if (web.isLight) web.text else Color.White,
                modifier = Modifier.align(Alignment.CenterVertically))
            McpBadge(if (server.isPreset) "プリセット" else "カスタム", if (server.isPreset) Tw.blue700.copy(alpha = 0.5f) else Tw.purple700.copy(alpha = 0.5f),
                if (server.isPreset) Tw.blue100 else Tw.purple100, Modifier.align(Alignment.CenterVertically), round = false)
            val (label, kind) = when {
                server.authType == "none" -> "認証不要" to "neutral"
                server.authStatus == "connected" -> "接続済み" to "ok"
                server.authStatus == "expired" -> "期限切れ（再認証）" to "expired"
                server.authStatus == "needs_auth" -> "認証が必要" to "auth"
                else -> "未認証" to "neutral"
            }
            val (bg, fg) = when (kind) {
                "ok" -> Tw.emerald700.copy(alpha = 0.6f) to Tw.emerald100
                "expired" -> Tw.red700.copy(alpha = 0.6f) to Tw.red100
                "auth" -> Tw.amber600.copy(alpha = 0.5f) to Tw.amber100
                else -> web.twBg(Tw.gray700) to Tw.gray300
            }
            McpBadge(label, bg, fg, Modifier.align(Alignment.CenterVertically))
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Spacer(Modifier.weight(1f))
            if (!server.isPreset) SettingsSmallButton("削除", { confirmDelete = true }, tone = SettingsButtonTone.Red, fontSize = 10.sp)
            WebToggle(server.enabled, { enabled ->
                status.set(if (enabled) "有効化しています..." else "無効化しています...", false)
                model.setMcpServerEnabled(server, enabled)
                status.set(if (enabled) "有効にしました。チャットのモデルへツールが公開されます。" else "無効にしました。", false)
            }, contentDescription = if (server.enabled) "無効化" else "有効化")
        }
        if (server.url.isNotBlank()) Text(server.url, fontSize = 10.sp, color = Tw.gray500)
        if (server.description.isNotBlank()) Text(server.description, fontSize = 10.sp, color = Tw.gray500)
        if (server.lastError.isNotBlank()) Text(server.lastError, fontSize = 10.sp, color = Tw.red400)
        if (server.authType == "bearer") Text("Bearer トークン ${if (server.authHasToken) "（保存済み・********）" else "（未設定）"}",
            fontSize = 10.sp, color = if (server.authHasToken) Tw.emerald300 else Tw.amber300)
        if (server.authType == "oauth" && !server.oauthClientRegistered) SettingsDesc("OAuthクライアント情報を保存すると「認証する」が使えます。")
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(if (server.toolCount > 0) "${server.toolCount}ツール" else "ツール未取得", fontSize = 10.sp,
                color = if (server.toolCount > 0) Tw.emerald300 else Tw.gray500)
            SettingsSmallButton("ツール一覧", {
                toolsOpen = true
                tools = null
                toolsError = null
                ops.run("取得に失敗しました") {
                    try { tools = mcpTools(server.id) } catch (e: Exception) {
                        if (e is kotlinx.coroutines.CancellationException) throw e
                        toolsError = serverErrorText(e, "取得に失敗しました")
                    }
                }
            }, fontSize = 10.sp)
            Spacer(Modifier.weight(1f))
            SettingsSmallButton("接続テスト", {
                status.set("接続テスト中...", false)
                ops.run("接続テストに失敗しました") {
                    try {
                        val reply = mcpTest(server.id)
                        val probe = reply.optJSONObject("probe")
                        probe?.optString("message")?.takeIf { it.isNotBlank() }?.let { status.set(it, !probe.optBoolean("ok")) }
                        model.loadMcpServers()
                    } catch (e: Exception) {
                        if (e is kotlinx.coroutines.CancellationException) throw e
                        status.set(serverErrorText(e, "接続テストに失敗しました"), true)
                    }
                }
            }, fontSize = 10.sp, icon = R.drawable.fa_solid_plug)
            Text(when (server.connectionState) {
                "error" -> "エラー"
                "connected" -> "接続OK"
                "needs_auth" -> "認証待ち"
                else -> "未接続"
            }, fontSize = 9.sp, color = Tw.gray600)
        }
        if (toolsOpen) {
            val list = tools
            when {
                toolsError != null -> Text(toolsError.orEmpty(), fontSize = 10.sp, color = Tw.red400)
                list == null -> Text("読み込み中...", fontSize = 10.sp, color = Tw.gray500)
                list.isEmpty() -> Text("ツール一覧がありません。「接続テスト」で取得してください。", fontSize = 10.sp, color = Tw.gray600)
                else -> Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(4.dp)).background(Color.Black.copy(alpha = 0.2f))
                    .border(1.dp, web.twBorder(Tw.gray800), RoundedCornerShape(4.dp)).padding(8.dp)) {
                    list.forEach { tool ->
                        Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Column(Modifier.weight(1f)) {
                                Text(tool.name, fontSize = 11.sp, fontFamily = FontFamily.Monospace, color = Tw.cyan200)
                                if (tool.description.isNotBlank()) Text(tool.description, fontSize = 10.sp, color = Tw.gray500, maxLines = 2,
                                    overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis)
                            }
                            McpBadge(if (tool.readOnly) "読み取り" else "変更",
                                if (tool.readOnly) Tw.emerald800.copy(alpha = 0.4f) else Tw.amber800.copy(alpha = 0.4f),
                                if (tool.readOnly) Tw.emerald200 else Tw.amber200, round = false)
                        }
                    }
                }
            }
        }
    }
    if (confirmDelete) BrowserConfirmDialog("このカスタムMCPサーバーを削除しますか？") { ok ->
        confirmDelete = false
        if (ok) ops.run("削除に失敗しました") {
            try { mcpDelete(server.id); status.set("削除しました。", false); model.loadMcpServers() } catch (e: Exception) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                status.set(serverErrorText(e, "削除に失敗しました"), true)
            }
        }
    }
}

@Composable
private fun McpBadge(text: String, background: Color, color: Color, modifier: Modifier = Modifier, round: Boolean = true) {
    Text(text, fontSize = 9.sp, fontWeight = FontWeight.Bold, color = color,
        modifier = modifier.clip(if (round) CircleShape else RoundedCornerShape(4.dp)).background(background)
            .padding(horizontal = if (round) 8.dp else 6.dp, vertical = 2.dp))
}

/** `カスタムMCPサーバーを追加` (unauthenticated servers only, ANDROID_ONLY.md). */
@Composable
private fun McpCustomForm(model: ChatViewModel, ops: AccountOps) {
    var name by remember { mutableStateOf("") }
    var url by remember { mutableStateOf("") }
    var description by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("") }
    var statusColor by remember { mutableStateOf(Tw.gray400) }
    var busy by remember { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Column { SettingsFieldLabel("表示名"); SettingsTextField(name, { name = it.take(120) }, Modifier.fillMaxWidth(), placeholder = "例: 社内ナレッジMCP") }
        Column { SettingsFieldLabel("MCP URL（Streamable HTTP）"); SettingsTextField(url, { url = it.take(2048) }, Modifier.fillMaxWidth(), placeholder = "https://example.com/mcp") }
        Column {
            SettingsFieldLabel("認証方式")
            SettingsSelect("none", webOptions("none" to "認証なし"), {})
            SettingsDesc("Bearer トークンと OAuth 2.0 のサーバーはWeb版で追加します。", Modifier.padding(top = 4.dp))
        }
        Column { SettingsFieldLabel("説明（任意）"); SettingsTextField(description, { description = it.take(500) }, Modifier.fillMaxWidth(), placeholder = "このサーバーの説明") }
        Row(Modifier.fillMaxWidth().padding(top = 4.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End)) {
            Text(status, fontSize = 10.sp, color = statusColor, modifier = Modifier.weight(1f))
            WebButton(onClick = {
                if (name.isBlank() || url.isBlank()) { status = "表示名とURLは必須です"; statusColor = Color(0xFFF87171) }
                else {
                    busy = true
                    status = "接続テスト中..."; statusColor = Tw.gray400
                    ops.run("追加に失敗しました") {
                        try {
                            val reply = mcpAdd(name.trim(), url.trim(), description.trim())
                            val probe = reply.optJSONObject("probe")
                            status = probe?.optString("message")?.ifBlank { null } ?: "追加しました"
                            statusColor = if (probe?.optBoolean("ok") == true) Color(0xFF34D399) else Color(0xFFFBBF24)
                            name = ""; url = ""; description = ""
                            model.loadMcpServers()
                        } catch (e: Exception) {
                            if (e is kotlinx.coroutines.CancellationException) throw e
                            status = serverErrorText(e, "追加に失敗しました"); statusColor = Color(0xFFF87171)
                        } finally { busy = false }
                    }
                }
            }, variant = WebButtonVariant.Primary, enabled = !busy, radius = 11.dp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp), fontSize = 12.sp) {
                Text("接続テストして追加")
            }
        }
        SettingsDesc("URLはサーバー側で安全性（SSRF対策）を検査します。内部ネットワーク・ループバック等への接続はできません。", color = Tw.gray400)
    }
}
