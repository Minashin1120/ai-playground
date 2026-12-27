package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.minashin1120.aiplayground.data.StartupCrashGuard
import com.minashin1120.aiplayground.data.StartupCrashReporter

/**
 * Minimal, dependency-free recovery UI shown when [StartupCrashGuard] detects that the main UI
 * cannot safely start (e.g. ART VerifyError or consecutive startup crashes).
 *
 * Intentionally avoids referencing PlaygroundScreen, PlaygroundConversation, MathSteps, or ViewModel.
 */
@Composable
internal fun StartupCrashRecoveryScreen(
    report: StartupCrashGuard.CrashReport,
    onContinueAnyway: () -> Unit,
    onExit: () -> Unit,
) {
    val dark = isSystemInDarkTheme()
    val scheme = if (dark) darkColorScheme() else lightColorScheme()
    val context = LocalContext.current
    var attempt by remember(report.crashId) { mutableIntStateOf(0) }
    var sending by remember(report.crashId) { mutableStateOf(true) }
    var result by remember(report.crashId) { mutableStateOf<StartupCrashReporter.Result?>(null) }

    LaunchedEffect(report.crashId, attempt) {
        StartupCrashGuard.recordStage("recovery_ui", phase = "start")
        sending = true
        result = StartupCrashReporter.sendPending(context.applicationContext, force = attempt > 0)
        sending = false
    }

    MaterialTheme(colorScheme = scheme) {
        Surface(
            modifier = Modifier.fillMaxSize(),
            color = MaterialTheme.colorScheme.background,
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .safeDrawingPadding()
                    .padding(20.dp),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "起動時のクラッシュを検知しました",
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.error,
                    )
                    Text(
                        text = "アプリが正常に起動できない状態を事前に検知したため、安全な復旧画面を表示しています。原因調査のため、機密情報を含まないクラッシュ情報とログをフィードバックとして自動送信します。",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onBackground,
                    )

                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                text = "フィードバック自動送信の状態",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.SemiBold,
                            )
                            if (sending) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                                    Spacer(Modifier.width(10.dp))
                                    Text(
                                        text = "クラッシュ情報とログを送信しています…",
                                        style = MaterialTheme.typography.bodyMedium,
                                    )
                                }
                            } else {
                                val statusText = when (val r = result) {
                                    is StartupCrashReporter.Result.Sent -> {
                                        val idLabel = if (r.feedbackId.isNotBlank()) "（ID: ${r.feedbackId}）" else ""
                                        "送信が完了しました$idLabel。ログ ${r.logsCount} 件を添付しました。"
                                    }
                                    StartupCrashReporter.Result.SkippedDuplicate,
                                    StartupCrashReporter.Result.NoPending ->
                                        "同じクラッシュ報告はすでに送信済みです。"
                                    StartupCrashReporter.Result.SkippedNoSession ->
                                        "ログイン情報が見つからないため自動送信できませんでした。ログイン済みアカウントがある場合は、ネットワーク確認後に再試行するか、アップデートをご確認ください。"
                                    is StartupCrashReporter.Result.Failed -> {
                                        val codeLabel = r.status?.let { " / HTTP $it" }.orEmpty()
                                        "自動送信に失敗しました（${r.errorClass}$codeLabel）。ネットワーク状態を確認して「ログを再送信」を押してください。"
                                    }
                                    null -> "待機中"
                                }
                                Text(text = statusText, style = MaterialTheme.typography.bodyMedium)
                            }
                        }
                    }

                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Text(
                                text = "検知内容（送信されるサマリー）",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.SemiBold,
                            )
                            Text(
                                text = "バージョン: ${report.appVersion} (${report.versionCode})\n" +
                                    "発生フェーズ: ${report.stage}\n" +
                                    "例外種別: ${report.errorClass}\n" +
                                    (if (report.targetName.isNotBlank()) "検証対象: ${report.targetName}\n" else "") +
                                    "連続起動失敗回数: ${report.consecutiveFailures}",
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                lineHeight = 18.sp,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(
                                        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                                        RoundedCornerShape(8.dp),
                                    )
                                    .padding(10.dp),
                            )
                        }
                    }

                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (!sending && (result is StartupCrashReporter.Result.Failed || result is StartupCrashReporter.Result.SkippedNoSession)) {
                            Button(
                                onClick = { attempt++ },
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text("ログを再送信")
                            }
                        }
                        OutlinedButton(
                            onClick = {
                                StartupCrashGuard.clearConsecutiveFailuresForRetry()
                                onContinueAnyway()
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text("通常起動を試す")
                        }
                        OutlinedButton(
                            onClick = onExit,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text("アプリを終了")
                        }
                    }
                }
            }
        }
    }
}
