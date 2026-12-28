package com.minashin1120.aiplayground.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.ui.unit.dp
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.window.DialogProperties
import com.minashin1120.aiplayground.AppUpdatePhase
import com.minashin1120.aiplayground.AppUpdateUiState

@Composable
fun AppUpdateDialog(
    state: AppUpdateUiState,
    onDismiss: () -> Unit,
    onDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onHide: () -> Unit,
    onRetry: () -> Unit,
    onInstall: () -> Unit,
) {
    val update = state.update ?: return
    val downloading = state.phase == AppUpdatePhase.Downloading
    val installing = state.phase == AppUpdatePhase.Installing
    val progress = downloadFraction(state)
    NoticeAlertDialog(
        // Back or a tap beside the dialog only hides a running download; the top bar brings it back.
        onDismissRequest = { if (downloading) onHide() else onDismiss() },
        // A stray tap beside the dialog must not hide a running install.
        properties = DialogProperties(dismissOnClickOutside = !installing),
        title = {
            Text(
                when (state.phase) {
                    AppUpdatePhase.Downloading -> "Android版をダウンロード中"
                    AppUpdatePhase.Ready -> "更新ファイルの準備ができました"
                    AppUpdatePhase.AwaitingInstallPermission -> "インストール許可が必要です"
                    AppUpdatePhase.Installing -> "Android版を更新しています"
                    AppUpdatePhase.Error -> "Android版を更新できません"
                    AppUpdatePhase.UpToDate -> "Android版は最新です"
                    AppUpdatePhase.PendingEdition -> "組み込みPython版を準備中"
                    else -> if (update.isEditionSwitch) "${update.edition.displayLabel}へ切り替え" else "新しいAndroid版があります"
                }
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("AI Playground ${update.versionName}（${update.edition.displayLabel}）が利用できます。")
                when (state.phase) {
                    AppUpdatePhase.Available -> Text(
                        if (update.isEditionSwitch) "GitHubから${update.edition.displayLabel}のAPKを取得して、現在のデータを保持したまま上書きインストールします。"
                        else "GitHubからAPKを直接取得して、Androidの標準インストーラーで更新します。"
                    )
                    AppUpdatePhase.Downloading -> {
                        Text(formatUpdateProgress(state.downloadedBytes, state.totalBytes))
                        if (progress == null) LinearProgressIndicator(Modifier.fillMaxWidth())
                        else LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
                    }
                    AppUpdatePhase.Ready -> Text("取得したAPKの検証が完了しました。インストールを開始できます。")
                    AppUpdatePhase.AwaitingInstallPermission -> Text("Android設定で「このアプリからのインストール」を許可してください。戻るとインストールを続けます。")
                    AppUpdatePhase.Installing -> Text("Androidの確認画面が表示されます。画面を閉じた場合は、もう一度インストールを選べます。")
                    AppUpdatePhase.Error -> Text(state.errorMessage ?: "通信状態を確認して、もう一度お試しください。")
                    AppUpdatePhase.UpToDate -> Unit
                    AppUpdatePhase.PendingEdition -> Unit
                    AppUpdatePhase.Checking -> Unit
                }
                // Shows what the installed version will change, using the GitHub Release body
                // (the same bullets as the Android release notes) without leaving this dialog.
                update.releaseNotes?.let { notes -> UpdateReleaseNotes(notes) }
            }
        },
        confirmButton = {
            when (state.phase) {
                AppUpdatePhase.Available -> TextButton(onClick = onDownload) { Text("ダウンロード") }
                AppUpdatePhase.Downloading -> TextButton(onClick = onCancelDownload) { Text("キャンセル") }
                AppUpdatePhase.Ready -> TextButton(onClick = onInstall) { Text("インストール") }
                AppUpdatePhase.AwaitingInstallPermission -> TextButton(onClick = onInstall) { Text("設定を開く") }
                AppUpdatePhase.Installing -> Unit
                AppUpdatePhase.Error -> TextButton(onClick = onRetry) { Text("再試行") }
                AppUpdatePhase.UpToDate -> Unit
                AppUpdatePhase.PendingEdition -> Unit
                AppUpdatePhase.Checking -> Unit
            }
        },
        dismissButton = {
            if (!installing) TextButton(onClick = { if (downloading) onHide() else onDismiss() }) {
                Text(if (downloading) "バックグラウンドで続ける" else "後で")
            }
        },
    )
}

/** Bullet list of the update contents, scrollable so a long release body keeps the dialog usable. */
@Composable
private fun UpdateReleaseNotes(markdown: String) {
    val items = remember(markdown) { appChangelogItems(markdown) }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("更新内容", style = MaterialTheme.typography.titleSmall)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 200.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            if (items == null) {
                MarkdownText(markdown)
            } else {
                items.forEach { item ->
                    Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text("・")
                        Box(Modifier.weight(1f)) { MarkdownText(item) }
                    }
                }
            }
        }
    }
}

/** Thin bar over the top edge while the update dialog is hidden (download running or APK ready); tapping it reopens the dialog. */
@Composable
fun AppUpdateProgressBar(state: AppUpdateUiState, onShow: () -> Unit, modifier: Modifier = Modifier) {
    val ready = state.phase == AppUpdatePhase.Ready
    if ((state.phase != AppUpdatePhase.Downloading && !ready) || !state.dialogHidden) return
    val progress = if (ready) 1f else downloadFraction(state)
    Box(
        modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .clickable(onClickLabel = if (ready) "更新のインストールを表示" else "更新の進捗を表示", onClick = onShow)
            .semantics {
                contentDescription = if (ready) "更新ファイルの準備ができました。タップしてインストール"
                else "Android版をダウンロード中 ${formatUpdateProgress(state.downloadedBytes, state.totalBytes)}"
            }
            // Taller transparent touch target around the 3dp bar.
            .height(16.dp),
    ) {
        val barModifier = Modifier.fillMaxWidth().height(3.dp)
        val color = MaterialTheme.colorScheme.primary
        val track = MaterialTheme.colorScheme.primary.copy(alpha = 0.2f)
        if (progress == null) LinearProgressIndicator(barModifier, color = color, trackColor = track)
        else LinearProgressIndicator(progress = { progress }, modifier = barModifier, color = color, trackColor = track)
    }
}

private fun downloadFraction(state: AppUpdateUiState): Float? = state.totalBytes?.takeIf { it > 0L }?.let {
    (state.downloadedBytes.toFloat() / it).coerceIn(0f, 1f)
}

internal fun formatUpdateProgress(downloaded: Long, total: Long?): String {
    if (total == null || total <= 0L) return "${formatBytes(downloaded)}を取得しました。"
    val percent = (downloaded * 100L / total).coerceIn(0L, 100L)
    return "$percent%（${formatBytes(downloaded)} / ${formatBytes(total)}）"
}

private fun formatBytes(bytes: Long): String = when {
    bytes >= 1024L * 1024L -> "%.1f MB".format(bytes / (1024f * 1024f))
    bytes >= 1024L -> "%.1f KB".format(bytes / 1024f)
    else -> "$bytes B"
}
