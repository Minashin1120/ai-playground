package com.minashin1120.aiplayground

import android.content.ClipData
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Build
import android.os.Parcelable
import android.provider.Settings
import android.view.MotionEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.browser.customtabs.CustomTabsIntent
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.lifecycleScope
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.StartupCrashGuard
import com.minashin1120.aiplayground.data.StartupCrashReporter
import com.minashin1120.aiplayground.ui.PlaygroundScreen
import com.minashin1120.aiplayground.ui.StartupCrashRecoveryScreen
import com.minashin1120.aiplayground.ui.shouldPlayStartupAnimation
import kotlinx.coroutines.launch

/** `<activity-alias>` in the manifest: the 「画像を分割」 entry of the system share sheet. */
private const val IMAGE_SPLIT_SHARE_ALIAS = "com.minashin1120.aiplayground.ImageSplitShareActivity"

/** `<activity-alias>` in the manifest: the 「メッセージとしてプレビュー」 entry of the system share sheet. */
private const val TEXT_PREVIEW_SHARE_ALIAS = "com.minashin1120.aiplayground.TextPreviewShareActivity"

/** Browser flows on servers other than the official host return through this scheme (server `_MOBILE_APP_CALLBACK`). */
private const val APP_AUTH_SCHEME = "com.minashin1120.aiplayground.auth"

/**
 * Activity classes that have already had the chance to show the startup intro in this process. A configuration change
 * recreates the activity in the same process and must not replay it; a task restored after the system killed the
 * process starts with an empty set and therefore plays it again.
 */
private val startupAnimationShownActivities = mutableSetOf<String>()

open class MainActivity : ComponentActivity() {
    private val model: ChatViewModel by viewModels()
    private val updateModel: AppUpdateViewModel by viewModels()
    private val changelogModel: AppChangelogViewModel by viewModels()
    private val installerLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        updateModel.installerClosed()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val preflight = StartupCrashGuard.runPreflightChecks(applicationContext, restored = savedInstanceState != null)
        if (preflight.shouldShowRecovery && preflight.pendingReport != null) {
            showCrashRecoveryContent(preflight.pendingReport, savedInstanceState)
            return
        }
        if (preflight.pendingReport != null) {
            // Previous launch crashed, but this launch passed preflight: auto-send crash report in background.
            lifecycleScope.launch { StartupCrashReporter.sendPending(applicationContext) }
        }
        enterMainContent(savedInstanceState)
    }

    private fun showCrashRecoveryContent(report: StartupCrashGuard.CrashReport, savedInstanceState: Bundle?) {
        setContent {
            StartupCrashRecoveryScreen(
                report = report,
                onContinueAnyway = { enterMainContent(savedInstanceState) },
                onExit = { finishAffinity() },
            )
        }
    }

    private fun enterMainContent(savedInstanceState: Bundle?) {
        try {
            StartupCrashGuard.recordStage("main_activity", phase = "start")
            handleBubbleIntent(intent)
            handleAuthIntent(intent)
            handleShareIntent(intent)
            handleUpdateIntent(intent)
            handleSettingsIntent(intent)
            // A fresh launch asks GitHub for a new version. Returning to the app (another app, a picker,
            // a browser sign-in) or a rotation does not, nor does opening a bubble. A restored process
            // has a new ViewModel whose phase is still Checking and no request in flight, so ask again
            // instead of leaving 「確認中…」 on the disabled button.
            if (this !is ChatBubbleActivity && (savedInstanceState == null ||
                    updateModel.state.value.phase == AppUpdatePhase.Checking)) {
                updateModel.check(BuildConfig.VERSION_NAME)
            }
            val startupAnimationKey = javaClass.name
            val playStartupAnimation = shouldPlayStartupAnimation(
                hasSavedState = savedInstanceState != null,
                shownInProcess = startupAnimationKey in startupAnimationShownActivities,
            )
            startupAnimationShownActivities.add(startupAnimationKey)
            StartupCrashGuard.recordStage("set_content", phase = "start")
            setContent {
                val updateState = updateModel.state.collectAsStateWithLifecycle().value
                val changelogState = changelogModel.state.collectAsStateWithLifecycle().value
                PlaygroundScreen(model, appUpdate = updateState,
                    appChangelog = changelogState,
                    playStartupAnimation = playStartupAnimation,
                    onDismissUpdate = updateModel::dismiss,
                    onDownloadUpdate = ::startUpdateDownload,
                    onCancelDownload = updateModel::cancelDownload,
                    onHideUpdate = updateModel::hideDialog,
                    onShowUpdate = updateModel::showDialog,
                    onRetryUpdate = ::startUpdateDownload,
                    onInstallUpdate = ::installUpdate,
                    onCheckForUpdate = {
                        // A kept APK is installed from the dialog; only otherwise ask the server again.
                        if (updateModel.state.value.phase == AppUpdatePhase.Ready) updateModel.showDialog()
                        else updateModel.check(BuildConfig.VERSION_NAME)
                    },
                    onSwitchEdition = { target ->
                        if (updateModel.state.value.phase == AppUpdatePhase.Ready) updateModel.showDialog()
                        else updateModel.switchEdition(BuildConfig.VERSION_NAME, target)
                    },
                    onOpenChangelog = changelogModel::load,
                    onRetryChangelog = changelogModel::load,
                    onOpenBubble = { openBubble() },
                    onWeb = { path ->
                    val safePath = path.takeIf { it.startsWith('/') && !it.startsWith("//") } ?: "/"
                    val url = com.minashin1120.aiplayground.data.ServerOrigin.base + safePath
                    openExternalUrl(url)
                }, onFile = { reference ->
                    model.openFile(reference) { file, mime ->
                        val uri = FileProvider.getUriForFile(this, "$packageName.files", file)
                        val intent = Intent(Intent.ACTION_VIEW).setDataAndType(uri, mime)
                            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        try { startActivity(Intent.createChooser(intent, "添付を開く")) }
                        catch (ignored: Exception) { model.notify("この添付を開けるアプリが見つかりません。") }
                    }
                })
            }
        } catch (error: Throwable) {
            val report = StartupCrashGuard.recordMainContentFailure(error)
            showCrashRecoveryContent(report, savedInstanceState)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        ActivityLog.log("activity.new_intent", "action" to intent.action)
        handleBubbleIntent(intent)
        handleAuthIntent(intent)
        handleShareIntent(intent)
        handleUpdateIntent(intent)
        handleSettingsIntent(intent)
    }

    /**
     * Bot detection counts taps and moves (no positions); ログの収集を強化 records where the screen was
     * tapped (dp) and how long it was pressed, and a touch the system cancelled. Neither sees what was typed.
     */
    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        model.recordBotTouch(ev.actionMasked, ev.eventTime)
        if (ActivityLog.enabled && ev.actionMasked == MotionEvent.ACTION_CANCEL) {
            ActivityLog.log("ui.tap_cancel", "press_ms" to ev.eventTime - ev.downTime)
        }
        if (ActivityLog.enabled && ev.actionMasked == MotionEvent.ACTION_UP) {
            val density = resources.displayMetrics.density.takeIf { it > 0f } ?: 1f
            ActivityLog.log("ui.tap", "x" to (ev.x / density).toInt(), "y" to (ev.y / density).toInt(),
                "press_ms" to ev.eventTime - ev.downTime,
                "screen" to "${(window.decorView.width / density).toInt()}x${(window.decorView.height / density).toInt()}")
        }
        return super.dispatchTouchEvent(ev)
    }

    /** Update / local image notifications open the matching dialog; data stays in the app managers. */
    private fun handleUpdateIntent(intent: Intent?) {
        if (intent == null) return
        if (intent.getBooleanExtra(EXTRA_SHOW_APP_UPDATE, false)) {
            intent.removeExtra(EXTRA_SHOW_APP_UPDATE)
            updateModel.showDialog()
        }
        if (intent.getBooleanExtra(EXTRA_SHOW_ANIME_DENOISE, false)) {
            intent.removeExtra(EXTRA_SHOW_ANIME_DENOISE)
            model.restoreAnimeDenoise()
        }
    }

    /** 「AIで翻訳」 without a model opens the settings at the Android card. */
    private fun handleSettingsIntent(intent: Intent?) {
        val card = intent?.getStringExtra(EXTRA_OPEN_SETTINGS_CARD) ?: return
        intent.removeExtra(EXTRA_OPEN_SETTINGS_CARD)
        model.requestSettings(com.minashin1120.aiplayground.ui.SettingsTab.General.id, card)
    }

    private fun handleBubbleIntent(intent: Intent?) {
        if (intent?.action != Intent.ACTION_VIEW || !intent.hasExtra(EXTRA_BUBBLE_THREAD_ID)) return
        val threadId = intent.getStringExtra(EXTRA_BUBBLE_THREAD_ID)
        intent.removeExtra(EXTRA_BUBBLE_THREAD_ID)
        model.openBubbleTarget(threadId)
    }

    private fun handleAuthIntent(intent: Intent?) {
        val data = intent?.data ?: return
        if (!isAuthCallback(data)) return
        intent?.data = null
        data.getQueryParameter("integrity_ticket")?.let { model.integrityTurnstileComplete(it); return }
        data.getQueryParameter("turnstile_ticket")?.let { model.completeSessionTurnstile(it); return }
        data.getQueryParameter("linked")?.let { model.linkCompleted(it); return }
        when (data.getQueryParameter("error")) {
            // Same messages as the Web settings link flow.
            "google_already_linked" -> { model.notify("この Google アカウントは既に他のユーザーに紐付けられています。"); return }
            "minashin_already_linked" -> { model.notify("この Minashin アカウントは既に他のユーザーに紐付けられています。"); return }
        }
        data.getQueryParameter("code")?.let { model.exchangeNativeCode(it); return }
        data.getQueryParameter("error")?.let { model.notify("外部ログインに失敗しました。($it)") }
    }

    /**
     * The verified App Link of the official server, or the app scheme that other servers use (the manifest
     * can only verify one host). The app scheme is ignored while the official server is active, and a login
     * code is only redeemed with the PKCE verifier of a login this app started.
     */
    private fun isAuthCallback(data: Uri): Boolean {
        val official = com.minashin1120.aiplayground.data.ServerOrigin.DEFAULT
        if (data.scheme == "https") return data.host == official.host && data.path == "/android/auth/callback"
        return data.scheme == APP_AUTH_SCHEME && !com.minashin1120.aiplayground.data.ServerOrigin.isOfficial &&
            (data.path == "/callback" || data.schemeSpecificPart.substringBefore('?') == "/callback")
    }

    /**
     * Handles files and text shared from other apps via the system share sheet (Intent.ACTION_SEND[_MULTIPLE]).
     * Shared text (Intent.EXTRA_TEXT) is appended to the prompt input.
     * The 「画像を分割」 share target (an activity-alias) opens the 画像分割 dialog instead of attaching, and
     * the 「メッセージとしてプレビュー」 target shows the shared text as a message bubble.
     */
    private fun handleShareIntent(intent: Intent?) {
        // Recents restores the original share Intent. Handling it again attaches the same files
        // and text a second time. The in-memory action is cleared after the first handling, but
        // the system keeps the original Intent for the task.
        if (intent == null || intent.isLaunchedFromHistory()) return
        if (intent.component?.className == TEXT_PREVIEW_SHARE_ALIAS) {
            if (intent.action != Intent.ACTION_SEND) return
            logSharedTextShape(intent)
            val text = runCatching { intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString() }.getOrNull().orEmpty()
            intent.action = null
            intent.removeExtra(Intent.EXTRA_STREAM)
            intent.removeExtra(Intent.EXTRA_TEXT)
            // Reopening an earlier preview from Recents after the process ended hands back the share
            // intent without its text: open the app as usual instead of reporting an empty share.
            if (text.isBlank() && intent.isLaunchedFromHistory()) return
            model.openSharedTextPreview(text.trim('\n', '\r'))
            return
        }
        val uris: List<Uri> = when (intent?.action) {
            Intent.ACTION_SEND -> intent.parcelableExtraCompat<Uri>(Intent.EXTRA_STREAM)?.let { listOf(it) } ?: emptyList()
            Intent.ACTION_SEND_MULTIPLE -> intent.parcelableArrayListExtraCompat<Uri>(Intent.EXTRA_STREAM) ?: emptyList()
            else -> emptyList()
        }
        val isSplit = intent?.component?.className == IMAGE_SPLIT_SHARE_ALIAS
        val text = if (intent?.action == Intent.ACTION_SEND && !isSplit) {
            runCatching { intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString() }.getOrNull()?.trim().orEmpty()
        } else ""
        if (uris.isEmpty() && text.isEmpty()) return
        intent?.action = null
        intent?.removeExtra(Intent.EXTRA_STREAM)
        intent?.removeExtra(Intent.EXTRA_TEXT)
        if (text.isNotEmpty()) model.insertSharedText(text)
        if (uris.isEmpty()) return
        if (isSplit) model.openImageSplit(uris) else model.upload(uris)
    }

    /**
     * 操作ログ (ログの収集を強化): the shape of text shared to 「メッセージとしてプレビュー」, so a sender app that
     * drops Markdown and formula delimiters can be told apart. Only types, lengths and counts, never the text.
     */
    private fun logSharedTextShape(intent: Intent) {
        if (!ActivityLog.enabled) return
        runCatching {
            val extras = intent.extras
            val text = intent.getCharSequenceExtra(Intent.EXTRA_TEXT)
            val plain = text?.toString().orEmpty()
            val clip = intent.clipData
            ActivityLog.log("share.text_shape",
                "type" to intent.type,
                "from_history" to intent.isLaunchedFromHistory(),
                "extras" to extras?.keySet()?.sorted().orEmpty(),
                "text_len" to plain.length,
                "text_class" to text?.javaClass?.simpleName,
                "html_len" to intent.getStringExtra(Intent.EXTRA_HTML_TEXT)?.length,
                "clip_items" to clip?.itemCount,
                "clip_types" to clip?.description?.let { d -> (0 until d.mimeTypeCount).map { d.getMimeType(it) } },
                "clip_html_len" to clip?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.htmlText?.length,
                "dollars" to plain.count { it == '$' },
                "tex_parens" to Regex("""\\[(\[]""").findAll(plain).count(),
                "tex_commands" to Regex("""\\[A-Za-z]+""").findAll(plain).count(),
                "heading_lines" to plain.lineSequence().count { it.trimStart().startsWith("#") },
                "bold_marks" to Regex("""\*\*""").findAll(plain).count(),
            )
        }
    }

    private fun Intent.isLaunchedFromHistory(): Boolean =
        flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0

    private fun openBubble() {
        when (createChatBubble(this, model.state.value.selected)) {
            ChatBubbleResult.ANDROID_17_USER_ACTION -> {
                model.notify("Android 17では、ホーム画面でAI Playgroundのアイコンを長押しし、「バブルに追加」を選択してください。")
            }
            ChatBubbleResult.SETTINGS_REQUIRED -> {
                try {
                    startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).apply {
                        putExtra(Settings.EXTRA_APP_PACKAGE, packageName)
                    })
                } catch (ignored: Exception) {
                    model.notify("Androidの通知設定を開けません。設定からAI Playgroundのバブルを許可してください。")
                }
            }
            ChatBubbleResult.POSTED -> Unit
        }
    }

    private fun startUpdateDownload() {
        // Without the foreground service the download still runs while the app stays open.
        if (updateModel.startDownload()) AppUpdateDownloadService.start(this)
    }

    private fun installUpdate() {
        val file = updateModel.state.value.readyFile
        if (file == null || !file.isFile) {
            updateModel.installFailed("更新ファイルが見つかりません。もう一度ダウンロードしてください。")
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !packageManager.canRequestPackageInstalls()) {
            updateModel.awaitInstallPermission()
            try {
                startActivity(Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:$packageName")))
            } catch (ignored: Exception) {
                updateModel.installFailed("Androidのインストール設定を開けません。端末の設定から許可してください。")
            }
            return
        }
        val uri = FileProvider.getUriForFile(this, "$packageName.files", file)
        val intent = Intent(Intent.ACTION_INSTALL_PACKAGE)
            .setDataAndType(uri, "application/vnd.android.package-archive")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        intent.clipData = ClipData.newRawUri("AI Playground update", uri)
        updateModel.markInstalling()
        try {
            installerLauncher.launch(intent)
        } catch (ignored: Exception) {
            updateModel.installFailed("Androidのインストーラーを開けません。端末の設定を確認してください。")
        }
    }

    private fun openExternalUrl(url: String) {
        try { CustomTabsIntent.Builder().build().launchUrl(this, Uri.parse(url)) }
        catch (ignored: Exception) { model.notify("ブラウザーを開けません。ブラウザーをインストールして再試行してください。") }
    }

    override fun onStart() {
        super.onStart()
        model.setForeground(true)
        // The dialog shows a finished or failed download itself once the app is visible again.
        clearAppUpdateResultNotification(this)
        clearAnswerNotification(this)
    }
    override fun onStop() { model.setForeground(false); super.onStop() }
    override fun onResume() {
        super.onResume()
        if (updateModel.state.value.phase == AppUpdatePhase.AwaitingInstallPermission &&
            (Build.VERSION.SDK_INT < Build.VERSION_CODES.O || packageManager.canRequestPackageInstalls())) {
            installUpdate()
        }
    }
}

@Suppress("DEPRECATION")
private inline fun <reified T : Parcelable> Intent.parcelableExtraCompat(name: String): T? =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) getParcelableExtra(name, T::class.java)
    else getParcelableExtra(name)

@Suppress("DEPRECATION")
private inline fun <reified T : Parcelable> Intent.parcelableArrayListExtraCompat(name: String): ArrayList<T>? =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) getParcelableArrayListExtra(name, T::class.java)
    else getParcelableArrayListExtra(name)
