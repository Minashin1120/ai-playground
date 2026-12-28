package com.minashin1120.aiplayground.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.ActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.scaleIn
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.animation.core.tween
import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.app.Activity
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalAccessibilityManager
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.core.content.FileProvider
import androidx.core.content.ContextCompat
import com.minashin1120.aiplayground.ANDROID_17_APP_BUBBLE_API
import com.minashin1120.aiplayground.ChatViewModel
import com.minashin1120.aiplayground.AppChangelogUiState
import com.minashin1120.aiplayground.AppUpdateUiState
import com.minashin1120.aiplayground.observeBackdropBlurEnabled
import com.minashin1120.aiplayground.data.isImageReference
import com.minashin1120.aiplayground.data.isIdeogramObjectRemoval
import com.minashin1120.aiplayground.data.isNanoBanana3MaskEnabled
import com.minashin1120.aiplayground.data.IMAGE_SPLIT_MAX_IMAGES
import com.minashin1120.aiplayground.data.ImageSplitOptions
import com.minashin1120.aiplayground.data.ActivityLog
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.StartupCrashGuard
import com.minashin1120.aiplayground.data.AI_SETTING_JUMP_TARGETS

import com.minashin1120.aiplayground.data.PasskeyClient
import com.minashin1120.aiplayground.data.GoogleAuthClient
import com.minashin1120.aiplayground.data.ServerOrigin
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import android.content.Context
import android.content.ContextWrapper

/** Phone layout keeps the history drawer closed until it has settled off-screen. */
internal fun shouldCoverPhoneHistoryUntilClosed(
    starting: Boolean,
    showThreads: Boolean,
    wideLayout: Boolean,
    drawerSettledClosed: Boolean,
): Boolean = starting || (showThreads && !wideLayout && !drawerSettledClosed)

/** Credential Manager needs the hosting Activity, not an arbitrary wrapper Context. */
private fun Context.findActivity(): Activity? {
    var current: Context? = this
    while (current is ContextWrapper) {
        if (current is Activity) return current
        current = current.baseContext
    }
    return current as? Activity
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PlaygroundScreen(
    model: ChatViewModel,
    onWeb: (String) -> Unit,
    onFile: (String) -> Unit,
    appChangelog: AppChangelogUiState = AppChangelogUiState(),
    appUpdate: AppUpdateUiState? = null,
    playStartupAnimation: Boolean = true,
    onDismissUpdate: () -> Unit = {},
    onDownloadUpdate: () -> Unit = {},
    onCancelDownload: () -> Unit = {},
    onHideUpdate: () -> Unit = {},
    onShowUpdate: () -> Unit = {},
    onRetryUpdate: () -> Unit = {},
    onInstallUpdate: () -> Unit = {},
    onCheckForUpdate: () -> Unit = {},
    onSwitchEdition: (com.minashin1120.aiplayground.data.AppEdition) -> Unit = {},
    onOpenChangelog: () -> Unit = {},
    onRetryChangelog: () -> Unit = {},
    onOpenBubble: () -> Unit = {},
) {
    val state by model.state.collectAsStateWithLifecycle()
    val imageSplit by model.imageSplit.collectAsStateWithLifecycle()
    val animeDenoise by model.animeDenoise.collectAsStateWithLifecycle()
    val animeDenoiseMinimized by model.animeDenoiseMinimized.collectAsStateWithLifecycle()
    val animeDenoiseOverrides by model.animeDenoiseOverrides.collectAsStateWithLifecycle()
    val sharedTextPreview by model.sharedTextPreview.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val focusManager = LocalFocusManager.current
    val keyboardController = LocalSoftwareKeyboardController.current
    val backdropBlurEnabled by remember(context) { observeBackdropBlurEnabled(context) }.collectAsStateWithLifecycle()
    val minimalPromptMode = state.preferences?.effectivePromptBarMode == "minimal"
    val gestureNavigation = remember(context) {
        val modeId = context.resources.getIdentifier("config_navBarInteractionMode", "integer", "android")
        modeId != 0 && context.resources.getInteger(modeId) == 2
    }
    val edgeToEdgeMinimal = gestureNavigation && minimalPromptMode
    val contentInsets = if (edgeToEdgeMinimal) {
        WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal)
    } else {
        WindowInsets.safeDrawing
    }
    // Web applies the light theme for a light system setting (theme-light.css) or manual light mode.
    PlaygroundTheme(darkTheme = isSystemInDarkTheme() && state.preferences?.lightModeEnabled != true,
        themeColor = state.preferences?.themeColor, liquidGlass = state.preferences?.liquidGlassEnabled == true) {
        val colors = MaterialTheme.colorScheme
        val reduceMotion = rememberReduceMotion()
        val animationsEnabled = !reduceMotion
        val startupSplashEnabled = playStartupAnimation && !reduceMotion
        // The message preview opens as a separate full-screen dialog window, which would hide the intro.
        // Keep it closed until the intro has finished (or immediately when the intro is disabled).
        var startupSplashFinished by remember(startupSplashEnabled) { mutableStateOf(!startupSplashEnabled) }
        CompositionLocalProvider(
            LocalContentColor provides colors.onBackground,
            LocalReduceMotion provides reduceMotion,
            LocalBackdropBlurEnabled provides backdropBlurEnabled,
            LocalAttachmentDownloader provides model::downloadAttachment,
            LocalImageCacheKey provides model::attachmentImageCacheKey,
            LocalAnimeDenoiseTrigger provides model::openAnimeDenoiseForMessageImage,
            LocalAnimeDenoisedPreviews provides animeDenoiseOverrides,
        ) {
            InAppNoticeProvider(
                progress = state.feedbackProgress,
                progressText = state.feedbackProgressText,
            ) {
            BoxWithConstraints(
                Modifier.fillMaxSize().background(
                    Brush.verticalGradient(listOf(colors.background, colors.surfaceContainerLow))
                )
            ) {
            // Match the Web breakpoint while retaining Android's portrait/landscape semantics.
            val layoutClass = playgroundLayoutClass(maxWidth, maxHeight)
            val wide = layoutClass == PlaygroundLayoutClass.Tablet
            var allowDrawerOpen by remember { mutableStateOf(false) }
            // Do not use rememberDrawerState: its saveable state can restore Open after process death.
            val drawer = remember {
                DrawerState(DrawerValue.Closed) { value ->
                    value == DrawerValue.Closed || allowDrawerOpen
                }
            }
            val scope = rememberCoroutineScope()
            var googleIdentityResult by remember { mutableStateOf<CompletableDeferred<ActivityResult>?>(null) }
            val googleIdentityLauncher = rememberLauncherForActivityResult(
                ActivityResultContracts.StartIntentSenderForResult(),
            ) { result -> googleIdentityResult?.complete(result) }
            // Runs the WebAuthn ceremony the ViewModel requested (sign-in, 2FA or passkey
            // registration) through Android Credential Manager, then hands the result back.
            LaunchedEffect(state.credentialRequest) {
                val request = state.credentialRequest ?: return@LaunchedEffect
                try {
                    val credentialJson = if (request.kind == "register") {
                        PasskeyClient.create(context.findActivity() ?: context, request.publicKeyJson)
                    } else {
                        PasskeyClient.get(context.findActivity() ?: context, request.publicKeyJson)
                    }
                    model.submitCredential(credentialJson)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    model.cancelCredentialRequest("パスキー操作を完了できませんでした。")
                }
            }
            LaunchedEffect(state.googleLoginRequest) {
                if (state.googleLoginRequest == 0L) return@LaunchedEffect
                try {
                    val activity = context.findActivity() ?: error("Googleログインを開始できません。")
                    val credential = GoogleAuthClient.getIdToken(
                        activity,
                        state.googleServerClientId,
                    ) { pendingIntent ->
                        val result = CompletableDeferred<ActivityResult>()
                        googleIdentityResult = result
                        try {
                            googleIdentityLauncher.launch(
                                IntentSenderRequest.Builder(pendingIntent).build(),
                            )
                            val activityResult = result.await()
                            if (activityResult.resultCode != Activity.RESULT_OK) {
                                throw IllegalStateException("Googleログインがキャンセルされました。")
                            }
                            activityResult.data
                        } finally {
                            if (googleIdentityResult === result) googleIdentityResult = null
                        }
                    }
                    model.completeGoogleLogin(credential)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: GoogleAuthClient.AuthException) {
                    model.cancelGoogleLogin(e.message ?: "Googleログインに失敗しました。", e.diagnosticLog)
                } catch (e: Exception) {
                    model.cancelGoogleLogin(e.message ?: "Googleログインに失敗しました。")
                }
            }
            val openDrawer: () -> Unit = {
                allowDrawerOpen = true
                scope.launch { drawer.open() }
            }
            val overlays = remember { PlaygroundOverlays() }
            var composerHeight by remember { mutableIntStateOf(0) }
            var topModelBarHeight by remember { mutableIntStateOf(0) }
            var bubbleAfterNotificationPermission by remember { mutableStateOf(false) }
            // ログの収集を強化: which modals and panels are open (names only).
            val panelStates = listOf(
                "model_picker" to overlays.modelPicker, "thread_settings" to overlays.threadSettings, "attach_menu" to overlays.attachMenu,
                "library" to overlays.libraryOpen, "file_view" to (overlays.viewingFile != null), "skill_editor" to overlays.skillEditorOpen,
                "skill_delete" to (overlays.skillDeleting != null), "project_editor" to overlays.projectEditorOpen,
                "project_delete" to (overlays.projectDeleting != null), "project_move" to (overlays.movingThreadProject != null),
                "project_add_chat" to (overlays.addingChatToProject != null),
                "history" to overlays.historyOpen, "branch" to overlays.branchOpen, "alpha" to overlays.alphaOpen,
                "legal" to (overlays.legalKind != null), "rename" to (overlays.renaming != null), "delete_thread" to (overlays.deleting != null),
                "settings" to overlays.settingsOpen, "settings_feedback_only" to (overlays.settingsOpen && overlays.settingsFeedbackOnly), "compression" to overlays.compressionOpen, "changelog" to overlays.changelogOpen,
                "advanced" to overlays.advancedOpen, "realtime" to overlays.realtimeOpen, "lyria" to overlays.lyriaOpen, "rich_paste" to overlays.richPasteOpen,
                "marker" to (overlays.markerTarget != null), "vision_picker" to overlays.visionPicker, "camera" to overlays.cameraOpen,
            )
            val openPanels = panelStates.filter { it.second }.joinToString(",") { it.first }
            LaunchedEffect(openPanels) { ActivityLog.log("ui.panels", *panelStates.map { it.first to it.second }.toTypedArray()) }
            LaunchedEffect(drawer) { snapshotFlow { drawer.isOpen }.collect { ActivityLog.log("ui.drawer", "open" to it) } }
            val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                if (bubbleAfterNotificationPermission) {
                    bubbleAfterNotificationPermission = false
                    if (granted) onOpenBubble() else model.notify("バブルを使うには通知権限が必要です。")
                }
            }
            val openBubble: () -> Unit = {
                if (Build.VERSION.SDK_INT < ANDROID_17_APP_BUBBLE_API &&
                    Build.VERSION.SDK_INT >= 33 &&
                    ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                    bubbleAfterNotificationPermission = true
                    notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                } else {
                    onOpenBubble()
                }
            }
            val microphone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                if (overlays.awaitingMic) {
                    overlays.awaitingMic = false
                    val startDock = overlays.startDockAfterMic
                    overlays.startDockAfterMic = false
                    if (!granted) model.notify("Realtime音声にはマイクの権限が必要です。")
                    else if (startDock) startRealtimeWith(model, model.state.value.model, overlays.realtimeOptions)
                    else overlays.realtimeOpen = true
                }
            }
            // The composer voice dock and the studio dialog share this start: a missing microphone
            // permission is requested first and remembered by the launcher above.
            val startRealtimeWithPermission: () -> Unit = {
                if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    startRealtimeWith(model, state.model, overlays.realtimeOptions)
                } else {
                    overlays.awaitingMic = true
                    overlays.startDockAfterMic = true
                    microphone.launch(Manifest.permission.RECORD_AUDIO)
                }
            }
            // Batch results and answers finished while the app is away are notified.
            LaunchedEffect(state.account?.id, state.localProfile) {
                if ((state.account != null || state.localProfile) && Build.VERSION.SDK_INT >= 33 &&
                    ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                    notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                }
            }
            val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { model.upload(it) }
            val projectFilePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
                val uuid = state.viewingProject?.uuid
                if (uuid != null && uris.isNotEmpty()) model.uploadProjectFiles(uuid, uris)
            }
            // Web recording mic: record, then transcribe with the STT API or the current LLM.
            val recordPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
                if (granted) model.toggleMicRecording() else model.notify("Microphone access denied or not available.")
            }
            val launchSpeech: () -> Unit = {
                val selected = state.model
                when {
                    // Web `mic-btn` with a voice model starts (or stops) the voice session in the dock.
                    isRealtimeAudioModel(state.account?.models?.firstOrNull { it.id == selected }) -> when {
                        state.realtime.active -> model.stopRealtime(save = true)
                        ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED ->
                            startRealtimeWith(model, selected, overlays.realtimeOptions)
                        else -> { overlays.awaitingMic = true; overlays.startDockAfterMic = true; microphone.launch(Manifest.permission.RECORD_AUDIO) }
                    }
                    ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED ->
                        model.toggleMicRecording()
                    else -> recordPermission.launch(Manifest.permission.RECORD_AUDIO)
                }
            }
            val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickMultipleVisualMedia()) { model.upload(it) }
            val splitPicker = rememberLauncherForActivityResult(
                ActivityResultContracts.PickMultipleVisualMedia(IMAGE_SPLIT_MAX_IMAGES),
            ) { model.openImageSplit(it) }
            val denoisePicker = rememberLauncherForActivityResult(
                ActivityResultContracts.PickVisualMedia(),
            ) { uri -> if (uri != null) model.openAnimeDenoiseForLocalUri(uri) }
            // Android 17 (API 37) can leave the app window without input focus after the system Files
            // picker (DocumentsUI) returns, which then looks like a crash / frozen app (feedback
            // fccc59662437). Start the picker only after the upload sheet's dialog window is gone.
            LaunchedEffect(overlays.pendingAttachmentPicker) {
                val action = overlays.pendingAttachmentPicker ?: return@LaunchedEffect
                withFrameNanos { }
                try {
                    when (action) {
                        AttachmentPicker.Files -> picker.launch(arrayOf("*/*"))
                        AttachmentPicker.Photos -> photoPicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo))
                        AttachmentPicker.Split -> splitPicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        AttachmentPicker.Denoise -> denoisePicker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    }
                    ActivityLog.log("ui.show", "source" to "picker")
                } catch (e: Exception) {
                    Diagnostics.failure("error", e, "phase" to "error")
                    model.notify("ファイル選択を開けませんでした。もう一度お試しください。")
                } finally {
                    if (overlays.pendingAttachmentPicker == action) overlays.pendingAttachmentPicker = null
                }
            }
            // 画像分割 「保存のみ」 before Android 10: MediaStore needs a storage permission there, so the user picks a folder.
            val splitFolderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { tree ->
                val options = overlays.pendingSplitSave
                overlays.pendingSplitSave = null
                if (tree != null && options != null) model.runImageSplit(options, attach = false, tree = tree)
            }
            val saveSplitOnly: (ImageSplitOptions) -> Unit = { options ->
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) model.runImageSplit(options, attach = false)
                else {
                    overlays.pendingSplitSave = options
                    try { splitFolderPicker.launch(null) }
                    catch (ignored: Exception) { overlays.pendingSplitSave = null; model.notify("保存先のフォルダーを選択できません。") }
                }
            }
            val denoiseFolderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { tree ->
                val pending = overlays.pendingDenoiseSave
                overlays.pendingDenoiseSave = false
                if (tree != null && pending) model.saveAnimeDenoiseResult(tree = tree)
            }
            val saveDenoiseOnly: () -> Unit = {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) model.saveAnimeDenoiseResult()
                else {
                    overlays.pendingDenoiseSave = true
                    try { denoiseFolderPicker.launch(null) }
                    catch (ignored: Exception) { overlays.pendingDenoiseSave = false; model.notify("保存先のフォルダーを選択できません。") }
                }
            }
            val maskPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
                if (uri != null) model.uploadImageMask(uri)
            }
            val launchCamera: () -> Unit = { overlays.attachMenu = false; overlays.cameraOpen = true }
            val notices = checkNotNull(LocalInAppNotices.current)
            SideEffect {
                notices.onAction = { kind, value ->
                    if (kind == "feedback" && !value.isNullOrBlank()) model.openFeedback(value)
                }
            }
            val noticeAccessibility = LocalAccessibilityManager.current
            val loader: FileBytesLoader = { reference, thumbnail, limit ->
                model.loadAttachmentBytes(reference, thumbnail, limit)
            }
            val openInApp: (String) -> Unit = { reference ->
                // Web `openImageViewer` steps through every `.chat-image` on screen: reply images, then attachments.
                val gallery = state.messages.flatMap { message ->
                    (if (message.role == "user") emptyList() else markdownImageReferences(message.content)) +
                        message.files.filter { isImageReference(it) }
                }.plus(markdownImageReferences(state.liveContent)).distinct()
                overlays.viewingFile = FileViewRequest(reference, gallery = gallery)
            }
            val openPendingAttachment: (String) -> Unit = { reference ->
                overlays.viewingFile = FileViewRequest(reference,
                    gallery = state.attachments.filter { isImageReference(it.name) || it.mime.startsWith("image/") }.map { it.reference },
                    editAttachment = state.attachments.any { it.reference == reference },
                )
            }
            // Web image viewer "Download": Android asks where to save it (ANDROID_ONLY.md §2).
            var pendingFileDownload by remember { mutableStateOf<String?>(null) }
            val fileSaver = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
                val reference = pendingFileDownload
                pendingFileDownload = null
                if (uri != null && reference != null) scope.launch {
                    runCatching {
                        val (local, _) = model.downloadAttachment(reference)
                        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                            context.contentResolver.openOutputStream(uri)?.use { out -> local.inputStream().use { it.copyTo(out) } }
                            local.delete()
                        }
                    }.onFailure { model.notify("ダウンロードに失敗しました") }
                }
            }
            val viewerClipboard = LocalClipboardManager.current
            val imageActions = ImageViewerActions(
                onDownload = { reference ->
                    pendingFileDownload = reference
                    val preferredName = overlays.viewingFile?.takeIf { it.reference == reference }?.displayName.orEmpty()
                    fileSaver.launch(fileViewerTitle(reference, preferredName))
                },
                onCopyUrl = { reference ->
                    viewerClipboard.setText(androidx.compose.ui.text.AnnotatedString(
                        com.minashin1120.aiplayground.data.ServerOrigin.base + "/files/" + reference.removePrefix("/files/")))
                    model.notify("画像URLをコピーしました")
                },
                onReuse = { reference -> model.reuseImage(reference) },
                onEdit = { reference -> overlays.markerMaskMode = false; overlays.markerTarget = state.attachments.firstOrNull { it.reference == reference } },
                onDenoise = { reference ->
                    val att = state.attachments.firstOrNull { it.reference == reference }
                    if (att != null) model.openAnimeDenoiseForAttachment(att.reference, att.name)
                    else model.openAnimeDenoiseForMessageImage(reference)
                },
                onDelete = { reference -> model.removeAttachment(reference) },
            )
            val sharePdf: () -> Unit = {
                model.exportPdf { file ->
                    try {
                        val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
                        val intent = Intent(Intent.ACTION_SEND).setType("application/pdf")
                            .putExtra(Intent.EXTRA_STREAM, uri)
                            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        context.startActivity(Intent.createChooser(intent, "PDFを共有"))
                    } catch (_: Exception) { model.notify("PDFを共有できません。") }
                }
            }
            // Code-block download: Web saves `code.<ext>`; Android asks where to save it (ANDROID_ONLY.md §2).
            var pendingCodeDownload by remember { mutableStateOf<String?>(null) }
            val codeSaver = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) { uri ->
                val code = pendingCodeDownload
                pendingCodeDownload = null
                if (uri != null && code != null) scope.launch(kotlinx.coroutines.Dispatchers.IO) {
                    runCatching { context.contentResolver.openOutputStream(uri)?.use { it.write(code.toByteArray(Charsets.UTF_8)) } }
                        .onFailure { model.notify("ダウンロードに失敗しました") }
                }
            }
            val codingKey = state.codingTarget?.id
            val codeActions = remember(model, codingKey) {
                MarkdownCodeActions(
                    onDownload = { code, language -> pendingCodeDownload = code; codeSaver.launch(codeDownloadName(language)) },
                    onCodingTarget = { code, language ->
                        val lang = language.ifBlank { "text" }
                        model.selectCodingTarget(com.minashin1120.aiplayground.data.CodingTarget(
                            com.minashin1120.aiplayground.data.codingTargetKey(lang, code), code, lang, ""))
                    },
                    selectedCodingKey = codingKey,
                )
            }
            LaunchedEffect(state.settingsRequest) {
                if (state.settingsRequest > 0L) {
                    state.settingsRequestTab?.let { overlays.settingsTab = it }
                    overlays.settingsCard = state.settingsRequestCard
                    overlays.settingsFeedbackOnly = false
                    overlays.settingsOpen = true
                }
            }
            LaunchedEffect(state.notice) {
                state.notice?.let {
                    val duration = noticeAccessibility?.calculateRecommendedTimeoutMillis(
                        NOTICE_DURATION_MILLIS, containsText = true, containsControls = true,
                    ) ?: NOTICE_DURATION_MILLIS
                    notices.add(it, duration, state.noticeActionKind, state.noticeActionValue)
                    model.dismissNotice()
                }
            }
            val closeDrawer: () -> Unit = { scope.launch { drawer.close() } }
            val showThreads = state.account != null
            LaunchedEffect(state.banned) {
                if (state.banned) {
                    allowDrawerOpen = false
                    overlays.deleting = null
                    overlays.renaming = null
                    overlays.skillDeleting = null
                    overlays.projectEditorOpen = false
                    overlays.projectEditing = null
                    overlays.projectDeleting = null
                    overlays.movingThreadProject = null
                    overlays.addingChatToProject = null
                    overlays.projectLibraryAttachUuid = null
                    overlays.projectFileNoteEditing = null
                    overlays.modelPicker = false
                    overlays.threadSettings = false
                    overlays.attachMenu = false
                    overlays.libraryOpen = false
                    overlays.viewingFile = null
                    overlays.skillEditorOpen = false
                    overlays.historyOpen = false
                    overlays.branchOpen = false
                    overlays.alphaOpen = false
                    overlays.legalKind = null
                    overlays.settingsOpen = false
                    overlays.changelogOpen = false
                    overlays.advancedOpen = false
                    overlays.realtimeOpen = false
                    overlays.lyriaOpen = false
                    overlays.richPasteOpen = false
                    overlays.markerTarget = null
                    overlays.visionPicker = false
                    closeDrawer()
                }
            }
            val hasOverlay = overlays.modelPicker || overlays.threadSettings || overlays.attachMenu || overlays.libraryOpen || overlays.viewingFile != null ||
                overlays.skillEditorOpen || overlays.projectEditorOpen || overlays.movingThreadProject != null || overlays.addingChatToProject != null || overlays.projectFileNoteEditing != null ||
                overlays.historyOpen || overlays.branchOpen || overlays.alphaOpen || overlays.legalKind != null ||
                overlays.settingsOpen || overlays.changelogOpen || overlays.advancedOpen || overlays.realtimeOpen || overlays.lyriaOpen || overlays.richPasteOpen || overlays.markerTarget != null || overlays.visionPicker || overlays.compressionOpen
            BackHandler(enabled = hasOverlay || state.viewingProject != null || (!wide && drawer.currentValue == DrawerValue.Open) || state.canGoBackInChats) {
                when {
                    overlays.markerTarget != null -> overlays.markerTarget = null
                    overlays.visionPicker -> overlays.visionPicker = false
                    overlays.attachMenu -> overlays.attachMenu = false
                    overlays.compressionOpen -> overlays.compressionOpen = false
                    overlays.modelPicker -> overlays.modelPicker = false
                    overlays.threadSettings -> overlays.threadSettings = false
                    overlays.settingsOpen -> overlays.settingsOpen = false
                    overlays.changelogOpen -> overlays.changelogOpen = false
                    overlays.advancedOpen -> overlays.advancedOpen = false
                    overlays.realtimeOpen -> overlays.realtimeOpen = false
                    overlays.lyriaOpen -> overlays.lyriaOpen = false
                    overlays.richPasteOpen -> overlays.richPasteOpen = false
                    overlays.viewingFile != null -> overlays.viewingFile = null
                    overlays.libraryOpen -> { overlays.libraryOpen = false; overlays.projectLibraryAttachUuid = null }
                    overlays.skillEditorOpen -> overlays.skillEditorOpen = false
                    overlays.projectEditorOpen -> overlays.projectEditorOpen = false
                    overlays.movingThreadProject != null -> overlays.movingThreadProject = null
                    overlays.addingChatToProject != null -> overlays.addingChatToProject = null
                    overlays.projectFileNoteEditing != null -> overlays.projectFileNoteEditing = null
                    overlays.alphaOpen -> overlays.alphaOpen = false
                    overlays.legalKind != null -> overlays.legalKind = null
                    overlays.historyOpen -> overlays.historyOpen = false
                    overlays.branchOpen -> overlays.branchOpen = false
                    state.viewingProject != null -> { focusManager.clearFocus(force = true); keyboardController?.hide(); model.closeProjectView() }
                    !wide && drawer.currentValue == DrawerValue.Open -> closeDrawer()
                    state.canGoBackInChats -> model.goBackInChats()
                }
            }
            LaunchedEffect(showThreads, wide, state.starting) {
                allowDrawerOpen = false
                if (!wide) {
                    // Close under the startup spinner so the open-then-close animation is never shown.
                    repeat(3) {
                        drawer.snapTo(DrawerValue.Closed)
                        withFrameNanos { }
                    }
                }
                if (!state.starting && showThreads && !wide) allowDrawerOpen = true
            }

            val versionLabel = "V${com.minashin1120.aiplayground.BuildConfig.VERSION_NAME}"
            val openExternal: (String) -> Unit = { url ->
                try { context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) }
                catch (_: Exception) { model.notify("ブラウザーを開けません。") }
            }
            val openFeedbackOnly: () -> Unit = {
                overlays.settingsCard = null
                overlays.settingsFeedbackOnly = true
                overlays.settingsOpen = true
            }
            fun sidebarActions(onNavigate: () -> Unit) = SidebarActions(
                onNavigate = onNavigate,
                onChangelog = { overlays.changelogOpen = true; onOpenChangelog() },
                onHistory = { overlays.historyOpen = true },
                onLowBandwidth = model::cycleLowBandwidth,
                onSettings = { overlays.settingsCard = null; overlays.settingsFeedbackOnly = false; overlays.settingsOpen = true },
                onLibrary = { overlays.libraryOpen = true },
                onNewChat = { model.newChat() },
                onBatch = { overlays.advancedOpen = true },
                onBranches = { if (state.selected == null) model.notify("チャットを選択してください") else overlays.branchOpen = true },
                onFeedback = openFeedbackOnly,
                onPdf = sharePdf,
                onExternal = openExternal,
                onSearch = model::search,
                // ANDROID_ONLY.md: the Drawer closes on tap and the chat shows its loading skeleton until the history arrives.
                onOpenThread = { thread -> overlays.historyOpen = false; onNavigate(); model.openThread(thread) },
                onBookmark = model::toggleBookmark,
                onRenameThread = { overlays.renaming = it },
                onDeleteThread = { overlays.deleting = it },
                onMoreThreads = model::moreThreads,
                onRefreshThreads = model::reloadThreads,
                onChooseSkill = { skill -> model.chooseSkill(skill) },
                onNewSkill = { overlays.skillEditing = null; overlays.skillEditorOpen = true },
                onEditSkill = { skill -> overlays.skillEditing = skill; overlays.skillEditorOpen = true },
                onDeleteSkill = { overlays.skillDeleting = it },
                onRefreshSkills = model::reloadSkills,
                onOpenProject = { project -> model.openProjectView(project.uuid) },
                onNewProject = { overlays.projectEditing = null; overlays.projectEditorOpen = true },
                onEditProject = { project -> overlays.projectEditing = project; overlays.projectEditorOpen = true },
                onDeleteProject = { overlays.projectDeleting = it },
                onRefreshProjects = model::reloadProjects,
                onMoveThreadProject = { overlays.movingThreadProject = it },
                onHelp = { onWeb("/help") },
                onLegal = { overlays.legalKind = it },
                onAlphaInfo = { overlays.alphaOpen = true },
                onLogout = { model.logout(); closeDrawer() },
            )

            val content: @Composable () -> Unit = {
                PromptSendMotionHost(state) {
                Scaffold(
                    modifier = Modifier.imePadding(),
                    containerColor = Color.Transparent,
                    contentWindowInsets = contentInsets,
                    topBar = {
                        // Web shows `header.main-chrome-header` below the md breakpoint only.
                        if (showThreads && !wide) MobileChatHeader(state, onMenu = openDrawer, onNewChat = { model.newChat() }, onPdf = sharePdf,
                            onOpenWeb = { onWeb(webChatPath(state)) }, onFeedback = openFeedbackOnly)
                    }, snackbarHost = {},
                    bottomBar = {
                        if (showThreads && state.viewingProject == null) CompositionLocalProvider(LocalComposerEstimator provides model::estimatePromptTokens,
                            LocalComposerDetailsEstimator provides model::estimatePromptTokenDetails) {
                        Composer(state, model, { overlays.modelPicker = true }, { overlays.attachMenu = true }, launchSpeech,
                            onRichPaste = { overlays.richPasteOpen = true }, onMask = {
                                if (isIdeogramObjectRemoval(state.model, state.generationValues) || isNanoBanana3MaskEnabled(state.model, state.generationValues)) {
                                    val image = state.attachments.firstOrNull { it.mime.startsWith("image/") || isImageReference(it.name) }
                                    if (image == null) model.notify("先にマスク対象の画像を添付してください")
                                    else { overlays.markerMaskMode = true; overlays.markerTarget = image }
                                } else maskPicker.launch("image/*")
                            },
                            onSettings = { overlays.settingsTab = "一般"; overlays.settingsCard = null; overlays.settingsFeedbackOnly = false; overlays.settingsOpen = true },
                            onChatInstructions = { model.ensureThread { overlays.threadSettings = true } },
                            onCompressionSettings = { overlays.compressionOpen = true },
                            onTemporarySettings = { model.requestSettings(SettingsTab.General.id, "temp-chat") },
                            loader = loader, onOpenFile = openPendingAttachment, onDockHeight = { composerHeight = it },
                            onRealtime = {
                                if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) overlays.realtimeOpen = true
                                else { overlays.awaitingMic = true; microphone.launch(Manifest.permission.RECORD_AUDIO) }
                            },
                            onLyria = { overlays.lyriaOpen = true },
                            realtimeOptions = overlays.realtimeOptions,
                            onRealtimeOptions = { overlays.realtimeOptions = it },
                            onRealtimeStart = startRealtimeWithPermission)
                        }
                    }
                ) { padding ->
                    val screen = when {
                        state.starting -> PlaygroundScreenKind.Starting
                        state.setupRequired -> PlaygroundScreenKind.Setup
                        state.account == null -> PlaygroundScreenKind.Auth
                        else -> PlaygroundScreenKind.Chat
                    }
                    // Let the conversation (and project view) scroll behind translucent frosted-glass chrome
                    // when SDK 37.2+ backdrop blur is enabled, and behind the edge-to-edge minimal composer.
                    val floatTopBar = backdropBlurEnabled && screen == PlaygroundScreenKind.Chat
                    val floatBottomBar = (edgeToEdgeMinimal || backdropBlurEnabled) && screen == PlaygroundScreenKind.Chat && state.viewingProject == null
                    val showTopModelBar = screen == PlaygroundScreenKind.Chat && state.viewingProject == null && state.preferences?.effectivePromptBarMode == "minimal"
                    val topOverlayDp = if (floatTopBar) {
                        padding.calculateTopPadding() + if (showTopModelBar) with(LocalDensity.current) { topModelBarHeight.toDp() } else 0.dp
                    } else 0.dp
                    val bottomOverlayDp = if (floatBottomBar) {
                        if (edgeToEdgeMinimal) with(LocalDensity.current) { composerHeight.toDp() }
                        else padding.calculateBottomPadding()
                    } else 0.dp
                    Box(Modifier.fillMaxSize().padding(
                        top = if (floatTopBar) 0.dp else padding.calculateTopPadding(),
                        bottom = if (floatBottomBar) 0.dp else padding.calculateBottomPadding(),
                        start = padding.calculateStartPadding(LocalLayoutDirection.current),
                        end = padding.calculateEndPadding(LocalLayoutDirection.current),
                    )) {
                        AnimatedContent(
                            targetState = screen,
                            modifier = Modifier.fillMaxSize().then(
                                if (showTopModelBar && !floatTopBar) Modifier.padding(top = with(LocalDensity.current) { topModelBarHeight.toDp() })
                                else Modifier
                            ),
                            transitionSpec = {
                                if (reduceMotion) EnterTransition.None togetherWith ExitTransition.None
                                else (fadeIn(tween(PlaygroundMotion.LONG, delayMillis = 60, easing = PlaygroundMotion.Standard)) +
                                    scaleIn(tween(PlaygroundMotion.LONG, delayMillis = 60, easing = PlaygroundMotion.Emphasized), initialScale = 0.98f)) togetherWith
                                    fadeOut(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Exit))
                            },
                            label = "playground screen",
                        ) { target ->
                            Box(Modifier.fillMaxSize()) {
                                when (target) {
                                    PlaygroundScreenKind.Starting -> CircularProgressIndicator(Modifier.align(Alignment.Center))
                                    PlaygroundScreenKind.Setup -> SetupScreen(state, model, onWeb)
                                    PlaygroundScreenKind.Auth -> AuthScreen(state, model, onWeb)
                                    PlaygroundScreenKind.Chat -> {
                                        var lastViewingProject by remember { mutableStateOf(state.viewingProject) }
                                        if (state.viewingProject != null) lastViewingProject = state.viewingProject
                                        AnimatedContent(
                                            targetState = state.viewingProject != null,
                                            modifier = Modifier.fillMaxSize(),
                                            transitionSpec = {
                                                if (reduceMotion) {
                                                    EnterTransition.None togetherWith ExitTransition.None
                                                } else if (targetState) {
                                                    (fadeIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard)) +
                                                        slideInVertically(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Emphasized)) { it / 16 } +
                                                        scaleIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Emphasized), initialScale = 0.985f)) togetherWith
                                                        fadeOut(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Exit))
                                                } else {
                                                    (fadeIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard)) +
                                                        scaleIn(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard), initialScale = 0.99f)) togetherWith
                                                        (fadeOut(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Exit)) +
                                                            slideOutVertically(tween(PlaygroundMotion.SHORT, easing = PlaygroundMotion.Exit)) { it / 18 })
                                                }
                                            },
                                            label = "project chat transition",
                                        ) { showingProject ->
                                            val viewingProject = state.viewingProject ?: lastViewingProject
                                            if (showingProject && viewingProject != null) {
                                                ProjectView(
                                                    state = state,
                                                    model = model,
                                                    project = viewingProject,
                                                    onBack = { focusManager.clearFocus(force = true); keyboardController?.hide(); model.closeProjectView() },
                                                    onNewChat = { model.startNewChatInProject(viewingProject) },
                                                    onEdit = { overlays.projectEditing = viewingProject; overlays.projectEditorOpen = true },
                                                    onDelete = { overlays.projectDeleting = viewingProject },
                                                    onUploadFiles = {
                                                        try { projectFilePicker.launch(arrayOf("*/*")) }
                                                        catch (_: Exception) { model.notify("ファイル選択を開けませんでした。") }
                                                    },
                                                    onAddFromLibrary = {
                                                        overlays.projectLibraryAttachUuid = viewingProject.uuid
                                                        overlays.libraryOpen = true
                                                    },
                                                    onEditFileNote = { file -> overlays.projectFileNoteEditing = viewingProject.uuid to file },
                                                    onRemoveFile = { file -> model.removeProjectFile(viewingProject.uuid, file.id) },
                                                    onOpenFile = { file ->
                                                        val ref = file.url.ifBlank { file.filepath }
                                                        overlays.viewingFile = FileViewRequest(ref, file.filename, file.filename.substringAfterLast('.', ""), file.mime)
                                                    },
                                                    onOpenThread = { thread -> focusManager.clearFocus(force = true); keyboardController?.hide(); model.openThread(thread) },
                                                    onAddExistingChat = {
                                                        model.openAddProjectChatPicker(viewingProject.uuid)
                                                        overlays.addingChatToProject = viewingProject
                                                    },
                                                    onRenameThread = { overlays.renaming = it },
                                                    onMoveThread = { overlays.movingThreadProject = it },
                                                    onDeleteThread = { overlays.deleting = it },
                                                    topOverlay = topOverlayDp,
                                                )
                                            } else {
                                                val activeProjectUuid = state.activeProjectId?.takeIf { it.isNotBlank() }
                                                val hasProjectBanner = activeProjectUuid != null
                                                var projectBannerHeightPx by remember { mutableIntStateOf(0) }
                                                val projectBannerHeightDp = if (hasProjectBanner && backdropBlurEnabled) {
                                                    with(LocalDensity.current) { projectBannerHeightPx.toDp() }
                                                } else 0.dp
                                                val conversationContent: @Composable (androidx.compose.ui.unit.Dp) -> Unit = { convTopOverlay ->
                                                    ProvideMarkdownCodeActions(codeActions) {
                                                        CompositionLocalProvider(
                                                            LocalCanvasMode provides state.canvasMode,
                                                            LocalOpenFileRequest provides { req ->
                                                                if (isImageReference(req.reference)) openInApp(req.reference)
                                                                else overlays.viewingFile = req
                                                            },
                                                        ) {
                                                            Conversation(
                                                                state, model, openInApp, loader,
                                                                animationsEnabled = animationsEnabled,
                                                                topOverlay = convTopOverlay,
                                                                bottomOverlay = bottomOverlayDp,
                                                                onSettingJump = { key ->
                                                                    val target = AI_SETTING_JUMP_TARGETS[key]
                                                                    if (target?.richPaste == true) overlays.richPasteOpen = true
                                                                    else {
                                                                        overlays.settingsTab = SettingsTab.entries.firstOrNull { it.id == target?.tab }?.label ?: "一般"
                                                                        overlays.settingsCard = null
                                                                        overlays.settingsFeedbackOnly = false
                                                                        overlays.settingsOpen = true
                                                                    }
                                                                },
                                                            )
                                                        }
                                                    }
                                                }
                                                if (backdropBlurEnabled) {
                                                    Box(Modifier.fillMaxSize()) {
                                                        conversationContent(topOverlayDp + projectBannerHeightDp)
                                                        if (activeProjectUuid != null) {
                                                            Box(
                                                                Modifier
                                                                    .align(Alignment.TopCenter)
                                                                    .fillMaxWidth()
                                                                    .padding(top = topOverlayDp)
                                                                    .onSizeChanged { projectBannerHeightPx = it.height },
                                                            ) {
                                                                ProjectChatBanner(
                                                                    projectName = state.activeProjectName,
                                                                    onOpenProject = { model.openProjectView(activeProjectUuid) },
                                                                    onExitProject = { model.newChat() },
                                                                )
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    Column(Modifier.fillMaxSize()) {
                                                        if (activeProjectUuid != null) {
                                                            Box(Modifier.padding(top = topOverlayDp)) {
                                                                ProjectChatBanner(
                                                                    projectName = state.activeProjectName,
                                                                    onOpenProject = { model.openProjectView(activeProjectUuid) },
                                                                    onExitProject = { model.newChat() },
                                                                )
                                                            }
                                                        }
                                                        Box(Modifier.weight(1f).fillMaxWidth()) {
                                                            conversationContent(if (hasProjectBanner) 0.dp else topOverlayDp)
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Web `#top-model-bar` (minimal prompt bar): overlaid at top so frosted blur samples scrolling messages.
                        AnimatedVisibility(
                            showTopModelBar,
                            modifier = Modifier
                                .align(Alignment.TopCenter)
                                .fillMaxWidth()
                                .padding(top = if (floatTopBar) padding.calculateTopPadding() else 0.dp)
                                .onSizeChanged { topModelBarHeight = it.height },
                            enter = expandFadeIn(reduceMotion),
                            exit = shrinkFadeOut(reduceMotion),
                        ) {
                            TopModelBar(state) { overlays.modelPicker = true }
                        }
                    }
                }
            }

            }
            // region: Responsive layout and drawer
            if (showThreads && wide) {
                Row(Modifier.fillMaxSize()) {
                    Sidebar(state, versionLabel, sidebarActions {})
                    Box(Modifier.weight(1f)) { content() }
                }
            } else {
                val web = LocalWebPalette.current
                // Keep the moving drawer inexpensive to render; a full-screen blur makes swipe
                // tracking janky on devices where the chat content is already GPU-heavy.
                ModalNavigationDrawer(drawerState = drawer, gesturesEnabled = showThreads && allowDrawerOpen,
                    scrimColor = if (web.isLight) Color(15, 23, 42).copy(alpha = 0.32f) else Color(4, 8, 20).copy(alpha = 0.55f),
                    drawerContent = {
                        ModalDrawerSheet(
                            Modifier.width(PlaygroundDimens.drawerPane),
                            drawerShape = androidx.compose.ui.graphics.RectangleShape,
                            drawerContainerColor = Color.Transparent,
                            drawerTonalElevation = 0.dp,
                            windowInsets = WindowInsets(0, 0, 0, 0),
                        ) {
                            if (showThreads) Sidebar(state, versionLabel, sidebarActions(closeDrawer))
                        }
                    }) { Box { content() } }
            }

            // region: Canvas and transition overlays
            // Web `#canvas-panel` below 1024px: a full-screen layer over the header and the composer.
            ModalHost(showThreads && state.canvasMode && LocalConfiguration.current.screenWidthDp.dp < CANVAS_SIDE_PANEL_MIN_WIDTH) {
                androidx.compose.ui.window.Dialog(onDismissRequest = model::toggleCanvas,
                    properties = androidx.compose.ui.window.DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
                    WebModalWindow(0.dp)
                    WebModalScrim(colors.background)
                    ModalPanelMotion(fullScreen = true, onDismissRequest = model::toggleCanvas) {
                        CanvasPanel(canvasSourceText(state), fullScreen = true, notify = model::notify, onClose = model::toggleCanvas,
                            modifier = Modifier.fillMaxSize().safeDrawingPadding())
                    }
                }
            }
            ChatTransitionVeil(
                navigationId = state.chatNavigationId,
                kind = state.chatNavigationKind,
                animationsEnabled = animationsEnabled,
            )

            AnimatedVisibility(
                visible = shouldCoverPhoneHistoryUntilClosed(state.starting && !startupSplashEnabled, showThreads, wide, allowDrawerOpen),
                enter = EnterTransition.None,
                exit = if (reduceMotion) ExitTransition.None else fadeOut(tween(PlaygroundMotion.MEDIUM, easing = PlaygroundMotion.Standard)),
                label = "startup cover",
            ) {
                Box(
                    Modifier.fillMaxSize().background(
                        Brush.verticalGradient(listOf(colors.background, colors.surfaceContainerLow))
                    )
                ) {
                    CircularProgressIndicator(Modifier.align(Alignment.Center))
                }
            }
            // endregion

            // region: Dialogs, sheets and confirmations
            val bgDenoise = animeDenoise?.takeIf { animeDenoiseMinimized && (it.running || it.resultBytes != null) }
            if (bgDenoise != null) {
                AnimeDenoiseBackgroundStrip(
                    uiState = bgDenoise,
                    onRestore = model::restoreAnimeDenoise,
                    modifier = Modifier.align(Alignment.TopCenter).statusBarsPadding(),
                )
            }
            PlaygroundDialogs(
                state = state,
                model = model,
                overlays = overlays,
                loader = loader,
                imageActions = imageActions,
                imageSplit = imageSplit,
                animeDenoise = if (animeDenoiseMinimized) null else animeDenoise,
                animeDenoiseOverrides = animeDenoiseOverrides,
                sharedTextPreview = sharedTextPreview,
                codeActions = codeActions,
                sidebarActions = { onNavigate -> sidebarActions(onNavigate) },
                closeDrawer = closeDrawer,
                openInApp = openInApp,
                openPendingAttachment = openPendingAttachment,
                onWeb = onWeb,
                onFile = onFile,
                onRetryChangelog = onRetryChangelog,
                appChangelog = appChangelog,
                appUpdate = appUpdate,
                onCheckForUpdate = onCheckForUpdate,
                onSwitchEdition = onSwitchEdition,
                openBubble = openBubble,
                startupSplashFinished = startupSplashFinished,
                launchCamera = launchCamera,
                startRealtimeWithPermission = startRealtimeWithPermission,
                onSaveSplitOnly = saveSplitOnly,
                onSaveDenoiseOnly = saveDenoiseOnly,
            )
            // endregion
            // region: Status overlays
            if (state.banned) BannedScreen(
                reason = state.banReason,
                bannedAt = state.banAt,
                appeal = state.banAppeal,
                onSubmitAppeal = model::submitBanAppeal,
                onLogout = model::logout,
            )
            if (!state.banned) appUpdate?.let { update ->
                if (!update.dialogHidden) AppUpdateDialog(
                    update,
                    onDismiss = onDismissUpdate,
                    onDownload = onDownloadUpdate,
                    onCancelDownload = onCancelDownload,
                    onHide = onHideUpdate,
                    onRetry = onRetryUpdate,
                    onInstall = onInstallUpdate,
                )
                // ANDROID_ONLY.md: a hidden update download stays visible as a bar over the top edge.
                AppUpdateProgressBar(update, onShowUpdate, Modifier.align(Alignment.TopCenter))
            }
            LaunchedEffect(Unit) {
                StartupCrashGuard.recordStage("splash", phase = "start")
            }
            StartupSplash(startupSplashEnabled, ready = !state.starting, onFinished = {
                startupSplashFinished = true
                StartupCrashGuard.markLaunchHealthy(restored = !playStartupAnimation)
            })
            // endregion
            }
            }
        }
    }
}

/** Top-level screens swapped with a shared cross-fade. */
private enum class PlaygroundScreenKind { Starting, Setup, Auth, Chat }
