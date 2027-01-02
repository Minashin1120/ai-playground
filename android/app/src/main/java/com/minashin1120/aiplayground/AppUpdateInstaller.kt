package com.minashin1120.aiplayground

import android.app.Activity
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.content.pm.PackageManager
import android.os.Build
import com.minashin1120.aiplayground.data.Diagnostics
import com.minashin1120.aiplayground.data.NetworkTrace
import kotlinx.coroutines.CancellationException
import java.io.File
import java.io.IOException
import java.lang.ref.WeakReference
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

internal const val ACTION_APP_UPDATE_INSTALL_RESULT =
    "com.minashin1120.aiplayground.action.APP_UPDATE_INSTALL_RESULT"
private const val EXTRA_INSTALL_OP =
    "com.minashin1120.aiplayground.extra.INSTALL_OP"
private const val INSTALL_SESSION_ENTRY_NAME = "base.apk"
private const val INSTALL_STAGE_COMMIT = 210
private const val INSTALL_STAGE_RESULT = 211

internal sealed interface InstallResultAction {
    data object RequestUserAction : InstallResultAction
    data object Success : InstallResultAction
    data object Aborted : InstallResultAction
    data class Failure(val message: String) : InstallResultAction
}

internal fun classifyInstallResult(status: Int): InstallResultAction = when (status) {
    PackageInstaller.STATUS_PENDING_USER_ACTION -> InstallResultAction.RequestUserAction
    PackageInstaller.STATUS_SUCCESS -> InstallResultAction.Success
    PackageInstaller.STATUS_FAILURE_ABORTED -> InstallResultAction.Aborted
    PackageInstaller.STATUS_FAILURE_STORAGE ->
        InstallResultAction.Failure("ストレージの空き容量が不足しているため更新できません。")
    PackageInstaller.STATUS_FAILURE_CONFLICT ->
        InstallResultAction.Failure("既存のアプリと署名が異なるため更新できません。")
    PackageInstaller.STATUS_FAILURE_INCOMPATIBLE ->
        InstallResultAction.Failure("この端末では更新APKをインストールできません。")
    PackageInstaller.STATUS_FAILURE_INVALID ->
        InstallResultAction.Failure("更新ファイルが無効です。もう一度ダウンロードしてください。")
    PackageInstaller.STATUS_FAILURE_BLOCKED ->
        InstallResultAction.Failure("端末の設定により更新がブロックされました。")
    else -> if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
        status == PackageInstaller.STATUS_FAILURE_TIMEOUT
    ) {
        InstallResultAction.Failure("更新がタイムアウトしました。もう一度お試しください。")
    } else {
        InstallResultAction.Failure("更新をインストールできませんでした。端末の設定を確認してください。")
    }
}

private fun installStartErrorMessage(error: Throwable): String = when (error) {
    is SecurityException -> "インストールが許可されていません。端末の設定を確認してください。"
    is IOException -> error.message ?: "更新ファイルを読み込めませんでした。もう一度ダウンロードしてください。"
    else -> "Androidのインストーラーを開始できませんでした。端末の設定を確認してください。"
}

@Suppress("DEPRECATION")
private fun Intent.installConfirmationIntent(): Intent? =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        getParcelableExtra(Intent.EXTRA_INTENT, Intent::class.java)
    } else {
        getParcelableExtra<Intent>(Intent.EXTRA_INTENT)
    }

/**
 * Installs a verified update APK via [PackageInstaller] sessions.
 *
 * On Android 12+ it requests [PackageInstaller.SessionParams.USER_ACTION_NOT_REQUIRED] so updates
 * proceed without a confirmation screen whenever system conditions are satisfied; when the OS
 * requires confirmation, [AppUpdateInstallReceiver] falls back on
 * [PackageInstaller.STATUS_PENDING_USER_ACTION].
 */
object AppUpdateInstaller {
    private val committing = AtomicBoolean(false)

    @Volatile
    private var activeSessionId: Int? = null

    @Volatile
    private var hostActivityRef: WeakReference<Activity>? = null

    fun attachHost(activity: Activity) {
        hostActivityRef = WeakReference(activity)
    }

    fun detachHost(activity: Activity) {
        if (hostActivityRef?.get() === activity) {
            hostActivityRef = null
        }
    }

    internal fun isSessionCurrent(sessionId: Int): Boolean {
        val current = activeSessionId
        return current == null || sessionId == -1 || current == sessionId
    }

    internal fun clearActiveSession(sessionId: Int) {
        if (sessionId == -1 || activeSessionId == sessionId) {
            activeSessionId = null
        }
    }

    internal fun launchConfirmation(context: Context, confirmIntent: Intent): Boolean {
        val host = hostActivityRef?.get()
        if (host != null && !host.isFinishing && !host.isDestroyed) {
            try {
                host.startActivity(Intent(confirmIntent))
                return true
            } catch (_: Exception) {
                // Fall back to launching from the receiver context below.
            }
        }
        return try {
            context.startActivity(Intent(confirmIntent).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            true
        } catch (_: Exception) {
            false
        }
    }

    internal fun commitUpdate(
        context: Context,
        file: File,
        onFailed: (String) -> Unit,
    ) {
        if (!committing.compareAndSet(false, true)) return
        val appContext = context.applicationContext ?: context
        val packageInstaller = appContext.packageManager.packageInstaller
        val op = UUID.randomUUID().toString()
        var sessionId = -1
        try {
            if (!file.isFile) {
                throw IOException("更新ファイルが見つかりません。もう一度ダウンロードしてください。")
            }
            val fileSize = file.length()
            if (fileSize <= 0L) {
                throw IOException("更新ファイルが無効です。もう一度ダウンロードしてください。")
            }
            Diagnostics.log(
                "app_update.state",
                "op" to op,
                "reason_code" to INSTALL_STAGE_COMMIT,
                "phase" to "start",
                "bytes" to fileSize,
            )
            val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL).apply {
                setAppPackageName(appContext.packageName)
                setSize(fileSize)
                setInstallReason(PackageManager.INSTALL_REASON_USER)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_NOT_REQUIRED)
                }
            }
            sessionId = packageInstaller.createSession(params)
            activeSessionId = sessionId
            packageInstaller.openSession(sessionId).use { session ->
                session.openWrite(INSTALL_SESSION_ENTRY_NAME, 0L, fileSize).use { out ->
                    file.inputStream().use { input ->
                        input.copyTo(out)
                    }
                    session.fsync(out)
                }
                val resultIntent = Intent(appContext, AppUpdateInstallReceiver::class.java)
                    .setPackage(appContext.packageName)
                    .setAction(ACTION_APP_UPDATE_INSTALL_RESULT)
                    .putExtra(EXTRA_INSTALL_OP, op)
                val flags = PendingIntent.FLAG_UPDATE_CURRENT or
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) PendingIntent.FLAG_MUTABLE else 0
                val pendingIntent = PendingIntent.getBroadcast(appContext, sessionId, resultIntent, flags)
                session.commit(pendingIntent.intentSender)
            }
            Diagnostics.log(
                "app_update.state",
                "op" to op,
                "reason_code" to INSTALL_STAGE_COMMIT,
                "phase" to "done",
                "bytes" to fileSize,
            )
        } catch (cancelled: CancellationException) {
            if (sessionId != -1) {
                runCatching { packageInstaller.abandonSession(sessionId) }
                clearActiveSession(sessionId)
            }
            throw cancelled
        } catch (error: Throwable) {
            if (sessionId != -1) {
                runCatching { packageInstaller.abandonSession(sessionId) }
                clearActiveSession(sessionId)
            }
            Diagnostics.log(
                "app_update.state",
                "op" to op,
                "reason_code" to INSTALL_STAGE_COMMIT,
                "phase" to "error",
                "error_code" to NetworkTrace.failureCode(error),
            )
            onFailed(installStartErrorMessage(error))
        } finally {
            committing.set(false)
        }
    }
}

/** Receives [PackageInstaller] session commit results for self-updates. */
class AppUpdateInstallReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != ACTION_APP_UPDATE_INSTALL_RESULT) return
        val sessionId = intent.getIntExtra(PackageInstaller.EXTRA_SESSION_ID, -1)
        if (!AppUpdateInstaller.isSessionCurrent(sessionId)) return
        val status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)
        val op = intent.getStringExtra(EXTRA_INSTALL_OP)
        val updates = (context.applicationContext as? PlaygroundApplication)?.appUpdates

        when (val action = classifyInstallResult(status)) {
            InstallResultAction.RequestUserAction -> {
                Diagnostics.log(
                    "app_update.state",
                    "op" to op,
                    "reason_code" to INSTALL_STAGE_RESULT,
                    "phase" to "start",
                    "status" to status,
                )
                val confirmIntent = intent.installConfirmationIntent()
                if (confirmIntent == null || !AppUpdateInstaller.launchConfirmation(context, confirmIntent)) {
                    AppUpdateInstaller.clearActiveSession(sessionId)
                    Diagnostics.log(
                        "app_update.state",
                        "op" to op,
                        "reason_code" to INSTALL_STAGE_RESULT,
                        "phase" to "error",
                        "status" to status,
                    )
                    updates?.installFailed("Androidのインストーラーを開けません。端末の設定を確認してください。")
                }
            }
            InstallResultAction.Success -> {
                AppUpdateInstaller.clearActiveSession(sessionId)
                Diagnostics.log(
                    "app_update.state",
                    "op" to op,
                    "reason_code" to INSTALL_STAGE_RESULT,
                    "phase" to "done",
                    "status" to status,
                )
            }
            InstallResultAction.Aborted -> {
                AppUpdateInstaller.clearActiveSession(sessionId)
                Diagnostics.log(
                    "app_update.state",
                    "op" to op,
                    "reason_code" to INSTALL_STAGE_RESULT,
                    "phase" to "cancelled",
                    "status" to status,
                )
                updates?.installAborted()
            }
            is InstallResultAction.Failure -> {
                AppUpdateInstaller.clearActiveSession(sessionId)
                Diagnostics.log(
                    "app_update.state",
                    "op" to op,
                    "reason_code" to INSTALL_STAGE_RESULT,
                    "phase" to "error",
                    "status" to status,
                )
                updates?.installFailed(action.message)
            }
        }
    }
}
