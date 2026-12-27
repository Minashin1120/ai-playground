package com.minashin1120.aiplayground.data

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import org.json.JSONArray
import org.json.JSONObject

/**
 * Sends crash reports detected by [StartupCrashGuard] to `/api/feedback` with structured,
 * privacy-filtered startup/crash logs attached.
 *
 * Works independently of [com.minashin1120.aiplayground.ChatViewModel] so reports can still
 * be delivered when the main UI cannot start.
 */
object StartupCrashReporter {
    private const val MAX_ATTACHED_ENTRIES = 240
    private val sendMutex = Mutex()

    sealed class Result {
        data class Sent(val feedbackId: String, val logsCount: Int) : Result()
        data object NoPending : Result()
        data object SkippedDuplicate : Result()
        data object SkippedNoSession : Result()
        data class Failed(val errorClass: String, val status: Int?) : Result()
    }

    /**
     * Attempts to send the pending crash report if one exists.
     * When [force] is true (user manually tapped retry), signature cooldown is bypassed.
     */
    suspend fun sendPending(context: Context, force: Boolean = false): Result = sendMutex.withLock {
        val report = StartupCrashGuard.pendingCrash() ?: return@withLock Result.NoPending
        if (!force && StartupCrashGuard.isDuplicateRecentlySent(report.crashId, report.signature)) {
            StartupCrashGuard.markCrashReported(report.crashId, report.signature)
            Diagnostics.log(
                "app.crash_report",
                "stage" to "crash_report",
                "phase" to "cancelled",
                "reason_code" to 1,
                "ok" to true,
            )
            return@withLock Result.SkippedDuplicate
        }
        val session = withContext(Dispatchers.IO) { runCatching { TokenStore(context).load() }.getOrNull() }
        if (session == null || session.token.isBlank()) {
            Diagnostics.log(
                "app.crash_report",
                "stage" to "crash_report",
                "phase" to "cancelled",
                "reason_code" to 2,
                "ok" to false,
            )
            return@withLock Result.SkippedNoSession
        }

        val started = System.nanoTime()
        Diagnostics.log(
            "app.crash_report",
            "stage" to "crash_report",
            "phase" to "start",
            "reason_code" to report.reasonCode,
        )
        val origin = session.origin?.toHttpUrlOrNull() ?: ServerOrigin.current
        val api = PlaygroundApi(origin)
        val entries = withContext(Dispatchers.IO) { buildLogEntries(report) }
        val payload = buildFeedbackPayload(report, entries)

        return@withLock try {
            val reply = withContext(Dispatchers.IO) { api.postLong("/api/feedback", payload, session.token) }
            val feedbackId = reply.optString("public_id").ifBlank {
                reply.optInt("feedback_id", 0).takeIf { it > 0 }?.toString().orEmpty()
            }
            val logsCount = reply.optInt("logs_count", entries.length())
            StartupCrashGuard.markCrashReported(report.crashId, report.signature)
            val ms = (System.nanoTime() - started) / 1_000_000L
            Diagnostics.log(
                "app.crash_report",
                "stage" to "crash_report",
                "phase" to "done",
                "ok" to true,
                "ms" to ms,
                "count" to logsCount,
            )
            Result.Sent(feedbackId = feedbackId, logsCount = logsCount)
        } catch (error: Throwable) {
            val status = (error as? ApiException)?.status
            val errorClass = Diagnostics.classifyError(error)
            val ms = (System.nanoTime() - started) / 1_000_000L
            Diagnostics.failure(
                "app.crash_report",
                error,
                "stage" to "crash_report",
                "phase" to "error",
                "status" to status,
                "retry" to true,
                "ms" to ms,
            )
            Result.Failed(errorClass = errorClass, status = status)
        }
    }

    internal fun buildFeedbackPayload(report: StartupCrashGuard.CrashReport, entries: JSONArray): JSONObject {
        val isStartup = report.reasonCode != StartupCrashGuard.REASON_UNCAUGHT_CRASH || report.stage != "runtime"
        val title = if (isStartup) {
            "[自動送信] Android起動クラッシュ検知 (v${report.appVersion})"
        } else {
            "[自動送信] Androidクラッシュ検知 (v${report.appVersion})"
        }
        val message = buildMessage(report)
        val clientLogs = JSONObject()
            .put("client", "android")
            .put("version", report.appVersion)
            .put("window_seconds", ActivityLog.WINDOW_MS / 1000)
            .put("entries", entries)
        return JSONObject()
            .put("title", title)
            .put("message", message)
            .put("client", "android")
            .put("version", report.appVersion)
            .put("client_logs", clientLogs)
    }

    internal fun buildMessage(report: StartupCrashGuard.CrashReport): String {
        val reasonLabel = when (report.reasonCode) {
            StartupCrashGuard.REASON_PREFLIGHT_CLASS_VERIFY -> "起動前クラッシュチェック（クラス検証エラー）"
            StartupCrashGuard.REASON_INCOMPLETE_LAUNCH -> "前回起動がスプラッシュ完了前に異常終了"
            StartupCrashGuard.REASON_SET_CONTENT_ERROR -> "メイン画面の初期化エラー"
            else -> "未捕捉例外によるクラッシュ"
        }
        val sb = StringBuilder()
        sb.appendLine("アプリのクラッシュチェックシステムが異常を検知し、ログと共に自動送信しました。")
        sb.appendLine()
        sb.appendLine("- 検知種別: $reasonLabel (code=${report.reasonCode})")
        sb.appendLine("- 発生フェーズ: ${report.stage}")
        sb.appendLine("- 例外種別: ${report.errorClass}")
        if (report.causeClasses.isNotEmpty()) {
            sb.appendLine("- 原因種別: ${report.causeClasses.joinToString(" -> ")}")
        }
        if (report.targetName.isNotBlank()) {
            sb.appendLine("- 検証対象: ${report.targetName} (index=${report.targetIndex})")
        }
        sb.appendLine("- アプリ版: ${report.appVersion} (versionCode=${report.versionCode})")
        sb.appendLine("- 端末環境: Android SDK ${report.sdkInt}${if (report.abi.isNotBlank()) " / ABI=${report.abi}" else ""}")
        sb.appendLine("- 連続起動失敗回数: ${report.consecutiveFailures}")
        sb.appendLine("- メモリ: ${report.usedMb}MB / ${report.maxMb}MB")
        if (report.stack.length() > 0) {
            sb.appendLine("- アプリ内スタック位置:")
            for (i in 0 until report.stack.length()) {
                val frame = report.stack.optJSONObject(i) ?: continue
                val codeFile = frame.optString("code_file")
                val line = frame.optInt("line", 0)
                if (codeFile.isNotBlank()) {
                    sb.appendLine("  - $codeFile:$line")
                }
            }
        }
        return sb.toString().trim()
    }

    private fun buildLogEntries(report: StartupCrashGuard.CrashReport): JSONArray {
        val out = JSONArray()
        if (ActivityLog.enabled) {
            val recent = runCatching { ActivityLog.recent(maxChars = 512 * 1024) }.getOrNull()
            if (recent != null) {
                val start = (recent.length() - 160).coerceAtLeast(0)
                for (i in start until recent.length()) {
                    val item = recent.optJSONObject(i)?.let { LogPolicy.entry(it) } ?: continue
                    if (out.length() < MAX_ATTACHED_ENTRIES) out.put(item)
                }
            }
        }
        for (i in 0 until report.breadcrumbs.length()) {
            val item = report.breadcrumbs.optJSONObject(i)?.let { LogPolicy.entry(it) } ?: continue
            if (out.length() < MAX_ATTACHED_ENTRIES) out.put(item)
        }
        return out
    }
}
