package com.minashin1120.aiplayground.data

import android.content.Context
import android.os.Build
import com.minashin1120.aiplayground.BuildConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Pre-flight startup crash check and persistent crash breadcrumb recorder.
 *
 * Detects:
 * 1. Class loading / ART bytecode verification failures (such as [VerifyError] / [LinkageError])
 *    on critical UI classes *before* entering the main Compose tree / splash screen.
 * 2. Incomplete previous launches (process died before reaching healthy startup completion).
 * 3. Uncaught exceptions/errors via [Diagnostics]'s default uncaught exception handler.
 *
 * Privacy guarantee: never records exception messages, prompts, answers, titles, filenames,
 * URLs or credentials. Every breadcrumb passes through [LogPolicy.entry], and stack traces keep
 * only allowlisted app file names and line numbers.
 */
object StartupCrashGuard {
    private const val DIR_NAME = "startup_guard"
    private const val LAUNCH_STATE_FILE = "launch_state.json"
    private const val PENDING_CRASH_FILE = "pending_crash.json"
    private const val SENT_STATE_FILE = "sent_crashes.json"
    private const val MAX_BREADCRUMBS = 80
    private const val MAX_CAUSE_DEPTH = 4
    private const val INCOMPLETE_LAUNCH_WINDOW_MS = 10 * 60 * 1000L
    private const val RECOVERY_FAILURE_THRESHOLD = 2
    private const val DUPLICATE_SIGNATURE_COOLDOWN_MS = 10 * 60 * 1000L

    internal const val REASON_PREFLIGHT_CLASS_VERIFY = 1
    internal const val REASON_INCOMPLETE_LAUNCH = 2
    internal const val REASON_UNCAUGHT_CRASH = 3
    internal const val REASON_SET_CONTENT_ERROR = 4

    /** Critical UI classes verified before launching the main Compose screen. */
    internal val PREFLIGHT_CLASS_TARGETS = listOf(
        "com.minashin1120.aiplayground.ui.MathStepsKt",
        "com.minashin1120.aiplayground.ui.MathStepsViewsKt",
        "com.minashin1120.aiplayground.ui.StartupSplashKt",
        "com.minashin1120.aiplayground.ui.PlaygroundScreenKt",
        "com.minashin1120.aiplayground.ui.PlaygroundConversationKt",
        "com.minashin1120.aiplayground.ui.MessageBubbleKt",
        "com.minashin1120.aiplayground.ui.MarkdownTextKt",
    )

    data class CrashReport(
        val crashId: String,
        val signature: String,
        val reasonCode: Int,
        val stage: String,
        val errorClass: String,
        val causeClasses: List<String>,
        val targetIndex: Int,
        val targetName: String,
        val appVersion: String,
        val versionCode: Int,
        val sdkInt: Int,
        val abi: String,
        val consecutiveFailures: Int,
        val usedMb: Long,
        val maxMb: Long,
        val occurredAt: Long,
        val stack: JSONArray,
        val breadcrumbs: JSONArray,
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("crash_id", crashId)
            .put("signature", signature)
            .put("reason_code", reasonCode)
            .put("stage", stage)
            .put("error", errorClass)
            .put("causes", JSONArray(causeClasses))
            .put("target_index", targetIndex)
            .put("target_name", targetName)
            .put("version", appVersion)
            .put("version_code", versionCode)
            .put("sdk", sdkInt)
            .put("abi", abi)
            .put("consecutive_failures", consecutiveFailures)
            .put("used_mb", usedMb)
            .put("max_mb", maxMb)
            .put("occurred_at", occurredAt)
            .put("stack", stack)
            .put("breadcrumbs", breadcrumbs)

        companion object {
            fun fromJson(json: JSONObject): CrashReport? = runCatching {
                val crashId = json.optString("crash_id").takeIf { it.isNotBlank() } ?: return null
                val causesArray = json.optJSONArray("causes") ?: JSONArray()
                val causes = (0 until causesArray.length()).mapNotNull { i ->
                    causesArray.optString(i).takeIf { it.isNotBlank() }
                }
                CrashReport(
                    crashId = crashId,
                    signature = json.optString("signature"),
                    reasonCode = json.optInt("reason_code", REASON_UNCAUGHT_CRASH),
                    stage = json.optString("stage", "runtime"),
                    errorClass = json.optString("error", "Error"),
                    causeClasses = causes,
                    targetIndex = json.optInt("target_index", -1),
                    targetName = json.optString("target_name"),
                    appVersion = json.optString("version", BuildConfig.VERSION_NAME),
                    versionCode = json.optInt("version_code", BuildConfig.VERSION_CODE),
                    sdkInt = json.optInt("sdk", Build.VERSION.SDK_INT),
                    abi = json.optString("abi"),
                    consecutiveFailures = json.optInt("consecutive_failures", 1),
                    usedMb = json.optLong("used_mb", 0L),
                    maxMb = json.optLong("max_mb", 0L),
                    occurredAt = json.optLong("occurred_at", System.currentTimeMillis()),
                    stack = json.optJSONArray("stack") ?: JSONArray(),
                    breadcrumbs = json.optJSONArray("breadcrumbs") ?: JSONArray(),
                )
            }.getOrNull()
        }
    }

    data class PreflightResult(
        val ok: Boolean,
        val shouldShowRecovery: Boolean,
        val pendingReport: CrashReport?,
        val consecutiveFailures: Int,
        val durationMs: Long,
    )

    private val lock = Any()
    @Volatile private var dir: File? = null
    @Volatile private var currentStage: String = "app_init"
    @Volatile private var launchStartedAtMs: Long = 0L
    @Volatile private var launchHealthyMarked: Boolean = false
    private val breadcrumbs = ArrayDeque<JSONObject>(MAX_BREADCRUMBS)
    private var consecutiveFailuresCache: Int = 0

    fun init(app: Context) {
        synchronized(lock) {
            dir = File(app.noBackupFilesDir, DIR_NAME).apply { mkdirs() }
            currentStage = "app_init"
            launchStartedAtMs = System.currentTimeMillis()
            launchHealthyMarked = false
        }
        recordStage("app_init", phase = "done", ok = true)
    }

    /** Records a structured, allowlisted startup/runtime breadcrumb and mirrors it to Diagnostics/ActivityLog. */
    fun recordStage(
        stage: String,
        phase: String = "start",
        ok: Boolean? = null,
        failed: Boolean? = null,
        error: Throwable? = null,
        ms: Long? = null,
        reasonCode: Int? = null,
        count: Int? = null,
        index: Int? = null,
    ) {
        currentStage = stage
        val now = System.currentTimeMillis()
        val raw = JSONObject()
            .put("t", now)
            .put("ev", "app.startup_check")
            .put("stage", stage)
            .put("phase", phase)
            .put("version", BuildConfig.VERSION_NAME)
            .put("version_code", BuildConfig.VERSION_CODE)
            .put("sdk", Build.VERSION.SDK_INT)
        if (ok != null) raw.put("ok", ok)
        if (failed != null) raw.put("failed", failed)
        if (error != null) {
            raw.put("error", Diagnostics.classifyError(error))
            raw.put("stack", Diagnostics.safeFrames(error.stackTrace))
        }
        if (ms != null) raw.put("ms", ms)
        if (reasonCode != null) raw.put("reason_code", reasonCode)
        if (count != null) raw.put("count", count)
        if (index != null) raw.put("index", index)
        val safe = LogPolicy.entry(raw)
        if (safe != null) {
            synchronized(lock) {
                if (breadcrumbs.size >= MAX_BREADCRUMBS) breadcrumbs.removeFirst()
                breadcrumbs.addLast(safe)
            }
        }
        val fields = mutableListOf<Pair<String, Any?>>(
            "stage" to stage,
            "phase" to phase,
            "version" to BuildConfig.VERSION_NAME,
            "version_code" to BuildConfig.VERSION_CODE,
            "sdk" to Build.VERSION.SDK_INT,
        )
        if (ok != null) fields += "ok" to ok
        if (failed != null) fields += "failed" to failed
        if (ms != null) fields += "ms" to ms
        if (reasonCode != null) fields += "reason_code" to reasonCode
        if (count != null) fields += "count" to count
        if (index != null) fields += "index" to index
        if (error != null) Diagnostics.failure("app.startup_check", error, *fields.toTypedArray())
        else Diagnostics.log("app.startup_check", *fields.toTypedArray())
    }

    /**
     * Runs before MainActivity renders the main Compose screen / splash animation.
     * 1. Checks whether the previous launch died before reaching healthy completion.
     * 2. Pre-loads & verifies critical UI classes (including MathStepsKt) inside try/catch(Throwable).
     * 3. Decides whether to show the safe recovery UI instead of entering the main UI.
     */
    fun runPreflightChecks(app: Context, restored: Boolean): PreflightResult {
        if (dir == null) init(app)
        val started = System.nanoTime()
        launchStartedAtMs = System.currentTimeMillis()
        launchHealthyMarked = false
        recordStage("preflight", phase = "start")

        var failures = inspectAndBeginLaunchState()
        val verifyFailure = verifyCriticalClasses(app.classLoader)
        val elapsedMs = (System.nanoTime() - started) / 1_000_000L

        if (verifyFailure != null) {
            failures = (failures + 1).coerceAtLeast(1)
            synchronized(lock) {
                consecutiveFailuresCache = failures
                writeLaunchState(inProgress = false, failures = failures, lastStage = "class_verify")
            }
            val report = persistCrash(
                reasonCode = REASON_PREFLIGHT_CLASS_VERIFY,
                stage = "class_verify",
                error = verifyFailure.error,
                targetIndex = verifyFailure.index,
                targetName = verifyFailure.targetName,
                consecutiveFailures = failures,
            )
            recordStage(
                "preflight",
                phase = "error",
                ok = false,
                failed = true,
                error = verifyFailure.error,
                ms = elapsedMs,
                reasonCode = REASON_PREFLIGHT_CLASS_VERIFY,
                index = verifyFailure.index,
                count = failures,
            )
            return PreflightResult(
                ok = false,
                shouldShowRecovery = true,
                pendingReport = report,
                consecutiveFailures = failures,
                durationMs = elapsedMs,
            )
        }

        val pending = pendingCrash()
        val shouldRecover = !restored && failures >= RECOVERY_FAILURE_THRESHOLD && pending != null
        recordStage(
            "preflight",
            phase = "done",
            ok = !shouldRecover,
            failed = shouldRecover,
            ms = elapsedMs,
            count = failures,
        )
        return PreflightResult(
            ok = !shouldRecover,
            shouldShowRecovery = shouldRecover,
            pendingReport = pending,
            consecutiveFailures = failures,
            durationMs = elapsedMs,
        )
    }

    /** Records a synchronous failure thrown while entering setContent / main screen. */
    fun recordMainContentFailure(error: Throwable): CrashReport {
        val failures = synchronized(lock) {
            consecutiveFailuresCache = (consecutiveFailuresCache + 1).coerceAtLeast(1)
            writeLaunchState(inProgress = false, failures = consecutiveFailuresCache, lastStage = "set_content")
            consecutiveFailuresCache
        }
        val report = persistCrash(
            reasonCode = REASON_SET_CONTENT_ERROR,
            stage = "set_content",
            error = error,
            targetIndex = -1,
            targetName = "",
            consecutiveFailures = failures,
        )
        recordStage(
            "set_content",
            phase = "error",
            ok = false,
            failed = true,
            error = error,
            reasonCode = REASON_SET_CONTENT_ERROR,
            count = failures,
        )
        return report
    }

    /** Marks the current launch healthy once the splash/initial screen has settled. */
    fun markLaunchHealthy(restored: Boolean = false) {
        if (launchHealthyMarked) return
        launchHealthyMarked = true
        val elapsedMs = (System.currentTimeMillis() - launchStartedAtMs).coerceAtLeast(0L)
        synchronized(lock) {
            consecutiveFailuresCache = 0
            writeLaunchState(inProgress = false, failures = 0, lastStage = "runtime")
        }
        currentStage = "runtime"
        val safe = LogPolicy.entry(
            JSONObject()
                .put("t", System.currentTimeMillis())
                .put("ev", "app.startup_ready")
                .put("stage", "splash")
                .put("phase", "done")
                .put("ms", elapsedMs)
                .put("restored", restored)
                .put("ok", true)
                .put("version", BuildConfig.VERSION_NAME)
                .put("version_code", BuildConfig.VERSION_CODE)
        )
        if (safe != null) {
            synchronized(lock) {
                if (breadcrumbs.size >= MAX_BREADCRUMBS) breadcrumbs.removeFirst()
                breadcrumbs.addLast(safe)
            }
        }
        Diagnostics.log(
            "app.startup_ready",
            "stage" to "splash",
            "phase" to "done",
            "ms" to elapsedMs,
            "restored" to restored,
            "ok" to true,
            "version" to BuildConfig.VERSION_NAME,
            "version_code" to BuildConfig.VERSION_CODE,
        )
    }

    /** Called when the user explicitly taps "通常起動を試す" on the recovery screen. */
    fun clearConsecutiveFailuresForRetry() {
        synchronized(lock) {
            consecutiveFailuresCache = 0
            writeLaunchState(inProgress = true, failures = 0, lastStage = "main_activity")
        }
        recordStage("recovery_ui", phase = "done", ok = true)
    }

    /** Called from the default UncaughtExceptionHandler before the process terminates. */
    fun recordUncaughtCrash(thread: Thread, error: Throwable) {
        runCatching {
            val stage = currentStage
            val failures = synchronized(lock) {
                if (!launchHealthyMarked) consecutiveFailuresCache = (consecutiveFailuresCache + 1).coerceAtLeast(1)
                writeLaunchState(inProgress = false, failures = consecutiveFailuresCache, lastStage = stage)
                consecutiveFailuresCache
            }
            persistCrash(
                reasonCode = REASON_UNCAUGHT_CRASH,
                stage = stage,
                error = error,
                targetIndex = -1,
                targetName = "",
                consecutiveFailures = failures,
            )
        }
    }

    fun pendingCrash(): CrashReport? = synchronized(lock) {
        val file = pendingCrashFile() ?: return null
        if (!file.isFile) return null
        runCatching { CrashReport.fromJson(JSONObject(file.readText())) }.getOrNull()
    }

    fun isDuplicateRecentlySent(crashId: String, signature: String, now: Long = System.currentTimeMillis()): Boolean =
        synchronized(lock) {
            val state = readSentState()
            val sentIds = state.optJSONArray("ids") ?: JSONArray()
            for (i in 0 until sentIds.length()) {
                if (sentIds.optString(i) == crashId) return true
            }
            if (signature.isNotBlank()) {
                val signatures = state.optJSONObject("signatures")
                val lastAt = signatures?.optLong(signature, 0L) ?: 0L
                if (lastAt > 0L && now - lastAt < DUPLICATE_SIGNATURE_COOLDOWN_MS) return true
            }
            false
        }

    fun markCrashReported(crashId: String, signature: String, now: Long = System.currentTimeMillis()) {
        synchronized(lock) {
            val state = readSentState()
            val ids = state.optJSONArray("ids") ?: JSONArray()
            val nextIds = JSONArray()
            val start = (ids.length() - 19).coerceAtLeast(0)
            for (i in start until ids.length()) nextIds.put(ids.optString(i))
            nextIds.put(crashId)
            val signatures = state.optJSONObject("signatures") ?: JSONObject()
            if (signature.isNotBlank()) signatures.put(signature, now)
            state.put("ids", nextIds).put("signatures", signatures)
            writeSentState(state)
            val current = pendingCrash()
            if (current == null || current.crashId == crashId) {
                pendingCrashFile()?.delete()
            }
        }
    }

    private data class ClassVerifyFailure(val index: Int, val targetName: String, val error: Throwable)

    private fun verifyCriticalClasses(classLoader: ClassLoader?): ClassVerifyFailure? {
        val loader = classLoader ?: StartupCrashGuard::class.java.classLoader
        PREFLIGHT_CLASS_TARGETS.forEachIndexed { index, fqcn ->
            try {
                val cls = Class.forName(fqcn, false, loader)
                // Accessing declaredMethods triggers ART class verification for bytecode defects
                // such as VerifyError without executing any Composable body.
                cls.declaredMethods.size
            } catch (error: Throwable) {
                return ClassVerifyFailure(index, fqcn.substringAfterLast('.'), error)
            }
        }
        return null
    }

    private fun inspectAndBeginLaunchState(): Int = synchronized(lock) {
        val now = System.currentTimeMillis()
        val prev = readLaunchState()
        var failures = 0
        if (prev != null) {
            val prevInProgress = prev.optBoolean("in_progress", false)
            val prevStartedAt = prev.optLong("started_at", 0L)
            val prevVersion = prev.optString("version")
            val prevFailures = prev.optInt("consecutive_failures", 0).coerceIn(0, 20)
            val prevStage = prev.optString("last_stage", "main_activity")
            val sameVersion = prevVersion == BuildConfig.VERSION_NAME
            if (sameVersion) {
                failures = prevFailures
                if (prevInProgress && prevStartedAt > 0L && now - prevStartedAt <= INCOMPLETE_LAUNCH_WINDOW_MS) {
                    failures = (failures + 1).coerceAtMost(20)
                    if (pendingCrash() == null) {
                        persistCrashUnlocked(
                            reasonCode = REASON_INCOMPLETE_LAUNCH,
                            stage = prevStage.ifBlank { "main_activity" },
                            error = null,
                            targetIndex = -1,
                            targetName = "",
                            consecutiveFailures = failures,
                        )
                    }
                    recordStage(
                        "preflight",
                        phase = "error",
                        ok = false,
                        failed = true,
                        reasonCode = REASON_INCOMPLETE_LAUNCH,
                        count = failures,
                    )
                }
            }
        }
        consecutiveFailuresCache = failures
        writeLaunchState(inProgress = true, failures = failures, lastStage = "main_activity")
        failures
    }

    private fun persistCrash(
        reasonCode: Int,
        stage: String,
        error: Throwable?,
        targetIndex: Int,
        targetName: String,
        consecutiveFailures: Int,
    ): CrashReport = synchronized(lock) {
        persistCrashUnlocked(reasonCode, stage, error, targetIndex, targetName, consecutiveFailures)
    }

    private fun persistCrashUnlocked(
        reasonCode: Int,
        stage: String,
        error: Throwable?,
        targetIndex: Int,
        targetName: String,
        consecutiveFailures: Int,
    ): CrashReport {
        val errorClass = error?.let { Diagnostics.classifyError(it) } ?: "Error"
        val causes = mutableListOf<String>()
        var cursor = error?.cause
        while (cursor != null && causes.size < MAX_CAUSE_DEPTH) {
            causes += Diagnostics.classifyError(cursor)
            cursor = cursor.cause
        }
        val stack = error?.let { Diagnostics.safeFrames(it.stackTrace) } ?: JSONArray()
        val topFrame = if (stack.length() > 0) {
            val first = stack.optJSONObject(0)
            "${first?.optString("code_file").orEmpty()}:${first?.optInt("line", 0) ?: 0}"
        } else targetName
        val signature = "${BuildConfig.VERSION_NAME}|$reasonCode|$stage|$errorClass|$topFrame"
        val mem = Diagnostics.memory()
        val crumbs = JSONArray()
        breadcrumbs.forEach { crumbs.put(JSONObject(it.toString())) }
        val crashEvent = LogPolicy.entry(
            JSONObject()
                .put("t", System.currentTimeMillis())
                .put("ev", "app.crash")
                .put("stage", stage)
                .put("error", errorClass)
                .put("failed", true)
                .put("reason_code", reasonCode)
                .put("count", consecutiveFailures)
                .put("used_mb", mem.optLong("used_mb"))
                .put("max_mb", mem.optLong("max_mb"))
                .put("version", BuildConfig.VERSION_NAME)
                .put("version_code", BuildConfig.VERSION_CODE)
                .put("sdk", Build.VERSION.SDK_INT)
                .put("stack", stack)
        )
        if (crashEvent != null) crumbs.put(crashEvent)
        val report = CrashReport(
            crashId = UUID.randomUUID().toString(),
            signature = signature,
            reasonCode = reasonCode,
            stage = stage,
            errorClass = errorClass,
            causeClasses = causes,
            targetIndex = targetIndex,
            targetName = targetName,
            appVersion = BuildConfig.VERSION_NAME,
            versionCode = BuildConfig.VERSION_CODE,
            sdkInt = Build.VERSION.SDK_INT,
            abi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
            consecutiveFailures = consecutiveFailures,
            usedMb = mem.optLong("used_mb"),
            maxMb = mem.optLong("max_mb"),
            occurredAt = System.currentTimeMillis(),
            stack = stack,
            breadcrumbs = crumbs,
        )
        runCatching {
            pendingCrashFile()?.let { target ->
                target.parentFile?.mkdirs()
                target.writeText(report.toJson().toString())
            }
        }
        return report
    }

    private fun launchStateFile(): File? = dir?.let { File(it, LAUNCH_STATE_FILE) }
    private fun pendingCrashFile(): File? = dir?.let { File(it, PENDING_CRASH_FILE) }
    private fun sentStateFile(): File? = dir?.let { File(it, SENT_STATE_FILE) }

    private fun readLaunchState(): JSONObject? = runCatching {
        val file = launchStateFile() ?: return null
        if (!file.isFile) return null
        JSONObject(file.readText())
    }.getOrNull()

    private fun writeLaunchState(inProgress: Boolean, failures: Int, lastStage: String) {
        runCatching {
            val file = launchStateFile() ?: return
            file.parentFile?.mkdirs()
            val json = JSONObject()
                .put("in_progress", inProgress)
                .put("started_at", System.currentTimeMillis())
                .put("version", BuildConfig.VERSION_NAME)
                .put("version_code", BuildConfig.VERSION_CODE)
                .put("consecutive_failures", failures)
                .put("last_stage", lastStage)
            file.writeText(json.toString())
        }
    }

    private fun readSentState(): JSONObject = runCatching {
        val file = sentStateFile() ?: return JSONObject()
        if (!file.isFile) return JSONObject()
        JSONObject(file.readText())
    }.getOrDefault(JSONObject())

    private fun writeSentState(state: JSONObject) {
        runCatching {
            val file = sentStateFile() ?: return
            file.parentFile?.mkdirs()
            file.writeText(state.toString())
        }
    }
}
