package com.minashin1120.aiplayground

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

const val LOCAL_IMAGE_CHANNEL_ID = "local_image_processing"
const val EXTRA_SHOW_ANIME_DENOISE = "com.minashin1120.aiplayground.SHOW_ANIME_DENOISE"
const val EXTRA_RESUME_WAIFU2X_OVERLAY = "com.minashin1120.aiplayground.RESUME_WAIFU2X_OVERLAY"
const val EXTRA_RESUME_REALESRGAN_OVERLAY = "com.minashin1120.aiplayground.RESUME_REALESRGAN_OVERLAY"
private const val LOCAL_IMAGE_PROGRESS_NOTIFICATION_ID = 0x5556
private const val LOCAL_IMAGE_RESULT_NOTIFICATION_ID = 0x5557
private const val ACTION_START_LOCAL_IMAGE = "com.minashin1120.aiplayground.action.START_LOCAL_IMAGE"
private const val ACTION_CANCEL_LOCAL_IMAGE = "com.minashin1120.aiplayground.action.CANCEL_LOCAL_IMAGE"
private const val LOCAL_IMAGE_WAKE_LOCK_MS = 60L * 60 * 1000

fun createLocalImageNotificationChannel(context: Context) {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        val manager = context.getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(
                LOCAL_IMAGE_CHANNEL_ID,
                "画像のローカル処理",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Waifu2x・Real-ESRGAN・ノイズ除去をバックグラウンドで続行している間の進捗と完了を通知します"
            },
        )
    }
}

fun clearLocalImageResultNotification(context: Context) {
    context.getSystemService(NotificationManager::class.java).cancel(LOCAL_IMAGE_RESULT_NOTIFICATION_ID)
}

/**
 * Foreground service that keeps on-device Waifu2x overlay and Anime Denoise inference running
 * when the modal is closed, the user switches apps, or the screen turns off.
 */
class LocalImageProcessingService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var watchJob: Job? = null
    private var latestStartId = 0
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        latestStartId = startId
        val manager = (application as PlaygroundApplication).localImageJobs
        when (intent?.action) {
            ACTION_CANCEL_LOCAL_IMAGE -> {
                manager.cancelAllActive()
                leaveForeground()
                stopSelf(startId)
                return START_NOT_STICKY
            }
            ACTION_START_LOCAL_IMAGE, null -> {
                val initial = manager.bgNotification.value ?: LocalImageBgNotification(
                    kind = LocalImageJobKind.WAIFU2X_OVERLAY,
                    title = "画像をローカル処理中",
                    label = "準備中...",
                    progress = 0f,
                    running = true,
                )
                try {
                    ServiceCompat.startForeground(
                        this,
                        LOCAL_IMAGE_PROGRESS_NOTIFICATION_ID,
                        progressNotification(initial),
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC else 0,
                    )
                } catch (_: Exception) {
                    stopSelf(startId)
                    return START_NOT_STICKY
                }
                clearLocalImageResultNotification(this)
                holdCpu()
                if (watchJob?.isActive != true) {
                    watchJob = scope.launch { watch(manager) }
                }
                return START_NOT_STICKY
            }
            else -> {
                if (watchJob?.isActive != true) stopSelf(startId)
                return START_NOT_STICKY
            }
        }
    }

    private suspend fun watch(manager: LocalImageJobManager) {
        var lastPct = -1
        var lastPostedAt = 0L
        manager.bgNotification.collect { state ->
            if (state == null) {
                leaveForeground()
                stopSelf(latestStartId)
                watchJob?.cancel()
                return@collect
            }
            if (state.running) {
                val pct = (state.progress * 100f).roundToInt().coerceIn(0, 100)
                val now = SystemClock.elapsedRealtime()
                if (pct != lastPct || now - lastPostedAt >= 600L) {
                    lastPct = pct
                    lastPostedAt = now
                    postNotification(LOCAL_IMAGE_PROGRESS_NOTIFICATION_ID, progressNotification(state))
                }
            } else {
                leaveForeground()
                val inForeground = (application as PlaygroundApplication).isInForeground
                if (!inForeground || state.kind == LocalImageJobKind.WAIFU2X_OVERLAY || state.kind == LocalImageJobKind.REALESRGAN_OVERLAY) {
                    postNotification(LOCAL_IMAGE_RESULT_NOTIFICATION_ID, resultNotification(state))
                }
                stopSelf(latestStartId)
                watchJob?.cancel()
            }
        }
    }

    private fun openIntent(kind: LocalImageJobKind): PendingIntent {
        val intent = when (kind) {
            LocalImageJobKind.WAIFU2X_OVERLAY -> Intent(this, Waifu2xOverlayActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                .putExtra(EXTRA_RESUME_WAIFU2X_OVERLAY, true)
            LocalImageJobKind.REALESRGAN_OVERLAY -> Intent(this, RealEsrganOverlayActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                .putExtra(EXTRA_RESUME_REALESRGAN_OVERLAY, true)
            LocalImageJobKind.ANIME_DENOISE -> Intent(this, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP)
                .putExtra(EXTRA_SHOW_ANIME_DENOISE, true)
        }
        return PendingIntent.getActivity(
            this,
            kind.ordinal + 20,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun progressNotification(state: LocalImageBgNotification): Notification {
        val pct = (state.progress * 100f).roundToInt().coerceIn(0, 100)
        val cancel = PendingIntent.getService(
            this,
            2,
            Intent(this, LocalImageProcessingService::class.java).setAction(ACTION_CANCEL_LOCAL_IMAGE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, LOCAL_IMAGE_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_playground)
            .setContentTitle(state.title)
            .setContentText(state.label)
            .setProgress(100, pct, pct <= 0)
            .setContentIntent(openIntent(state.kind))
            .addAction(0, "キャンセル", cancel)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    private fun resultNotification(state: LocalImageBgNotification): Notification =
        NotificationCompat.Builder(this, LOCAL_IMAGE_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_playground)
            .setContentTitle(state.title)
            .setContentText(state.label)
            .setStyle(NotificationCompat.BigTextStyle().bigText(state.label))
            .setContentIntent(openIntent(state.kind))
            .setAutoCancel(true)
            .build()

    private fun postNotification(id: Int, notification: Notification) {
        if (Build.VERSION.SDK_INT >= 33 && ContextCompat.checkSelfPermission(
                this, Manifest.permission.POST_NOTIFICATIONS,
            ) != PackageManager.PERMISSION_GRANTED
        ) return
        getSystemService(NotificationManager::class.java).notify(id, notification)
    }

    private fun holdCpu() {
        if (wakeLock?.isHeld == true) return
        wakeLock = try {
            getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AIPlayground:local_image")
                .apply { setReferenceCounted(false); acquire(LOCAL_IMAGE_WAKE_LOCK_MS) }
        } catch (_: Exception) {
            null
        }
    }

    private fun leaveForeground() {
        wakeLock?.let { lock -> if (lock.isHeld) runCatching { lock.release() } }
        wakeLock = null
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        leaveForeground()
        stopSelf()
    }

    override fun onDestroy() {
        leaveForeground()
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        fun start(context: Context) {
            val intent = Intent(context, LocalImageProcessingService::class.java).setAction(ACTION_START_LOCAL_IMAGE)
            runCatching {
                ContextCompat.startForegroundService(context, intent)
            }
        }
    }
}
