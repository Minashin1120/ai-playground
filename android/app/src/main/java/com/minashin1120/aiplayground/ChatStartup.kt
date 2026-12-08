package com.minashin1120.aiplayground

import android.content.SharedPreferences
import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.ConnectionStatus
import com.minashin1120.aiplayground.data.HistoryCacheMode
import com.minashin1120.aiplayground.data.LOW_BANDWIDTH_PREF_KEY
import com.minashin1120.aiplayground.data.PlaygroundApi
import com.minashin1120.aiplayground.data.ServerOrigin
import com.minashin1120.aiplayground.data.StoredSession
import com.minashin1120.aiplayground.data.TokenStore
import com.minashin1120.aiplayground.data.compressionSettingsFrom
import com.minashin1120.aiplayground.data.normalizeLowBandwidthPreference
import com.minashin1120.aiplayground.data.parseServerInfo
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * 起動時の復元と再接続だけを持つ（Web の初期化と接続バナーの「再接続」）。
 * 端末内のプロフィール・保存済みアカウント・サーバー情報を読み、失敗は
 * `ChatSessionLifecycle` の通知・後始末へ委ねる。画面の状態は `mutable` へ書く。
 */
internal class ChatStartup(
    private val state: StateFlow<ChatState>,
    private val mutable: MutableStateFlow<ChatState>,
    private val scope: CoroutineScope,
    private val prefs: SharedPreferences,
    private val store: TokenStore,
    private val api: PlaygroundApi,
    private val profiles: ChatProfiles,
    private val lowBandwidth: ChatLowBandwidth,
    private val accountSetup: ChatAccountSetup,
    private val banState: ChatBanState,
    private val lifecycle: ChatSessionLifecycle,
    private val preferences: ChatPreferences,
    private val connection: ChatConnectionMonitor,
    private val hasSession: () -> Boolean,
    private val notify: (String) -> Unit,
    private val reloadThread: suspend (String) -> Unit,
    private val saveSession: (StoredSession?) -> Unit,
) {
    /** True while [start] is still running its initial load so recovery probes do not duplicate it. */
    @Volatile
    var startupRunning: Boolean = false
        private set

    /** True when the initial online account load failed and should be retried once connectivity returns. */
    @Volatile
    var needsOnlineReload: Boolean = false
        private set

    private var reloadJob: Job? = null

    private suspend fun fetchServerConfig() {
        val config = try {
            api.get("/api/mobile/v1/config")
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            return
        }
        val info = parseServerInfo(ServerOrigin.current, config)
        if (info != null) profiles.applyServerInfo(info) else mutable.update { it.copy(
            googleServerClientId = config.optString("google_server_client_id"),
            integrityProjectNumber = config.optString("play_integrity_cloud_project_number"),
        ) }
    }

    /** The `init` block of the view model: restore the profile, the saved session and the server config. */
    fun start() = scope.launch {
        startupRunning = true
        try {
            mutable.update { it.copy(compression = compressionSettingsFrom(prefs),
                lowBandwidthPreference = normalizeLowBandwidthPreference(prefs.getString(LOW_BANDWIDTH_PREF_KEY, "auto"))) }
            lowBandwidth.recompute(false)
            mutable.update { it.copy(
                historyCacheMode = HistoryCacheMode.from(prefs.getString("offline_history_cache_mode", HistoryCacheMode.VIEWED.value)),
                cacheMobileDataAllowed = prefs.getBoolean("offline_cache_mobile_data", false),
            ) }
            profiles.restoreServerOrigin(withContext(Dispatchers.IO) { store.loadForOffline() }?.origin
                ?: prefs.getString(ChatViewModel.PREF_SERVER_ORIGIN, null))
            if (prefs.getString(ChatViewModel.PREF_PROFILE_MODE, ChatViewModel.PROFILE_SERVER) == ChatViewModel.PROFILE_LOCAL) {
                // The no-account profile never contacts the Playground server.
                profiles.enterLocalProfile()
                mutable.update { it.copy(starting = false) }
                return@launch
            }
            val session: StoredSession? = withContext(Dispatchers.IO) { store.load() ?: store.loadForOffline() }
            saveSession(session)
            // A signed-in account is shown from the device cache at once; the server refreshes it in the background,
            // so the startup spinner never waits for the sequential requests below.
            if (session != null && accountSetup.restoreOfflineAccount(asOffline = false)) mutable.update { it.copy(starting = false) }
            fetchServerConfig()
            if (session != null) {
                try {
                    accountSetup.loadAccount()
                    needsOnlineReload = false
                } catch (error: CancellationException) {
                    throw error
                } catch (error: Exception) {
                    val terminal = error is ApiException && (error.code == "banned" || error.code == "setup_required" || error.status == 401)
                    if (error is ApiException && error.code == "banned") banState.enter(error)
                    else if (error is ApiException && error.code == "setup_required") accountSetup.loadSetup()
                    else if (error is ApiException && error.status == 401) lifecycle.clearSession()
                    else needsOnlineReload = true
                    if (!terminal) {
                        if (!accountSetup.restoreOfflineAccount()) lifecycle.report(error)
                    }
                }
            }
            preferences.refreshOfflineCacheStats()
            mutable.update { it.copy(starting = false) }
        } finally {
            startupRunning = false
        }
    }

    /** Retries the online startup load once connectivity recovers after an offline startup. */
    fun refreshOnlineIfNeeded() {
        if (!needsOnlineReload || startupRunning || reloadJob?.isActive == true) return
        if (!hasSession() || state.value.localProfile || state.value.banned || state.value.setupRequired) {
            needsOnlineReload = false
            return
        }
        reloadJob = scope.launch {
            try {
                fetchServerConfig()
                accountSetup.loadAccount()
                needsOnlineReload = false
                preferences.refreshOfflineCacheStats()
            } catch (e: CancellationException) {
                throw e
            } catch (error: Exception) {
                if (error is ApiException && error.code == "banned") {
                    needsOnlineReload = false
                    banState.enter(error)
                } else if (error is ApiException && error.code == "setup_required") {
                    needsOnlineReload = false
                    accountSetup.loadSetup()
                } else if (error is ApiException && error.status == 401) {
                    needsOnlineReload = false
                    lifecycle.clearSession()
                }
            }
        }
    }

    /** Clears the offline banner and retries the last account or history load. */
    fun reconnect() {
        connection.cancelRecoveredHide()
        mutable.update { it.copy(offline = false, connectionStatus = ConnectionStatus.UNKNOWN, connectionMessage = "", connectionBannerVisible = false) }
        scope.launch {
            try {
                if (!hasSession()) notify("再接続するにはログインしてください。") else {
                    fetchServerConfig()
                    accountSetup.loadAccount()
                    needsOnlineReload = false
                    state.value.selected?.let { reloadThread(it.id) }
                }
                connection.probe()
            } catch (e: Exception) { lifecycle.report(e) }
        }
    }
}
