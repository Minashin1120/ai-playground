package com.minashin1120.aiplayground.data

import android.os.Build
import com.minashin1120.aiplayground.BuildConfig
import okhttp3.Call
import okhttp3.Callback
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

enum class AppEdition(val id: String, val assetPrefix: String, val displayLabel: String) {
    STANDARD("standard", "app", "標準版（Pythonなし）"),
    PYTHON("python", "app-python", "組み込みPython版");

    fun opposite(): AppEdition = if (this == PYTHON) STANDARD else PYTHON
}

fun currentAppEdition(): AppEdition =
    if (BuildConfig.EMBEDDED_PYTHON_ENABLED) AppEdition.PYTHON else AppEdition.STANDARD

data class AppUpdate(
    val versionName: String,
    val tagName: String,
    val apkUrl: String,
    val checksumUrl: String,
    val apkSizeBytes: Long?,
    /** GitHub Release の本文（`ci/changelogs/vX.Y.Z.md` と同じ箇条書き）。更新内容の表示に使う。 */
    val releaseNotes: String? = null,
    val edition: AppEdition = AppEdition.STANDARD,
    val isEditionSwitch: Boolean = false,
)

sealed interface AppUpdateCheckResult {
    data class Available(val update: AppUpdate) : AppUpdateCheckResult
    data class PendingEditionBuild(val versionName: String, val edition: AppEdition) : AppUpdateCheckResult
    object UpToDate : AppUpdateCheckResult
    data class Failed(val message: String) : AppUpdateCheckResult
}

private data class AppVersion(val major: Int, val minor: Int, val patch: Int) : Comparable<AppVersion> {
    override fun compareTo(other: AppVersion): Int = compareValuesBy(this, other, AppVersion::major, AppVersion::minor, AppVersion::patch)
}

private const val REPOSITORY = "Minashin1120/ai-playground"
private const val RELEASES_API_URL = "https://api.github.com/repos/$REPOSITORY/releases?per_page=100"
private val SUPPORTED_SPLIT_ABIS = setOf("arm64-v8a", "armeabi-v7a")
private val ANDROID_TAG = Regex("^android-v(\\d+)\\.(\\d+)\\.(\\d+)$")
private val VERSION_NAME = Regex("^(?:v)?(\\d+)\\.(\\d+)\\.(\\d+)(?:[-+].*)?$")

private fun parseVersion(value: String): AppVersion? {
    val match = VERSION_NAME.matchEntire(value.trim()) ?: return null
    val values = match.groupValues.drop(1).take(3).map { it.toIntOrNull() ?: return null }
    return AppVersion(values[0], values[1], values[2])
}

/** The release body is the same bullet list as `ci/changelogs/vX.Y.Z.md`; blank bodies become null. */
private fun releaseNotesFrom(body: String): String? =
    body.replace("\r\n", "\n").trim().takeIf { it.isNotEmpty() }

internal fun defaultSupportedAbis(): List<String> =
    runCatching { Build.SUPPORTED_ABIS?.toList().orEmpty() }.getOrDefault(emptyList())

private fun selectReleaseAssets(
    assets: org.json.JSONArray,
    supportedAbis: List<String>,
    edition: AppEdition,
): Triple<String, String, Long?>? {
    val sizesByName = HashMap<String, Long?>()
    for (assetIndex in 0 until assets.length()) {
        val asset = assets.optJSONObject(assetIndex) ?: continue
        val name = asset.optString("name")
        if (name.isEmpty()) continue
        sizesByName[name] = asset.optLong("size", -1L).takeIf { it > 0L }
    }
    val prefix = edition.assetPrefix
    for (abi in supportedAbis) {
        if (abi !in SUPPORTED_SPLIT_ABIS) continue
        val splitApk = "$prefix-$abi-release.apk"
        val splitChecksum = "$splitApk.sha256"
        if (splitApk in sizesByName && splitChecksum in sizesByName) {
            return Triple(splitApk, splitChecksum, sizesByName[splitApk])
        }
    }
    val universalApk = "$prefix-release.apk"
    val universalChecksum = "$universalApk.sha256"
    if (universalApk in sizesByName && universalChecksum in sizesByName) {
        return Triple(universalApk, universalChecksum, sizesByName[universalApk])
    }
    return null
}

/**
 * Evaluates GitHub releases for [edition]. Never falls back from [AppEdition.PYTHON] to
 * [AppEdition.STANDARD] so a two-stage release cannot accidentally overwrite an embedded Python build.
 */
internal fun checkAndroidUpdateFromJson(
    payload: String,
    currentVersion: String,
    supportedAbis: List<String> = defaultSupportedAbis(),
    edition: AppEdition = AppEdition.STANDARD,
): AppUpdateCheckResult {
    val current = parseVersion(currentVersion) ?: return AppUpdateCheckResult.UpToDate
    val releases = runCatching { org.json.JSONArray(payload) }.getOrNull() ?: return AppUpdateCheckResult.UpToDate
    var newest: Pair<AppVersion, AppUpdate>? = null
    var pendingEdition: Pair<AppVersion, String>? = null
    for (index in 0 until releases.length()) {
        val release = releases.optJSONObject(index) ?: continue
        if (release.optBoolean("draft") || release.optBoolean("prerelease")) continue
        val tag = release.optString("tag_name")
        val tagMatch = ANDROID_TAG.matchEntire(tag) ?: continue
        val versionName = tagMatch.groupValues.drop(1).joinToString(".")
        val version = parseVersion(versionName) ?: continue
        if (version <= current) continue
        val assets = release.optJSONArray("assets") ?: continue
        val selected = selectReleaseAssets(assets, supportedAbis, edition)
        if (selected != null) {
            if (newest?.first?.let { version <= it } == true) continue
            val (apkAsset, checksumAsset, apkSizeBytes) = selected
            newest = version to AppUpdate(
                versionName = versionName,
                tagName = tag,
                apkUrl = "https://github.com/$REPOSITORY/releases/download/$tag/$apkAsset",
                checksumUrl = "https://github.com/$REPOSITORY/releases/download/$tag/$checksumAsset",
                apkSizeBytes = apkSizeBytes,
                releaseNotes = releaseNotesFrom(release.optString("body")),
                edition = edition,
            )
        } else if (edition == AppEdition.PYTHON && selectReleaseAssets(assets, supportedAbis, AppEdition.STANDARD) != null) {
            if (pendingEdition?.first?.let { version <= it } != true) {
                pendingEdition = version to versionName
            }
        }
    }
    newest?.second?.let { return AppUpdateCheckResult.Available(it) }
    pendingEdition?.second?.let { return AppUpdateCheckResult.PendingEditionBuild(it, edition) }
    return AppUpdateCheckResult.UpToDate
}

/** Finds the newest stable Android release matching [edition] without considering Web release tags. */
internal fun latestAndroidUpdateFromJson(
    payload: String,
    currentVersion: String,
    supportedAbis: List<String> = defaultSupportedAbis(),
    edition: AppEdition = AppEdition.STANDARD,
): AppUpdate? = (checkAndroidUpdateFromJson(payload, currentVersion, supportedAbis, edition) as? AppUpdateCheckResult.Available)?.update

/** Finds the newest stable release (including [currentVersion]) carrying [targetEdition] assets for edition switching. */
internal fun editionSwitchUpdateFromJson(
    payload: String,
    currentVersion: String,
    targetEdition: AppEdition,
    supportedAbis: List<String> = defaultSupportedAbis(),
): AppUpdateCheckResult {
    val current = parseVersion(currentVersion) ?: return AppUpdateCheckResult.Failed("現在のバージョンを判別できませんでした。")
    val releases = runCatching { org.json.JSONArray(payload) }.getOrNull()
        ?: return AppUpdateCheckResult.Failed("リリース情報を解釈できませんでした。")
    var newest: Pair<AppVersion, AppUpdate>? = null
    var pendingEdition: Pair<AppVersion, String>? = null
    for (index in 0 until releases.length()) {
        val release = releases.optJSONObject(index) ?: continue
        if (release.optBoolean("draft") || release.optBoolean("prerelease")) continue
        val tag = release.optString("tag_name")
        val tagMatch = ANDROID_TAG.matchEntire(tag) ?: continue
        val versionName = tagMatch.groupValues.drop(1).joinToString(".")
        val version = parseVersion(versionName) ?: continue
        if (version < current) continue
        val assets = release.optJSONArray("assets") ?: continue
        val selected = selectReleaseAssets(assets, supportedAbis, targetEdition)
        if (selected != null) {
            if (newest?.first?.let { version <= it } == true) continue
            val (apkAsset, checksumAsset, apkSizeBytes) = selected
            newest = version to AppUpdate(
                versionName = versionName,
                tagName = tag,
                apkUrl = "https://github.com/$REPOSITORY/releases/download/$tag/$apkAsset",
                checksumUrl = "https://github.com/$REPOSITORY/releases/download/$tag/$checksumAsset",
                apkSizeBytes = apkSizeBytes,
                releaseNotes = releaseNotesFrom(release.optString("body")),
                edition = targetEdition,
                isEditionSwitch = true,
            )
        } else if (targetEdition == AppEdition.PYTHON && selectReleaseAssets(assets, supportedAbis, AppEdition.STANDARD) != null) {
            if (pendingEdition?.first?.let { version <= it } != true) {
                pendingEdition = version to versionName
            }
        }
    }
    newest?.second?.let { return AppUpdateCheckResult.Available(it) }
    pendingEdition?.second?.let { return AppUpdateCheckResult.PendingEditionBuild(it, targetEdition) }
    return AppUpdateCheckResult.Failed("${targetEdition.displayLabel}のリリースファイルが見つかりませんでした。")
}

class AppUpdateChecker(
    private val client: OkHttpClient = OkHttpClient.Builder()
        .dns(NetworkDns)
        .eventListenerFactory { NetworkTrace(context = 3) }
        .followRedirects(false)
        .followSslRedirects(false)
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(10, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.SECONDS)
        .build(),
    private val releasesUrl: String = RELEASES_API_URL,
    private val supportedAbis: () -> List<String> = { defaultSupportedAbis() },
    private val edition: () -> AppEdition = { currentAppEdition() },
) {
    private var call: Call? = null
    /** Bumped when a newer check replaces this one, or when the caller cancels it. */
    private val generation = AtomicInteger()

    fun check(currentVersion: String, onResult: (AppUpdateCheckResult) -> Unit) {
        fetchReleases(currentVersion, onResult) { body ->
            checkAndroidUpdateFromJson(body, currentVersion, supportedAbis(), edition())
        }
    }

    fun checkEditionSwitch(currentVersion: String, targetEdition: AppEdition, onResult: (AppUpdateCheckResult) -> Unit) {
        fetchReleases(currentVersion, onResult) { body ->
            editionSwitchUpdateFromJson(body, currentVersion, targetEdition, supportedAbis())
        }
    }

    private fun fetchReleases(
        currentVersion: String,
        onResult: (AppUpdateCheckResult) -> Unit,
        parse: (String) -> AppUpdateCheckResult,
    ) {
        val ticket = generation.incrementAndGet()
        call?.cancel()
        val request = Request.Builder()
            .url(releasesUrl)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28")
            .header("User-Agent", "AIPlayground-Android/$currentVersion")
            .get()
            .build()
        call = client.newCall(request).also { pending ->
            pending.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    // A call that hits callTimeout is already canceled. Ignoring that used to leave
                    // the settings row on 「確認中…」 with the button disabled.
                    if (ticket != generation.get()) return
                    onResult(AppUpdateCheckResult.Failed(dnsFailureMessage(e) ?: "更新情報を取得できませんでした。通信状態を確認してください。"))
                }

                override fun onResponse(call: Call, response: Response) {
                    if (ticket != generation.get()) {
                        response.close()
                        return
                    }
                    val result = runCatching {
                        response.use {
                            if (!it.isSuccessful) {
                                AppUpdateCheckResult.Failed("更新情報を取得できませんでした（HTTP ${it.code}）。")
                            } else {
                                parse(readBoundedUtf8(it.body.byteStream(), 2 * 1024 * 1024))
                            }
                        }
                    }.getOrElse { AppUpdateCheckResult.Failed("更新情報を解釈できませんでした。") }
                    if (ticket == generation.get()) onResult(result)
                }
            })
        }
    }

    fun cancel() {
        generation.incrementAndGet()
        call?.cancel()
        call = null
    }
}
