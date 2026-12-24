package com.minashin1120.aiplayground

import android.annotation.SuppressLint
import android.content.Context
import android.os.Build
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

private const val BACKDROP_BLUR_PREFS = "backdrop_blur_setting"
private const val BACKDROP_BLUR_ENABLED_KEY = "enabled"
private const val BACKDROP_BLUR_TAG = "BackdropBlur"

/** Numeric value of Build.VERSION_CODES_FULL.CINNAMON_BUN_2 (Android 17 QPR2, SDK 37.2). */
internal const val ANDROID_17_QPR2_SDK_FULL = 3700002

private val backdropBlurLock = Any()

@Volatile
private var backdropBlurState: MutableStateFlow<Boolean>? = null

/**
 * Returns true when the running OS supports Android 17 QPR2 (SDK 37.2) backdrop RenderEffect APIs.
 * Always checks SDK_INT >= BAKLAVA before reading SDK_INT_FULL so Android 15 or lower never throws
 * NoSuchFieldError.
 */
@SuppressLint("NewApi")
fun isBackdropBlurSupported(
    sdkInt: Int = Build.VERSION.SDK_INT,
    sdkIntFullProvider: () -> Int = { Build.VERSION.SDK_INT_FULL },
): Boolean {
    if (sdkInt < Build.VERSION_CODES.BAKLAVA) return false
    return runCatching { sdkIntFullProvider() >= ANDROID_17_QPR2_SDK_FULL }.getOrDefault(false)
}

/** Reads the on-device opt-in flag; always false on OS versions below Android 17 QPR2 (SDK 37.2). */
fun isBackdropBlurEnabled(context: Context): Boolean {
    if (!isBackdropBlurSupported()) return false
    return context.applicationContext
        .getSharedPreferences(BACKDROP_BLUR_PREFS, Context.MODE_PRIVATE)
        .getBoolean(BACKDROP_BLUR_ENABLED_KEY, false)
}

/** Observes the live opt-in state so toggling the setting updates chrome immediately without restart. */
fun observeBackdropBlurEnabled(context: Context): StateFlow<Boolean> {
    backdropBlurState?.let { return it.asStateFlow() }
    return synchronized(backdropBlurLock) {
        backdropBlurState ?: MutableStateFlow(isBackdropBlurEnabled(context)).also {
            backdropBlurState = it
        }
    }.asStateFlow()
}

/** Persists the on-device opt-in flag (ignored as false when the OS is below SDK 37.2). */
fun setBackdropBlurEnabled(context: Context, enabled: Boolean) {
    val supported = isBackdropBlurSupported()
    val effective = supported && enabled
    context.applicationContext
        .getSharedPreferences(BACKDROP_BLUR_PREFS, Context.MODE_PRIVATE)
        .edit()
        .putBoolean(BACKDROP_BLUR_ENABLED_KEY, effective)
        .apply()
    synchronized(backdropBlurLock) {
        val existing = backdropBlurState
        if (existing != null) existing.value = effective
        else backdropBlurState = MutableStateFlow(effective)
    }
    Log.i(BACKDROP_BLUR_TAG, "set enabled=$effective (requested=$enabled, supported=$supported)")
}
