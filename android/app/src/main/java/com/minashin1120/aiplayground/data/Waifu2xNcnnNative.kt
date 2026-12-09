// JNI bridge for native Tencent/ncnn Vulkan FP16 Waifu2x acceleration on Android.
package com.minashin1120.aiplayground.data

internal interface Waifu2xNcnnCallback {
    fun onProgress(doneTiles: Int, totalTiles: Int): Boolean
    fun onStripReady(outBytes: ByteArray, rowCount: Int): Boolean
}

internal object Waifu2xNcnnNative {
    private val libraryLoaded: Boolean = try {
        System.loadLibrary("waifu2x_ncnn")
        true
    } catch (_: Throwable) {
        false
    }

    fun isVulkanAvailable(): Boolean {
        if (!libraryLoaded) return false
        return try {
            nativeIsVulkanAvailable()
        } catch (_: Throwable) {
            false
        }
    }

    fun vulkanHeapBudgetMb(): Int {
        if (!libraryLoaded) return 0
        return try {
            nativeGetVulkanHeapBudgetMb().coerceAtLeast(0)
        } catch (_: Throwable) {
            0
        }
    }

    fun supportsFp16Arithmetic(): Boolean {
        if (!libraryLoaded) return false
        return try {
            nativeSupportsFp16Arithmetic()
        } catch (_: Throwable) {
            false
        }
    }

    fun recommendedTileSize(): Int {
        if (!libraryLoaded) return 256
        return try {
            nativeRecommendedTileSize()
        } catch (_: Throwable) {
            256
        }
    }

    fun isFp16ArithmeticActive(handle: Long): Boolean {
        if (!libraryLoaded || handle == 0L) return false
        return try {
            nativeIsFp16ArithmeticActive(handle)
        } catch (_: Throwable) {
            false
        }
    }

    @JvmStatic
    external fun nativeIsVulkanAvailable(): Boolean

    @JvmStatic
    external fun nativeGetVulkanHeapBudgetMb(): Int

    @JvmStatic
    external fun nativeSupportsFp16Arithmetic(): Boolean

    @JvmStatic
    external fun nativeRecommendedTileSize(): Int

    @JvmStatic
    external fun nativeIsFp16ArithmeticActive(handle: Long): Boolean

    @JvmStatic
    external fun nativeCreate(
        paramPath: String,
        binPath: String,
        cachePath: String,
        scale: Int,
        prepadding: Int,
        accelTier: Int,
    ): Long

    @JvmStatic
    external fun nativeDestroy(handle: Long)

    @JvmStatic
    external fun nativeProcessImage(
        handle: Long,
        argbPixels: IntArray,
        w: Int,
        h: Int,
        channels: Int,
        tileSize: Int,
        callback: Waifu2xNcnnCallback,
    ): Int
}
