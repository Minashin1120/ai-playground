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

    fun recommendedTileSize(): Int {
        if (!libraryLoaded) return 128
        return try {
            nativeRecommendedTileSize()
        } catch (_: Throwable) {
            128
        }
    }

    @JvmStatic
    external fun nativeIsVulkanAvailable(): Boolean

    @JvmStatic
    external fun nativeRecommendedTileSize(): Int

    @JvmStatic
    external fun nativeCreate(paramPath: String, binPath: String, scale: Int, prepadding: Int): Long

    @JvmStatic
    external fun nativeDestroy(handle: Long)

    @JvmStatic
    external fun nativeProcessImage(
        handle: Long,
        inPixels: ByteArray,
        w: Int,
        h: Int,
        channels: Int,
        tileSize: Int,
        callback: Waifu2xNcnnCallback,
    ): Int
}
