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

    fun vulkanVendorEnum(): String {
        if (!libraryLoaded) return "other"
        val vendorId = try {
            nativeGetVulkanVendorId()
        } catch (_: Throwable) {
            0
        }
        return mapVulkanVendorIdToEnum(vendorId)
    }

    fun mapVulkanVendorIdToEnum(vendorId: Int): String = when (vendorId and 0xFFFF) {
        0x5143 -> "qualcomm"
        0x13B5 -> "arm"
        0x1010 -> "imagination"
        0x8086 -> "intel"
        0x1002 -> "amd"
        0x10DE -> "nvidia"
        0x106B -> "apple"
        else -> "other"
    }

    fun vulkanMaxStorageBufMb(): Int {
        if (!libraryLoaded) return 0
        return try {
            nativeGetVulkanMaxStorageBufMb().coerceAtLeast(0)
        } catch (_: Throwable) {
            0
        }
    }

    fun initDawnCache(cacheDirPath: String): Long {
        if (!libraryLoaded || cacheDirPath.isBlank()) return 0L
        return try {
            nativeInitDawnCache(cacheDirPath)
        } catch (_: Throwable) {
            0L
        }
    }

    fun dawnCacheHits(): Long {
        if (!libraryLoaded) return 0L
        return try {
            nativeGetDawnCacheHits().coerceAtLeast(0L)
        } catch (_: Throwable) {
            0L
        }
    }

    fun dawnCacheMisses(): Long {
        if (!libraryLoaded) return 0L
        return try {
            nativeGetDawnCacheMisses().coerceAtLeast(0L)
        } catch (_: Throwable) {
            0L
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

    fun isFp16ArithmeticActive(handle: Long): Boolean {
        if (!libraryLoaded || handle == 0L) return false
        return try {
            nativeIsFp16ArithmeticActive(handle)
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

    @JvmStatic
    external fun nativeIsVulkanAvailable(): Boolean

    @JvmStatic
    external fun nativeGetVulkanHeapBudgetMb(): Int

    @JvmStatic
    external fun nativeGetVulkanVendorId(): Int

    @JvmStatic
    external fun nativeGetVulkanMaxStorageBufMb(): Int

    @JvmStatic
    external fun nativeInitDawnCache(cacheDirPath: String): Long

    @JvmStatic
    external fun nativeGetDawnCacheHits(): Long

    @JvmStatic
    external fun nativeGetDawnCacheMisses(): Long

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
        tileSizeX: Int,
        tileSizeY: Int,
        callback: Waifu2xNcnnCallback,
    ): Int
}
