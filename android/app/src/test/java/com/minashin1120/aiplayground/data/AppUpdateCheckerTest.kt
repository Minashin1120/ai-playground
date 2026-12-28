package com.minashin1120.aiplayground.data

import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.OkHttpClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class AppUpdateCheckerTest {
    @Test fun onlyNewestStableAndroidReleaseIsSelected() {
        val payload = """
            [
              {"tag_name":"v4.8.999","draft":false,"prerelease":false},
              {"tag_name":"android-v1.14.0","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":12345},
                {"name":"app-release.apk.sha256","size":80}
              ]},
              {"tag_name":"android-v1.15.0","draft":false,"prerelease":true,"assets":[]},
              {"tag_name":"android-v1.13.9","draft":false,"prerelease":false,"assets":[]}
            ]
        """.trimIndent()

        val update = latestAndroidUpdateFromJson(payload, "1.13.4")

        assertEquals("1.14.0", update?.versionName)
        assertEquals("android-v1.14.0", update?.tagName)
        assertEquals("https://github.com/Minashin1120/ai-playground/releases/download/android-v1.14.0/app-release.apk", update?.apkUrl)
        assertEquals("https://github.com/Minashin1120/ai-playground/releases/download/android-v1.14.0/app-release.apk.sha256", update?.checksumUrl)
        assertEquals(12345L, update?.apkSizeBytes)
    }

    @Test fun releaseBodyIsUsedAsUpdateNotes() {
        val payload = """
            [
              {"tag_name":"android-v1.20.0","draft":false,"prerelease":false,
               "body":"- 変更点1\r\n- 変更点2\n\n","assets":[
                {"name":"app-release.apk"},
                {"name":"app-release.apk.sha256"}
              ]}
            ]
        """.trimIndent()

        assertEquals("- 変更点1\n- 変更点2", latestAndroidUpdateFromJson(payload, "1.19.0")?.releaseNotes)
    }

    @Test fun blankReleaseBodyHasNoUpdateNotes() {
        val payload = """
            [
              {"tag_name":"android-v1.20.0","draft":false,"prerelease":false,"body":"   \n",
               "assets":[
                {"name":"app-release.apk"},
                {"name":"app-release.apk.sha256"}
              ]}
            ]
        """.trimIndent()

        assertNull(latestAndroidUpdateFromJson(payload, "1.19.0")?.releaseNotes)
    }

    @Test fun olderAndroidReleaseDoesNotTriggerUpdate() {
        val payload = """[{"tag_name":"android-v1.13.4","draft":false,"prerelease":false,"assets":[]}]"""

        assertNull(latestAndroidUpdateFromJson(payload, "1.13.4"))
    }

    @Test fun malformedVersionsAndDraftsAreIgnored() {
        val payload = """
            [
              {"tag_name":"android-vnext","draft":false,"prerelease":false},
              {"tag_name":"android-v1.20.0","draft":true,"prerelease":false,"assets":[]},
              {"tag_name":"android-v1.19.0","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk"},
                {"name":"app-release.apk.sha256"}
              ]}
            ]
        """.trimIndent()

        assertEquals("1.19.0", latestAndroidUpdateFromJson(payload, "1.13.4")?.versionName)
    }

    @Test fun releaseWithoutRequiredAssetsIsIgnored() {
        val payload = """
            [
              {"tag_name":"android-v1.20.0","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk"}
              ]},
              {"tag_name":"android-v1.19.0","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk"},
                {"name":"app-release.apk.sha256"}
              ]}
            ]
        """.trimIndent()

        assertEquals("1.19.0", latestAndroidUpdateFromJson(payload, "1.13.4")?.versionName)
    }

    @Test fun selectsPreferredAbiSplitAssetWhenAvailable() {
        val payload = """
            [
              {"tag_name":"android-v1.74.29","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":46000000},
                {"name":"app-release.apk.sha256","size":80},
                {"name":"app-arm64-v8a-release.apk","size":32000000},
                {"name":"app-arm64-v8a-release.apk.sha256","size":80},
                {"name":"app-armeabi-v7a-release.apk","size":27000000},
                {"name":"app-armeabi-v7a-release.apk.sha256","size":80}
              ]}
            ]
        """.trimIndent()

        val arm64 = latestAndroidUpdateFromJson(payload, "1.74.28", listOf("arm64-v8a", "armeabi-v7a"))
        assertEquals(
            "arm64-v8a device should pick arm64 split APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.74.29/app-arm64-v8a-release.apk",
            arm64?.apkUrl,
        )
        assertEquals(
            "arm64-v8a device should pick arm64 checksum",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.74.29/app-arm64-v8a-release.apk.sha256",
            arm64?.checksumUrl,
        )
        assertEquals("arm64-v8a split size should match", 32000000L, arm64?.apkSizeBytes)

        val arm32 = latestAndroidUpdateFromJson(payload, "1.74.28", listOf("armeabi-v7a", "armeabi"))
        assertEquals(
            "armeabi-v7a device should pick armeabi-v7a split APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.74.29/app-armeabi-v7a-release.apk",
            arm32?.apkUrl,
        )
        assertEquals("armeabi-v7a split size should match", 27000000L, arm32?.apkSizeBytes)
    }

    @Test fun fallsBackToUniversalAssetWhenSplitMissingOrUnsupportedAbi() {
        val payload = """
            [
              {"tag_name":"android-v1.74.29","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":46000000},
                {"name":"app-release.apk.sha256","size":80},
                {"name":"app-arm64-v8a-release.apk","size":32000000}
              ]}
            ]
        """.trimIndent()

        val missingChecksum = latestAndroidUpdateFromJson(payload, "1.74.28", listOf("arm64-v8a"))
        assertEquals(
            "missing split checksum should fall back to universal APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.74.29/app-release.apk",
            missingChecksum?.apkUrl,
        )

        val unsupportedAbi = latestAndroidUpdateFromJson(payload, "1.74.28", listOf("x86_64"))
        assertEquals(
            "unsupported ABI should fall back to universal APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.74.29/app-release.apk",
            unsupportedAbi?.apkUrl,
        )
    }

    @Test fun timedOutReleaseLookupStillFinishes() {
        MockWebServer().use { server ->
            server.start()
            val checker = AppUpdateChecker(
                client = OkHttpClient.Builder()
                    .callTimeout(1, TimeUnit.SECONDS)
                    .connectTimeout(1, TimeUnit.SECONDS)
                    .readTimeout(1, TimeUnit.SECONDS)
                    .build(),
                releasesUrl = server.url("/releases").toString(),
            )
            val done = CountDownLatch(1)
            var result: AppUpdateCheckResult? = null
            checker.check("1.0.0") {
                result = it
                done.countDown()
            }
            assertTrue(done.await(5, TimeUnit.SECONDS))
            assertTrue(result is AppUpdateCheckResult.Failed)
        }
    }

    @Test fun emptyReleaseListIsUpToDate() {
        MockWebServer().use { server ->
            server.start()
            server.enqueue(MockResponse.Builder()
                .addHeader("Content-Type", "application/json")
                .body("[]").build())
            val checker = AppUpdateChecker(
                releasesUrl = server.url("/releases").toString(),
            )
            val done = CountDownLatch(1)
            var result: AppUpdateCheckResult? = null
            checker.check("1.0.0") {
                result = it
                done.countDown()
            }
            assertTrue("check should finish within timeout", done.await(5, TimeUnit.SECONDS))
            assertTrue("expected UpToDate, got $result", result is AppUpdateCheckResult.UpToDate)
        }
    }

    @Test fun pythonEditionSelectsPythonAssetsAndNeverFallsBackToStandard() {
        val payload = """
            [
              {"tag_name":"android-v1.80.1","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":35000000},
                {"name":"app-release.apk.sha256","size":80},
                {"name":"app-arm64-v8a-release.apk","size":30000000},
                {"name":"app-arm64-v8a-release.apk.sha256","size":80},
                {"name":"app-python-release.apk","size":75000000},
                {"name":"app-python-release.apk.sha256","size":80},
                {"name":"app-python-arm64-v8a-release.apk","size":68000000},
                {"name":"app-python-arm64-v8a-release.apk.sha256","size":80}
              ]}
            ]
        """.trimIndent()

        val py = latestAndroidUpdateFromJson(payload, "1.80.0", listOf("arm64-v8a"), AppEdition.PYTHON)
        assertEquals(
            "python edition should select app-python arm64 split APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.80.1/app-python-arm64-v8a-release.apk",
            py?.apkUrl,
        )
        assertEquals("python edition should be recorded on AppUpdate", AppEdition.PYTHON, py?.edition)

        val std = latestAndroidUpdateFromJson(payload, "1.80.0", listOf("arm64-v8a"), AppEdition.STANDARD)
        assertEquals(
            "standard edition should select standard arm64 split APK",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.80.1/app-arm64-v8a-release.apk",
            std?.apkUrl,
        )
        assertEquals("standard edition should be recorded on AppUpdate", AppEdition.STANDARD, std?.edition)
    }

    @Test fun pythonEditionReportsPendingWhenTwoStageReleaseOnlyHasStandardAssets() {
        val payload = """
            [
              {"tag_name":"android-v1.80.2","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":35000000},
                {"name":"app-release.apk.sha256","size":80},
                {"name":"app-arm64-v8a-release.apk","size":30000000},
                {"name":"app-arm64-v8a-release.apk.sha256","size":80}
              ]}
            ]
        """.trimIndent()

        val result = checkAndroidUpdateFromJson(payload, "1.80.1", listOf("arm64-v8a"), AppEdition.PYTHON)
        assertTrue("expected PendingEditionBuild while python assets are building, got $result", result is AppUpdateCheckResult.PendingEditionBuild)
        val pending = result as AppUpdateCheckResult.PendingEditionBuild
        assertEquals("pending version should match standard release", "1.80.2", pending.versionName)
        assertEquals("pending edition should be PYTHON", AppEdition.PYTHON, pending.edition)
    }

    @Test fun editionSwitchAllowsSameVersionForOppositeEdition() {
        val payload = """
            [
              {"tag_name":"android-v1.80.1","draft":false,"prerelease":false,"assets":[
                {"name":"app-release.apk","size":35000000},
                {"name":"app-release.apk.sha256","size":80},
                {"name":"app-python-release.apk","size":75000000},
                {"name":"app-python-release.apk.sha256","size":80}
              ]}
            ]
        """.trimIndent()

        val switched = editionSwitchUpdateFromJson(payload, "1.80.1", AppEdition.PYTHON, listOf("x86_64"))
        assertTrue("expected Available for edition switch, got $switched", switched is AppUpdateCheckResult.Available)
        val update = (switched as AppUpdateCheckResult.Available).update
        assertEquals("edition switch should target PYTHON", AppEdition.PYTHON, update.edition)
        assertTrue("edition switch flag should be true", update.isEditionSwitch)
        assertEquals(
            "universal python APK should be selected for unsupported split ABI",
            "https://github.com/Minashin1120/ai-playground/releases/download/android-v1.80.1/app-python-release.apk",
            update.apkUrl,
        )
    }
}
