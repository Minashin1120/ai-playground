package com.minashin1120.aiplayground

import android.content.pm.PackageInstaller
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AppUpdateInstallerTest {
    @Test fun pendingUserActionFallsBackToConfirmationPrompt() {
        assertEquals(
            InstallResultAction.RequestUserAction,
            classifyInstallResult(PackageInstaller.STATUS_PENDING_USER_ACTION),
        )
    }

    @Test fun successAndAbortedMapToDistinctActions() {
        assertEquals(InstallResultAction.Success, classifyInstallResult(PackageInstaller.STATUS_SUCCESS))
        assertEquals(InstallResultAction.Aborted, classifyInstallResult(PackageInstaller.STATUS_FAILURE_ABORTED))
    }

    @Test fun failureStatusesMapToJapaneseMessages() {
        val statuses = listOf(
            PackageInstaller.STATUS_FAILURE,
            PackageInstaller.STATUS_FAILURE_BLOCKED,
            PackageInstaller.STATUS_FAILURE_CONFLICT,
            PackageInstaller.STATUS_FAILURE_INCOMPATIBLE,
            PackageInstaller.STATUS_FAILURE_INVALID,
            PackageInstaller.STATUS_FAILURE_STORAGE,
            PackageInstaller.STATUS_FAILURE_TIMEOUT,
            999,
        )
        statuses.forEach { status ->
            val result = classifyInstallResult(status)
            assertTrue("expected Failure for status=$status, got $result", result is InstallResultAction.Failure)
            assertTrue((result as InstallResultAction.Failure).message.isNotBlank())
        }
    }

    @Test fun sessionCurrentAllowsCallbackWhenNoSessionIsTracked() {
        AppUpdateInstaller.clearActiveSession(-1)
        assertTrue(AppUpdateInstaller.isSessionCurrent(42))
        assertTrue(AppUpdateInstaller.isSessionCurrent(-1))
    }
}
