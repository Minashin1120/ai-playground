package com.minashin1120.aiplayground

import com.minashin1120.aiplayground.data.ApiException
import com.minashin1120.aiplayground.data.direct.DirectHttp
import com.minashin1120.aiplayground.data.direct.DirectRouter
import com.minashin1120.aiplayground.data.local.LocalSettingsStore
import com.minashin1120.aiplayground.data.python.EmbeddedPythonExecutor
import com.minashin1120.aiplayground.data.python.PythonInputImage
import com.minashin1120.aiplayground.data.python.PythonRunResult
import com.minashin1120.aiplayground.data.python.UnavailablePythonExecutor
import com.minashin1120.aiplayground.data.secure.EncryptedFileStore
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import javax.crypto.KeyGenerator

class ServerDownFallbackTest {
    @get:Rule val folder = TemporaryFolder()

    private fun settingsWithKeys(vararg keys: Pair<String, String>): LocalSettingsStore {
        fun crypto(id: Byte): EncryptedFileStore {
            val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
            return EncryptedFileStore(byteArrayOf(id)) { key }
        }
        val store = LocalSettingsStore(folder.newFolder(), crypto(1), crypto(2))
        if (keys.isNotEmpty()) {
            val secrets = JSONObject()
            keys.forEach { (k, v) -> secrets.put(k, v) }
            store.importSecrets(secrets, overwrite = true)
        }
        return store
    }

    private val availablePython = object : EmbeddedPythonExecutor {
        override val isAvailable: Boolean = true
        override suspend fun execute(code: String, inputImages: List<PythonInputImage>, timeoutMs: Long) = PythonRunResult("ok")
        override fun release() = Unit
    }

    @Test fun classifiesServerDownErrorsAccurately() {
        assertTrue("503 should be treated as server down", ServerDownFallback.isServerDownError(ApiException(503, JSONObject())))
        assertTrue("502 should be treated as server down", ServerDownFallback.isServerDownError(ApiException(502, JSONObject())))
        assertTrue("IOException should be treated as server down", ServerDownFallback.isServerDownError(IOException("timeout")))
        assertFalse("400 must not trigger server-down fallback", ServerDownFallback.isServerDownError(ApiException(400, JSONObject())))
        assertFalse("401 must not trigger server-down fallback", ServerDownFallback.isServerDownError(ApiException(401, JSONObject())))
    }

    @Test fun allowsFallbackWithDeviceKeyAndEmbeddedPython() {
        val settings = settingsWithKeys("deepseek_key" to "sk-ds-test", "openai_key" to "sk-oa-test")
        val router = DirectRouter(DirectHttp())
        val dsPython = JSONObject().put("model", "deepseek-v4.1-flash").put("enable_python", true)

        assertTrue(
            "DeepSeek with Python ON should allow server-down fallback in embedded Python edition",
            ServerDownFallback.canFallback(dsPython, settings, router, { "chat" }, availablePython),
        )
        assertFalse(
            "DeepSeek with Python ON must not fallback in standard edition without embedded Python",
            ServerDownFallback.canFallback(dsPython, settings, router, { "chat" }, UnavailablePythonExecutor),
        )
        val oaPython = JSONObject().put("model", "gpt-5.4").put("enable_python", true)
        assertTrue(
            "OpenAI uses cloud code_interpreter so fallback works even in standard edition",
            ServerDownFallback.canFallback(oaPython, settings, router, { "chat" }, UnavailablePythonExecutor),
        )
    }

    @Test fun blocksFallbackForServerOnlyFeaturesOrMissingKeys() {
        val settings = settingsWithKeys("deepseek_key" to "sk-ds-test")
        val router = DirectRouter(DirectHttp())

        assertFalse(
            "Coding mode must not fallback",
            ServerDownFallback.canFallback(JSONObject().put("model", "deepseek-v4.1-flash").put("coding_mode", true), settings, router, { "chat" }, availablePython),
        )
        assertFalse(
            "MCP must not fallback",
            ServerDownFallback.canFallback(JSONObject().put("model", "deepseek-v4.1-flash").put("enable_mcp", true), settings, router, { "chat" }, availablePython),
        )
        assertFalse(
            "Missing device API key must not fallback",
            ServerDownFallback.canFallback(JSONObject().put("model", "grok-4.5-fast").put("enable_python", true), settings, router, { "chat" }, availablePython),
        )
    }
}
