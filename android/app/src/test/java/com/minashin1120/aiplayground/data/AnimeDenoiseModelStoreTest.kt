package com.minashin1120.aiplayground.data

import kotlinx.coroutines.runBlocking
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.OkHttpClient
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest

class AnimeDenoiseModelStoreTest {
    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    @Test
    fun downloadsFromServerVerifiesSha256AndReusesCache() = runBlocking {
        val payload = "fake-onnx-model-bytes-v1".encodeToByteArray()
        val expectedHash = sha256(payload)
        val dir = Files.createTempDirectory("denoise-model-test").toFile()
        try {
            MockWebServer().use { server ->
                server.enqueue(MockResponse.Builder().code(200).body(payload.decodeToString()).build())
                server.start()
                val store = AnimeDenoiseModelStore(
                    modelsDir = dir,
                    expectedSha256 = expectedHash,
                    fallbackUrl = "",
                    client = OkHttpClient(),
                )
                val baseUrl = server.url("/").toString().trimEnd('/')
                val file = store.ensureModel(baseUrl)
                assertTrue(file.isFile)
                assertEquals(payload.size.toLong(), file.length())
                val req = server.takeRequest()
                assertEquals(AnimeDenoiseModelStore.SERVER_MODEL_PATH, req.target)
                assertNull("Must not send Authorization header for public model", req.headers["Authorization"])

                // Second call must hit cache without another network request.
                val cached = store.ensureModel(baseUrl)
                assertEquals(file.absolutePath, cached.absolutePath)
                assertEquals(1, server.requestCount)
            }
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun fallsBackWhenServerReturns404AndRejectsCorruptHash() = runBlocking {
        val payload = "fallback-onnx-model-bytes".encodeToByteArray()
        val expectedHash = sha256(payload)
        val dir = Files.createTempDirectory("denoise-model-fallback").toFile()
        try {
            MockWebServer().use { server ->
                server.enqueue(MockResponse.Builder().code(404).body("missing").build())
                server.enqueue(MockResponse.Builder().code(200).body(payload.decodeToString()).build())
                server.start()
                val baseUrl = server.url("/").toString().trimEnd('/')
                val fallbackUrl = server.url("/fallback/esrgan.onnx").toString()
                val store = AnimeDenoiseModelStore(
                    modelsDir = dir,
                    expectedSha256 = expectedHash,
                    fallbackUrl = fallbackUrl,
                    client = OkHttpClient(),
                )
                val file = store.ensureModel(baseUrl)
                assertTrue(file.isFile)
                assertEquals(2, server.requestCount)
            }

            // Tampered bytes must fail SHA-256 verification and not persist.
            val dir2 = Files.createTempDirectory("denoise-model-tampered").toFile()
            try {
                MockWebServer().use { server ->
                    server.enqueue(MockResponse.Builder().code(200).body("tampered-bytes").build())
                    server.start()
                    val store = AnimeDenoiseModelStore(
                        modelsDir = dir2,
                        expectedSha256 = expectedHash,
                        fallbackUrl = "",
                        client = OkHttpClient(),
                    )
                    try {
                        store.ensureModel(server.url("/").toString().trimEnd('/'))
                        fail("Expected SHA-256 mismatch IOException")
                    } catch (_: IOException) {
                        assertTrue(!File(dir2, AnimeDenoiseModelStore.MODEL_FILENAME).exists())
                    }
                }
            } finally {
                dir2.deleteRecursively()
            }
        } finally {
            dir.deleteRecursively()
        }
    }
}
