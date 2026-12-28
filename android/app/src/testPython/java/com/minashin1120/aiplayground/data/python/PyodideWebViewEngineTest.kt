package com.minashin1120.aiplayground.data.python

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.util.Base64

class PyodideWebViewEngineTest {
    @Test fun resolvesOnlyAllowlistedVirtualAssetPaths() {
        assertEquals("pyodide_host/host.html", PyodideWebViewEngine.resolveSafeAssetPath("/host.html"))
        assertEquals("pyodide_host/worker.js", PyodideWebViewEngine.resolveSafeAssetPath("/worker.js"))
        assertEquals("pyodide/pyodide.asm.wasm", PyodideWebViewEngine.resolveSafeAssetPath("/pyodide/pyodide.asm.wasm"))
        assertNull("path traversal must be blocked", PyodideWebViewEngine.resolveSafeAssetPath("/pyodide/../secret"))
        assertNull("nested directory must be blocked", PyodideWebViewEngine.resolveSafeAssetPath("/pyodide/sub/file.js"))
        assertNull("unknown root path must be blocked", PyodideWebViewEngine.resolveSafeAssetPath("/etc/passwd"))
        assertNull("backslash must be blocked", PyodideWebViewEngine.resolveSafeAssetPath("/pyodide/a\\b.js"))
    }

    @Test fun mapsMimeTypesForPyodideAssets() {
        assertEquals("application/wasm", PyodideWebViewEngine.mimeTypeForAsset("pyodide/pyodide.asm.wasm"))
        assertEquals("application/javascript", PyodideWebViewEngine.mimeTypeForAsset("pyodide/pyodide.mjs"))
        assertEquals("application/json", PyodideWebViewEngine.mimeTypeForAsset("pyodide/pyodide-lock.json"))
        assertEquals("application/octet-stream", PyodideWebViewEngine.mimeTypeForAsset("pyodide/python_stdlib.zip"))
        assertNull("unknown extension should be rejected", PyodideWebViewEngine.mimeTypeForAsset("pyodide/foo.exe"))
    }

    @Test fun parsesWorkerResultSanitizingPathsAndValidatingImages() {
        val pngBytes = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47)
        val payload = JSONObject()
            .put("output", "File /data/user/0/com.example/secret.txt\n42")
            .put(
                "images",
                JSONArray()
                    .put(JSONObject().put("name", "plot.png").put("base64", Base64.getEncoder().encodeToString(pngBytes)))
                    .put(JSONObject().put("name", "bad.txt").put("base64", Base64.getEncoder().encodeToString(pngBytes))),
            )
            .toString()

        val result = PyodideWebViewEngine.parseWorkerResult(payload)
        assertTrue("Host path should be redacted: ${result.output}", result.output.contains("[path redacted]"))
        assertFalse("Raw /data path must not leak: ${result.output}", result.output.contains("/data/user/0"))
        assertEquals("Only valid image extension should be accepted", 1, result.images.size)
        assertEquals("plot.png", result.images.single().name)
        assertEquals("image/png", result.images.single().mime)
        assertArrayEquals(pngBytes, result.images.single().bytes)
    }
}
