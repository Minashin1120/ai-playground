package com.minashin1120.aiplayground.data.python

import android.content.Context

/** Standard edition (no embedded Python bundled). */
object PythonRuntimeProvider {
    fun create(@Suppress("UNUSED_PARAMETER") context: Context): EmbeddedPythonExecutor = UnavailablePythonExecutor
}
