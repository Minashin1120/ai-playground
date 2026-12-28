package com.minashin1120.aiplayground.data.python

import android.content.Context

/** Embedded Python edition backed by the offline, network-isolated Pyodide sandbox. */
object PythonRuntimeProvider {
    fun create(context: Context): EmbeddedPythonExecutor = PyodideWebViewEngine(context.applicationContext)
}
