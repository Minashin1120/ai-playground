package com.minashin1120.aiplayground.ui

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.view.GestureDetector
import android.view.OrientationEventListener
import android.view.ScaleGestureDetector
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.Preview
import androidx.camera.core.ZoomState
import androidx.camera.core.UseCase
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.extensions.ExtensionMode
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.MutableLiveData
import com.minashin1120.aiplayground.data.ActivityLog
import java.util.concurrent.TimeUnit
import java.util.concurrent.Executor

internal val PREFERRED_CAMERA_EXTENSION_MODES = listOf(ExtensionMode.AUTO, ExtensionMode.HDR)

internal fun selectCameraExtensionMode(isAvailable: (Int) -> Boolean): Int =
    PREFERRED_CAMERA_EXTENSION_MODES.firstOrNull(isAvailable) ?: ExtensionMode.NONE

internal fun supportsOpticalStabilization(availableModes: IntArray?): Boolean =
    availableModes?.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) == true

internal data class CameraFocusState(
    val request: Int,
    val x: Float,
    val y: Float,
    val finished: Boolean = false,
    val success: Boolean = false,
    val op: String = java.util.UUID.randomUUID().toString(),
)

/** Own the capture use case so its rotation follows the sensor even with screen rotation locked. */
internal class InAppCameraSession(private val context: Context) {
    private val preview = Preview.Builder().setResolutionSelector(ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY).build()).build()
    private val imageCapture: ImageCapture = ImageCapture.Builder()
        .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
        .setJpegQuality(100)
        .setResolutionSelector(ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY).build())
        .build()
    val zoomState = MutableLiveData<ZoomState>()
    val focusState = MutableLiveData<CameraFocusState?>()
    private var focusRequest = 0
    private var camera: Camera? = null
    private var desiredRotation = android.view.Surface.ROTATION_0
    private var captureRotationLocked = false
    private val orientationListener = object : OrientationEventListener(context) {
        override fun onOrientationChanged(orientation: Int) {
            if (orientation == ORIENTATION_UNKNOWN) return
            desiredRotation = UseCase.snapToSurfaceRotation(orientation)
            if (!captureRotationLocked) imageCapture.targetRotation = desiredRotation
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    fun attachPreview(view: PreviewView) {
        val displayRotation = view.display?.rotation ?: android.view.Surface.ROTATION_0
        preview.targetRotation = displayRotation
        desiredRotation = displayRotation
        imageCapture.targetRotation = desiredRotation
        preview.setSurfaceProvider(view.surfaceProvider)
        val pinch = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val state = zoomState.value ?: return false
                setZoomRatio((state.zoomRatio * detector.scaleFactor).coerceIn(state.minZoomRatio, state.maxZoomRatio))
                return true
            }
        })
        var multiTouch = false
        val tap = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(event: android.view.MotionEvent) = true
            override fun onSingleTapUp(event: android.view.MotionEvent): Boolean {
                if (multiTouch) return false
                focusAt(view, event.x, event.y)
                view.performClick()
                return true
            }
        })
        view.setOnTouchListener { _, event ->
            if (event.actionMasked == android.view.MotionEvent.ACTION_DOWN) multiTouch = false
            if (event.pointerCount > 1) multiTouch = true
            pinch.onTouchEvent(event)
            tap.onTouchEvent(event)
            true
        }
    }

    private fun focusAt(view: PreviewView, x: Float, y: Float) {
        val activeCamera = camera ?: return
        // FIT_CENTER can leave black bars outside the actual camera image.
        val info = preview.resolutionInfo ?: return
        val crop = info.cropRect
        val rotated = info.rotationDegrees % 180 != 0
        val imageWidth = (if (rotated) crop.height() else crop.width()).toFloat()
        val imageHeight = (if (rotated) crop.width() else crop.height()).toFloat()
        if (imageWidth <= 0f || imageHeight <= 0f || view.width <= 0 || view.height <= 0) return
        val scale = minOf(view.width / imageWidth, view.height / imageHeight)
        val left = (view.width - imageWidth * scale) / 2f
        val top = (view.height - imageHeight * scale) / 2f
        if (x < left || x > view.width - left || y < top || y > view.height - top) return
        val point = view.meteringPointFactory.createPoint(x, y)
        cancelFocusLog()
        val state = CameraFocusState(++focusRequest, x, y)
        focusState.value = state
        ActivityLog.log("media.start", "source" to "camera", "type" to "image", "interaction_stage" to "focus", "op" to state.op)
        fun finish(success: Boolean) {
            if (state.request != focusRequest || camera !== activeCamera) return
            focusState.value = state.copy(finished = true, success = success)
            ActivityLog.log(if (success) "media.ready" else "media.error", "source" to "camera",
                "type" to "image", "interaction_stage" to "focus", "op" to state.op)
        }
        try {
            val action = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                .setAutoCancelDuration(5, TimeUnit.SECONDS).build()
            if (!activeCamera.cameraInfo.isFocusMeteringSupported(action)) {
                finish(false)
                return
            }
            val future = activeCamera.cameraControl.startFocusAndMetering(action)
            future.addListener({
                try { finish(future.get().isFocusSuccessful) }
                catch (_: Exception) { finish(false) }
            }, ContextCompat.getMainExecutor(context))
        } catch (_: Exception) { finish(false) }
    }

    private fun cancelFocusLog() {
        val state = focusState.value ?: return
        if (!state.finished) ActivityLog.log("media.close", "source" to "camera", "type" to "image",
            "interaction_stage" to "focus", "phase" to "cancelled", "op" to state.op)
    }

    @SuppressLint("MissingPermission")
    fun bind(owner: LifecycleOwner, onError: () -> Unit): () -> Unit {
        var disposed = false
        var provider: ProcessCameraProvider? = null
        val mainExecutor = ContextCompat.getMainExecutor(context)
        val observer = object : DefaultLifecycleObserver {
            override fun onStart(owner: LifecycleOwner) { orientationListener.enable() }
            override fun onStop(owner: LifecycleOwner) { orientationListener.disable() }
        }
        owner.lifecycle.addObserver(observer)
        ActivityLog.log("state", "camera" to true, "phase" to "start")

        fun bindWithSelector(ready: ProcessCameraProvider, selector: CameraSelector, extensionMode: Int): Camera {
            ready.unbind(preview, imageCapture)
            val bound = ready.bindToLifecycle(owner, selector, preview, imageCapture)
            enableOpticalStabilizationIfSupported(bound)
            camera = bound
            bound.cameraInfo.zoomState.observe(owner) { zoomState.value = it }
            val resolution = imageCapture.resolutionInfo?.resolution
            ActivityLog.log(
                "state",
                "camera" to true,
                "phase" to "done",
                "reason_code" to extensionMode,
                "w" to (resolution?.width ?: 0),
                "h" to (resolution?.height ?: 0),
            )
            return bound
        }

        fun bindBestAvailable(ready: ProcessCameraProvider, extensions: ExtensionsManager?) {
            if (disposed || owner.lifecycle.currentState == Lifecycle.State.DESTROYED) return
            val baseSelector = CameraSelector.DEFAULT_BACK_CAMERA
            val preferredMode = extensions?.let { manager ->
                selectCameraExtensionMode { mode ->
                    runCatching { manager.isExtensionAvailable(baseSelector, mode) }.getOrDefault(false)
                }
            } ?: ExtensionMode.NONE
            if (preferredMode != ExtensionMode.NONE && extensions != null) {
                try {
                    val extensionSelector = extensions.getExtensionEnabledCameraSelector(baseSelector, preferredMode)
                    bindWithSelector(ready, extensionSelector, preferredMode)
                    return
                } catch (_: Exception) {
                    ActivityLog.log("media.error", "source" to "camera", "type" to "image", "phase" to "error", "reason_code" to preferredMode)
                    runCatching { ready.unbind(preview, imageCapture) }
                }
            }
            try {
                bindWithSelector(ready, baseSelector, ExtensionMode.NONE)
            } catch (_: Exception) {
                ActivityLog.log("media.error", "source" to "camera", "type" to "image", "phase" to "error", "reason_code" to ExtensionMode.NONE)
                onError()
            }
        }

        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (disposed || owner.lifecycle.currentState == Lifecycle.State.DESTROYED) return@addListener
            val ready = try {
                future.get()
            } catch (_: Exception) {
                ActivityLog.log("media.error", "source" to "camera", "type" to "image", "phase" to "error")
                onError()
                return@addListener
            }
            provider = ready
            val extensionsFuture = try {
                ExtensionsManager.getInstanceAsync(context, ready)
            } catch (_: Exception) {
                bindBestAvailable(ready, null)
                return@addListener
            }
            extensionsFuture.addListener({
                if (disposed || owner.lifecycle.currentState == Lifecycle.State.DESTROYED) return@addListener
                val extensions = runCatching { extensionsFuture.get() }.getOrNull()
                bindBestAvailable(ready, extensions)
            }, mainExecutor)
        }, mainExecutor)
        return {
            disposed = true
            owner.lifecycle.removeObserver(observer)
            orientationListener.disable()
            camera?.cameraInfo?.zoomState?.removeObservers(owner)
            cancelFocusLog()
            focusRequest++
            provider?.unbind(preview, imageCapture)
            camera = null
            focusState.value = null
            ActivityLog.log("state", "camera" to false, "phase" to "done")
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun enableOpticalStabilizationIfSupported(activeCamera: Camera) {
        runCatching {
            val modes = Camera2CameraInfo.from(activeCamera.cameraInfo)
                .getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
            if (!supportsOpticalStabilization(modes)) return
            Camera2CameraControl.from(activeCamera.cameraControl).addCaptureRequestOptions(
                CaptureRequestOptions.Builder()
                    .setCaptureRequestOption(
                        CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                        CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON,
                    )
                    .build(),
            )
        }
    }

    /** Freeze the shutter orientation until CameraX has finished this capture. */
    fun takePicture(options: ImageCapture.OutputFileOptions, executor: Executor, callback: ImageCapture.OnImageSavedCallback) {
        captureRotationLocked = true
        val unlock = {
            captureRotationLocked = false
            imageCapture.targetRotation = desiredRotation
        }
        try {
            imageCapture.takePicture(options, executor, object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(result: ImageCapture.OutputFileResults) {
                    unlock()
                    callback.onImageSaved(result)
                }
                override fun onError(exception: ImageCaptureException) {
                    unlock()
                    callback.onError(exception)
                }
            })
        } catch (exception: Exception) {
            unlock()
            throw exception
        }
    }

    fun setZoomRatio(ratio: Float) { camera?.cameraControl?.setZoomRatio(ratio) }
}
