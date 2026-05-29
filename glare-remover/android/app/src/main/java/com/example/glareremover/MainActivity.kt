package com.example.glareremover

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.example.glareremover.camera.CameraManager
import com.example.glareremover.databinding.ActivityMainBinding
import com.example.glareremover.processing.FaceDetectorHelper
import com.example.glareremover.processing.FrameProcessor
import com.example.glareremover.processing.LocalProcessor
import com.example.glareremover.processing.LocalStrategy
import com.example.glareremover.processing.ProcessingStrategy
import com.example.glareremover.processing.ServerClient
import com.example.glareremover.processing.ServerStrategy
import kotlinx.coroutines.launch
import org.opencv.android.OpenCVLoader

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraManager: CameraManager
    private lateinit var faceDetector: FaceDetectorHelper
    private lateinit var serverClient: ServerClient
    private lateinit var localProcessor: LocalProcessor
    private var frameProcessor: FrameProcessor? = null

    private val requestPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, "Разрешение на камеру не получено", Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "OpenCV не загружен!", Toast.LENGTH_LONG).show()
        }

        faceDetector = FaceDetectorHelper()
        serverClient = ServerClient(binding.etServerUrl.text.toString())
        localProcessor = LocalProcessor()

        // Восстановить сохранённый режим
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val useLocal = prefs.getBoolean(PREFS_KEY_USE_LOCAL, true)
        binding.switchLocalProcessing.isChecked = useLocal
        updateStatusText(useLocal)

        binding.switchLocalProcessing.setOnCheckedChangeListener { _, checked ->
            prefs.edit().putBoolean(PREFS_KEY_USE_LOCAL, checked).apply()
            frameProcessor?.setStrategy(buildStrategy(checked))
            updateStatusText(checked)
            if (!checked) checkServerHealth()
        }

        binding.etServerUrl.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                val url = binding.etServerUrl.text.toString().trim()
                serverClient.updateUrl(url)
                if (!binding.switchLocalProcessing.isChecked) checkServerHealth()
            }
            false
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun buildStrategy(useLocal: Boolean): ProcessingStrategy =
        if (useLocal) LocalStrategy(localProcessor) else ServerStrategy(serverClient)

    private fun updateStatusText(useLocal: Boolean) {
        binding.tvStatus.text = if (useLocal) "Режим: локально (on-device)"
                                else "Режим: сервер"
    }

    private fun startCamera() {
        val initialStrategy = buildStrategy(binding.switchLocalProcessing.isChecked)
        val processor = FrameProcessor(
            faceDetector = faceDetector,
            strategy = initialStrategy,
            scope = lifecycleScope,
            onResult = { result ->
                runOnUiThread {
                    val showingClean = result.compositedBitmap != null
                    if (showingClean) {
                        binding.ivProcessedResult.setImageBitmap(result.compositedBitmap)
                        binding.ivProcessedResult.visibility = View.VISIBLE
                    } else {
                        binding.ivProcessedResult.visibility = View.GONE
                    }
                    binding.overlayRenderer.update(
                        faceBoxes = result.faceBoxes,
                        glareRoiRect = if (showingClean) null else result.glareRoiRect,
                        fps = result.fps,
                        frameWidth = result.frameWidth,
                        frameHeight = result.frameHeight,
                    )
                }
            },
        )
        frameProcessor = processor
        cameraManager = CameraManager(this, binding.previewView, processor)
        cameraManager.start(this)
    }

    private fun checkServerHealth() {
        lifecycleScope.launch {
            val ok = serverClient.checkHealth()
            binding.tvStatus.text = if (ok) "Сервер: подключён ✓" else "Сервер: недоступен ✗"
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::cameraManager.isInitialized) cameraManager.stop()
        if (::faceDetector.isInitialized) faceDetector.close()
    }

    companion object {
        private const val PREFS_NAME = "glare_prefs"
        private const val PREFS_KEY_USE_LOCAL = "use_local_processing"
    }
}
