package com.example.glareremover

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.inputmethod.EditorInfo
import android.widget.Toast
import android.view.View
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.example.glareremover.camera.CameraManager
import com.example.glareremover.databinding.ActivityMainBinding
import com.example.glareremover.processing.FaceDetectorHelper
import com.example.glareremover.processing.FrameProcessor
import com.example.glareremover.processing.ServerClient
import kotlinx.coroutines.launch
import org.opencv.android.OpenCVLoader

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraManager: CameraManager
    private lateinit var faceDetector: FaceDetectorHelper
    private lateinit var serverClient: ServerClient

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

        binding.etServerUrl.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                val url = binding.etServerUrl.text.toString().trim()
                serverClient.updateUrl(url)
                checkServerHealth(url)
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

    private fun startCamera() {
        val processor = FrameProcessor(
            faceDetector = faceDetector,
            serverClient = serverClient,
            scope = lifecycleScope,
            onResult = { result ->
                runOnUiThread {
                    // Показать обработанный кадр если сервер вернул результат,
                    // иначе скрыть — будет виден живой PreviewView
                    val showingClean = result.compositedBitmap != null
                    if (showingClean) {
                        binding.ivProcessedResult.setImageBitmap(result.compositedBitmap)
                        binding.ivProcessedResult.visibility = View.VISIBLE
                    } else {
                        binding.ivProcessedResult.visibility = View.GONE
                    }
                    binding.overlayRenderer.update(
                        faceBoxes = result.faceBoxes,
                        // Не показывать красный бокс, если уже видим очищенный кадр
                        glareRoiRect = if (showingClean) null else result.glareRoiRect,
                        fps = result.fps,
                        frameWidth = result.frameWidth,
                        frameHeight = result.frameHeight,
                    )
                }
            },
        )
        cameraManager = CameraManager(this, binding.previewView, processor)
        cameraManager.start(this)
        checkServerHealth(binding.etServerUrl.text.toString())
    }

    private fun checkServerHealth(url: String) {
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
}
