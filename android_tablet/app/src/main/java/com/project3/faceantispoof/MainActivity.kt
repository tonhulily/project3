package com.project3.faceantispoof

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.core.content.ContextCompat
import com.project3.faceantispoof.ui.MainScreen
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {
    private val vm: FasViewModel by viewModels()

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) vm.startCamera() else vm.showError("Cần cấp quyền camera để kiểm tra trực tiếp.")
    }
    private val pickImage = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let(vm::analyzeImage)
    }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { vm.analyzeVideo(it) }
    }

    /** Debug builds only: analyse a file from the app folder (--es test_file x.jpg). */
    private fun handleTestIntent(intent: Intent?) {
        val name = intent?.getStringExtra("test_file") ?: return
        if (!BuildConfig.DEBUG) return
        val uri = Uri.fromFile(File(getExternalFilesDir(null), name))
        val bench = intent.getBooleanExtra("bench_detector", false)
        lifecycleScope.launch {
            vm.state.first { it.loading == null }
            when {
                bench -> vm.benchmarkDetector(uri)
                name.substringAfterLast('.').lowercase() in setOf("jpg", "jpeg", "png", "webp") -> vm.analyzeImage(uri)
                else -> vm.analyzeVideo(uri)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleTestIntent(intent)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) handleTestIntent(intent)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContent {
            MaterialTheme(colorScheme = lightColorScheme()) {
                MainScreen(
                    vm = vm,
                    onCamera = {
                        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                            vm.startCamera()
                        } else {
                            cameraPermission.launch(Manifest.permission.CAMERA)
                        }
                    },
                    onPickImage = {
                        vm.stop()
                        pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                    onPickVideo = {
                        vm.stop()
                        pickVideo.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly))
                    },
                )
            }
        }
    }
}
