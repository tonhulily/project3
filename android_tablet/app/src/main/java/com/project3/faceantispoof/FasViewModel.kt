package com.project3.faceantispoof

import ai.onnxruntime.OrtEnvironment
import android.app.Application
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.os.Build
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class Source { NONE, CAMERA, IMAGE, VIDEO }

enum class Phase { IDLE, NO_FACE, TOO_SMALL, CHECKING, RESULT }

data class Verdict(
    val result: SessionRule.Result,
    val prob: Float,
    val rois: Map<String, Float>,
) {
    val decision: Decision get() = result.decision
}

data class UiState(
    val loading: String? = "Đang tải mô hình… (lần đầu mất khoảng 10–20 giây)",
    val error: String? = null,
    val source: Source = Source.NONE,
    val cameraOn: Boolean = false,
    val frontCamera: Boolean = true,
    val frame: Bitmap? = null,
    val sourceWidth: Int = 0,
    val sourceHeight: Int = 0,
    val faces: List<TrackedFace> = emptyList(),
    val phase: Phase = Phase.IDLE,
    val verdicts: Map<Int, Verdict> = emptyMap(),
    val progress: String? = null,
    val finished: Boolean = false,
    val lastMs: Long? = null,
    val showPoints: Boolean = true,
    val backend: Backend? = null,
    val backendNote: String = "",
    val compileSeconds: Int = 0,
) {
    val primary: TrackedFace? get() = faces.firstOrNull()
    val primaryVerdict: Verdict?
        get() = primary?.let { verdicts[it.id] } ?: if (faces.isEmpty()) verdicts.values.firstOrNull() else null
}

/** Runs detection and scoring for camera, image and video, and holds the UI state. */
class FasViewModel(app: Application) : AndroidViewModel(app) {
    val cfg = FasConfig.load(app)
    private val env = OrtEnvironment.getEnvironment()
    private var detector: FaceDetector? = null
    private var model: SpoofModel? = null
    private val ready = CompletableDeferred<Unit>()
    @Volatile private var lastUri: Uri? = null
    private val session = AtomicInteger(0)          // bumps on every new source; stale results are dropped
    private var tracker = FaceTracker()
    private val scores = HashMap<Int, ArrayList<Score>>()
    private val lastScored = HashMap<Int, Long>()
    private val scoring = AtomicBoolean(false)

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    val device: String = "${Build.MANUFACTURER} ${Build.MODEL}" +
        (if (Build.VERSION.SDK_INT >= 31) " · chip ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else " · ${Build.HARDWARE}")

    init {
        Log.i(TAG, "device: $device")
        loadModel()
    }

    private fun assetFile(name: String): String {
        val app = getApplication<Application>()
        val out = File(app.filesDir, name)
        val installed = app.packageManager.getPackageInfo(app.packageName, 0).lastUpdateTime
        if (!out.exists() || out.lastModified() < installed) {
            val tmp = File(app.filesDir, "$name.part")
            app.assets.open(name).use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            tmp.renameTo(out)
        }
        return out.absolutePath
    }

    private fun loadModel() {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                if (detector == null) {
                    _state.update { it.copy(loading = "Đang tải mô hình…") }
                    Log.i(TAG, "creating detector session")
                    detector = FaceDetector(env, assetFile(cfg.detectorFile), cfg)
                    (cfg.encoders.values + cfg.encoderWeights + "head.onnx" + cfg.rois.map { "pos_$it.bin" })
                        .forEach { assetFile(it) }
                }
                val app = getApplication<Application>()
                val tag = app.packageManager.getPackageInfo(app.packageName, 0).lastUpdateTime.toString()
                val m = SpoofModel(env, app.filesDir, cfg, tag) { msg -> _state.update { it.copy(loading = msg) } }
                model = m
                _state.update {
                    it.copy(loading = null, error = null, backend = m.backend,
                        backendNote = m.note, compileSeconds = m.compileSeconds)
                }
                Log.i(TAG, "models loaded, encoder on ${m.backend}")
            } catch (e: Throwable) {
                _state.update { it.copy(loading = null, error = "Không tải được mô hình: ${e.message}") }
                Log.e(TAG, "model loading failed", e)
            } finally {
                ready.complete(Unit)
            }
        }
    }

    private fun newSession(source: Source, cameraOn: Boolean = false, forgetMs: Long = 1000L): Int {
        val id = session.incrementAndGet()
        tracker = FaceTracker(forgetMs = forgetMs)
        synchronized(scores) { scores.clear(); lastScored.clear() }
        _state.update {
            it.copy(source = source, cameraOn = cameraOn, frame = null,
                faces = emptyList(), phase = Phase.CHECKING, verdicts = emptyMap(), progress = null,
                finished = false, lastMs = null, error = null)
        }
        return id
    }

    fun startCamera() {
        newSession(Source.CAMERA, cameraOn = true)
    }

    fun switchCamera() {
        _state.update { it.copy(frontCamera = !it.frontCamera) }
        if (_state.value.cameraOn) startCamera()
    }

    fun stop() {
        session.incrementAndGet()
        _state.update { it.copy(cameraOn = false, progress = null) }
    }

    fun retry() {
        val st = _state.value
        if (st.loading != null) return
        when (st.source) {
            Source.CAMERA -> if (st.cameraOn) {
                session.incrementAndGet()
                synchronized(scores) { scores.clear(); lastScored.clear() }
                _state.update { it.copy(verdicts = emptyMap(), phase = Phase.CHECKING, error = null) }
            } else {
                startCamera()
            }
            Source.IMAGE -> lastUri?.let { analyzeImage(it) }
            Source.VIDEO -> lastUri?.let { analyzeVideo(it) }
            Source.NONE -> {}
        }
    }

    fun togglePoints() = _state.update { it.copy(showPoints = !it.showPoints) }

    fun showError(msg: String) = _state.update { it.copy(error = msg) }

    fun onCameraFrame(frame: Bitmap) {
        val st = _state.value
        if (!st.cameraOn || st.loading != null) return
        val id = session.get()
        val now = System.currentTimeMillis()
        val faces = tracker.update(detector?.detectAll(frame, cfg.maxFaces) ?: emptyList(), now)
        forgetGone(tracker.ids())
        publishFrame(id, frame, faces)

        val usable = faces.filter { it.face.bigEnough }
        if (usable.isEmpty() || !scoring.compareAndSet(false, true)) return
        val next = synchronized(scores) {
            usable.minBy { lastScored[it.id] ?: 0L }.also { lastScored[it.id] = now }
        }
        viewModelScope.launch(Dispatchers.Default) {
            try {
                if (session.get() != id) return@launch
                model?.score(Aligner.Frame(frame), next.face.landmarks)?.let { if (session.get() == id) addScore(next.id, it) }
            } catch (e: Throwable) {
                Log.e(TAG, "camera scoring failed", e)
            } finally {
                scoring.set(false)
            }
        }
    }

    private fun forgetGone(ids: Set<Int>) {
        val gone = synchronized(scores) {
            (scores.keys - ids).also { g -> g.forEach { scores.remove(it); lastScored.remove(it) } }
        }
        if (gone.isNotEmpty()) _state.update { it.copy(verdicts = it.verdicts - gone) }
    }

    fun analyzeImage(uri: Uri) {
        val id = newSession(Source.IMAGE)
        lastUri = uri
        viewModelScope.launch(Dispatchers.Default) {
            ready.await()
            val bmp: Bitmap
            val px: Aligner.Frame
            try {
                bmp = decodeImage(uri)
                px = Aligner.Frame(bmp)
            } catch (e: Throwable) {
                return@launch showError("Không mở được ảnh: ${e.message}")
            }
            val faces = tracker.update(detector?.detectAll(bmp, cfg.maxFaces) ?: emptyList(), 0L)
            publishFrame(id, bmp, faces)
            val usable = faces.filter { it.face.bigEnough }
            usable.forEachIndexed { i, f ->
                if (session.get() != id) return@launch
                _state.update { it.copy(progress = "Đang phân tích ${i + 1}/${usable.size}…") }
                model?.score(px, f.face.landmarks)?.let { if (session.get() == id) addScore(f.id, it) }
            }
            if (session.get() == id) {
                _state.update { it.copy(finished = true, progress = null) }
                Log.i(TAG, "image result: ${_state.value.verdicts.ifEmpty { "no face" }}")
            }
        }
    }

    fun analyzeVideo(uri: Uri, frames: Int = 8) {
        val id = newSession(Source.VIDEO, forgetMs = Long.MAX_VALUE)
        lastUri = uri
        viewModelScope.launch(Dispatchers.Default) {
            ready.await()
            val r = MediaMetadataRetriever()
            try {
                r.setDataSource(getApplication(), uri)
                val durMs = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                val rotation = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toInt() ?: 0
                val encW = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toInt() ?: 0
                val encH = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toInt() ?: 0
                for (i in 0 until frames) {
                    if (session.get() != id) return@launch
                    _state.update { it.copy(progress = "Đang phân tích ${i + 1}/$frames…") }
                    val tUs = (durMs * 1000 * (0.05 + 0.9 * i / (frames - 1).coerceAtLeast(1))).toLong()
                    var bmp = r.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST) ?: continue
                    bmp = uprightVideoFrame(bmp, rotation, encW, encH)
                    val faces = tracker.update(detector?.detectAll(bmp, cfg.maxFaces) ?: emptyList(), i.toLong())
                    publishFrame(id, bmp, faces)
                    val px = Aligner.Frame(bmp)
                    for (f in faces.filter { it.face.bigEnough }) {
                        model?.score(px, f.face.landmarks)?.let { if (session.get() == id) addScore(f.id, it) }
                    }
                }
                if (session.get() == id) {
                    _state.update { it.copy(finished = true, progress = null) }
                    Log.i(TAG, "video result: ${_state.value.verdicts.ifEmpty { "no face" }}")
                }
            } catch (e: Throwable) {
                showError("Không đọc được video: ${e.message}")
            } finally {
                r.release()
            }
        }
    }

    fun benchmarkDetector(uri: Uri, runs: Int = 30) {
        viewModelScope.launch(Dispatchers.Default) {
            ready.await()
            val img = decodeImage(uri)
            val cam = Bitmap.createScaledBitmap(img, 480, 640, true)
            val det = detector ?: return@launch
            repeat(5) { det.detectAll(cam, cfg.maxFaces) }
            val t0 = System.nanoTime()
            repeat(runs) { det.detectAll(cam, cfg.maxFaces) }
            Log.i(TAG, "benchmark detector 480x640: %.1f ms/frame".format((System.nanoTime() - t0) / 1e6 / runs))
        }
    }

    private fun publishFrame(id: Int, frame: Bitmap, faces: List<TrackedFace>) {
        if (session.get() != id) return
        val shown = limitSize(frame, MAX_SHOWN_SIDE)
        _state.update {
            val main = faces.firstOrNull()
            it.copy(frame = shown, sourceWidth = frame.width, sourceHeight = frame.height, faces = faces, phase = when {
                main == null -> Phase.NO_FACE
                faces.none { f -> f.face.bigEnough } -> Phase.TOO_SMALL
                faces.any { f -> it.verdicts.containsKey(f.id) } -> Phase.RESULT
                else -> Phase.CHECKING
            })
        }
    }

    private fun addScore(person: Int, s: Score) {
        Log.i(TAG, "score face $person p=%.4f in %d ms, rois=%s".format(
            s.spoof, s.millis, s.rois.mapValues { "%.3f".format(it.value) }))
        val camera = _state.value.source == Source.CAMERA
        val used = synchronized(scores) {
            val list = scores.getOrPut(person) { ArrayList() }.apply { add(s) }
            if (camera) while (list.size > cfg.session.frames) list.removeAt(0)
            list.toList()
        }
        val p = used.map { it.spoof }.average().toFloat()
        val rois = cfg.rois.associateWith { k -> used.map { it.rois.getValue(k) }.average().toFloat() }
        val result = cfg.session.decide(used.map { it.spoof }, used.map { it.rois })
        Log.i(TAG, "verdict face $person ${result.decision} live ${result.live}/${result.n} need ${result.need} conflicts ${result.conflicts}")
        _state.update {
            it.copy(verdicts = it.verdicts + (person to Verdict(result, p, rois)),
                lastMs = s.millis, phase = if (it.faces.any { f -> f.face.bigEnough }) Phase.RESULT else it.phase)
        }
    }

    private fun decodeImage(uri: Uri): Bitmap {
        val src = ImageDecoder.createSource(getApplication<Application>().contentResolver, uri)
        // ImageDecoder applies the EXIF orientation; software bitmap so the pixels can be read
        return ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val s = sqrt(MAX_PIXELS / (info.size.width.toFloat() * info.size.height))
            if (s < 1f) decoder.setTargetSize((info.size.width * s).roundToInt(), (info.size.height * s).roundToInt())
        }.let { if (it.config == Bitmap.Config.ARGB_8888) it else it.copy(Bitmap.Config.ARGB_8888, false) }
    }

    private fun uprightVideoFrame(bmp: Bitmap, rotation: Int, encW: Int, encH: Int): Bitmap {
        if (rotation % 180 == 0 || encW == encH) return bmp
        val stillEncoded = (bmp.width > bmp.height) == (encW > encH)
        if (!stillEncoded) return bmp
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(rotation.toFloat()) }, true)
    }

    private fun limitSize(bmp: Bitmap, maxSide: Int): Bitmap {
        val s = maxSide.toFloat() / max(bmp.width, bmp.height)
        return if (s >= 1f) bmp else Bitmap.createScaledBitmap(bmp, (bmp.width * s).roundToInt(), (bmp.height * s).roundToInt(), true)
    }

    companion object {
        const val TAG = "FAS"
        const val MAX_PIXELS = 50_000_000f
        // Android refuses to draw bitmaps over 100 MB
        const val MAX_SHOWN_SIDE = 2048
    }

    override fun onCleared() {
        session.incrementAndGet()
        model?.close()
        detector?.close()
    }
}
