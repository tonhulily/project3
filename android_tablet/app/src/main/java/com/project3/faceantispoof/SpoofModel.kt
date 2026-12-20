package com.project3.faceantispoof

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

class Score(val spoof: Float, val rois: Map<String, Float>, val millis: Long)

enum class Backend(val label: String) {
    NPU("NPU Qualcomm (HTP)"),
    NPU_PARTIAL("NPU + CPU (một phần chạy CPU)"),
    GPU("GPU Adreno (QNN)"),
    CPU("CPU"),
}

/** Runs the exported multi-ROI model; the encoder tries NPU, then NPU + CPU, GPU and CPU. */
class SpoofModel(
    private val env: OrtEnvironment,
    dir: File,
    private val cfg: FasConfig,
    cacheTag: String,
    onStatus: (String) -> Unit,
) : AutoCloseable {
    private val encoders = HashMap<String, OrtSession>()
    private val head: OrtSession
    private val pos: Map<String, FloatBuffer>
    var backend: Backend = Backend.CPU
        private set
    var note: String = ""
        private set
    var compileSeconds: Int = 0
        private set

    init {
        val qnnAvailable = OrtProvider.QNN in OrtEnvironment.getAvailableProviders()
        Log.i(TAG, "providers ${OrtEnvironment.getAvailableProviders()}")
        if (qnnAvailable) {
            for (strict in listOf(true, false)) {
                val failed = File(dir, "qnn_ctx_${cacheTag}_${if (strict) "full" else "part"}.failed")
                if (failed.exists()) {
                    note = "NPU không dùng được: ${failed.readText()}"
                    continue
                }
                try {
                    createNpuEncoders(dir, strict, cacheTag, onStatus)
                    backend = if (strict) Backend.NPU else Backend.NPU_PARTIAL
                    break
                } catch (e: Throwable) {
                    Log.w(TAG, "NPU (${if (strict) "all nodes" else "partial"}) unavailable: ${e.message}")
                    closeEncoders()
                    val why = e.message?.lineSequence()?.firstOrNull()?.take(160) ?: e.javaClass.simpleName
                    note = "NPU không dùng được: $why"
                    failed.writeText(why)
                }
            }
            if (encoders.isEmpty()) tryGpu(dir, cacheTag)
        } else {
            note = "Bản ONNX Runtime này không có QNN."
        }
        if (encoders.isEmpty()) {
            onStatus("Đang tải mô hình (CPU)…")
            for ((shape, file) in cfg.encoders) encoders[shape] = env.createSession(File(dir, file).path, cpuOptions())
            backend = Backend.CPU
        } else {
            note = when (backend) {
                Backend.NPU_PARTIAL -> "Một số phép tính NPU không hỗ trợ, chạy trên CPU."
                Backend.GPU -> "$note · dùng GPU thay thế."
                else -> ""
            }
        }
        head = env.createSession(File(dir, "head.onnx").path, cpuOptions())
        pos = cfg.rois.associateWith { r ->
            val bytes = File(dir, "pos_$r.bin").readBytes()
            val src = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                put(src)
                rewind()
            }
        }
        Log.i(TAG, "encoder backend: $backend $note")
    }

    private fun cpuOptions() = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads((Runtime.getRuntime().availableProcessors() - 2).coerceIn(2, 6))
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    private fun qnnOptions(strict: Boolean) = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setIntraOpNumThreads((Runtime.getRuntime().availableProcessors() - 2).coerceIn(2, 6))
        // strict: fail instead of silently running unsupported nodes on the CPU
        addConfigEntry("session.disable_cpu_ep_fallback", if (strict) "1" else "0")
        addQnn(mapOf(
            "backend_path" to "libQnnHtp.so",
            "htp_performance_mode" to "burst",
            "enable_htp_fp16_precision" to "1",
        ))
    }

    /** Loads the compiled NPU graphs saved by an earlier start, or compiles and saves them. */
    private fun createNpuEncoders(dir: File, strict: Boolean, cacheTag: String, onStatus: (String) -> Unit) {
        val mode = if (strict) "full" else "part"
        dir.listFiles { f -> f.name.startsWith("qnn_ctx_") && !f.name.contains("_${cacheTag}_") }?.forEach { it.delete() }
        for ((shape, file) in cfg.encoders) {
            val ctx = File(dir, "qnn_ctx_${cacheTag}_${mode}_$shape.onnx")
            val t0 = System.currentTimeMillis()
            if (ctx.exists()) {
                onStatus("Đang nạp mô hình NPU $shape…")
                try {
                    encoders[shape] = env.createSession(ctx.path, qnnOptions(strict))
                    Log.i(TAG, "NPU $shape from cache in ${System.currentTimeMillis() - t0} ms")
                    continue
                } catch (e: Throwable) {
                    Log.w(TAG, "NPU cache $shape unusable, recompiling: ${e.message}")
                    ctx.delete()
                }
            }
            onStatus("Đang biên dịch mô hình cho NPU ($shape)…\nChỉ lần đầu, có thể mất 1–5 phút.")
            val opts = qnnOptions(strict).apply {
                addConfigEntry("ep.context_enable", "1")
                addConfigEntry("ep.context_file_path", ctx.path)
                addConfigEntry("ep.context_embed_mode", "1")
            }
            encoders[shape] = env.createSession(File(dir, file).path, opts)
            val s = ((System.currentTimeMillis() - t0) / 1000).toInt()
            compileSeconds += s
            Log.i(TAG, "NPU $shape compiled in $s s (${if (strict) "all nodes" else "partial"}), cache ${ctx.exists()}")
        }
    }

    private fun tryGpu(dir: File, cacheTag: String) {
        val failed = File(dir, "qnn_ctx_${cacheTag}_gpu.failed")
        if (failed.exists()) return
        try {
            for ((shape, file) in cfg.encoders) {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads((Runtime.getRuntime().availableProcessors() - 2).coerceIn(2, 6))
                    addQnn(mapOf("backend_path" to "libQnnGpu.so"))
                }
                encoders[shape] = env.createSession(File(dir, file).path, opts)
            }
            backend = Backend.GPU
        } catch (e: Throwable) {
            Log.w(TAG, "QNN GPU unavailable: ${e.message}")
            closeEncoders()
            failed.writeText(e.message?.take(160) ?: "")
        }
    }

    private fun closeEncoders() {
        encoders.values.forEach { runCatching { it.close() } }
        encoders.clear()
    }

    @Synchronized
    fun score(frame: Aligner.Frame, landmarks: FloatArray): Score {
        val t0 = System.currentTimeMillis()
        val m = Aligner.similarity(landmarks, cfg.template)
        val tokens = FloatArray(cfg.rois.size * DIM)
        val timing = StringBuilder()
        cfg.rois.forEachIndexed { i, r ->
            val (h, w) = cfg.inputSizes.getValue(r).let { it[0] to it[1] }
            val tc = System.currentTimeMillis()
            val crop = Aligner.roiTensor(frame, m, cfg.roiRects.getValue(r), h, w)
            val te = System.currentTimeMillis()
            val encoder = encoders.getValue("${h}x$w")
            OnnxTensor.createTensor(env, FloatBuffer.wrap(crop), longArrayOf(1, 3, h.toLong(), w.toLong())).use { x ->
                val p = pos.getValue(r).also { it.rewind() }
                OnnxTensor.createTensor(env, p, longArrayOf(1, cfg.posTokens.getValue(r).toLong(), DIM.toLong())).use { pt ->
                    encoder.run(mapOf("x" to x, "pos" to pt)).use { out ->
                        (out.get("token").get() as OnnxTensor).floatBuffer.get(tokens, i * DIM, DIM)
                    }
                }
            }
            timing.append("$r ${w}x$h crop ${te - tc} ms + encoder ${System.currentTimeMillis() - te} ms; ")
        }
        val th = System.currentTimeMillis()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(tokens), longArrayOf(1, cfg.rois.size.toLong(), DIM.toLong())).use { t ->
            head.run(mapOf("tokens" to t)).use { out ->
                Log.i(TAG, "timing [$backend]: ${timing}head ${System.currentTimeMillis() - th} ms")
                val spoof = (out.get("spoof").get() as OnnxTensor).floatBuffer.get(0)
                val rb = (out.get("rois").get() as OnnxTensor).floatBuffer
                val rois = cfg.rois.mapIndexed { i, r -> r to rb.get(i) }.toMap()
                return Score(spoof, rois, System.currentTimeMillis() - t0)
            }
        }
    }

    override fun close() {
        closeEncoders()
        head.close()
    }

    companion object {
        const val DIM = 768
        private const val TAG = "FAS"
    }
}
