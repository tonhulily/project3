package com.project3.faceantispoof

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

class Face(val box: RectF, val landmarks: FloatArray, val bigEnough: Boolean) {
    val eyeDistance: Float get() = hypot(landmarks[0] - landmarks[2], landmarks[1] - landmarks[3])
}

/** YuNet face detection with ONNX Runtime, matching OpenCV's FaceDetectorYN. */
class FaceDetector(private val env: OrtEnvironment, modelPath: String, private val cfg: FasConfig) : AutoCloseable {
    private val session: OrtSession
    private var input = FloatArray(0)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads((Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, opts)
    }

    private var calls = 0
    private var totalMs = 0L

    fun detect(frame: Bitmap): Face? = detectAll(frame, 1).firstOrNull()

    @Synchronized
    fun detectAll(frame: Bitmap, maxFaces: Int): List<Face> {
        val t0 = System.currentTimeMillis()
        return detectImpl(frame, maxFaces).also {
            totalMs += System.currentTimeMillis() - t0
            if (++calls % 20 == 1) {
                android.util.Log.i("FAS", "detector: ${frame.width}x${frame.height}, mean ${totalMs / calls} ms over $calls frames")
            }
        }
    }

    private fun detectImpl(frame: Bitmap, maxFaces: Int): List<Face> {
        val w = frame.width
        val h = frame.height
        val scale = min(1f, cfg.maxSide.toFloat() / max(w, h))
        val sw = (w * scale).roundToInt()
        val sh = (h * scale).roundToInt()
        val src = if (scale < 1f) Bitmap.createScaledBitmap(frame, sw, sh, true) else frame
        val px = IntArray(sw * sh)
        src.getPixels(px, 0, sw, 0, 0, sw, sh)

        val pw = (sw + 31) / 32 * 32
        val ph = (sh + 31) / 32 * 32
        val plane = pw * ph
        if (input.size != 3 * plane) input = FloatArray(3 * plane) else java.util.Arrays.fill(input, 0f)
        val inp = input
        for (y in 0 until sh) {
            val row = y * sw
            val o0 = y * pw
            for (x in 0 until sw) {
                val c = px[row + x]
                val o = o0 + x
                inp[o] = (c and 0xFF).toFloat()
                inp[plane + o] = ((c shr 8) and 0xFF).toFloat()
                inp[2 * plane + o] = ((c shr 16) and 0xFF).toFloat()
            }
        }

        val cands = ArrayList<Candidate>()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(inp), longArrayOf(1, 3, ph.toLong(), pw.toLong())).use { t ->
            session.run(mapOf("input" to t)).use { out ->
                fun buf(name: String): FloatBuffer = (out.get(name).get() as OnnxTensor).floatBuffer
                for (s in intArrayOf(8, 16, 32)) {
                    val cols = pw / s
                    val cls = buf("cls_$s")
                    val obj = buf("obj_$s")
                    val bbox = buf("bbox_$s")
                    val kps = buf("kps_$s")
                    for (i in 0 until cls.capacity()) {
                        val score = sqrt(cls.get(i).coerceIn(0f, 1f) * obj.get(i).coerceIn(0f, 1f))
                        if (score < cfg.scoreThreshold) continue
                        val r = i / cols
                        val c = i % cols
                        val bw = exp(bbox.get(i * 4 + 2)) * s
                        val bh = exp(bbox.get(i * 4 + 3)) * s
                        val cx = (c + bbox.get(i * 4)) * s
                        val cy = (r + bbox.get(i * 4 + 1)) * s
                        val lm = FloatArray(10)
                        for (k in 0 until 5) {
                            lm[2 * k] = (kps.get(i * 10 + 2 * k) + c) * s
                            lm[2 * k + 1] = (kps.get(i * 10 + 2 * k + 1) + r) * s
                        }
                        cands.add(Candidate(score, RectF(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), lm))
                    }
                }
            }
        }
        if (src !== frame) src.recycle()

        val kept = ArrayList<Candidate>()
        for (cand in cands.sortedByDescending { it.score }) {
            if (kept.all { iou(it.box, cand.box) <= cfg.nmsIou }) kept.add(cand)
        }
        return kept.sortedByDescending { it.box.width() * it.box.height() }.take(maxFaces).map { c ->
            val lm = FloatArray(10) { c.landmarks[it] / scale }
            val box = RectF(c.box.left / scale, c.box.top / scale, c.box.right / scale, c.box.bottom / scale)
            Face(box, lm, hypot(lm[0] - lm[2], lm[1] - lm[3]) >= cfg.decideMinEyeDistance)
        }
    }

    private class Candidate(val score: Float, val box: RectF, val landmarks: FloatArray)

    private fun iou(a: RectF, b: RectF): Float {
        val w = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val h = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = w * h
        return inter / (a.width() * a.height() + b.width() * b.height() - inter)
    }

    override fun close() = session.close()
}
