package com.project3.faceantispoof

import android.content.Context
import org.json.JSONObject

data class RoiRect(val x0: Float, val y0: Float, val x1: Float, val y1: Float, val cropW: Int, val cropH: Int)

/** Model settings read from assets/model_config.json (written by tools/export_tablet.py). */
class FasConfig(json: JSONObject) {
    val rois: List<String>
    val inputSizes: Map<String, IntArray>
    val posTokens: Map<String, Int>
    val session: SessionRule = json.getJSONObject("session").let { s ->
        SessionRule(s.getDouble("far_target"), s.getDouble("t"), s.getDouble("q"), s.getInt("frames"),
            s.getDouble("conflict_high"), s.getDouble("conflict_low"), s.getDouble("conflict_share"))
    }
    val sessionTest: String = json.getJSONObject("session").getJSONObject("test").let { s ->
        "tấn công lọt %.1f%% (%d/%d) · người thật bị từ chối %.1f%% (%d/%d)".format(
            s.getDouble("far") * 100, s.getInt("attack_accepted"), s.getInt("n_attack"),
            s.getDouble("frr") * 100, s.getInt("live_rejected"), s.getInt("n_live"))
    }
    val test: Map<String, Triple<Float, Float, Float>>

    val detectorFile: String
    val detectorInput: Int
    val scoreThreshold: Float
    val nmsIou: Float
    val decideMinEyeDistance: Float
    val maxSide: Int
    val template: FloatArray
    val roiRects: Map<String, RoiRect>
    val maxFaces: Int = json.optInt("max_faces", 3)
    val encoders: Map<String, String> = json.getJSONObject("encoders").let { o ->
        o.keys().asSequence().associateWith { o.getString(it) }
    }
    val encoderWeights: String = json.getString("encoder_weights")

    init {
        val r = json.getJSONArray("rois")
        rois = List(r.length()) { r.getString(it) }
        val sizes = json.getJSONObject("input_sizes")
        inputSizes = rois.associateWith { k -> sizes.getJSONArray(k).let { intArrayOf(it.getInt(0), it.getInt(1)) } }
        val pt = json.getJSONObject("pos_tokens")
        posTokens = rois.associateWith { pt.getInt(it) }
        val t = json.getJSONObject("test")
        test = t.keys().asSequence().associateWith { lvl ->
            val x = t.getJSONObject(lvl)
            Triple(x.getDouble("accuracy").toFloat(), x.getDouble("apcer").toFloat(), x.getDouble("bpcer").toFloat())
        }

        val det = json.getJSONObject("detector")
        detectorFile = det.getString("file")
        detectorInput = det.getInt("input")
        scoreThreshold = det.getDouble("score_threshold").toFloat()
        nmsIou = det.getDouble("nms_iou").toFloat()
        decideMinEyeDistance = det.optDouble("decide_min_eye_distance", 80.0).toFloat()
        maxSide = det.getInt("max_side")

        val tp = json.getJSONArray("template")
        template = FloatArray(10) { tp.getJSONArray(it / 2).getDouble(it % 2).toFloat() }
        val rr = json.getJSONObject("roi_rects")
        roiRects = rr.keys().asSequence().associateWith { k ->
            val o = rr.getJSONObject(k)
            val rect = o.getJSONArray("rect")
            val crop = o.getJSONArray("crop")
            RoiRect(rect.getDouble(0).toFloat(), rect.getDouble(1).toFloat(), rect.getDouble(2).toFloat(),
                rect.getDouble(3).toFloat(), crop.getInt(0), crop.getInt(1))
        }
    }

    companion object {
        fun load(context: Context): FasConfig =
            FasConfig(JSONObject(context.assets.open("model_config.json").bufferedReader().use { it.readText() }))
    }
}
