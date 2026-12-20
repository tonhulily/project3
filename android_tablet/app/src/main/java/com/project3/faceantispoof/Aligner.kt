package com.project3.faceantispoof

import android.graphics.Bitmap
import kotlin.math.floor

/** Aligns a face with its 5 landmarks and crops the ROIs, exactly as in training. */
object Aligner {
    fun similarity(src: FloatArray, dst: FloatArray): DoubleArray {
        val n = src.size / 2
        var msx = 0.0; var msy = 0.0; var mdx = 0.0; var mdy = 0.0
        for (i in 0 until n) {
            msx += src[2 * i]; msy += src[2 * i + 1]; mdx += dst[2 * i]; mdy += dst[2 * i + 1]
        }
        msx /= n; msy /= n; mdx /= n; mdy /= n
        var a = 0.0; var b = 0.0; var norm = 0.0
        for (i in 0 until n) {
            val sx = src[2 * i] - msx; val sy = src[2 * i + 1] - msy
            val dx = dst[2 * i] - mdx; val dy = dst[2 * i + 1] - mdy
            a += sx * dx + sy * dy
            b += sx * dy - sy * dx
            norm += sx * sx + sy * sy
        }
        val ca = a / norm
        val sa = b / norm
        return doubleArrayOf(
            ca, -sa, mdx - (ca * msx - sa * msy),
            sa, ca, mdy - (sa * msx + ca * msy),
        )
    }

    class Frame(bitmap: Bitmap) {
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height).also { bitmap.getPixels(it, 0, width, 0, 0, width, height) }
    }

    fun roiTensor(frame: Frame, m: DoubleArray, rect: RoiRect, outH: Int, outW: Int): FloatArray {
        val cw = rect.cropW
        val ch = rect.cropH
        val sx = cw / (rect.x1 - rect.x0).toDouble()
        val sy = ch / (rect.y1 - rect.y0).toDouble()
        val t00 = sx * m[0]; val t01 = sx * m[1]; val t02 = sx * m[2] - rect.x0 * sx
        val t10 = sy * m[3]; val t11 = sy * m[4]; val t12 = sy * m[5] - rect.y0 * sy
        val det = t00 * t11 - t01 * t10
        val i00 = t11 / det; val i01 = -t01 / det; val i10 = -t10 / det; val i11 = t00 / det
        val i02 = -(i00 * t02 + i01 * t12)
        val i12 = -(i10 * t02 + i11 * t12)

        val crop = FloatArray(3 * ch * cw)
        val plane = ch * cw
        val w = frame.width
        val h = frame.height
        val px = frame.pixels
        for (oy in 0 until ch) {
            for (ox in 0 until cw) {
                val fx = i00 * ox + i01 * oy + i02
                val fy = i10 * ox + i11 * oy + i12
                val x0 = floor(fx).toInt()
                val y0 = floor(fy).toInt()
                val ax = (fx - x0).toFloat()
                val ay = (fy - y0).toFloat()
                var r = 0f; var g = 0f; var b = 0f
                for (k in 0 until 4) {
                    val x = x0 + (k and 1)
                    val y = y0 + (k shr 1)
                    if (x < 0 || x >= w || y < 0 || y >= h) continue
                    val wt = (if (k and 1 == 1) ax else 1f - ax) * (if (k shr 1 == 1) ay else 1f - ay)
                    val c = px[y * w + x]
                    r += wt * ((c shr 16) and 0xFF)
                    g += wt * ((c shr 8) and 0xFF)
                    b += wt * (c and 0xFF)
                }
                val o = oy * cw + ox
                crop[o] = r; crop[plane + o] = g; crop[2 * plane + o] = b
            }
        }
        val out = if (ch == outH && cw == outW) crop else downsample2x(crop, ch, cw)
        for (i in out.indices) out[i] /= 255f
        return out
    }

    private fun downsample2x(img: FloatArray, h: Int, w: Int): FloatArray {
        val k = floatArrayOf(1f, 3f, 3f, 1f)
        val oh = h / 2
        val ow = w / 2
        val tmp = FloatArray(3 * h * ow)
        for (c in 0 until 3) for (y in 0 until h) for (x in 0 until ow) {
            var s = 0f; var ws = 0f
            for (j in 0 until 4) {
                val xi = 2 * x - 1 + j
                if (xi < 0 || xi >= w) continue
                s += k[j] * img[(c * h + y) * w + xi]; ws += k[j]
            }
            tmp[(c * h + y) * ow + x] = s / ws
        }
        val out = FloatArray(3 * oh * ow)
        for (c in 0 until 3) for (y in 0 until oh) for (x in 0 until ow) {
            var s = 0f; var ws = 0f
            for (j in 0 until 4) {
                val yi = 2 * y - 1 + j
                if (yi < 0 || yi >= h) continue
                s += k[j] * tmp[(c * h + yi) * ow + x]; ws += k[j]
            }
            out[(c * oh + y) * ow + x] = s / ws
        }
        return out
    }
}
