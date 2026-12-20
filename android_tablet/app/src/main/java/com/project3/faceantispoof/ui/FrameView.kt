package com.project3.faceantispoof.ui

import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Typeface
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.project3.faceantispoof.Decision
import com.project3.faceantispoof.Phase
import com.project3.faceantispoof.TrackedFace
import com.project3.faceantispoof.Verdict
import kotlin.math.min
import kotlin.math.roundToInt

/** Draws the frame with a box and a label for every face. */
@Composable
fun FrameView(frame: Bitmap, sourceWidth: Int, sourceHeight: Int, faces: List<TrackedFace>, phase: Phase, verdicts: Map<Int, Verdict>,
              showPoints: Boolean, modifier: Modifier) {
    val image = remember(frame) { frame.asImageBitmap() }
    Canvas(modifier) {
        val scale = min(size.width / sourceWidth, size.height / sourceHeight)
        val dw = sourceWidth * scale
        val dh = sourceHeight * scale
        val ox = (size.width - dw) / 2
        val oy = (size.height - dh) / 2
        drawImage(image, dstOffset = IntOffset(ox.roundToInt(), oy.roundToInt()),
            dstSize = IntSize(dw.roundToInt(), dh.roundToInt()))

        val paint = Paint().apply {
            color = Color.White.toArgb(); textSize = 20.sp.toPx(); typeface = Typeface.DEFAULT_BOLD; isAntiAlias = true
        }
        val pad = 8.dp.toPx()
        faces.forEachIndexed { i, tf ->
            val face = tf.face
            val verdict = verdicts[tf.id]
            val (color, label) = when {
                !face.bigEnough -> Palette.WAIT to "Lại gần hơn"
                verdict == null -> Palette.WAIT to "Đang kiểm tra…"
                verdict.decision == Decision.UNSURE -> Palette.UNSURE to "Không chắc chắn"
                verdict.decision == Decision.SPOOF -> Palette.SPOOF to "Giả mạo"
                else -> Palette.LIVE to "Thật"
            }
            val text = if (faces.size > 1) "${i + 1} · $label" else label
            val left = ox + face.box.left * scale
            val top = oy + face.box.top * scale
            val bw = face.box.width() * scale
            val bh = face.box.height() * scale
            drawRoundRect(color, Offset(left, top), Size(bw, bh), CornerRadius(10.dp.toPx()), style = Stroke(4.dp.toPx()))
            if (showPoints) {
                for (k in 0 until 5) {
                    val c = Offset(ox + face.landmarks[2 * k] * scale, oy + face.landmarks[2 * k + 1] * scale)
                    drawCircle(Color.Black, 5.dp.toPx(), c)
                    drawCircle(Palette.POINT, 3.5.dp.toPx(), c)
                }
            }
            val tw = paint.measureText(text) + 2 * pad
            val th = paint.textSize + pad
            val ty = if (top - th - 6.dp.toPx() > oy) top - th - 6.dp.toPx() else top + bh + 6.dp.toPx()
            val tx = left.coerceAtMost(size.width - tw).coerceAtLeast(0f)
            drawRoundRect(color, Offset(tx, ty), Size(tw, th), CornerRadius(8.dp.toPx()))
            drawContext.canvas.nativeCanvas.drawText(text, tx + pad, ty + th - pad * 0.9f, paint)
        }
    }
}
