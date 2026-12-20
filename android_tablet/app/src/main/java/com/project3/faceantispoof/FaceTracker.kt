package com.project3.faceantispoof

import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

data class TrackedFace(val id: Int, val face: Face)

/** Gives each face a stable id across frames, so every person gets their own result. */
class FaceTracker(private val minIou: Float = 0.3f, private val forgetMs: Long = 1000L) {
    private class Track(var box: RectF, var lastSeen: Long)

    private val tracks = LinkedHashMap<Int, Track>()
    private var next = 1

    @Synchronized
    fun update(faces: List<Face>, now: Long): List<TrackedFace> {
        val free = tracks.keys.toMutableSet()
        val out = faces.map { face ->
            val best = free.maxByOrNull { iou(face.box, tracks.getValue(it).box) }
            val id = if (best != null && iou(face.box, tracks.getValue(best).box) >= minIou) {
                free.remove(best)
                best
            } else {
                next++.also { tracks[it] = Track(face.box, now) }
            }
            tracks.getValue(id).apply { box = face.box; lastSeen = now }
            TrackedFace(id, face)
        }
        tracks.entries.removeAll { now - it.value.lastSeen > forgetMs }
        return out
    }

    @Synchronized
    fun ids(): Set<Int> = tracks.keys.toSet()

    private fun iou(a: RectF, b: RectF): Float {
        val w = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val h = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = w * h
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union > 0f) inter / union else 0f
    }
}
