package com.project3.faceantispoof

import kotlin.math.ceil

enum class Decision { LIVE, UNSURE, SPOOF }

/** Session decision: live only if a share >= [q] of the scored frames has P(spoof) < [t]. */
class SessionRule(
    val farTarget: Double,
    val t: Double,
    val q: Double,
    val frames: Int,
    private val conflictHigh: Double,
    private val conflictLow: Double,
    private val conflictShare: Double,
) {
    data class Result(val decision: Decision, val n: Int, val live: Int, val need: Int, val conflicts: Int)

    fun conflict(rois: Map<String, Float>): Boolean {
        val face = rois["face"]?.toDouble() ?: return false
        val others = rois.filterKeys { it != "face" }.values.map { it.toDouble() }
        if (others.isEmpty()) return false
        return (face > conflictHigh && others.max() < conflictLow) || (face < conflictLow && others.min() > conflictHigh)
    }

    fun decide(spoof: List<Float>, rois: List<Map<String, Float>>): Result {
        val conflict = rois.map(::conflict)
        val n = spoof.size
        val live = spoof.indices.count { spoof[it] < t && !conflict[it] }
        val conflicts = conflict.count { it }
        val need = ceil(q * n - 1e-9).toInt()
        val decision = when {
            live >= need -> Decision.LIVE
            conflicts >= conflictShare * n -> Decision.UNSURE
            else -> Decision.SPOOF
        }
        return Result(decision, n, live, need, conflicts)
    }
}
