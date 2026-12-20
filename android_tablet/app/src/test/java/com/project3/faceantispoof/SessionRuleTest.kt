package com.project3.faceantispoof

import org.junit.Assert.assertEquals
import org.junit.Test

/** Checks the session rule against the cases of the laptop app. */
class SessionRuleTest {
    private val rule = SessionRule(0.01, 0.12136225271999952, 0.3, 8, 0.9, 0.2, 0.5)
    private fun rois(face: Float, rest: Float) = mapOf("face" to face, "eyes" to rest, "mouth" to rest, "jaw" to rest)
    private fun check(expected: Decision, live: Int, need: Int, p: List<Float>, r: List<Map<String, Float>>) {
        val x = rule.decide(p, r)
        assertEquals(expected, x.decision)
        assertEquals(live, x.live)
        assertEquals(need, x.need)
    }
    private val real = rois(0.05f, 0.05f)
    private val fake = rois(0.95f, 0.95f)

    @Test fun threeOfEightIsLive() =
        check(Decision.LIVE, 3, 3, List(5) { 0.9f } + List(3) { 0.05f }, List(5) { fake } + List(3) { real })

    @Test fun twoOfEightIsSpoof() =
        check(Decision.SPOOF, 2, 3, List(6) { 0.9f } + List(2) { 0.05f }, List(6) { fake } + List(2) { real })

    @Test fun oneFrame() {
        check(Decision.LIVE, 1, 1, listOf(0.12f), listOf(real))
        check(Decision.SPOOF, 0, 1, listOf(0.13f), listOf(real))
    }

    @Test fun exactShareNeedsNoExtraFrame() =  // 0.3 * 10 must not round up to 4
        check(Decision.LIVE, 3, 3, List(7) { 0.9f } + List(3) { 0.05f }, List(7) { fake } + List(3) { real })

    @Test fun contradictingRoisNeverLive() {
        check(Decision.UNSURE, 2, 3, List(8) { 0.05f }, List(6) { rois(0.95f, 0.1f) } + List(2) { real })
        check(Decision.UNSURE, 0, 3, List(8) { 0.05f }, List(8) { rois(0.1f, 0.95f) })
    }
}
