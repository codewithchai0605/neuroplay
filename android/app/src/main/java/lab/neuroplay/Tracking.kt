package lab.neuroplay

import kotlin.math.abs

/** Keep the last plausible sprite through a short occlusion. Never choose between two plausible players. */
internal class PlayerAssociation {
    private var anchor: List<Int>? = null
    private var timeNs = 0L

    fun select(candidates: List<List<Int>>, time: Long, w: Int, h: Int): List<Int>? {
        val prior = anchor
        val player = if (prior == null) candidates.singleOrNull() else {
            val dt = (time - timeNs) / 1e9
            if (dt <= 0.0 || dt > 0.65) return null
            // In recording 2 the player climbed 256 px in 83 ms during a fast bounce.
            // Use sprite centers so an animation changing its height adds less apparent motion.
            val maxX = w * (0.025 + 1.55 * dt).coerceAtMost(0.30)
            val maxY = h * (0.025 + 2.8 * dt).coerceAtMost(0.48)
            fun atWall(box: List<Int>) = box[1] <= 4 || box[1] + box[3] >= w - 4
            candidates.filter { b ->
                val areaRatio = (b[3].toDouble() * b[4]) / (prior[3].toDouble() * prior[4])
                val plausibleArea = areaRatio in 0.4..2.5 ||
                    (atWall(b) && areaRatio in 0.25..0.4) ||
                    (atWall(prior) && areaRatio in 2.5..4.0)
                plausibleArea &&
                    abs((b[1]-prior[1]) + (b[3]-prior[3])*0.5) <= maxX &&
                    abs((b[2]-prior[2]) + (b[4]-prior[4])*0.5) <= maxY
            }.singleOrNull()
        }
        if (player != null) { anchor=player; timeNs=time }
        return player
    }
}

/** Only transient observation failures can enter this gate. Times use monotonic uptime. */
internal class TrackingRecovery {
    private var untilMs: Long? = null
    private var consistentPairs = 0
    var reason = ""
        private set
    var recoveredGaps = 0
        private set
    val waiting get() = untilMs != null

    fun miss(now: Long, cause: String) {
        if (!waiting) untilMs = now + 450
        reason = cause
        consistentPairs = 0
    }

    fun expired(now: Long) = untilMs?.let { now >= it } == true

    fun canSteer(now: Long): Boolean {
        if (!waiting) return true
        if (expired(now) || ++consistentPairs < 2) return false
        untilMs = null
        recoveredGaps++
        return true
    }
}

/** Match one current enemy to one previous box after subtracting camera scroll. */
internal fun takeEnemyMatch(box: List<Int>, remaining: MutableList<List<Int>>, scroll: Int,
                            width: Int, height: Int): List<Int>? {
    fun distance(old: List<Int>): Double {
        val dx = abs(box[1] - old[1]).toDouble() / width
        val dy = abs(box[2] - old[2] - scroll).toDouble() / height
        return if (dx < 0.0556 && dy < 0.0954) 2 * dx + dy else Double.POSITIVE_INFINITY
    }
    val best = remaining.minByOrNull(::distance) ?: return null
    if (!distance(best).isFinite() || remaining.any { it !== best && abs(distance(it)-distance(best)) < 0.005 }) return null
    remaining.remove(best)
    return best
}

private data class PlatformPair(val current: Int, val previous: Int, val shift: Int, val horizontalError: Double)

/** Find a common scroll first, so a fast-moving platform cannot steal its neighbor's match. */
internal fun cameraShift(
    current: List<List<Int>>, previous: List<List<Int>>, width: Int, height: Int,
    frameSeconds: Double = 0.05
): Int? {
    if (minOf(current.size, previous.size) < 2 || frameSeconds !in 0.015..0.15) return null
    val tolerance = maxOf(2, (height * 0.006).toInt())
    val maxShift = height * (0.018 + 2.8 * frameSeconds)
    val pairs = mutableListOf<PlatformPair>()
    for ((i, box) in current.withIndex()) {
        for ((j, old) in previous.withIndex()) {
            val centerError = abs(box[1] - old[1] + 0.5 * (box[3] - old[3]))
            val shift = box[2] - old[2]
            if (centerError > width * 0.065 || abs(shift) > maxShift) continue
            if (minOf(box[3], old[3]) < 0.5 * maxOf(box[3], old[3])) continue
            pairs += PlatformPair(i, j, shift, centerError)
            if (pairs.size > 128) return null
        }
    }
    val possible = minOf(pairs.distinctBy { it.current }.size, pairs.distinctBy { it.previous }.size)
    val required = maxOf(2, possible / 2 + 1)
    var bestCount = 0
    val winners = mutableListOf<Int>()
    for (offset in pairs.map { it.shift }.distinct()) {
        val inliers = pairs.filter { abs(it.shift - offset) <= tolerance }
        if (inliers.size < maxOf(required, bestCount)) continue
        val usedNew = BooleanArray(current.size)
        val usedOld = BooleanArray(previous.size)
        val shifts = mutableListOf<Int>()
        for (p in inliers.sortedBy { abs(it.shift - offset) + it.horizontalError }) {
            if (usedNew[p.current] || usedOld[p.previous]) continue
            usedNew[p.current] = true
            usedOld[p.previous] = true
            shifts += p.shift
        }
        if (shifts.size < maxOf(required, bestCount)) continue
        if (shifts.size > bestCount) {
            bestCount = shifts.size
            winners.clear()
        }
        shifts.sort()
        winners += shifts[shifts.size / 2]
    }
    if (winners.isEmpty() || winners.max() - winners.min() > tolerance) return null
    winners.sort()
    return winners[winners.size / 2]
}

/** Decode JNI detections once. Kinds 4-7 are still valid camera landmarks. */
internal class TrackedFrame(val time: Long, raw: IntArray) {
    val players = ArrayList<List<Int>>(2)
    val platforms = ArrayList<List<Int>>(8)
    val enemies = ArrayList<List<Int>>(2)
    val pickups = ArrayList<List<Int>>(2)

    init {
        for (i in raw.indices step 5) {
            val box = listOf(raw[i], raw[i+1], raw[i+2], raw[i+3], raw[i+4])
            when (box[0]) {
                1 -> players.add(box)
                2, in 4..7 -> platforms.add(box)
                3 -> enemies.add(box)
                8, 9 -> pickups.add(box)
            }
        }
    }

    fun tileTag(box: List<Int>, width: Int): Int {
        if (box[0] != 2) return box[0]
        val item = pickups.singleOrNull {
            val x = it[1] + it[3]/2
            x in box[1]..(box[1]+box[3]) && box[2]-it[2]-it[4] in -width/80..width/18
        }
        return item?.get(0) ?: box[0]
    }
}

/** Predict horizontal movement only for uniquely matched arrow tiles.
 * Discard edge clipping, width changes and shifts too small to resolve. */
internal fun platformSpeed(box: List<Int>, old: List<List<Int>>, scroll: Int,
                           width: Int, height: Int, dt: Float): Float {
    if (box[0] != 4 || dt <= 0f) return 0f
    val prev = old.singleOrNull {
        it[0] == 4 && abs(box[2]-it[2]-scroll) <= maxOf(3,height/130) &&
            abs(box[3]-it[3]) <= maxOf(4,width/90) &&
            abs(box[1]-it[1]) <= width*(0.012f + dt*0.55f)
    } ?: return 0f
    val dx = box[1]-prev[1]+(box[3]-prev[3])*0.5f
    if (abs(dx) < 3) return 0f
    return (dx/(width*dt)).coerceIn(-0.45f,0.45f)
}

/** A newly visible enemy has a known position but no measured world velocity.
 * Keep the obstacle and avoid extrapolating it until the second observation. */
internal fun enemyMotion(box: List<Int>, old: MutableList<List<Int>>, scroll: Int,
                         width: Int, height: Int, dt: Float): Pair<Float,Float> {
    val prev = takeEnemyMatch(box,old,scroll,width,height) ?: return 0f to 0f
    return (box[1]-prev[1])/dt to (box[2]-prev[2]-scroll)/dt
}
