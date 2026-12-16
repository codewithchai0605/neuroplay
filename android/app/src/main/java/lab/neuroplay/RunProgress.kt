package lab.neuroplay

/** Motion between accepted frame pairs. Positive height is upward in world coordinates. */
internal class RunProgress(private val viewportHeight: Int) {
    private var heightPx = 0L
    private var peakPx = 0L
    var trackedNanos = 0L
        private set
    var decisions = 0L
        private set
    val peakViewports: Double get() = peakPx.toDouble() / viewportHeight

    fun track(playerDeltaY: Int, cameraDeltaY: Int, elapsedNanos: Long) {
        heightPx += cameraDeltaY.toLong() - playerDeltaY
        peakPx = maxOf(peakPx, heightPx)
        trackedNanos += elapsedNanos
    }

    private var samples = 0L
    private var totalNanos = 0L
    private var maxNanos = 0L

    fun measuredDecision(nanos: Long) {
        if (nanos < 0L) return
        samples++
        totalNanos += nanos
        maxNanos = maxOf(maxNanos, nanos)
    }

    fun timing(): String = if (samples == 0L) "" else
        "\nFrame received to decision: %.1f ms mean, %.1f ms max".format(
            totalNanos / samples / 1e6, maxNanos / 1e6)

    fun appliedDecision() { decisions++ }
}
