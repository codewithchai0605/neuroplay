package lab.neuroplay

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class TrackingTest {
    @Test fun acceptsTheFastBounceSeenAtThirteenSecondsInRecordingTwo() {
        val track=PlayerAssociation()
        val before=listOf(1,205,761,53,103)
        val after=listOf(1,208,505,50,106)
        assertEquals(before,track.select(listOf(before),0,720,1363))
        assertEquals(after,track.select(listOf(after),83_300_000,720,1363))
    }

    @Test fun missingOrFarSpriteCannotReplaceThePlayerAnchor() {
        val track=PlayerAssociation()
        val player=listOf(1,100,500,64,72)
        val distractor=listOf(1,570,900,64,72)
        assertEquals(player,track.select(listOf(player),0,720,1363))
        assertNull(track.select(emptyList(),50_000_000,720,1363))
        assertNull(track.select(listOf(distractor),100_000_000,720,1363))
        assertEquals(player,track.select(listOf(player,distractor),150_000_000,720,1363))
        assertNull(track.select(listOf(player,listOf(1,125,510,64,72)),200_000_000,720,1363))
    }

    @Test fun acceptsClippingAndRestoredWidthAtEitherWall() {
        for ((full, clipped) in listOf(
            listOf(1, 20, 500, 64, 72) to listOf(1, 0, 506, 20, 72),
            listOf(1, 636, 500, 64, 72) to listOf(1, 700, 506, 20, 72)
        )) {
            val track = PlayerAssociation()
            assertEquals(full, track.select(listOf(full), 0, 720, 1363))
            assertNull(track.select(listOf(clipped.toMutableList().apply { this[1] = full[1] }),
                50_000_000, 720, 1363))
            assertEquals(clipped, track.select(listOf(clipped), 50_000_000, 720, 1363))
            assertEquals(full, track.select(listOf(full), 100_000_000, 720, 1363))
        }
    }
    @Test fun briefDropoutRequiresTwoConsecutiveConfirmedPairs() {
        val gate=TrackingRecovery()
        gate.miss(1000,"missing player")
        assertEquals(false,gate.canSteer(1050))
        gate.miss(1100,"new enemy")
        assertEquals(false,gate.canSteer(1150))
        assertEquals(true,gate.canSteer(1200))
        assertEquals(false,gate.waiting)
        assertEquals(1,gate.recoveredGaps)
    }

    @Test fun badFramesCannotKeepExtendingTheRecoveryWindow() {
        val gate=TrackingRecovery()
        gate.miss(1000,"capture gap")
        gate.miss(1350,"platform tracks disagree")
        assertEquals(false,gate.canSteer(1400))
        assertEquals(true,gate.expired(1450))
        assertEquals(false,gate.canSteer(1450))
        assertEquals(false,gate.canSteer(2000))
        assertEquals(0,gate.recoveredGaps)
    }

    @Test fun enemyAssociationUsesCameraMotionAndConsumesEachMatchOnce() {
        val prior=listOf(3,100,100,40,30)
        val distractor=listOf(3,100,235,40,30)
        val current=listOf(3,100,240,40,30)
        val pool=mutableListOf(prior,distractor)
        assertEquals(prior,takeEnemyMatch(current,pool,140,720,1363))
        assertNull(takeEnemyMatch(current,pool,140,720,1363))
        assertNull(takeEnemyMatch(current,mutableListOf(prior,listOf(3,101,100,40,30)),140,720,1363))
    }
    @Test fun trackedClimbCorrectsForCameraAndKeepsTheHighPoint() {
        val run=RunProgress(1000)
        run.track(30,30,50_000_000)
        run.appliedDecision()
        assertEquals(0.0,run.peakViewports,0.0)
        run.track(-40,10,50_000_000)
        run.track(20,0,50_000_000)
        assertEquals(0.05,run.peakViewports,0.0)
        assertEquals(1L,run.decisions)
        assertEquals(150_000_000L,run.trackedNanos)
    }
    private fun platform(x: Int, y: Int) = listOf(2, x, y, 90, 12)
    @Test fun fastScrollFindsTheCommonShiftAcrossNeighboringPlatforms() {
        val old = listOf(platform(20,90), platform(20,210))
        val current = listOf(platform(20,250), platform(20,370))
        assertEquals(160,cameraShift(current,old,720,1363,0.083))
    }

    @Test fun ambiguousRepeatedRowsAndSinglePlatformGiveNoMotionEstimate() {
        val old = listOf(platform(20,80), platform(20,180), platform(20,280))
        val current = listOf(platform(20,180), platform(20,280))
        assertNull(cameraShift(current,old,720,1363,0.083))
        assertNull(cameraShift(current.take(1),old,720,1363))
    }

    @Test fun twoIndependentPlatformsConfirmCameraMotion() {
        val before = listOf(platform(40, 80), platform(210, 300))
        val after = listOf(platform(210, 316), platform(40, 96))
        assertEquals(16, cameraShift(after, before, 720, 1363))
    }

    @Test fun duplicateAndInconsistentMatchesStopControl() {
        val before = listOf(platform(40, 80), platform(210, 300))
        assertNull(cameraShift(listOf(platform(40, 90), platform(42, 92)), before, 720, 1363))
        assertNull(cameraShift(listOf(platform(40, 90), platform(210, 340)), before, 720, 1363))
    }

    @Test fun recordingLatencyMatchesTrainingInput() {
        assertEquals(1f / 120f, Geometry.recording.policyLatencySeconds, 0f)
    }

    @Test fun novelEnemyStaysAnObstacleWithoutAnInventedVelocity() {
        val enemy = listOf(3,104,196,68,44)
        assertEquals(0f to 0f,enemyMotion(enemy,mutableListOf(),120,720,1363,0.05f))
        val previous=mutableListOf(listOf(3,99,76,68,44))
        assertEquals(100f to 0f,enemyMotion(enemy,previous,120,720,1363,0.05f))
        assertEquals(0,previous.size)
    }

    @Test fun tileMetadataDoesNotConsumePlatformSlots() {
        val raw = intArrayOf(1,220,410,60,72, 2,100,600,150,24,
            8,134,548,40,40, 6,370,800,120,24, 9,310,100,24,36)
        val frame = TrackedFrame(0,raw)
        assertEquals(2,frame.platforms.size)
        assertEquals(8,frame.tileTag(frame.platforms.first(),720))
        assertEquals(6,frame.tileTag(frame.platforms.last(),720))
        assertEquals(0,frame.enemies.size)
    }

    @Test fun onlyUniqueMovingTilesGetAnExtrapolatedSpeed() {
        val old = listOf(4,100,440,152,24)
        val moving = listOf(4,108,540,152,24)
        assertEquals(8f/36, platformSpeed(moving,listOf(old),100,720,1363,.05f),0.001f)
        assertEquals(0f, platformSpeed(moving,listOf(old,old),100,720,1363,.05f))
        assertEquals(0f, platformSpeed(platform(108,540),listOf(old),100,720,1363,.05f))
    }
}
