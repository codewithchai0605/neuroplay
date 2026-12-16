package lab.neuroplay

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.app.KeyguardManager
import android.content.Intent
import android.graphics.Path
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.accessibility.AccessibilityEvent
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

// All session state and gesture callbacks run on the main looper.
class Practice : AccessibilityService() {
 companion object { var service:Practice?=null; private set }
 private val handler=Handler(Looper.getMainLooper())
 private val observation=ByteBuffer.allocateDirect(46*4).order(ByteOrder.nativeOrder())
 private var target=""
 private var mode=""
 private var entered=false
 private var pending=false
 private var generation=0
 private var previous:TrackedFrame?=null
 private val tileHints=ByteBuffer.allocateDirect(48).order(ByteOrder.nativeOrder())
 private var playerTrack=PlayerAssociation()
 private var previousPlayer:List<Int>?=null
 private var progress:RunProgress?=null
 private var recovery:TrackingRecovery?=null
 val waitingForTracking get()=recovery?.waiting==true
 private var deadline=0L
 private var left=0f
 private var right=0f
 private var touchY=0f
 private var rightY=0f
 private var armedAt=0L
 private var floating:FloatingControl?=null
 val isArmed get()=target.isNotEmpty()
 fun foregroundIs(pkg:String):Boolean {
 if(getSystemService(KeyguardManager::class.java).isKeyguardLocked)return false
 val active=rootInActiveWindow?.packageName?.toString()
 if(active==pkg)return true
 if(active!=packageName)return false
 val focused=windows.firstOrNull{it.isFocused}?:return false
 return focused.type==android.view.accessibility.AccessibilityWindowInfo.TYPE_APPLICATION && focused.root?.packageName?.toString()==pkg
 }
 fun openControl(pkg:String,calibrate:Boolean){closeControl();floating=FloatingControl(this,pkg,calibrate);floating?.show()}
 fun closeControl(){halt("Session stopped");floating?.close();floating=null}
 fun mask()=floating?.screenMask()
 private var previousAction=1
 private var continued=false
 private var closingStroke=false
 private var latestAction=1
 private var busyUntil=0L
 private var trial=0
 private var nextTrial=0L
 private var log:File?=null
 private val durations=listOf(25L,50L,75L,100L,150L,200L,300L,500L)
 private val watchdog=object:Runnable {override fun run(){
 if(target.isEmpty())return
 val now=SystemClock.uptimeMillis()
 if(getSystemService(KeyguardManager::class.java).isKeyguardLocked){halt("Screen locked");return}
 if(entered && !inTarget()){halt("Selected game left the foreground");return}
 if(recovery?.expired(now)==true){halt("Tracking timed out: ${recovery?.reason}");return}
 if(now>deadline){
     if(!entered || mode=="calibration"){halt(if(entered)"Calibration frame timeout" else "Selected game did not open in time");return}
     // No current frame to steer from. Discard the old velocity reference.
     previous=null
     trackingMiss("no fresh capture frames",deadline)
     if(target.isEmpty())return
 }
 handler.postDelayed(this,75)
 }}
 private fun trackingMiss(reason:String, since:Long=SystemClock.uptimeMillis()){
     val gate=recovery?:run{halt(reason);return}
     val wasWaiting=gate.waiting
     gate.miss(since,reason)
     latestAction=1
     previousAction=1
     if(gate.expired(SystemClock.uptimeMillis())){halt("Tracking timed out: $reason");return}
     if(!wasWaiting){Monitor.status="Waiting for tracking: $reason";floating?.refresh()}
 }
 private fun inTarget()=foregroundIs(target)
 fun arm(pkg:String,calibrate:Boolean,points:String,continueTouch:Boolean){
 halt("Disarmed")
 val coords=points.split(",").map{it.trim().toFloatOrNull()}
 if(pkg==packageName || pkg.startsWith("com.android.") || pkg.startsWith("com.google.android.") || !pkg.matches(Regex("[A-Za-z][A-Za-z0-9_]*(\\.[A-Za-z0-9_]+)+")) || coords.size !in 3..4 || coords.any{it==null || !it.isFinite()} || Monitor.frame==null){Monitor.status="Start capture and enter a practice package and three coordinates.";return}
 val profile=Monitor.geometry
 if(!profile.verified || (!calibrate && !Monitor.modelReady)){Monitor.status="Import a measured device profile and compatible policy before control.";return}
 left=coords[0]!!;right=coords[1]!!;touchY=coords[2]!!;rightY=coords.getOrNull(3)?:touchY
 if(left<profile.left || right>=profile.left+profile.width || left>=right || touchY<profile.top || touchY>=profile.top+profile.height || rightY<profile.top || rightY>=profile.top+profile.height || mask()?.let{it.contains(left.toInt(),touchY.toInt()) || it.contains(right.toInt(),rightY.toInt())}==true){Monitor.status="Touch coordinates must lie inside the recording viewport.";return}
 if(closingStroke || SystemClock.uptimeMillis()<busyUntil){Monitor.status="Wait for the active stroke to finish.";return}
 continued=continueTouch && !calibrate
 progress=if(calibrate)null else RunProgress(profile.height)
 recovery=if(calibrate)null else TrackingRecovery()
 armedAt=SystemClock.elapsedRealtimeNanos();target=pkg;floating?.refresh();mode=if(calibrate)"calibration" else "policy";trial=0;nextTrial=SystemClock.uptimeMillis()+800
 if(calibrate){log=File(filesDir,"trial-${System.currentTimeMillis()}.csv");log?.writeText("event,t_ns,frame_ns,trial,action,requested_ms,x,y,vx,vy,viewport_width\n")}
 Monitor.status="Armed for $pkg. Open the selected practice app within 15 seconds.";deadline=SystemClock.uptimeMillis()+15000;handler.post(watchdog)
 }
 fun halt(reason:String){
     val wasArmed=isArmed
     progress?.let{run->
         val summary="Last tracked run • %d decisions in %.1f s • %.2f screens climbed (estimated)\n%d tracking gaps recovered • %s".format(
             run.decisions,run.trackedNanos/1e9,run.peakViewports,recovery?.recoveredGaps?:0,reason)+run.timing()
         Monitor.lastRun=summary
         getSharedPreferences("run-summary",MODE_PRIVATE).edit().putString("last",summary).apply()
     }
     progress=null
     recovery=null
     playerTrack=PlayerAssociation();previousPlayer=null
     generation++;target="";entered=false;pending=false;previous=null;previousAction=1;latestAction=1;log=null
     handler.removeCallbacks(watchdog);floating?.refresh();Monitor.status=reason
     if(wasArmed && reason!="Paused") floating?.showPauseReason(reason)
 }
 override fun onServiceConnected(){service=this;Monitor.accessibilityReady=true}
 override fun onAccessibilityEvent(e:AccessibilityEvent?){if(target.isEmpty()||e==null)return
 if(!entered)return
 if(e.eventType==AccessibilityEvent.TYPE_TOUCH_INTERACTION_START)halt("Android reported a touch interaction")
 else if(e.eventType==AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED && !inTarget())halt("Active window left the selected game")
 }
 override fun onInterrupt(){closeControl();stopService(Intent(this,Capture::class.java))}
 override fun onDestroy(){Monitor.accessibilityReady=false;closeControl();stopService(Intent(this,Capture::class.java));service=null;super.onDestroy()}
 fun frame(f:Preview){
 if(target.isEmpty() || f.arrival<armedAt)return
 if(mode=="calibration" && f.arrival-armedAt>=120_000_000_000L){halt("Two-minute calibration finished. Samples saved locally.");return}
 if(!inTarget()){if(entered)halt("Foreground app changed");return}
 val w=f.w.toFloat();val h=f.h.toFloat()
 if(f.w!=Monitor.geometry.width || f.h!=Monitor.geometry.height || !f.mapped){halt("Unverified capture geometry");return}
 val frameNow=SystemClock.uptimeMillis()
 if(recovery?.expired(frameNow)==true){halt("Tracking timed out: ${recovery?.reason}");return}
 if(entered && frameNow>deadline){previous=null;trackingMiss("no fresh capture frames",deadline);if(target.isEmpty())return}
 if(SystemClock.elapsedRealtimeNanos()-f.arrival>150_000_000L){previous=null;trackingMiss("stale capture frame");return}
 if(!entered){entered=true;nextTrial=SystemClock.uptimeMillis()+1000}
 deadline=SystemClock.uptimeMillis()+180
 val frame=TrackedFrame(f.time,f.boxes)
 val old=previous;previous=frame
 val candidates=frame.players
 val last=previousPlayer
 val p=playerTrack.select(candidates,f.time,f.w,f.h);previousPlayer=p
 if(p==null){trackingMiss(if(candidates.isEmpty())"player not visible" else "player position unconfirmed");return}
 if(old==null || last==null)return
 val dt=(f.time-old.time)/1e9f;if(dt !in 0.015f..0.15f){trackingMiss("capture frame gap");return}
 val dx=p[1]-last[1];val dy=p[2]-last[2]
 val plats=frame.platforms;val oldPlats=old.platforms
 val scroll=cameraShift(plats,oldPlats,f.w,f.h,dt.toDouble())?:run{
     trackingMiss("camera scroll unconfirmed (${oldPlats.size} → ${plats.size} platform boxes)")
     return
 }
 // Squashing and stretching shift the top-left corner even at rest.
 val vx=(dx+(p[3]-last[3])*0.5f)/dt
 val vy=(dy-scroll+(p[4]-last[4])*0.5f)/dt
 val now=SystemClock.uptimeMillis()
 fun sample(event:String,a:Int,ms:Long){log?.appendText("$event,${SystemClock.elapsedRealtimeNanos()},${f.time},$trial,$a,$ms,${p[1]},${p[2]},$vx,$vy,${f.w}\n")}
 var duration=50L
 val action=if(mode=="calibration"){
 sample("frame",previousAction,0)
 if(pending || now<nextTrial || p[1]<w*0.25f || p[1]+p[3]>w*0.75f || abs(vx)>180)return
 if(trial>=durations.size*4){halt("Calibration samples saved locally");return}
 duration=durations[trial/4];if(trial%2==0)0 else 2
 }else{
 observation.clear()
 tileHints.clear()
 val oldEnemies=old.enemies.toMutableList()
 fun put(x:Float){observation.putFloat(x.coerceIn(-2f,2f))}
 put(p[1]/w);put(p[2]/h);put(vx/w);put(vy/h);put(p[3]/w);put(p[4]/h);put(previousAction-1f);put(Monitor.geometry.policyLatencySeconds)
 for(kind in 2..3){
     val count=if(kind==2)6 else 2
     val objects=if(kind==2)plats else frame.enemies
     objects.sortBy { abs(it[2]-p[2])/h+0.4f*abs(it[1]-p[1])/w }
     for(i in 0 until count){
         val b=objects.getOrNull(i)
         if(b==null){
             repeat(if(kind==2)4 else 7){put(0f)}
             if(kind==2)tileHints.putLong(0L)
             continue
         }
         put((b[1]-p[1])/w);put((b[2]-p[2])/h)
         if(kind==3){
             val (ex,ey)=enemyMotion(b,oldEnemies,scroll,f.w,f.h,dt)
             put((ex-vx)/w);put((ey-vy)/h)
         }else{
             tileHints.putInt(frame.tileTag(b,f.w))
             tileHints.putFloat(platformSpeed(b,oldPlats,scroll,f.w,f.h,dt))
         }
         put(b[3]/w);if(kind==3)put(b[4]/h);put(1f)
     }
 }
 val waiting=waitingForTracking
 if(recovery?.canSteer(now)!=true)return
 if(waiting){floating?.refresh();Monitor.status="Tracking restored"}
 Native.decideTracked(observation,tileHints)
 }
 if(action !in 0..2){halt("Import a compatible model");return}
 progress?.measuredDecision(SystemClock.elapsedRealtimeNanos()-f.arrival)
 progress?.track(dy,scroll,f.time-old.time)
 latestAction=action
 if(pending)return
 previousAction=action;if(action==1){progress?.appliedDecision();return}
 if(!inTarget() || getSystemService(KeyguardManager::class.java).isKeyguardLocked){halt("Practice no longer foreground");return}
 val path=Path().apply{moveTo(if(action==0)left else right,if(action==0)touchY else rightY)}
 val needsRelease=continued
 val first=GestureDescription.StrokeDescription(path,0,duration,needsRelease)
 val gesture=GestureDescription.Builder().addStroke(first).build()
 val token=generation;pending=true;busyUntil=now+duration+100;sample("dispatch",action,duration)
 closingStroke=needsRelease
 val accepted=dispatchGesture(gesture,object:GestureResultCallback(){
 override fun onCompleted(g:GestureDescription){
 if(needsRelease){
 // End the original pointer even if the watchdog disarmed during the first segment.
 // A zero-distance continuation can release that pointer without a new touch-down.
 val extend=token==generation && !waitingForTracking && inTarget() && latestAction==action && SystemClock.uptimeMillis()<deadline
 val tail=if(extend)50L else 1L
 val finalSegment=first.continueStroke(path,0,tail,false)
 val ok=dispatchGesture(GestureDescription.Builder().addStroke(finalSegment).build(),object:GestureResultCallback(){
 override fun onCompleted(g:GestureDescription){closingStroke=false;if(token==generation){pending=false}}
 override fun onCancelled(g:GestureDescription){closingStroke=false;if(token==generation)halt("Continued stroke cancelled. Recalibrate bounded presses.")}
 },handler)
 if(!ok){closingStroke=false;if(token==generation)halt("Continuation rejected. Select bounded presses and recalibrate.")}
 return
 }
 if(token!=generation)return;sample("complete",action,duration);pending=false;if(mode=="calibration"){trial++;nextTrial=SystemClock.uptimeMillis()+750;previousAction=1}}
 override fun onCancelled(g:GestureDescription){if(needsRelease)closingStroke=false;if(token==generation)halt("Gesture cancelled")}
 },handler)
 if(!accepted){closingStroke=false;halt("Platform rejected touch")} else progress?.appliedDecision()
 }
}
