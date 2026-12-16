package lab.neuroplay

import android.app.*
import android.content.*
import android.graphics.PixelFormat
import android.hardware.display.*
import android.media.ImageReader
import android.media.projection.*
import android.os.*
import android.view.WindowManager
import java.nio.*

class Capture:Service(){
 private val worker=HandlerThread("vision")
 private val main=Handler(Looper.getMainLooper())
 private var projection:MediaProjection?=null
 private var reader:ImageReader?=null
 private var display:VirtualDisplay?=null
 @Volatile private var stopped=false
 @Volatile private var processFrames=false
 private var stopReason="Capture stopped"
 private fun finish(reason:String){
     if(stopped)return
     stopped=true;processFrames=false;stopReason=reason
     Practice.service?.halt(reason)
     stopSelf()
 }
 private val screenLock = object:BroadcastReceiver(){
     override fun onReceive(context:Context, intent:Intent) {
         Practice.service?.halt("Screen turned off")
         finish("Screen turned off. Start a new session to play.")
     }
 }
 private val output=ByteBuffer.allocateDirect(1280).order(ByteOrder.nativeOrder())
 private var last=0L
 override fun onBind(intent:Intent?)=null
 override fun onCreate(){super.onCreate();worker.start();registerReceiver(screenLock,IntentFilter(Intent.ACTION_SCREEN_OFF))}
 override fun onStartCommand(intent:Intent?,flags:Int,id:Int):Int{
 if(intent?.action=="stop" || projection!=null){finish("Session stopped");return START_NOT_STICKY}
 val grant=intent?.getParcelableExtra<Intent>("grant")?:run{stopSelf();return START_NOT_STICKY}
 val nm=getSystemService(NotificationManager::class.java)
 nm.createNotificationChannel(NotificationChannel("capture","Practice capture",NotificationManager.IMPORTANCE_LOW))
 val stop=PendingIntent.getService(this,1,Intent(this,Capture::class.java).setAction("stop"),PendingIntent.FLAG_IMMUTABLE)
 startForeground(1,Notification.Builder(this,"capture").setContentTitle("NeuroPlay capture active").setSmallIcon(android.R.drawable.ic_menu_view).setOngoing(true).addAction(Notification.Action.Builder(null,"Stop",stop).build()).build())
 runCatching{
 val manager=displayWindowManager()
 val bounds=manager.maximumWindowMetrics.bounds
 val rotation=displayRotationDegrees()
 val w=bounds.width();val h=bounds.height()
 val selected=intent?.getStringExtra("package")
 if(selected!=null){requireNotNull(Practice.service){"Enable accessibility first"}.openControl(selected,intent.getBooleanExtra("calibrate",false))}
 var enteredGame=false
 val openedAt=SystemClock.uptimeMillis()
 val monitorDisplay=object:Runnable{override fun run(){
     if(stopped)return
     if(displayRotationDegrees()!=rotation || manager.maximumWindowMetrics.bounds!=bounds){finish("Display changed. Restart the session.");return}
     processFrames=selected==null || Practice.service?.foregroundIs(selected)==true
     if(selected!=null && !processFrames && (enteredGame || SystemClock.uptimeMillis()-openedAt>120000)){
         finish("Selected game left the foreground. Start a new session to play.");return
     }
     enteredGame=enteredGame || processFrames
     main.postDelayed(this,100)
 }}
 main.post(monitorDisplay)
 val p=getSystemService(MediaProjectionManager::class.java).getMediaProjection(Activity.RESULT_OK,grant)
 projection=p
 p.registerCallback(object:MediaProjection.Callback(){override fun onStop(){if(!stopped)finish("Screen sharing ended")};override fun onCapturedContentResize(width:Int,height:Int){if(width!=w || height!=h)finish("Display size changed. Restart capture.")}},main)
 val r=ImageReader.newInstance(w,h,PixelFormat.RGBA_8888,2);reader=r
 r.setOnImageAvailableListener({src->runCatching{src.acquireLatestImage()?.use{img->
 if(stopped || !processFrames || img.timestamp-last<30_000_000)return@use
 last=img.timestamp;val start=SystemClock.elapsedRealtimeNanos();val plane=img.planes[0];val crop=img.cropRect
 val profile=Monitor.geometry
 val mapped=w==profile.captureWidth && h==profile.captureHeight && crop==android.graphics.Rect(0,0,w,h);if(mapped)crop.set(profile.left,profile.top,profile.left+profile.width,profile.top+profile.height)
 val count=Native.analyze(plane.buffer,img.width,img.height,plane.rowStride,plane.pixelStride,crop.left,crop.top,crop.width(),crop.height(),img.timestamp,output)
 if(count<0){main.post{finish("Unsupported screen capture format")};return@use}
 val boxes=IntArray(count*5){output.getInt(it*4)}
 val f=Preview(crop.width(),crop.height(),boxes,(SystemClock.elapsedRealtimeNanos()-start)/1e6,img.timestamp,start,mapped)
 main.removeCallbacksAndMessages(this);main.postAtTime({if(!stopped && processFrames && profile==Monitor.geometry){
 val service=Practice.service
 val mask=service?.mask()
 val clean=if(mask==null)f else {
 val out=IntArray(boxes.size);var n=0
 for(i in boxes.indices step 5){val x=boxes[i+1]+crop.left;val y=boxes[i+2]+crop.top
 if(x<mask.right && x+boxes[i+3]>mask.left && y<mask.bottom && y+boxes[i+4]>mask.top)continue
 boxes.copyInto(out,n,i,i+5);n+=5}
 f.copy(boxes=out.copyOf(n))}
 Monitor.frame=clean;service?.frame(clean)
 }},this,SystemClock.uptimeMillis())
 }}.onFailure{main.post{finish("Could not read the screen capture")}}},Handler(worker.looper))
 display=p.createVirtualDisplay("Practice capture",w,h,resources.configuration.densityDpi,DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,r.surface,null,null)
 Monitor.floatingSession=selected!=null
 Monitor.captureActive=true
 Monitor.status="Capture active"
 }.onFailure{finish("Capture failed: ${it.message}")};return START_NOT_STICKY}
 override fun onDestroy(){unregisterReceiver(screenLock);Monitor.floatingSession=false;Monitor.captureActive=false;Practice.service?.closeControl();stopped=true;main.removeCallbacksAndMessages(this);display?.release();projection?.stop()
 val old=reader;Handler(worker.looper).post{old?.close();worker.quitSafely()};Monitor.frame=null;Monitor.status=stopReason;stopForeground(STOP_FOREGROUND_REMOVE);super.onDestroy()}
}
