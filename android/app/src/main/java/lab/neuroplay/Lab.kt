package lab.neuroplay

import android.app.Activity
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import java.nio.ByteBuffer
import java.io.File

object Native {
 init { System.loadLibrary("neuro_android") }
 external fun version():Int
 external fun loadFor(data:String,profile:String,calibration:String):Int
 fun load(data:String)=loadFor(data,Monitor.geometry.id,Monitor.geometry.calibration)
 external fun decide(input:ByteBuffer):Int
 external fun decidePractice(input:ByteBuffer):Int
 external fun decideTracked(input:ByteBuffer,hints:ByteBuffer):Int
 external fun analyze(input:ByteBuffer,w:Int,h:Int,row:Int,pixel:Int,x:Int,y:Int,cw:Int,ch:Int,time:Long,output:ByteBuffer):Int
}
data class Preview(val w:Int,val h:Int,val boxes:IntArray,val ms:Double,val time:Long,val arrival:Long,val mapped:Boolean)
object Monitor {
 var geometry by mutableStateOf(Geometry.recording)
 var modelReady by mutableStateOf(false)
 var floatingSession by mutableStateOf(false)
 var captureActive by mutableStateOf(false)
 var accessibilityReady by mutableStateOf(false)
 var frame by mutableStateOf<Preview?>(null)
 var status by mutableStateOf("Capture stopped")
 var lastRun by mutableStateOf("")
}
class Lab:ComponentActivity(){
 private var requestedPackage:String?=null
 private var calibrationRequested=false
 private var launchAfterCapture by mutableStateOf<String?>(null)
 private var starting by mutableStateOf(false)
 private fun bundledPolicy()=assets.open("practice-policy.json").bufferedReader().use{it.readText()}
 private fun restoreActive(){
     val active=File(filesDir,"active")
     Monitor.modelReady=(active.isFile && runCatching{Native.load(android.util.AtomicFile(active).readFully().decodeToString())==1}.getOrDefault(false)) ||
         runCatching{Native.load(bundledPolicy())==1}.getOrDefault(false)
 }
 private fun persistPolicy(name:String, data:ByteArray){
     val file=android.util.AtomicFile(File(filesDir,name))
     val stream=file.startWrite()
     try {stream.write(data);file.finishWrite(stream)} catch(e:Exception){file.failWrite(stream);throw e}
 }
 private val notifications=registerForActivityResult(ActivityResultContracts.RequestPermission()){
     // Android can still show the capture indicator and the floating Stop control if declined.
     launchScreenConsent()
 }
 private val consent=registerForActivityResult(ActivityResultContracts.StartActivityForResult()){r->
 if(r.resultCode==Activity.RESULT_OK && r.data!=null) {
 launchAfterCapture=requestedPackage
 startForegroundService(Intent(this,Capture::class.java).putExtra("grant",r.data).putExtra("package",requestedPackage).putExtra("calibrate",calibrationRequested))
 }else {
     starting=false
     Monitor.status="Screen sharing was declined. Tap Start again when ready."
 }
 requestedPackage=null
 }
 private val picker=registerForActivityResult(ActivityResultContracts.OpenDocument()){uri->if(uri!=null) runCatching {
 val bytes=contentResolver.openInputStream(uri)!!.use{input->
 val out=java.io.ByteArrayOutputStream();val block=ByteArray(8192)
 while(true){val n=input.read(block);if(n<0)break;require(out.size()+n<=1_000_000);out.write(block,0,n)};out.toByteArray()}
 require(bytes.size<=1_000_000)
 val active=File(filesDir,"active")
 val previous=if(active.isFile) android.util.AtomicFile(active).readFully() else bundledPolicy().encodeToByteArray()
 require(Native.load(bytes.decodeToString())==1){"Model and profile must match"}
 persistPolicy("previous",previous);persistPolicy("active",bytes)
 Monitor.modelReady=true;Monitor.status="Model imported"
 }.onFailure{restoreActive();Monitor.status="Import failed: ${it.message}"}}
 private val geometryPicker=registerForActivityResult(ActivityResultContracts.OpenDocument()){uri->if(uri!=null)runCatching{
 val raw=contentResolver.openInputStream(uri)!!.bufferedReader().use{r->val buffer=CharArray(8193);val n=r.readBlock(buffer);require(n in 1..8192);String(buffer,0,n)}
 val geometry=Geometry.read(raw);Practice.service?.halt("Profile changed");stopService(Intent(this,Capture::class.java));Monitor.geometry=geometry
 getPreferences(MODE_PRIVATE).edit().putString("profile",raw).apply();Monitor.modelReady=false;Monitor.status="Device profile imported"
 }.onFailure{Monitor.status="Invalid device profile"}}
 private fun java.io.Reader.readBlock(out:CharArray):Int{var n=0;while(n<out.size){val k=read(out,n,out.size-n);if(k<0)break;n+=k};return n}
 private fun latestTrial()=filesDir.listFiles()?.filter{it.name.startsWith("trial-") && it.extension=="csv"}?.maxByOrNull{it.name}
 private val saveProfile=registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")){uri->
     if(uri!=null) runCatching {
         val json=requireNotNull(getSharedPreferences("practice-controls",MODE_PRIVATE).getString("last-profile",null))
         requireNotNull(contentResolver.openOutputStream(uri,"wt")).bufferedWriter().use{it.write(json)}
         Monitor.status="Measured viewport exported"
     }.onFailure{Monitor.status="Could not export the measured viewport"}
 }
 private val saveTrial=registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")){uri->
     if(uri!=null) runCatching {
         val trial=requireNotNull(latestTrial())
         requireNotNull(contentResolver.openOutputStream(uri,"wt")).use{out->trial.inputStream().use{it.copyTo(out)}}
         Monitor.status="Calibration samples exported"
     }.onFailure{Monitor.status="Could not export calibration samples"}
 }
 private fun requestCapture(pkg:String?, calibrate:Boolean=false) {
 requestedPackage=pkg
 calibrationRequested=calibrate
 starting=true
 Monitor.status="Waiting for screen sharing"
 if(android.os.Build.VERSION.SDK_INT>=33 &&
     checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)!=android.content.pm.PackageManager.PERMISSION_GRANTED &&
     !getPreferences(MODE_PRIVATE).getBoolean("askedNotifications",false)){
     getPreferences(MODE_PRIVATE).edit().putBoolean("askedNotifications",true).apply()
     notifications.launch(android.Manifest.permission.POST_NOTIFICATIONS)
 } else launchScreenConsent()
 }
 private fun launchScreenConsent() {
 val manager=getSystemService(MediaProjectionManager::class.java)
 consent.launch(if(android.os.Build.VERSION.SDK_INT>=34)manager.createScreenCaptureIntent(android.media.projection.MediaProjectionConfig.createConfigForDefaultDisplay()) else manager.createScreenCaptureIntent())
 }
 override fun onSaveInstanceState(out:Bundle){super.onSaveInstanceState(out);out.putString("pendingPackage",requestedPackage);out.putString("launchPackage",launchAfterCapture);out.putBoolean("calibrate",calibrationRequested)}
 override fun onCreate(savedInstanceState:Bundle?){super.onCreate(savedInstanceState)
 Monitor.lastRun=getSharedPreferences("run-summary",MODE_PRIVATE).getString("last","").orEmpty()
 requestedPackage=savedInstanceState?.getString("pendingPackage")
 calibrationRequested=savedInstanceState?.getBoolean("calibrate")?:false
 launchAfterCapture=savedInstanceState?.getString("launchPackage")
 starting=requestedPackage!=null || launchAfterCapture!=null
 if(Monitor.frame==null && !Monitor.floatingSession){
 getPreferences(MODE_PRIVATE).getString("profile",null)?.let{raw->runCatching{Monitor.geometry=Geometry.read(raw)}}
 restoreActive()
 }
 val games=packageManager.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER),0)
 .map{it.loadLabel(packageManager).toString() to it.activityInfo.packageName}
 .filter{it.second!=packageName && !it.second.startsWith("com.android.") && !it.second.startsWith("com.google.android.")}
 .distinctBy{it.second}.sortedBy{it.first.lowercase()}
 setContent{ MaterialTheme { Column(Modifier.fillMaxSize().systemBarsPadding().verticalScroll(rememberScrollState()).padding(16.dp),verticalArrangement=Arrangement.spacedBy(8.dp)){
 Text("NeuroPlay",style=MaterialTheme.typography.headlineMedium)
 var pkg by remember { mutableStateOf(getPreferences(MODE_PRIVATE).getString("package","")?:"") }
 var allowed by rememberSaveable(pkg) { mutableStateOf(false) }
 var choosing by remember { mutableStateOf(false) }
 var advanced by remember { mutableStateOf(false) }
 LaunchedEffect(Monitor.captureActive, Monitor.status, launchAfterCapture) {
     if (Monitor.captureActive) {
         starting=false
         val target=launchAfterCapture
         launchAfterCapture=null
         if (Monitor.floatingSession && target!=null) {
             runCatching {
                 val launch=requireNotNull(packageManager.getLaunchIntentForPackage(target))
                 startActivity(launch)
             }.onFailure { Monitor.status="Open the selected game manually, then enter offline practice." }
         }
     } else if (Monitor.status!="Waiting for screen sharing") {
         starting=false
         launchAfterCapture=null
     }
 }
 Text("The model watches the player and platforms, then chooses left, right or no press. It runs on your phone.")
 if(!Monitor.modelReady) Text("Open Lab settings and import a compatible model.")
 Box {
 OutlinedButton(enabled=!starting && !Monitor.captureActive,onClick={choosing=true}){Text(games.find{it.second==pkg}?.first?:"Choose practice game")}
 DropdownMenu(expanded=choosing,onDismissRequest={choosing=false}){games.forEach{(name,id)->DropdownMenuItem(text={Text("$name ($id)")},onClick={pkg=id;getPreferences(MODE_PRIVATE).edit().putString("package",id).apply();choosing=false})}}
 }
 if(!Monitor.accessibilityReady) {
     Text("Enable NeuroPlay in Accessibility so it can press the game controls.")
     OutlinedButton(onClick={startActivity(Intent(android.provider.Settings.ACTION_ACCESSIBILITY_SETTINGS))}){Text("Open Accessibility settings")}
 }
 Row{Checkbox(allowed,{allowed=it},enabled=!starting && !Monitor.captureActive);Text("I have permission to automate this offline practice session.")}
 if(Monitor.captureActive) {
     Button(onClick={Practice.service?.halt("Stopped");stopService(Intent(this@Lab,Capture::class.java))}){Text("Stop session")}
 } else {
     Button(enabled=!starting && allowed && games.any{it.second==pkg} && Monitor.modelReady && Monitor.accessibilityReady,onClick={requestCapture(pkg)}){
         Text(if(starting)"Starting…" else "Start and open game")
     }
 }
 Text("Approve screen sharing, then enter the practice round. On first use, tap ⚙ to mark the play area and controls. Tap ▶ to play or Ⅱ to pause. Hold the button to stop.")
 Text(Monitor.status)
 if(!Monitor.floatingSession && Monitor.lastRun.isNotEmpty()) Text(Monitor.lastRun)
 TextButton(onClick={advanced=!advanced}){Text(if(advanced)"Hide lab settings" else "Lab settings")}
 if(advanced && !Monitor.floatingSession){
 Text("Touch calibration measures left and right presses for up to two minutes and saves positions and timing locally. Keep the phone still. In the practice round, tap ◎ to begin.")
 OutlinedButton(enabled=!starting && !Monitor.captureActive && allowed && games.any{it.second==pkg} && Monitor.accessibilityReady,onClick={requestCapture(pkg,true)}){Text("Open game for touch calibration")}
 TextButton(enabled=!Monitor.captureActive && latestTrial()!=null,onClick={saveTrial.launch("neuroplay-controls.csv")}){Text("Save latest calibration CSV")}
 TextButton(onClick={getSharedPreferences("practice-controls",MODE_PRIVATE).edit().clear().apply();Monitor.status="Control positions cleared"}){Text("Reset saved touch positions")}
 Text("${Monitor.geometry.id} • ${Monitor.geometry.width} × ${Monitor.geometry.height}")
 TextButton(onClick={geometryPicker.launch(arrayOf("application/json","text/plain"))}){Text("Import measured device profile")}
 TextButton(enabled=getSharedPreferences("practice-controls",MODE_PRIVATE).contains("last-profile"),onClick={saveProfile.launch("device.local.json")}){Text("Save last measured device profile")}
 Text("Capture processes the selected screen locally. Only detected shapes appear here.")
 Row{Button(enabled=!Monitor.captureActive && !starting,onClick={requestCapture(null)}){Text("Capture preview")};TextButton(onClick={Practice.service?.halt("Stopped");stopService(Intent(this@Lab,Capture::class.java))}){Text("Stop")}}
 Row{TextButton(enabled=!Monitor.captureActive,onClick={picker.launch(arrayOf("application/json","application/octet-stream","text/plain"))}){Text("Import model")}
 TextButton(enabled=!Monitor.captureActive && File(filesDir,"previous").isFile,onClick={runCatching{
     val bytes=android.util.AtomicFile(File(filesDir,"previous")).readFully()
     require(Native.load(bytes.decodeToString())==1);persistPolicy("active",bytes)
     Monitor.modelReady=true;Monitor.status="Previous model restored"
 }.onFailure{restoreActive();Monitor.status="Could not restore the previous model for this profile"}}){Text("Roll back")}}
 if(File(filesDir,"active").isFile) {
     TextButton(enabled=!Monitor.captureActive && !starting,onClick={
         runCatching {
             require(Native.load(bundledPolicy())==1)
             val active=android.util.AtomicFile(File(filesDir,"active"))
             persistPolicy("previous",active.readFully())
             active.delete()
             check(!File(filesDir,"active").exists())
             Monitor.modelReady=true
             Monitor.status="Bundled model selected. Roll back to restore your imported model."
         }.onFailure{restoreActive();Monitor.status="Could not select the bundled model for this profile"}
     }){Text("Use bundled model")}
 }
 var points by remember { mutableStateOf("") }
 var continuous by remember { mutableStateOf(false) }
 OutlinedTextField(pkg,{pkg=it},label={Text("Permitted practice package")},singleLine=true)
 OutlinedTextField(points,{points=it},label={Text("Physical touch pixels: left X, right X, Y")},singleLine=true)
 Row{Checkbox(allowed,{allowed=it});Text("I verified offline practice permission, full-screen capture and the touch positions.")}
 Row{Checkbox(continuous,{continuous=it});Text("Test paired continued strokes (up to 100 ms)")}
 TextButton(onClick={startActivity(Intent(android.provider.Settings.ACTION_ACCESSIBILITY_SETTINGS))}){Text("Enable practice accessibility service")}
 Row{Button(enabled=allowed,onClick={Practice.service?.arm(pkg,false,points,continuous)?:run{Monitor.status="Enable accessibility first"}}){Text("Arm policy")}
 TextButton(enabled=allowed,onClick={Practice.service?.arm(pkg,true,points,false)?:run{Monitor.status="Enable accessibility first"}}){Text("Run local calibration")}}
 Text(Monitor.status)
 Monitor.frame?.let{f->Text("${f.w} × ${f.h} • %.1f ms".format(f.ms));Canvas(Modifier.fillMaxWidth().height(320.dp)){val s=minOf(size.width/f.w,size.height/f.h);for(i in f.boxes.indices step 5){val color=when(f.boxes[i]){1->Color.Green;2->Color.Blue;3->Color.Red;4->Color.Cyan;5->Color.Magenta;6,8->Color.Yellow;7,9->Color(0xffff8800);else->Color.DarkGray};drawRect(color,Offset(f.boxes[i+1]*s,f.boxes[i+2]*s),Size(f.boxes[i+3]*s,f.boxes[i+4]*s),style=Stroke(2f))}}}
 }
 }}}}
}
