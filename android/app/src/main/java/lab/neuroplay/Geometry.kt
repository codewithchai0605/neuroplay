package lab.neuroplay

import org.json.JSONObject
data class Geometry(val id:String,val captureWidth:Int,val captureHeight:Int,val left:Int,val top:Int,val width:Int,val height:Int,val verified:Boolean,val calibration:String) {
 // The model learned this feature from the simulator's input delay, in seconds.
 val policyLatencySeconds = if(calibration=="provisional-v1") 1f / 120f else runCatching {
     val physics = JSONObject(calibration)
     val hz = physics.getInt("hz")
     require(hz > 0)
     physics.getInt("latency_ticks").coerceAtLeast(0).toFloat() / hz
 }.getOrDefault(0.05f)
 companion object {
 val recording=Geometry("recordings-720-v1",720,1576,0,180,720,1363,false,"provisional-v1")
 fun read(text:String):Geometry {
 val j=JSONObject(text);val c=j.getJSONArray("capture");val v=j.getJSONArray("viewport")
 require(j.getInt("version")==1 && j.getInt("rotation")==0)
 val screen=j.optJSONArray("logical_display")?:j.optJSONArray("override_display")?:j.optJSONArray("physical_display")
 val w=c.getInt(0);val h=c.getInt(1);val x=v.getInt(0);val y=v.getInt(1);val vw=v.getInt(2);val vh=v.getInt(3)
 require(w in 64..8192 && h in 128..8192 && vw in 64..w && vh in 128..h && x in 0..w-vw && y in 0..h-vh)
 return Geometry(j.getString("id"),w,h,x,y,vw,vh,!j.getBoolean("provisional") && screen?.getInt(0)==w && screen.getInt(1)==h,j.optString("calibration","provisional-v1"))
 }
 }
}

internal fun android.content.Context.displayRotationDegrees() =
    getSystemService(android.hardware.display.DisplayManager::class.java)
        .getDisplay(android.view.Display.DEFAULT_DISPLAY).rotation * 90

internal fun android.content.Context.displayWindowManager(): android.view.WindowManager {
 val display = getSystemService(android.hardware.display.DisplayManager::class.java)
     .getDisplay(android.view.Display.DEFAULT_DISPLAY)
 val visual = createDisplayContext(display).createWindowContext(android.view.WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,null)
 return visual.getSystemService(android.view.WindowManager::class.java)
}
internal fun android.content.Context.displayBounds()=displayWindowManager().maximumWindowMetrics.bounds
