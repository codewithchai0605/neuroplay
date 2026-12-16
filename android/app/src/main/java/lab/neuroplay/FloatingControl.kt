package lab.neuroplay

import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.os.SystemClock
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import org.json.JSONObject

/** Owned by the enabled accessibility service, only while a foreground capture is active. */
class FloatingControl(private val service: Practice, private val pkg: String, private val calibrate:Boolean) {
    private val wm = service.getSystemService(WindowManager::class.java)
    private val prefs = service.getSharedPreferences("practice-controls", Context.MODE_PRIVATE)
    private val bounds get() = service.displayBounds()
    private val key get() = "$pkg/${bounds.width()}x${bounds.height()}"
    private var button: Button? = null
    private var guide: TextView? = null
    private var points = ""
    private var configured = false
    private var waitUntil = 0L
    private fun message(text: String) = Toast.makeText(service, text, Toast.LENGTH_SHORT).show()
    fun showPauseReason(reason: String) = message(reason)

    private fun layout(w: Int, h: Int) = WindowManager.LayoutParams(
        w, h, WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
        PixelFormat.TRANSLUCENT
    ).apply { gravity = Gravity.TOP or Gravity.RIGHT }

    fun show() {
        val saved = prefs.getString(key, null)
        if (saved != null) runCatching { applySetup(JSONObject(saved)) }
        val size = (48 * service.resources.displayMetrics.density).toInt()
        val icon = Button(service).apply {
            minWidth = 0; minHeight = 0
            setPadding(0, 0, 0, 0)
            textSize = 20f
            var pauseOnDown=false
            setOnTouchListener { _,e -> if(e.action==MotionEvent.ACTION_DOWN) pauseOnDown=service.isArmed; false }
            setOnClickListener {
                if (pauseOnDown || service.isArmed) {
                    service.halt("Paused")
                } else if (!service.foregroundIs(pkg)) {
                    message("Open the selected practice game first.")
                } else if (!configured) {
                    beginSetup()
                } else if (SystemClock.uptimeMillis() >= waitUntil) {
                    service.arm(pkg, calibrate, points, false)
                    if (!service.isArmed) message(Monitor.status)
                }
                refresh()
            }
            setOnLongClickListener {
                service.halt("Stopped")
                service.stopService(Intent(service, Capture::class.java))
                true
            }
        }
        val params = layout(size, size)
        wm.addView(icon, params)
        button = icon
        refresh()
    }

    fun refresh() {
        button?.let {
            val text = if (service.waitingForTracking) "…" else if (service.isArmed) "Ⅱ" else if (!configured) "⚙" else if (calibrate) "◎" else "▶"
            if (it.text.toString() != text) it.text = text
            it.contentDescription = if (service.isArmed) "Pause" else if (!configured) "Set up game controls" else if (calibrate) "Start touch calibration" else "Play policy"
        }
    }

    fun screenMask(): Rect? {
        val v = button ?: return null
        if (!v.isShown || v.width == 0) return null
        val xy = IntArray(2)
        v.getLocationOnScreen(xy)
        return Rect(xy[0], xy[1], xy[0] + v.width, xy[1] + v.height)
    }

    private fun beginSetup() {
        if (guide != null) return
        val hints = listOf("Tap the top-left corner of the playable area",
            "Tap the bottom-right corner of the playable area",
            "Tap the left movement control", "Tap the right movement control")
        val taps = mutableListOf<Pair<Int,Int>>()
        val panel = TextView(service).apply {
            text = hints.first()
            setTextColor(Color.WHITE)
            setShadowLayer(4f, 1f, 1f, Color.BLACK)
            gravity = Gravity.CENTER
            textSize = 18f
            setBackgroundColor(0x33000000)
        }
        panel.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_UP) {
                if (event.eventTime-event.downTime>=700) {closeGuide();message("Setup cancelled");return@setOnTouchListener true}
                if (!service.foregroundIs(pkg)) {
                    closeGuide(); message("Game changed. Setup cancelled.")
                } else {
                    taps += event.rawX.toInt() to event.rawY.toInt()
                    if (taps.size < hints.size) panel.text = hints[taps.size] else {
                        closeGuide()
                        runCatching {
                            val (a,b,l,r) = taps
                            val w = bounds.width(); val h = bounds.height()
                            require(a.first >= 0 && a.second >= 0 && b.first < w && b.second < h &&
                                b.first - a.first >= 64 && b.second - a.second >= 128 && l.first < r.first &&
                                listOf(l,r).all { it.first in a.first..b.first && it.second in a.second..b.second })
                            val record = JSONObject().put("version",1).put("w",w).put("h",h).put("x",a.first).put("y",a.second)
                                .put("display_rotation",service.displayRotationDegrees()).put("dpi",service.resources.configuration.densityDpi)
                                .put("width",b.first-a.first+1).put("height",b.second-a.second+1)
                                .put("points","${l.first},${r.first},${l.second},${r.second}")
                            applySetup(record)
                            prefs.edit().putString(key,record.toString()).apply()
                            message(if(calibrate) "Controls saved. Tap ◎ to start calibration." else "Controls saved. Tap Play when ready.")
                        }.onFailure { message("Invalid corners or controls. Tap setup to try again.") }
                        refresh()
                    }
                }
            }
            true
        }
        button?.visibility = View.INVISIBLE
        guide = panel
        wm.addView(panel,layout(-1,-1))
    }

    private fun applySetup(data: JSONObject) {
        require(data.getInt("w")==bounds.width() && data.getInt("h")==bounds.height())
        require(data.optInt("version",1)==1 && data.optInt("display_rotation",0)==service.displayRotationDegrees())
        val density=service.resources.configuration.densityDpi
        require(data.optInt("dpi",density)==density)
        val g = Monitor.geometry.copy(captureWidth=bounds.width(),captureHeight=bounds.height(),
            left=data.getInt("x"),top=data.getInt("y"),width=data.getInt("width"),height=data.getInt("height"),verified=true)
        require(g.width in 64..g.captureWidth && g.height in 128..g.captureHeight &&
            g.left in 0..g.captureWidth-g.width && g.top in 0..g.captureHeight-g.height)
        points=data.getString("points")
        Monitor.geometry=g
        Monitor.frame=null
        configured=true
        waitUntil=SystemClock.uptimeMillis()+250
        val size=org.json.JSONArray(listOf(g.captureWidth,g.captureHeight))
        val profile=JSONObject().put("version",1).put("id",g.id).put("calibration",g.calibration)
            .put("capture",size).put("logical_display",size).put("physical_display",JSONObject.NULL)
            .put("override_display",JSONObject.NULL).put("density_dpi",density)
            .put("viewport",org.json.JSONArray(listOf(g.left,g.top,g.width,g.height)))
            .put("rotation",0).put("display_rotation",service.displayRotationDegrees())
            .put("orientation",if(g.captureHeight>=g.captureWidth)"portrait" else "landscape").put("provisional",false)
        prefs.edit().putString("last-profile",profile.toString(2)).apply()
    }
    private fun closeGuide() {
        guide?.let { wm.removeViewImmediate(it) }
        guide=null
        button?.visibility=View.VISIBLE
    }
    fun close() {
        closeGuide()
        button?.let { wm.removeViewImmediate(it) }
        button=null
    }
}
