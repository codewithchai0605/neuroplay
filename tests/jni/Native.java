package lab.neuroplay;

import java.nio.*;
import java.nio.file.*;

/** Host-side JVM integration check for the Android JNI entry points. */
public final class Native {
    native int version();
    native int loadFor(String artifact, String profile, String calibration);
    native int decide(ByteBuffer input);
    native int decideTracked(ByteBuffer input, ByteBuffer hints);
    native int decidePractice(ByteBuffer input);
    native int analyze(ByteBuffer pixels, int width, int height, int row, int pixel,
                       int x, int y, int w, int h, long time, ByteBuffer boxes);
    static void check(boolean ok) { if (!ok) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        System.load(Path.of(args[0]).toAbsolutePath().toString());
        Native engine = new Native();
        check(engine.version() == 2);
        String payload = Files.readString(Path.of(args[1]));
        check(engine.loadFor(payload, "recordings-720-v1", "provisional-v1") == 1);
        check(engine.loadFor(payload, "unrelated", "provisional-v1") == 0);
        ByteBuffer state = ByteBuffer.allocateDirect(184).order(ByteOrder.nativeOrder());
        int a = engine.decide(state);
        check(a >= 0 && a < 3);
        check(engine.decidePractice(state) == a);
        // Descending toward the only reachable platform, to the right.
        float[] sample = {0.4f,0.5f,0f,0.2f,0.06f,0.04f,0f,0f,0.17f,0.15f,0.2f,1f};
        for (int i=0;i<sample.length;i++) state.putFloat(i*4,sample[i]);
        check(engine.decidePractice(state) == 2);
        ByteBuffer hints = ByteBuffer.allocateDirect(48).order(ByteOrder.nativeOrder());
        check(engine.decideTracked(state, hints) == 2);
        hints.putInt(0,4).putFloat(4,0.12f);
        check(engine.decideTracked(state,hints) >= 0);
        hints.putFloat(4,Float.NaN);
        check(engine.decideTracked(state,hints) == -1);
        check(engine.decideTracked(state,ByteBuffer.allocateDirect(47)) == -1);
        state.putFloat(0, Float.NaN);
        check(engine.decide(state) == -1);
        ByteBuffer pixels = ByteBuffer.allocateDirect(40000);
        ByteBuffer boxes = ByteBuffer.allocateDirect(120);
        check(engine.analyze(pixels,100,100,400,4,0,10,100,80,1,boxes) >= 0);
        check(engine.analyze(pixels,100,100,410,4,0,10,100,80,1,boxes) == -1);
        System.out.println("JNI version, export parity probes, actions and frame bounds passed.");
    }
}
