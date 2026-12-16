package lab.neuroplay;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/** Feed 12 Hz neuro-trainer analyze output through the phone's real association code. */
public final class Replay {
    private static final List<String> TAGS = List.of("", "Player", "Platform", "Enemy",
            "MovingPlatform", "FragilePlatform", "GoldPlatform", "SpringPlatform", "Coin", "Jetpack");

    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        int start = (int)Math.ceil(Double.parseDouble(args[1]) * 12);
        int end = (int)Math.floor(Double.parseDouble(args[2]) * 12);
        var frames = new HashMap<Integer,List<Integer>>();
        try (var lines = Files.lines(Path.of(args[0]))) {
            lines.skip(1).forEach(line -> {
                String[] c = line.split(",");
                int i = (int)Math.round(Double.parseDouble(c[0]) * 12);
                var raw = frames.computeIfAbsent(i, key -> new ArrayList<>());
                int tag = TAGS.indexOf(c[2]);
                if (tag < 1) throw new IllegalArgumentException(c[2]);
                raw.add(tag);
                for (int j=3; j<7; j++) raw.add(Integer.parseInt(c[j]));
            });
        }
        // Compile with a standalone JDK. Only runtime needs the APK's compiled Kotlin classes.
        var tracking = Class.forName("lab.neuroplay.TrackingKt");
        var shift = tracking.getMethod("cameraShift", List.class,List.class,int.class,int.class,double.class);
        var match = tracking.getMethod("takeEnemyMatch", List.class,List.class,int.class,int.class,int.class);
        var frameType = Class.forName("lab.neuroplay.TrackedFrame");
        var constructor = frameType.getConstructor(long.class, int[].class);
        var platforms = frameType.getMethod("getPlatforms");
        var enemies = frameType.getMethod("getEnemies");
        var players = frameType.getMethod("getPlayers");
        var player = Class.forName("lab.neuroplay.PlayerAssociation").getConstructor().newInstance();
        var select = player.getClass().getMethod("select", List.class,long.class,int.class,int.class);
        Object old = null;
        int lost = 0, scrollGaps = 0, longest = 0, consecutive = 0, unmatched = 0;
        for (int i=start; i<=end; i++) {
            int[] raw = frames.getOrDefault(i, List.of()).stream().mapToInt(Integer::intValue).toArray();
            long time=i * 1000000000L / 12;
            Object frame = constructor.newInstance(time,raw);
            if (select.invoke(player,players.invoke(frame),time, 720, 1363) == null) lost++;
            if (old != null) {
                Integer scroll = (Integer)shift.invoke(null,platforms.invoke(frame), platforms.invoke(old), 720, 1363, 1./12);
                if (scroll == null) {
                    scrollGaps++;
                    longest = Math.max(longest, ++consecutive);
                } else {
                    consecutive = 0;
                    var previous = new ArrayList<>((List<List<Integer>>)enemies.invoke(old));
                    for (var box: (List<List<Integer>>)enemies.invoke(frame)) {
                        if (match.invoke(null,box, previous, scroll, 720, 1363) == null) unmatched++;
                    }
                }
            }
            old = frame;
        }
        System.out.printf("%s: %d frames, %d lost player, %d scroll gaps (longest %d pairs), %d unmatched boxes%n",
                args[0], end-start+1, lost, scrollGaps, longest, unmatched);
    }
}
