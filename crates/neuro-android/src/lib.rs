use jni::{
    objects::{JByteBuffer, JObject, JString},
    sys::{jint, jlong},
    JNIEnv,
};
use neuro_ml::Net;
use neuro_vision::{Frame, Segmenter};
use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Mutex,
};
thread_local! {static VISION:RefCell<Segmenter>=RefCell::new(Segmenter::default());}
struct Policy {
    net: Net,
    guide_viewport: Option<[u32; 4]>,
}
static POLICY: Mutex<Option<Policy>> = Mutex::new(None);
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_version(_: JNIEnv, _: JObject) -> jint {
    2
}
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_loadFor(
    mut env: JNIEnv,
    _: JObject,
    data: JString,
    profile: JString,
    calibration: JString,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        let s: String = env.get_string(&data).ok()?.into();
        let p: String = env.get_string(&profile).ok()?.into();
        let c: String = env.get_string(&calibration).ok()?.into();
        let n = neuro_ml::import_calibrated(&s, &p, &c)?;
        let reference = neuro_core::Profile::recording();
        *POLICY.lock().ok()? = Some(Policy {
            net: n,
            guide_viewport: (p == reference.id && c == "provisional-v1")
                .then_some(reference.viewport),
        });
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_decide(
    env: JNIEnv,
    _: JObject,
    input: JByteBuffer,
) -> jint {
    decide(env, input, false, None)
}
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_decidePractice(
    env: JNIEnv,
    _: JObject,
    input: JByteBuffer,
) -> jint {
    decide(env, input, true, None)
}
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_decideTracked(
    env: JNIEnv,
    _: JObject,
    input: JByteBuffer,
    hints: JByteBuffer,
) -> jint {
    decide(env, input, true, Some(hints))
}
fn decide(env: JNIEnv, input: JByteBuffer, assist: bool, hints: Option<JByteBuffer>) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        if env.get_direct_buffer_capacity(&input).ok()? != 184 {
            return None;
        }
        let ptr = env.get_direct_buffer_address(&input).ok()?;
        let bytes = unsafe { std::slice::from_raw_parts(ptr, 184) };
        let mut x = [0.; 46];
        for (v, b) in x.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *v = f32::from_ne_bytes(*b);
            if !v.is_finite() || v.abs() > 2. {
                return None;
            }
        }
        use neuro_simulator::{Tile, TileHint};
        let mut tiles = [TileHint::default(); 6];
        if let Some(hints) = hints {
            if env.get_direct_buffer_capacity(&hints).ok()? != 48 {
                return None;
            }
            let ptr = env.get_direct_buffer_address(&hints).ok()?;
            let data = unsafe { std::slice::from_raw_parts(ptr, 48) };
            for (tile, pair) in tiles.iter_mut().zip(data.as_chunks::<8>().0.iter()) {
                tile.tile = match i32::from_ne_bytes(pair[..4].try_into().ok()?) {
                    0 | 2 => Tile::Plain,
                    4 => Tile::Moving,
                    5 => Tile::Fragile,
                    6 => Tile::Gold,
                    7 => Tile::Spring,
                    8 => Tile::Coin,
                    9 => Tile::Jetpack,
                    _ => return None,
                };
                tile.velocity = f32::from_ne_bytes(pair[4..].try_into().ok()?);
                if !(-1.0..=1.0).contains(&tile.velocity) {
                    return None;
                }
            }
        }
        let guard = POLICY.lock().ok()?;
        let policy = guard.as_ref()?;
        let proposal = policy.net.action(&x);
        let action = match policy.guide_viewport.filter(|_| assist) {
            Some([_, _, width, height]) => neuro_simulator::guided_with_tiles(
                &x,
                proposal,
                &neuro_simulator::Physics::default(),
                width as f32,
                height as f32,
                &tiles,
            ),
            None => proposal,
        };
        Some(action as jint)
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "system" fn Java_lab_neuroplay_Native_analyze(
    env: JNIEnv,
    _: JObject,
    input: JByteBuffer,
    w: jint,
    h: jint,
    row: jint,
    pixel: jint,
    x: jint,
    y: jint,
    cw: jint,
    ch: jint,
    _time: jlong,
    output: JByteBuffer,
) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        if [w, h, row, pixel, cw, ch].iter().any(|&i| i <= 0) || x < 0 || y < 0 {
            return None;
        }
        let ptr = env.get_direct_buffer_address(&input).ok()?;
        let len = env.get_direct_buffer_capacity(&input).ok()?;
        let dst = env.get_direct_buffer_address(&output).ok()?;
        let cap = env.get_direct_buffer_capacity(&output).ok()?;
        if len > 256 * 1024 * 1024 || cap > 8192 {
            return None;
        }
        VISION.with(|v| {
            let mut v = v.borrow_mut();
            let boxes = v.process(Frame {
                bytes: unsafe { std::slice::from_raw_parts(ptr, len) },
                width: w as usize,
                height: h as usize,
                row: row as usize,
                pixel: pixel as usize,
                crop: [x as usize, y as usize, cw as usize, ch as usize],
            })?;
            let count = boxes.len().min(cap / 20);
            for (i, b) in boxes[..count].iter().enumerate() {
                let [x, y, w, h] = b.rect;
                for (j, value) in [b.kind.tag() as usize, x, y, w, h].iter().enumerate() {
                    unsafe {
                        std::ptr::write_unaligned(
                            dst.add(i * 20 + j * 4).cast::<i32>(),
                            *value as i32,
                        )
                    }
                }
            }
            Some(count as i32)
        })
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}
