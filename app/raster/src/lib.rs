//! Differentiable rasterizer for projected 3D Gaussians on the CPU (no dependencies).
//!
//! Same image formation as gsplat's CUDA kernel: front to back, `alpha = min(0.999, opacity *
//! exp(-sigma))`, contributions under 1/255 skipped, a pixel ends once its transmittance would drop
//! to 1e-4. Projection, spherical harmonics and the optimizer stay in PyTorch (lib/loom_raster.py).
//!
//! The image is cut into 16 x 16 tiles shared out over threads. Gradients are collected per tile
//! and added up in tile order, so results do not depend on the number of threads.
use std::sync::atomic::{AtomicUsize, Ordering};

pub mod ssim;

const TILE: usize = 16;
const MIN_ALPHA: f32 = 1.0 / 255.0;
const MAX_ALPHA: f32 = 0.999;
const MIN_T: f32 = 1e-4;

type Row = [f32; TILE];
const ZERO: Row = [0.0; TILE];

/// Projected Gaussians: `means` n x 2 (pixels), `conics` n x 3 (inverse covariance xx, xy, yy),
/// `colors` n x C, `radii` n x 2 (pixels, <= 0 = not drawn), `order` = indices front to back.
#[derive(Clone, Copy)]
pub struct Scene<'a> {
    pub width: usize,
    pub height: usize,
    pub means: &'a [f32],
    pub conics: &'a [f32],
    pub colors: &'a [f32],
    pub opacities: &'a [f32],
    pub radii: &'a [i32],
    pub order: &'a [i64],
}

/// Gradients of the loss with respect to the Scene's fields, same layout.
pub struct Grads<'a> {
    pub means: &'a mut [f32],
    pub conics: &'a mut [f32],
    pub colors: &'a mut [f32],
    pub opacities: &'a mut [f32],
}

/// Pixels `[lo, hi)` a Gaussian covers along one axis: those whose centre is within the radius.
fn span(mean: f32, radius: i32, size: usize) -> (usize, usize) {
    let r = radius as f32;
    let lo = (mean - r).floor().clamp(0.0, size as f32) as usize;
    let hi = (mean + r).ceil().clamp(0.0, size as f32) as usize;
    (lo, hi)
}

/// Gaussians per tile, front to back: `ids[start[t]..start[t + 1]]`.
struct Bins {
    start: Vec<usize>,
    ids: Vec<u32>,
    across: usize,
}

fn bin(s: &Scene) -> Bins {
    let (across, down) = (s.width.div_ceil(TILE), s.height.div_ceil(TILE));
    let tiles = |g: usize| {
        let (x0, x1) = span(s.means[2 * g], s.radii[2 * g], s.width);
        let (y0, y1) = span(s.means[2 * g + 1], s.radii[2 * g + 1], s.height);
        let drawn = s.radii[2 * g] > 0 && s.radii[2 * g + 1] > 0 && x0 < x1 && y0 < y1;
        drawn.then(|| (x0 / TILE..(x1 - 1) / TILE + 1, y0 / TILE..(y1 - 1) / TILE + 1))
    };
    let mut start = vec![0usize; across * down + 1];
    for &g in s.order {
        if let Some((xs, ys)) = tiles(g as usize) {
            for y in ys {
                for x in xs.clone() {
                    start[y * across + x + 1] += 1;
                }
            }
        }
    }
    for t in 0..across * down {
        start[t + 1] += start[t];
    }
    let mut at = start.clone();
    let mut ids = vec![0u32; start[across * down]];
    for &g in s.order {
        if let Some((xs, ys)) = tiles(g as usize) {
            for y in ys {
                for x in xs.clone() {
                    let t = y * across + x;
                    ids[at[t]] = g as u32;
                    at[t] += 1;
                }
            }
        }
    }
    Bins { start, ids, across }
}

/// e^x for x <= 0, within 2e-7 relative (x under -80 gives about 0).
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = if x > -80.0 { x } else { -80.0 };
    let shifted = x * std::f32::consts::LOG2_E + 12582912.0; // 1.5 * 2^23: rounds to an integer
    let k = shifted - 12582912.0;
    let r = x - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.666_666_6e-1 + r * (4.166_664_6e-2 + r * (8.333_050e-3 + r * 1.394_e-3)))));
    let two_k = f32::from_bits(shifted.to_bits().wrapping_sub(12582912f32.to_bits()).wrapping_add(127) << 23);
    p * two_k
}

/// Per-tile working memory, reused by a thread.
struct Tile<const C: usize> {
    color: [[Row; TILE]; C],
    t: [Row; TILE],
    /// 1 while the pixel still takes contributions, else 0
    open: [Row; TILE],
    /// per drawn row of each Gaussian (backward only): falloff exp(-sigma), alpha, T in front
    rows: Vec<[Row; 3]>,
}

impl<const C: usize> Tile<C> {
    fn new() -> Self {
        Tile { color: [[ZERO; TILE]; C], t: [ZERO; TILE], open: [ZERO; TILE], rows: Vec::new() }
    }
}

/// Where a Gaussian meets a tile, in tile pixels.
struct Hit {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

#[inline(always)]
fn hit(s: &Scene, g: usize, tx: usize, ty: usize) -> Hit {
    let (x0, x1) = span(s.means[2 * g], s.radii[2 * g], s.width);
    let (y0, y1) = span(s.means[2 * g + 1], s.radii[2 * g + 1], s.height);
    Hit { x0: x0.max(tx) - tx, x1: x1.min(tx + TILE) - tx, y0: y0.max(ty) - ty, y1: y1.min(ty + TILE) - ty }
}

/// Draw one tile. `KEEP` stores what the backward pass needs.
#[inline(always)]
fn draw<const C: usize, const KEEP: bool>(s: &Scene, ids: &[u32], tx: usize, ty: usize, w: &mut Tile<C>) {
    w.color = [[ZERO; TILE]; C];
    w.t = [[1.0; TILE]; TILE];
    w.open = [[1.0; TILE]; TILE];
    w.rows.clear();
    for &g in ids {
        let g = g as usize;
        let h = hit(s, g, tx, ty);
        let (mx, my) = (s.means[2 * g], s.means[2 * g + 1]);
        let [a, b, c] = [s.conics[3 * g], s.conics[3 * g + 1], s.conics[3 * g + 2]];
        let op = s.opacities[g];
        // columns outside the Gaussian's box take no part
        let mut inside = ZERO;
        inside[h.x0..h.x1].fill(1.0);
        for y in h.y0..h.y1 {
            let dy = my - ((ty + y) as f32 + 0.5);
            let (mut fall, mut al, mut front) = (ZERO, ZERO, ZERO);
            let (t, open) = (&mut w.t[y], &mut w.open[y]);
            for x in 0..TILE {
                let dx = mx - ((tx + x) as f32 + 0.5);
                let sigma = 0.5 * (a * dx * dx + c * dy * dy) + b * dx * dy;
                let e = exp_neg(-sigma);
                let raw = op * e;
                let alpha = if raw < MAX_ALPHA { raw } else { MAX_ALPHA };
                let take = if (alpha >= MIN_ALPHA) & (sigma >= 0.0) { open[x] * inside[x] } else { 0.0 };
                let next = t[x] * (1.0 - alpha * take);
                // this contribution would finish the pixel: it is left out, and so is all behind it
                let ends = (take > 0.0) & (next <= MIN_T);
                open[x] = if ends { 0.0 } else { open[x] };
                let alpha = if ends { 0.0 } else { alpha * take };
                fall[x] = e;
                al[x] = alpha;
                front[x] = t[x];
                t[x] *= 1.0 - alpha;
            }
            for k in 0..C {
                let col = s.colors[C * g + k];
                let out = &mut w.color[k][y];
                for x in 0..TILE {
                    out[x] += col * al[x] * front[x];
                }
            }
            if KEEP {
                w.rows.push([fall, al, front]);
            }
        }
    }
}

/// Gradient record per Gaussian in a tile: means 2, conics 3, opacity 1, colors C.
const FIXED: usize = 6;

#[inline(always)]
fn back<const C: usize>(s: &Scene, ids: &[u32], tx: usize, ty: usize, w: &mut Tile<C>, v_color: &[f32], v_alpha: &[f32], out: &mut Vec<f32>) {
    draw::<C, true>(s, ids, tx, ty, w);
    let (tw, th) = (TILE.min(s.width - tx), TILE.min(s.height - ty));
    let mut vc = [[ZERO; TILE]; C];
    let mut va = [ZERO; TILE];
    for y in 0..th {
        for x in 0..tw {
            let p = (ty + y) * s.width + tx + x;
            va[y][x] = v_alpha[p];
            for k in 0..C {
                vc[k][y][x] = v_color[p * C + k];
            }
        }
    }
    // what lies behind the current Gaussian: its colour and how much light it lets through
    let mut behind = [[ZERO; TILE]; C];
    let mut through = [[1.0f32; TILE]; TILE];
    out.clear();
    out.resize(ids.len() * (FIXED + C), 0.0);
    let mut row = w.rows.len();
    for (i, &g) in ids.iter().enumerate().rev() {
        let g = g as usize;
        let h = hit(s, g, tx, ty);
        let (mx, my) = (s.means[2 * g], s.means[2 * g + 1]);
        let [a, b, c] = [s.conics[3 * g], s.conics[3 * g + 1], s.conics[3 * g + 2]];
        let op = s.opacities[g];
        let col: [f32; C] = std::array::from_fn(|k| s.colors[C * g + k]);
        let rec = &mut out[i * (FIXED + C)..(i + 1) * (FIXED + C)];
        for y in (h.y0..h.y1).rev() {
            row -= 1;
            let [fall, al, front] = &w.rows[row];
            let dy = my - ((ty + y) as f32 + 0.5);
            let mut d_alpha = ZERO;
            for x in 0..TILE {
                d_alpha[x] = front[x] * through[y][x] * va[y][x];
            }
            for k in 0..C {
                let mut dc = ZERO;
                let (bh, v) = (&mut behind[k][y], &vc[k][y]);
                for x in 0..TILE {
                    d_alpha[x] += front[x] * (col[k] - bh[x]) * v[x];
                    dc[x] = al[x] * front[x] * v[x];
                    bh[x] = col[k] * al[x] + (1.0 - al[x]) * bh[x];
                }
                rec[FIXED + k] += sum(&dc);
            }
            let (mut gx, mut gy, mut ga, mut gb, mut gc, mut go) = (ZERO, ZERO, ZERO, ZERO, ZERO, ZERO);
            for x in 0..TILE {
                let dx = mx - ((tx + x) as f32 + 0.5);
                // no gradient where nothing was drawn, or where alpha was cut off at its maximum
                let live = if (al[x] > 0.0) & (op * fall[x] <= MAX_ALPHA) { d_alpha[x] } else { 0.0 };
                let ds = -op * fall[x] * live;
                gx[x] = ds * (a * dx + b * dy);
                gy[x] = ds * (b * dx + c * dy);
                ga[x] = 0.5 * ds * dx * dx;
                gb[x] = ds * dx * dy;
                gc[x] = 0.5 * ds * dy * dy;
                go[x] = fall[x] * live;
                through[y][x] *= 1.0 - al[x];
            }
            for (r, v) in rec.iter_mut().zip([&gx, &gy, &ga, &gb, &gc, &go]) {
                *r += sum(v);
            }
        }
    }
}

#[inline(always)]
fn sum(v: &Row) -> f32 {
    let mut s = [0.0f32; 8];
    for x in 0..8 {
        s[x] = v[x] + v[x + 8];
    }
    (s[0] + s[4]) + (s[1] + s[5]) + ((s[2] + s[6]) + (s[3] + s[7]))
}

// The same code compiled for AVX2 + FMA, used where the processor has it (any since about 2015).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn draw_avx2<const C: usize>(s: &Scene, ids: &[u32], tx: usize, ty: usize, w: &mut Tile<C>) {
    draw::<C, false>(s, ids, tx, ty, w)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn back_avx2<const C: usize>(s: &Scene, ids: &[u32], tx: usize, ty: usize, w: &mut Tile<C>, vc: &[f32], va: &[f32], out: &mut Vec<f32>) {
    back::<C>(s, ids, tx, ty, w, vc, va, out)
}

fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Run `job(tile, state)` for every tile on `threads` threads; returns the results in tile order.
fn each_tile<S, R: Send>(tiles: usize, threads: usize, state: impl Fn() -> S + Sync, job: impl Fn(usize, &mut S) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut st = state();
        let mut done = Vec::new();
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= tiles {
                return done;
            }
            done.push((t, job(t, &mut st)));
        }
    };
    let mut all: Vec<(usize, R)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (1..threads.clamp(1, tiles.max(1))).map(|_| sc.spawn(work)).collect();
        let mut v = work();
        for h in hs {
            v.extend(h.join().expect("rasterizer thread"));
        }
        v
    });
    all.sort_unstable_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// Draw the scene: `color` height x width x C (black background), `alpha` height x width.
pub fn forward<const C: usize>(s: &Scene, threads: usize, color: &mut [f32], alpha: &mut [f32]) {
    let b = bin(s);
    let quick = fast();
    let tiles = each_tile(b.start.len() - 1, threads, Tile::<C>::new, |t, w| {
        let (tx, ty) = (t % b.across * TILE, t / b.across * TILE);
        let ids = &b.ids[b.start[t]..b.start[t + 1]];
        if ids.is_empty() {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        if quick {
            // SAFETY: the processor has AVX2 and FMA (checked by `fast`).
            unsafe { draw_avx2::<C>(s, ids, tx, ty, w) };
            return Some(Box::new((w.color, w.t)));
        }
        let _ = quick;
        draw::<C, false>(s, ids, tx, ty, w);
        Some(Box::new((w.color, w.t)))
    });
    color.fill(0.0);
    alpha.fill(0.0);
    for (t, tile) in tiles.iter().enumerate() {
        let Some(tile) = tile else { continue };
        let (tx, ty) = (t % b.across * TILE, t / b.across * TILE);
        for y in 0..TILE.min(s.height - ty) {
            for x in 0..TILE.min(s.width - tx) {
                let p = (ty + y) * s.width + tx + x;
                alpha[p] = 1.0 - tile.1[y][x];
                for k in 0..C {
                    color[p * C + k] = tile.0[k][y][x];
                }
            }
        }
    }
}

/// Gradients of a loss given its gradients with respect to the image (`v_color`, `v_alpha`).
pub fn backward<const C: usize>(s: &Scene, threads: usize, v_color: &[f32], v_alpha: &[f32], g: &mut Grads) {
    let b = bin(s);
    let quick = fast();
    let recs = each_tile(b.start.len() - 1, threads, Tile::<C>::new, |t, w| {
        let (tx, ty) = (t % b.across * TILE, t / b.across * TILE);
        let ids = &b.ids[b.start[t]..b.start[t + 1]];
        let mut out = Vec::new();
        if ids.is_empty() {
            return out;
        }
        #[cfg(target_arch = "x86_64")]
        if quick {
            // SAFETY: the processor has AVX2 and FMA (checked by `fast`).
            unsafe { back_avx2::<C>(s, ids, tx, ty, w, v_color, v_alpha, &mut out) };
            return out;
        }
        let _ = quick;
        back::<C>(s, ids, tx, ty, w, v_color, v_alpha, &mut out);
        out
    });
    for v in [&mut *g.means, &mut *g.conics, &mut *g.colors, &mut *g.opacities] {
        v.fill(0.0);
    }
    for (t, rec) in recs.iter().enumerate() {
        for (r, &i) in rec.chunks_exact(FIXED + C).zip(&b.ids[b.start[t]..b.start[t + 1]]) {
            let i = i as usize;
            for k in 0..2 {
                g.means[2 * i + k] += r[k];
            }
            for k in 0..3 {
                g.conics[3 * i + k] += r[2 + k];
            }
            g.opacities[i] += r[5];
            for k in 0..C {
                g.colors[C * i + k] += r[FIXED + k];
            }
        }
    }
}

// ---- C interface (lib/loom_raster.py, ctypes)

/// Version of the C interface; the Python side refuses another one.
#[no_mangle]
pub extern "C" fn loom_raster_abi() -> u32 {
    1
}

/// # Safety
/// `means` n x 2, `conics` n x 3, `colors` n x channels, `opacities` n, `radii` n x 2 and `order`
/// (m indices below n) must be valid for reads.
#[allow(clippy::too_many_arguments)]
unsafe fn scene<'a>(
    n: usize,
    m: usize,
    c: usize,
    width: usize,
    height: usize,
    means: *const f32,
    conics: *const f32,
    colors: *const f32,
    opacities: *const f32,
    radii: *const i32,
    order: *const i64,
) -> Scene<'a> {
    use std::slice::from_raw_parts as sl;
    Scene {
        width,
        height,
        means: sl(means, n * 2),
        conics: sl(conics, n * 3),
        colors: sl(colors, n * c),
        opacities: sl(opacities, n),
        radii: sl(radii, n * 2),
        order: sl(order, m),
    }
}

/// Returns 0, 1 for an unsupported number of channels (1-4), or 2 after an internal error.
/// # Safety
/// See `scene`; `color` (height x width x channels) and `alpha` (height x width) valid for writes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn loom_raster_forward(
    n: usize,
    m: usize,
    channels: usize,
    width: usize,
    height: usize,
    threads: usize,
    means: *const f32,
    conics: *const f32,
    colors: *const f32,
    opacities: *const f32,
    radii: *const i32,
    order: *const i64,
    color: *mut f32,
    alpha: *mut f32,
) -> i32 {
    let run = || {
        let s = scene(n, m, channels, width, height, means, conics, colors, opacities, radii, order);
        let color = std::slice::from_raw_parts_mut(color, width * height * channels);
        let alpha = std::slice::from_raw_parts_mut(alpha, width * height);
        match channels {
            1 => forward::<1>(&s, threads, color, alpha),
            2 => forward::<2>(&s, threads, color, alpha),
            3 => forward::<3>(&s, threads, color, alpha),
            4 => forward::<4>(&s, threads, color, alpha),
            _ => return 1,
        }
        0
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or(2)
}

/// Returns like `loom_raster_forward`.
/// # Safety
/// See `scene`; `v_color`, `v_alpha` like the images; `g_*` like the inputs, valid for writes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn loom_raster_backward(
    n: usize,
    m: usize,
    channels: usize,
    width: usize,
    height: usize,
    threads: usize,
    means: *const f32,
    conics: *const f32,
    colors: *const f32,
    opacities: *const f32,
    radii: *const i32,
    order: *const i64,
    v_color: *const f32,
    v_alpha: *const f32,
    g_means: *mut f32,
    g_conics: *mut f32,
    g_colors: *mut f32,
    g_opacities: *mut f32,
) -> i32 {
    let run = || {
        use std::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};
        let s = scene(n, m, channels, width, height, means, conics, colors, opacities, radii, order);
        let (vc, va) = (sl(v_color, width * height * channels), sl(v_alpha, width * height));
        let mut g = Grads { means: slm(g_means, n * 2), conics: slm(g_conics, n * 3), colors: slm(g_colors, n * channels), opacities: slm(g_opacities, n) };
        match channels {
            1 => backward::<1>(&s, threads, vc, va, &mut g),
            2 => backward::<2>(&s, threads, vc, va, &mut g),
            3 => backward::<3>(&s, threads, vc, va, &mut g),
            4 => backward::<4>(&s, threads, vc, va, &mut g),
            _ => return 1,
        }
        0
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or(2)
}

/// Mean SSIM of two planar images (channels x height x width) into `value`, d value / d `a` into `grad`.
/// # Safety
/// `a`, `b` valid for reads, `grad` for writes of channels x height x width values, `value` for one.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn loom_raster_ssim(
    channels: usize,
    width: usize,
    height: usize,
    threads: usize,
    a: *const f32,
    b: *const f32,
    grad: *mut f32,
    value: *mut f32,
) -> i32 {
    let run = || {
        use std::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};
        let n = channels * width * height;
        *value = ssim::mean_ssim(sl(a, n), sl(b, n), width, height, threads, slm(grad, n)) as f32;
        0
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate() {
        for i in 0..20000 {
            let x = -(i as f32) * 0.002;
            let e = (x as f64).exp();
            assert!(((exp_neg(x) as f64 - e) / e).abs() < 1e-6, "exp({x})");
        }
        assert!(exp_neg(-1e9) < 1e-30);
    }

    struct Data {
        means: Vec<f32>,
        conics: Vec<f32>,
        colors: Vec<f32>,
        opacities: Vec<f32>,
        radii: Vec<i32>,
        order: Vec<i64>,
    }

    /// Wide, half-transparent Gaussians over a 40 x 24 image, crossing tile borders.
    fn data(n: usize) -> Data {
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let mut d = Data { means: vec![], conics: vec![], colors: vec![], opacities: vec![], radii: vec![], order: (0..n as i64).rev().collect() };
        for _ in 0..n {
            d.means.extend([rnd() * 40.0, rnd() * 24.0]);
            d.conics.extend([0.01 + 0.02 * rnd(), 0.004 * (rnd() - 0.5), 0.01 + 0.02 * rnd()]);
            d.colors.extend([rnd(), rnd(), rnd()]);
            d.opacities.push(0.2 + 0.4 * rnd());
            d.radii.extend([60, 60]);
        }
        d
    }

    fn scene(d: &Data) -> Scene<'_> {
        Scene { width: 40, height: 24, means: &d.means, conics: &d.conics, colors: &d.colors, opacities: &d.opacities, radii: &d.radii, order: &d.order }
    }

    fn image(d: &Data, threads: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut c, mut a) = (vec![0.0; 40 * 24 * 3], vec![0.0; 40 * 24]);
        forward::<3>(&scene(d), threads, &mut c, &mut a);
        (c, a)
    }

    fn grads(d: &Data, threads: usize) -> [Vec<f32>; 4] {
        let n = d.opacities.len();
        let mut g = [vec![0.0; n * 2], vec![0.0; n * 3], vec![0.0; n * 3], vec![0.0; n]];
        let [m, c, k, o] = &mut g;
        backward::<3>(&scene(d), threads, &weights(40 * 24 * 3), &weights(40 * 24), &mut Grads { means: m, conics: c, colors: k, opacities: o });
        g
    }

    fn weights(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 % 101) as f32) / 101.0).collect()
    }

    fn loss(d: &Data) -> f64 {
        let (c, a) = image(d, 1);
        let dot = |x: &[f32]| x.iter().zip(weights(x.len())).map(|(p, w)| *p as f64 * w as f64).sum::<f64>();
        dot(&c) + dot(&a)
    }

    #[test]
    fn one_gaussian() {
        let d = Data {
            means: vec![20.5, 12.5],
            conics: vec![0.1, 0.0, 0.1],
            colors: vec![1.0, 0.5, 0.0],
            opacities: vec![0.8],
            radii: vec![11, 11],
            order: vec![0],
        };
        let (c, a) = image(&d, 2);
        let p = 12 * 40 + 20;
        assert!((a[p] - 0.8).abs() < 1e-6 && (c[p * 3] - 0.8).abs() < 1e-6 && (c[p * 3 + 1] - 0.4).abs() < 1e-6);
        assert!((a[p + 2] - 0.8 * (-0.2f32).exp()).abs() < 1e-6);
        assert_eq!(a[0], 0.0);
    }

    #[test]
    fn gradients_match_finite_differences() {
        let d = data(8);
        let g = grads(&d, 1);
        let h = 2e-3f32;
        let check = |what: &str, i: usize, got: f32, field: fn(&mut Data) -> &mut Vec<f32>, h: f32| {
            let (mut lo, mut hi) = (data(8), data(8));
            field(&mut lo)[i] -= h;
            field(&mut hi)[i] += h;
            let want = (loss(&hi) - loss(&lo)) / (2.0 * h as f64);
            // contributions crossing the 1/255 cut-off make the loss step a little
            assert!((got as f64 - want).abs() < 0.03 * want.abs().max(1.0), "{what}[{i}]: {got} vs {want}");
        };
        for i in 0..8 {
            check("opacity", i, g[3][i], |d| &mut d.opacities, h);
            check("color", i * 3, g[2][i * 3], |d| &mut d.colors, h);
        }
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let d = data(300);
        assert_eq!(image(&d, 1), image(&d, 7));
        assert_eq!(grads(&d, 1), grads(&d, 7));
    }
}
