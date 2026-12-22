//! Mean SSIM of two images and its gradient, as the 3DGS loss defines it: 11 x 11 Gaussian window
//! (sigma 1.5), zero padding, averaged over pixels and channels. The window is applied as two 1D
//! passes, which makes it many times faster on a CPU than the 2D convolution.
const HALF: usize = 5;
const C1: f32 = 0.01 * 0.01;
const C2: f32 = 0.03 * 0.03;

fn window() -> [f32; 2 * HALF + 1] {
    let mut w: [f64; 11] = std::array::from_fn(|i| (-((i as f64 - HALF as f64).powi(2)) / (2.0 * 1.5 * 1.5)).exp());
    let s: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= s);
    w.map(|v| v as f32)
}

/// Blur in place (symmetric window and zero padding, so this is also its own adjoint).
#[inline(always)]
fn blur(img: &mut [f32], w: usize, tmp: &mut Vec<f32>) {
    let k = window();
    let h = img.len() / w;
    // along x, into tmp, with a zero border on both sides of the row
    tmp.clear();
    tmp.resize(img.len(), 0.0);
    let mut row = vec![0.0f32; w + 2 * HALF];
    for (src, dst) in img.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        row[HALF..HALF + w].copy_from_slice(src);
        for (i, c) in k.iter().enumerate() {
            for (d, s) in dst.iter_mut().zip(&row[i..i + w]) {
                *d += c * s;
            }
        }
    }
    // along y, back into img
    for (y, dst) in img.chunks_exact_mut(w).enumerate() {
        dst.fill(0.0);
        for (i, c) in k.iter().enumerate() {
            let Some(sy) = (y + i).checked_sub(HALF).filter(|sy| *sy < h) else { continue };
            for (d, s) in dst.iter_mut().zip(&tmp[sy * w..(sy + 1) * w]) {
                *d += c * s;
            }
        }
    }
}

/// One channel: the sum of the SSIM map, and its gradient with respect to `a` into `grad`.
#[inline(always)]
fn channel(a: &[f32], b: &[f32], w: usize, grad: &mut [f32]) -> f64 {
    let mut tmp = Vec::new();
    let mut blurred = |f: &dyn Fn(usize) -> f32| {
        let mut v: Vec<f32> = (0..a.len()).map(f).collect();
        blur(&mut v, w, &mut tmp);
        v
    };
    let (ma, mb) = (blurred(&|i| a[i]), blurred(&|i| b[i]));
    let (aa, bb, ab) = (blurred(&|i| a[i] * a[i]), blurred(&|i| b[i] * b[i]), blurred(&|i| a[i] * b[i]));
    // d map / d (blurred a), (blurred a^2), (blurred ab)
    let (mut dm, mut daa, mut dab) = (vec![0.0f32; a.len()], vec![0.0f32; a.len()], vec![0.0f32; a.len()]);
    let mut total = 0.0f64;
    for (y, _) in a.chunks_exact(w).enumerate() {
        let mut line = 0.0f32;
        for i in y * w..(y + 1) * w {
            let (m, n) = (ma[i], mb[i]);
            let (l1, l2) = (2.0 * m * n + C1, m * m + n * n + C1);
            let (s1, s2) = (2.0 * (ab[i] - m * n) + C2, (aa[i] - m * m) + (bb[i] - n * n) + C2);
            let den = 1.0 / (l2 * s2);
            let map = l1 * s1 * den;
            line += map;
            daa[i] = -map / s2;
            dab[i] = 2.0 * l1 * den;
            dm[i] = (2.0 * n * s1 - 2.0 * n * l1) * den - map * (2.0 * m / l2 - 2.0 * m / s2);
        }
        total += line as f64;
    }
    blur(&mut dm, w, &mut tmp);
    blur(&mut daa, w, &mut tmp);
    blur(&mut dab, w, &mut tmp);
    for i in 0..a.len() {
        grad[i] = dm[i] + 2.0 * a[i] * daa[i] + b[i] * dab[i];
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn channel_avx2(a: &[f32], b: &[f32], w: usize, grad: &mut [f32]) -> f64 {
    channel(a, b, w, grad)
}

/// Planar images (channels x height x width), one thread per channel.
pub fn mean_ssim(a: &[f32], b: &[f32], width: usize, height: usize, threads: usize, grad: &mut [f32]) -> f64 {
    let quick = crate::fast();
    let planes = a.len() / (width * height);
    let run = |a: &[f32], b: &[f32], g: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if quick {
            // SAFETY: the processor has AVX2 and FMA (checked by `fast`).
            return unsafe { channel_avx2(a, b, width, g) };
        }
        let _ = quick;
        channel(a, b, width, g)
    };
    let n = width * height;
    let total: f64 = if threads <= 1 {
        a.chunks_exact(n).zip(b.chunks_exact(n)).zip(grad.chunks_exact_mut(n)).map(|((a, b), g)| run(a, b, g)).sum()
    } else {
        std::thread::scope(|s| {
            let run = &run;
            let hs: Vec<_> = a.chunks_exact(n).zip(b.chunks_exact(n)).zip(grad.chunks_exact_mut(n)).map(|((a, b), g)| s.spawn(move || run(a, b, g))).collect();
            hs.into_iter().map(|h| h.join().expect("ssim thread")).sum()
        })
    };
    let scale = 1.0 / (n * planes) as f64;
    grad.iter_mut().for_each(|g| *g *= scale as f32);
    total * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_and_gradient() {
        let (w, h) = (23, 17);
        let img = |s: usize| (0..w * h).map(|i| ((i * s % 97) as f32) / 97.0).collect::<Vec<f32>>();
        let (a, b) = (img(31), img(57));
        let mut g = vec![0.0; w * h];
        assert!((mean_ssim(&b, &b, w, h, 1, &mut g) - 1.0).abs() < 1e-5);
        let v = mean_ssim(&a, &b, w, h, 1, &mut g);
        assert!(v.abs() < 0.9);
        for i in [0, 5, 100, 210, w * h - 1] {
            let eps = 4e-3;
            let at = |d: f32| {
                let mut x = a.clone();
                x[i] += d;
                mean_ssim(&x, &b, w, h, 1, &mut vec![0.0; w * h])
            };
            let want = (at(eps) - at(-eps)) / (2.0 * eps as f64);
            assert!((g[i] as f64 - want).abs() < 2e-5 + 0.02 * want.abs(), "{i}: {} vs {want}", g[i]);
        }
    }
}
