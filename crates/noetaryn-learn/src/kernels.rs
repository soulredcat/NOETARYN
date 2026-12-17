// SPDX-License-Identifier: Apache-2.0
//! Dense f32 kernels written so LLVM vectorizes them (contiguous inner loops;
//! reductions split over 8 independent accumulators, because strict IEEE
//! semantics forbid the compiler from reassociating a single sum). Matrices
//! are row-major. Profile before replacing any of these with intrinsics.

const LANES: usize = 8;

/// `a * b + c`, fused when the build targets FMA hardware (one rounding),
/// otherwise two operations. Builds therefore differ in the last bits; the
/// report records the target features.
#[inline(always)]
pub fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; LANES];
    let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for ((a, &xv), &yv) in acc.iter_mut().zip(x).zip(y) {
            *a = fmadd(xv, yv, *a);
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `y += alpha * x`
#[inline]
pub fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = fmadd(alpha, *xi, *yi);
    }
}

/// `out[m×n] += a[m×k] · b[k×n]`
pub fn matmul_acc(out: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    debug_assert!(out.len() >= m * n && a.len() >= m * k && b.len() >= k * n);
    for i in 0..m {
        let orow = &mut out[i * n..(i + 1) * n];
        for (p, &av) in a[i * k..(i + 1) * k].iter().enumerate() {
            if av != 0.0 {
                axpy(orow, av, &b[p * n..(p + 1) * n]);
            }
        }
    }
}

/// `out[m×k] += dy[m×n] · w[k×n]ᵀ`
pub fn matmul_bt_acc(out: &mut [f32], dy: &[f32], w: &[f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let dyrow = &dy[i * n..(i + 1) * n];
        let orow = &mut out[i * k..(i + 1) * k];
        for (p, o) in orow.iter_mut().enumerate() {
            *o += dot(dyrow, &w[p * n..(p + 1) * n]);
        }
    }
}

/// `gw[k×n] += x[m×k]ᵀ · dy[m×n]`
pub fn matmul_at_acc(gw: &mut [f32], x: &[f32], dy: &[f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let dyrow = &dy[i * n..(i + 1) * n];
        for (p, &xv) in x[i * k..(i + 1) * k].iter().enumerate() {
            if xv != 0.0 {
                axpy(&mut gw[p * n..(p + 1) * n], xv, dyrow);
            }
        }
    }
}

/// `out[r] += sum over rows of dy[m×n]` (bias gradient).
pub fn sum_rows_acc(out: &mut [f32], dy: &[f32], m: usize, n: usize) {
    for i in 0..m {
        axpy(out, 1.0, &dy[i * n..(i + 1) * n]);
    }
}

const GELU_C: f32 = 0.797_884_6; // sqrt(2/pi)
const GELU_A: f32 = 0.044_715;

/// tanh-approximated GELU.
#[inline]
pub fn gelu(u: f32) -> f32 {
    0.5 * u * (1.0 + (GELU_C * (u + GELU_A * u * u * u)).tanh())
}

#[inline]
pub fn gelu_grad(u: f32) -> f32 {
    let t = (GELU_C * (u + GELU_A * u * u * u)).tanh();
    0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * u * u)
}

pub const LN_EPS: f32 = 1e-5;

/// LayerNorm of each row of `x[m×n]` into `y`, saving mean and 1/std.
#[allow(clippy::too_many_arguments)]
pub fn layernorm(y: &mut [f32], mean: &mut [f32], rstd: &mut [f32], x: &[f32], g: &[f32], b: &[f32], m: usize, n: usize) {
    for i in 0..m {
        let row = &x[i * n..(i + 1) * n];
        let mu = row.iter().sum::<f32>() / n as f32;
        let var = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / n as f32;
        let r = 1.0 / (var + LN_EPS).sqrt();
        mean[i] = mu;
        rstd[i] = r;
        for j in 0..n {
            y[i * n + j] = (row[j] - mu) * r * g[j] + b[j];
        }
    }
}

/// Backward of [`layernorm`]: accumulates into `dx`, `dg`, `db`.
#[allow(clippy::too_many_arguments)]
pub fn layernorm_backward(
    dx: &mut [f32],
    dg: &mut [f32],
    db: &mut [f32],
    dy: &[f32],
    x: &[f32],
    g: &[f32],
    mean: &[f32],
    rstd: &[f32],
    m: usize,
    n: usize,
) {
    for i in 0..m {
        let (mu, r) = (mean[i], rstd[i]);
        let row = &x[i * n..(i + 1) * n];
        let dyr = &dy[i * n..(i + 1) * n];
        let (mut mean_dxhat, mut mean_dxhat_xhat) = (0f32, 0f32);
        for j in 0..n {
            let xhat = (row[j] - mu) * r;
            let dxhat = dyr[j] * g[j];
            mean_dxhat += dxhat;
            mean_dxhat_xhat += dxhat * xhat;
            dg[j] += dyr[j] * xhat;
            db[j] += dyr[j];
        }
        mean_dxhat /= n as f32;
        mean_dxhat_xhat /= n as f32;
        for j in 0..n {
            let xhat = (row[j] - mu) * r;
            let dxhat = dyr[j] * g[j];
            dx[i * n + j] += r * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_variants_agree_with_naive() {
        let (m, k, n) = (3, 5, 11);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut out = vec![0f32; m * n];
        matmul_acc(&mut out, &a, &b, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let want: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                assert!((out[i * n + j] - want).abs() < 1e-5);
            }
        }
        // dx = out · bᵀ and gw = aᵀ · out against the naive formulas.
        let mut dx = vec![0f32; m * k];
        matmul_bt_acc(&mut dx, &out, &b, m, k, n);
        let mut gw = vec![0f32; k * n];
        matmul_at_acc(&mut gw, &a, &out, m, k, n);
        for i in 0..m {
            for p in 0..k {
                let want: f32 = (0..n).map(|j| out[i * n + j] * b[p * n + j]).sum();
                assert!((dx[i * k + p] - want).abs() < 1e-4);
            }
        }
        for p in 0..k {
            for j in 0..n {
                let want: f32 = (0..m).map(|i| a[i * k + p] * out[i * n + j]).sum();
                assert!((gw[p * n + j] - want).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn gelu_derivative_matches_finite_difference() {
        for &u in &[-3.0f32, -1.0, -0.1, 0.0, 0.5, 2.0] {
            let h = 1e-3;
            let fd = (gelu(u + h) - gelu(u - h)) / (2.0 * h);
            assert!((fd - gelu_grad(u)).abs() < 1e-3, "{u}");
        }
    }
}
