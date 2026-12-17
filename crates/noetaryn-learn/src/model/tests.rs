// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::support::rng::Rng;

fn tiny() -> (Layout, Vec<f32>, Vec<u32>) {
    let config = ModelConfig { vocab: 11, ctx: 7, d_model: 8, n_layer: 2, n_head: 2, d_ff: 16 };
    let layout = Layout::new(config);
    let mut p = layout.init(3);
    // Larger random values everywhere so every path carries gradient.
    let mut rng = Rng::new(9);
    for v in p.iter_mut() {
        *v += (rng.normal() * 0.3) as f32;
    }
    let window: Vec<u32> = (0..7).map(|_| rng.below(11) as u32).collect();
    (layout, p, window)
}

fn mean_loss(layout: &Layout, p: &[f32], window: &[u32]) -> f64 {
    let mut ws = Workspace::new(&layout.config);
    let mut g = vec![0f32; layout.total];
    let (nll, n) = forward_backward(layout, p, &mut g, &mut ws, window, 1.0);
    nll / n as f64
}

#[test]
fn layout_is_contiguous_and_named() {
    let (layout, _, _) = tiny();
    let mut end = 0;
    for t in &layout.tensors {
        assert_eq!(t.offset, end);
        end += t.len();
    }
    assert_eq!(end, layout.total);
    assert_eq!(layout.tensors.first().unwrap().name, "tok_emb");
    assert_eq!(layout.tensors.last().unwrap().name, "lnf.b");
}

#[test]
fn gradients_match_finite_differences() {
    let (layout, mut p, window) = tiny();
    let n = (window.len() - 1) as f32;
    let mut ws = Workspace::new(&layout.config);
    let mut g = vec![0f32; layout.total];
    forward_backward(&layout, &p, &mut g, &mut ws, &window, 1.0 / n);
    let mut rng = Rng::new(17);
    let mut checked = 0;
    for t in &layout.tensors {
        for _ in 0..6 {
            let i = t.offset + rng.index(t.len());
            let orig = p[i];
            let eps = 3e-3f32;
            p[i] = orig + eps;
            let up = mean_loss(&layout, &p, &window);
            p[i] = orig - eps;
            let down = mean_loss(&layout, &p, &window);
            p[i] = orig;
            let numeric = (up - down) / (2.0 * f64::from(eps));
            let analytic = f64::from(g[i]);
            let tol = 2e-2 * numeric.abs().max(analytic.abs()) + 3e-4;
            assert!((numeric - analytic).abs() <= tol, "{} [{}]: analytic {analytic} numeric {numeric}", t.name, i - t.offset);
            checked += 1;
        }
    }
    assert_eq!(checked, layout.tensors.len() * 6);
}

#[test]
fn nll_paths_agree_and_generation_is_deterministic() {
    let (layout, p, window) = tiny();
    let mut ws = Workspace::new(&layout.config);
    let mut g = vec![0f32; layout.total];
    let (a, n) = forward_backward(&layout, &p, &mut g, &mut ws, &window, 1.0);
    let (b, m) = sequence_nll(&layout, &p, &mut ws, &window, 1);
    assert_eq!(n, m);
    assert!((a - b).abs() < 1e-4 * a.abs());
    let first = generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10);
    assert_eq!(first, generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10));
}
