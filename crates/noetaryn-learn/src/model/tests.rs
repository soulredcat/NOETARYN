// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::support::rng::Rng;

/// A model with larger random values everywhere, so every path carries gradient.
fn perturbed(config: ModelConfig) -> (Layout, Vec<f32>, Rng) {
    let layout = Layout::new(config);
    let mut p = layout.init(3);
    let mut rng = Rng::new(9);
    for v in p.iter_mut() {
        *v += (rng.normal() * 0.3) as f32;
    }
    (layout, p, rng)
}

fn tiny() -> (Layout, Vec<f32>, Vec<u32>) {
    let (layout, p, mut rng) = perturbed(ModelConfig { vocab: 11, ctx: 7, d_model: 8, n_layer: 2, n_head: 2, d_ff: 16, steps: Steps::Shared });
    let window: Vec<u32> = (0..7).map(|_| rng.below(11) as u32).collect();
    (layout, p, window)
}

/// BOS, then `text` as bytes.
fn doc(text: &str) -> Vec<u32> {
    std::iter::once(256).chain(text.bytes().map(u32::from)).collect()
}

fn traced(ctx: usize, steps: Steps) -> (Layout, Vec<f32>) {
    let (layout, p, _) = perturbed(ModelConfig { vocab: 257, ctx, d_model: 8, n_layer: 2, n_head: 2, d_ff: 16, steps });
    (layout, p)
}

fn mean_loss(layout: &Layout, p: &[f32], window: &[u32]) -> f64 {
    let mut ws = Workspace::new(&layout.config);
    let mut g = vec![0f32; layout.total];
    let (nll, n) = forward_backward(layout, p, &mut g, &mut ws, window, None, 1.0);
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
    let (layout, p, window) = tiny();
    gradients_match(&layout, p, &window);
    let (layout, p) = traced(12, Steps::Isolated);
    let mut window = doc("q?b=c,a,7");
    window.extend(doc("z"));
    gradients_match(&layout, p, &window);
}

fn gradients_match(layout: &Layout, mut p: Vec<f32>, window: &[u32]) {
    let layout = layout.clone();
    let n = (window.len() - 1) as f32;
    let mut ws = Workspace::new(&layout.config);
    let mut g = vec![0f32; layout.total];
    forward_backward(&layout, &p, &mut g, &mut ws, window, None, 1.0 / n);
    let mut rng = Rng::new(17);
    let mut checked = 0;
    for t in &layout.tensors {
        for _ in 0..6 {
            let i = t.offset + rng.index(t.len());
            let orig = p[i];
            let eps = 3e-3f32;
            p[i] = orig + eps;
            let up = mean_loss(&layout, &p, window);
            p[i] = orig - eps;
            let down = mean_loss(&layout, &p, window);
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
    let (a, n) = forward_backward(&layout, &p, &mut g, &mut ws, &window, None, 1.0);
    let (b, m) = sequence_nll(&layout, &p, &mut ws, &window, 1);
    assert_eq!(n, m);
    assert!((a - b).abs() < 1e-4 * a.abs());
    let first = generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10);
    assert_eq!(first, generate_greedy(&layout, &p, &mut ws, &window[..3], 4, 10));
}

#[test]
fn trace_steps_see_the_prompt_and_their_own_tokens() {
    let mut window = doc("q?b=c,a,7");
    window.extend(doc("z"));
    let plain = |i: u32| Slot { pos: i, hole: [0, 0] };
    assert_eq!(slots(Steps::Shared, &window), (0..12).map(plain).collect::<Vec<_>>());
    let step = |pos, hole| Slot { pos, hole };
    let mut expected: Vec<Slot> = (0..5).map(plain).collect();
    expected.extend([step(5, [5, 5]), step(6, [5, 5]), step(5, [5, 7]), step(6, [5, 7]), step(5, [5, 9]), plain(10), plain(11)]);
    assert_eq!(slots(Steps::Isolated, &window), expected);
    // `=` before any `?` opens nothing; a later `=` in a trace is a token of its step.
    let s = slots(Steps::Isolated, &doc("c=a;?c=a=b"));
    assert_eq!(s[8], step(8, [8, 8]));
    assert_eq!(s[10], step(10, [8, 8]));
    assert!(s[..8].iter().enumerate().all(|(i, x)| *x == plain(i as u32)));
    assert_eq!("isolated".parse::<Steps>(), Ok(Steps::Isolated));
    assert!("other".parse::<Steps>().is_err());
}

#[test]
fn isolated_steps_compute_the_same_function_at_every_step() {
    // The chain c -> a -> b -> c is a cycle, so its trace repeats each step.
    let window = doc("c=a;a=b;b=c;?c=a,b,c,a,b,c,a,");
    let commas: Vec<usize> = window.iter().enumerate().filter(|&(i, &t)| t == u32::from(b',') && i > 16).map(|(i, _)| i).collect();
    for steps in [Steps::Isolated, Steps::Shared] {
        let (layout, p) = traced(window.len(), steps);
        let mut ws = Workspace::new(&layout.config);
        forward(&layout, &p, &mut ws, &window);
        let logits = |t: usize| {
            let mut out = vec![0f32; 257];
            logits_at(&layout, &p, &ws, t, &mut out);
            out
        };
        // Steps 1, 4 and 7 look up `a`: identical rows when isolated, never when shared.
        let (first, fourth, seventh) = (logits(commas[0]), logits(commas[3]), logits(commas[6]));
        assert_eq!(steps == Steps::Isolated, first == fourth && first == seventh, "{steps:?}");
    }
}
