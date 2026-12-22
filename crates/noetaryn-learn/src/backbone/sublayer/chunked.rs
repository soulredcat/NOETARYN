// SPDX-License-Identifier: Apache-2.0
//! The chunkwise form of the recurrence (recurrence.rs), the reference of
//! the engine's chunkwise-parallel recurrence (BACKBONE.md, P2c).
//!
//! Chunks are fixed runs of `chunk` rows. Within one, the rows form a tree:
//! a row's predecessor is in the chunk or outside it, where its chain
//! enters from no state, from the state of the row before the chunk, or
//! from the branch state (that of the latest branch row before the chunk,
//! which every later jump continues from). With ℓ_t the log-decay summed
//! along the chain from where it enters the chunk through row t, and
//! `i ⊑ t` for i on t's chain within the chunk, the WY representation of
//! the delta rule (Yang et al., NeurIPS 2024; Gated DeltaNet, ICLR 2025),
//! restricted to chains, gives every innovation δ = w ⊙ v − r of the
//! chunk from one triangular solve:
//! - `δ_t = u_t − Σ_c b_tc k_tc e^{ℓ_tc} S₀(t)_c − Σ_{i ⊏ t} M_ti δ_i`,
//!   with `M_ti = Σ_c b_tc k_tc k_ic e^{ℓ_tc − ℓ_ic}`;
//! - `o_t = S₀(t)ᵀ (e^{ℓ_t} ⊙ q_t) + Σ_{i ⊑ t} (Σ_c q_tc k_ic e^{ℓ_tc − ℓ_ic}) δ_i`;
//! - `S_t = Diag(e^{ℓ_t}) S₀(t) + Σ_{i ⊑ t} (k_i ⊙ e^{ℓ_t − ℓ_i}) δ_iᵀ`,
//!
//! where S₀(t) is the state t's chain enters from. Every exponent is a sum
//! of log-decays along a chain, at most 0, so nothing overflows; chunks
//! need not be cut at branches, so they stay full.
//!
//! The adjoint runs the chunks in reverse with two state gradients, of the
//! row before the chunk and of the branch state, both given by the chunk's
//! two outputs: the states of its last row and of its latest branch row.

use super::recurrence::{InputGrads, Inputs};

/// Where a row's chain enters its chunk (the index of its entry state).
const ZERO: usize = 0;
const PREV: usize = 1;
const BRANCH: usize = 2;

/// One chunk: its rows, each row's predecessor within it, the entry of
/// each row's chain, the relation `i ⊑ t` (`on[t · n + i]`) and its latest
/// branch row.
struct Chunk {
    first: usize,
    n: usize,
    up: Vec<Option<usize>>,
    root: Vec<usize>,
    on: Vec<bool>,
    branch: Option<usize>,
}

/// Per row, whether a later row jumps to it.
fn branch_rows(pred: &[Option<usize>]) -> Vec<bool> {
    let mut out = vec![false; pred.len()];
    for (t, &p) in pred.iter().enumerate() {
        if let Some(p) = p.filter(|&p| p + 1 != t) {
            out[p] = true;
        }
    }
    out
}

fn chunks(pred: &[Option<usize>], chunk: usize, branch: &[bool]) -> Vec<Chunk> {
    (0..pred.len())
        .step_by(chunk)
        .map(|first| {
            let n = chunk.min(pred.len() - first);
            let up: Vec<Option<usize>> = (first..first + n).map(|t| pred[t].filter(|&p| p >= first).map(|p| p - first)).collect();
            let (mut root, mut on) = (Vec::with_capacity(n), vec![false; n * n]);
            for a in 0..n {
                root.push(match (up[a], pred[first + a]) {
                    (Some(u), _) => root[u],
                    (None, None) => ZERO,
                    (None, Some(p)) if p + 1 == first => PREV,
                    (None, Some(_)) => BRANCH,
                });
                on[a * n + a] = true;
                if let Some(u) = up[a] {
                    for i in 0..=u {
                        on[a * n + i] |= on[u * n + i];
                    }
                }
            }
            Chunk { first, n, up, root, on, branch: (0..n).rev().find(|&a| branch[first + a]) }
        })
        .collect()
}

/// One head of one chunk: its inputs, log-decays and innovations.
struct Local<'a> {
    x: &'a Inputs<'a>,
    ch: &'a Chunk,
    head: (usize, usize),
    kd: usize,
    lg: Vec<f64>,
    delta: Vec<f64>,
}

impl<'a> Local<'a> {
    fn new(x: &'a Inputs<'a>, ch: &'a Chunk, head: (usize, usize), entry: &[Vec<f64>; 3], (kd, vd): (usize, usize)) -> Self {
        let mut l = Local { x, ch, head, kd, lg: vec![0.0; ch.n * kd], delta: vec![0.0; ch.n * vd] };
        for a in 0..ch.n {
            for c in 0..kd {
                l.lg[a * kd + c] = x.alpha[l.ko(a, kd) + c].ln() + ch.up[a].map_or(0.0, |u| l.lg[u * kd + c]);
            }
        }
        for a in 0..ch.n {
            let s0 = &entry[ch.root[a]];
            for j in 0..vd {
                let u = x.write[l.ko(a, vd) + j] * x.v[l.ko(a, vd) + j];
                let from_entry: f64 = (0..kd).map(|c| l.b(a, c) * l.k(a, c) * l.gamma(a, c) * s0[c * vd + j]).sum();
                let within: f64 = (0..a).filter(|&i| ch.on[a * ch.n + i]).map(|i| l.m(a, i) * l.delta[i * vd + j]).sum();
                l.delta[a * vd + j] = u - from_entry - within;
            }
        }
        l
    }

    /// Offset of local row `a`'s entries of `width` per head.
    fn ko(&self, a: usize, width: usize) -> usize {
        ((self.ch.first + a) * self.head.1 + self.head.0) * width
    }

    fn q(&self, a: usize, c: usize) -> f64 {
        self.x.q[self.ko(a, self.kd) + c]
    }

    fn k(&self, a: usize, c: usize) -> f64 {
        self.x.k[self.ko(a, self.kd) + c]
    }

    fn b(&self, a: usize, c: usize) -> f64 {
        self.x.erase[self.ko(a, self.kd) + c]
    }

    fn gamma(&self, a: usize, c: usize) -> f64 {
        self.lg[a * self.kd + c].exp()
    }

    /// `e^{ℓ_tc − ℓ_ic}` for i ⊑ t.
    fn ratio(&self, t: usize, i: usize, c: usize) -> f64 {
        (self.lg[t * self.kd + c] - self.lg[i * self.kd + c]).exp()
    }

    fn m(&self, t: usize, i: usize) -> f64 {
        (0..self.kd).map(|c| self.b(t, c) * self.k(t, c) * self.k(i, c) * self.ratio(t, i, c)).sum()
    }

    fn a(&self, t: usize, i: usize) -> f64 {
        (0..self.kd).map(|c| self.q(t, c) * self.k(i, c) * self.ratio(t, i, c)).sum()
    }
}

/// The entry states of a chunk's head: zero, the state of the row before
/// it and the branch state.
fn entries(states: &[f64], ch: &Chunk, latest: Option<usize>, (head, heads, span): (usize, usize, usize)) -> [Vec<f64>; 3] {
    let at = |r: Option<usize>| r.map_or(vec![0.0; span], |r| states[(r * heads + head) * span..][..span].to_vec());
    [vec![0.0; span], at(ch.first.checked_sub(1)), at(latest)]
}

/// Runs the recurrence chunk by chunk; returns the outputs and every state
/// in the layouts of `recur`.
pub(super) fn recur_chunked(x: &Inputs<'_>, pred: &[Option<usize>], (heads, kd, vd): (usize, usize, usize), chunk: usize) -> (Vec<f64>, Vec<f64>) {
    let (rows, span) = (pred.len(), kd * vd);
    let branch = branch_rows(pred);
    let (mut states, mut out) = (vec![0.0; rows * heads * span], vec![0.0; rows * heads * vd]);
    for ch in chunks(pred, chunk.max(1), &branch) {
        let latest = (0..ch.first).rev().find(|&r| branch[r]);
        for h in 0..heads {
            let entry = entries(&states, &ch, latest, (h, heads, span));
            let l = Local::new(x, &ch, (h, heads), &entry, (kd, vd));
            for a in 0..ch.n {
                let s0 = &entry[ch.root[a]];
                let chain: Vec<usize> = (0..=a).filter(|&i| ch.on[a * ch.n + i]).collect();
                for j in 0..vd {
                    let from_entry: f64 = (0..kd).map(|c| l.q(a, c) * l.gamma(a, c) * s0[c * vd + j]).sum();
                    out[l.ko(a, vd) + j] = from_entry + chain.iter().map(|&i| l.a(a, i) * l.delta[i * vd + j]).sum::<f64>();
                    for c in 0..kd {
                        let carried: f64 = chain.iter().map(|&i| l.k(i, c) * l.ratio(a, i, c) * l.delta[i * vd + j]).sum();
                        states[l.ko(a, span) + c * vd + j] = l.gamma(a, c) * s0[c * vd + j] + carried;
                    }
                }
            }
        }
    }
    (out, states)
}

/// Adjoint of [`recur_chunked`] for output gradients `dout`, chunk by chunk
/// in reverse; it equals `recur_backward`.
pub(super) fn recur_chunked_backward(dout: &[f64], x: &Inputs<'_>, pred: &[Option<usize>], (heads, kd, vd): (usize, usize, usize), chunk: usize) -> InputGrads {
    let (_, states) = recur_chunked(x, pred, (heads, kd, vd), chunk);
    let span = kd * vd;
    let zeros = |n: usize| vec![0.0; n];
    let mut g = InputGrads { q: zeros(x.q.len()), k: zeros(x.k.len()), v: zeros(x.v.len()), erase: zeros(x.k.len()), write: zeros(x.v.len()), alpha: zeros(x.k.len()) };
    let branch = branch_rows(pred);
    let all = chunks(pred, chunk.max(1), &branch);
    for h in 0..heads {
        // Gradients of the state of the row before the chunk and of the branch state.
        let (mut d_prev, mut d_branch) = (zeros(span), zeros(span));
        for ch in all.iter().rev() {
            let latest = (0..ch.first).rev().find(|&r| branch[r]);
            let entry = entries(&states, ch, latest, (h, heads, span));
            let l = Local::new(x, ch, (h, heads), &entry, (kd, vd));
            let mut ends = vec![(ch.n - 1, std::mem::take(&mut d_prev))];
            let mut d_root = [zeros(span), zeros(span), zeros(span)];
            match ch.branch {
                Some(b) => ends.push((b, std::mem::take(&mut d_branch))),
                None => d_root[BRANCH] = std::mem::take(&mut d_branch),
            }
            chunk_adjoint(&l, dout, &entry, &ends, &mut d_root, &mut g);
            let [_, prev, branch_state] = d_root;
            (d_prev, d_branch) = (prev, branch_state);
        }
    }
    g
}

/// One head of one chunk: adds its input gradients to `g` and its entry
/// states' gradients to `d_root`, given the gradients of its outputs and
/// of its two output states (`ends`).
fn chunk_adjoint(l: &Local<'_>, dout: &[f64], entry: &[Vec<f64>; 3], ends: &[(usize, Vec<f64>)], d_root: &mut [Vec<f64>; 3], g: &mut InputGrads) {
    let (ch, kd) = (l.ch, l.kd);
    let (n, vd) = (ch.n, l.delta.len() / ch.n);
    let on = |t: usize, i: usize| ch.on[t * n + i];
    let d_o = |a: usize, j: usize| dout[l.ko(a, vd) + j];
    // dδ, then dR = (I + M)⁻ᵀ dδ.
    let mut dr = vec![0.0; n * vd];
    for i in (0..n).rev() {
        for j in 0..vd {
            let from_out: f64 = (i..n).filter(|&t| on(t, i)).map(|t| l.a(t, i) * d_o(t, j)).sum();
            let from_ends: f64 = ends.iter().filter(|(e, _)| on(*e, i)).map(|(e, ds)| (0..kd).map(|c| l.k(i, c) * l.ratio(*e, i, c) * ds[c * vd + j]).sum::<f64>()).sum();
            let later: f64 = (i + 1..n).filter(|&t| on(t, i)).map(|t| l.m(t, i) * dr[t * vd + j]).sum();
            dr[i * vd + j] = from_out + from_ends - later;
        }
    }
    let mut dlg = vec![0.0; n * kd];
    for a in 0..n {
        let root = ch.root[a];
        for j in 0..vd {
            g.write[l.ko(a, vd) + j] += dr[a * vd + j] * l.x.v[l.ko(a, vd) + j];
            g.v[l.ko(a, vd) + j] += dr[a * vd + j] * l.x.write[l.ko(a, vd) + j];
        }
        for c in 0..kd {
            let gamma = l.gamma(a, c);
            let (mut dq, mut de) = (0.0, 0.0);
            for j in 0..vd {
                dq += d_o(a, j) * entry[root][c * vd + j];
                de -= dr[a * vd + j] * entry[root][c * vd + j];
                d_root[root][c * vd + j] += gamma * (l.q(a, c) * d_o(a, j) - l.b(a, c) * l.k(a, c) * dr[a * vd + j]);
            }
            g.q[l.ko(a, l.kd) + c] += dq * gamma;
            g.erase[l.ko(a, l.kd) + c] += de * l.k(a, c) * gamma;
            g.k[l.ko(a, l.kd) + c] += de * l.b(a, c) * gamma;
            dlg[a * kd + c] += (dq * l.q(a, c) + de * l.b(a, c) * l.k(a, c)) * gamma;
            // Output states carry k_a e^{ℓ_e − ℓ_a} δ_a.
            for (e, ds) in ends.iter().filter(|(e, _)| on(*e, a)) {
                let dk: f64 = (0..vd).map(|j| l.delta[a * vd + j] * ds[c * vd + j]).sum();
                let r = l.ratio(*e, a, c);
                g.k[l.ko(a, l.kd) + c] += dk * r;
                dlg[e * kd + c] += dk * l.k(a, c) * r;
                dlg[a * kd + c] -= dk * l.k(a, c) * r;
            }
        }
        // Coefficients of this row on the rows of its chain: M (i ⊏ a) and A (i ⊑ a).
        for i in (0..=a).filter(|&i| on(a, i)) {
            let dm: f64 = if i < a { -(0..vd).map(|j| dr[a * vd + j] * l.delta[i * vd + j]).sum::<f64>() } else { 0.0 };
            let da: f64 = (0..vd).map(|j| d_o(a, j) * l.delta[i * vd + j]).sum();
            for c in 0..kd {
                let r = l.ratio(a, i, c);
                let (m_term, a_term) = (l.b(a, c) * l.k(a, c) * l.k(i, c) * r, l.q(a, c) * l.k(i, c) * r);
                g.erase[l.ko(a, l.kd) + c] += dm * l.k(a, c) * l.k(i, c) * r;
                g.k[l.ko(a, l.kd) + c] += dm * l.b(a, c) * l.k(i, c) * r;
                g.k[l.ko(i, l.kd) + c] += dm * l.b(a, c) * l.k(a, c) * r + da * l.q(a, c) * r;
                g.q[l.ko(a, l.kd) + c] += da * l.k(i, c) * r;
                dlg[a * kd + c] += dm * m_term + da * a_term;
                dlg[i * kd + c] -= dm * m_term + da * a_term;
            }
        }
    }
    for (e, ds) in ends {
        let root = ch.root[*e];
        for c in 0..kd {
            let gamma = l.gamma(*e, c);
            for j in 0..vd {
                dlg[e * kd + c] += gamma * ds[c * vd + j] * entry[root][c * vd + j];
                d_root[root][c * vd + j] += gamma * ds[c * vd + j];
            }
        }
    }
    // ℓ_a sums the log-decays along a's chain: accumulate down the tree.
    for a in (0..n).rev() {
        for c in 0..kd {
            if let Some(u) = ch.up[a] {
                dlg[u * kd + c] += dlg[a * kd + c];
            }
            g.alpha[l.ko(a, l.kd) + c] += dlg[a * kd + c] / l.x.alpha[l.ko(a, l.kd) + c];
        }
    }
    d_root[ZERO].fill(0.0);
}
