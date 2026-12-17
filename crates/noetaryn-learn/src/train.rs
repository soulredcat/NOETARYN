//! Deterministic data-parallel training with AdamW.
//!
//! Each step samples `batch_sequences` windows from the packed token stream.
//! The batch is split into a fixed number of gradient groups; every group
//! accumulates its sequences in order into its own buffer, groups are summed
//! in group order, and every parameter-space pass works on fixed-size chunks
//! whose partial results are combined in chunk order. The result is bitwise
//! reproducible for a given seed, configuration and build, whatever the
//! thread count. Checkpoints carry parameters, optimizer moments, step and
//! the data-sampler state, so a resumed run continues the same trajectory.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use noetaryn_store::safetensors::{self, Dtype, Safetensors, TensorRef};
use serde::{Deserialize, Serialize};

use crate::eval::{language, LanguageMetrics, ModelScorer};
use crate::model::{forward_backward, Layout, ModelConfig, Workspace};
use crate::parallel::par_each;
use crate::rng::Rng;

const CHUNK: usize = 1 << 15;
pub const CHECKPOINT_FORMAT: &str = "noetaryn.g1-checkpoint";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub model: ModelConfig,
    pub seed: u64,
    pub steps: u64,
    pub batch_sequences: usize,
    pub grad_groups: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: u64,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip: f32,
    pub log_every: u64,
    pub eval_every: u64,
    pub checkpoint_every: u64,
}

impl TrainConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.model.validate()?;
        if self.grad_groups == 0 || self.batch_sequences % self.grad_groups != 0 {
            return Err(format!("batch {} must be a positive multiple of grad_groups {}", self.batch_sequences, self.grad_groups));
        }
        if self.steps == 0 || self.lr <= 0.0 || self.min_lr < 0.0 || self.min_lr > self.lr {
            return Err("steps must be positive and 0 <= min_lr <= lr".into());
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err("betas must be in [0, 1)".into());
        }
        Ok(())
    }

    /// Linear warmup, then cosine decay to `min_lr` at the last step.
    pub fn lr_at(&self, step: u64) -> f32 {
        if step < self.warmup_steps {
            return self.lr * (step + 1) as f32 / self.warmup_steps as f32;
        }
        let span = (self.steps - self.warmup_steps).max(1) as f64;
        let progress = ((step - self.warmup_steps) as f64 / span).min(1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.lr - self.min_lr) * cosine as f32
    }
}

/// Training documents packed into one token stream in a seed-determined
/// document order (u16 storage: the vocabulary is far below 65,536).
#[derive(Debug, Clone)]
pub struct TokenStream {
    tokens: Vec<u16>,
}

impl TokenStream {
    pub fn pack(mut docs: Vec<Vec<u32>>, seed: u64) -> Self {
        Rng::stream(seed, "document-order").shuffle(&mut docs);
        let tokens = docs.iter().flatten().map(|&t| u16::try_from(t).expect("token exceeds u16")).collect();
        Self { tokens }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn window(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.tokens[start..start + len].iter().map(|&t| u32::from(t)));
    }
}

#[derive(Debug, Clone)]
pub struct TrainState {
    pub step: u64,
    pub params: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub sampler: Rng,
}

impl TrainState {
    pub fn fresh(layout: &Layout, seed: u64) -> Self {
        Self {
            step: 0,
            params: layout.init(seed),
            m: vec![0.0; layout.total],
            v: vec![0.0; layout.total],
            sampler: Rng::stream(seed, "batches"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: u64,
    pub loss: f64,
    pub lr: f32,
    pub grad_norm: f64,
    pub tokens_per_second: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidRecord {
    pub step: u64,
    pub english_valid: LanguageMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    Step(StepRecord),
    Valid(ValidRecord),
    Checkpoint { step: u64, sha256: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummary {
    pub start_step: u64,
    pub final_step: u64,
    pub parameters: usize,
    pub tokens_trained: u64,
    pub seconds: f64,
    pub tokens_per_second: f64,
    pub approx_train_flops: f64,
    pub threads: usize,
    pub final_train_loss: f64,
    pub final_valid: Option<LanguageMetrics>,
}

/// Every parameter's weight-decay factor (1 for matrices and embeddings).
fn decay_mask(layout: &Layout) -> Vec<f32> {
    let mut mask = vec![0f32; layout.total];
    for t in layout.tensors.iter().filter(|t| t.decay) {
        mask[t.offset..t.offset + t.len()].fill(1.0);
    }
    mask
}

#[allow(clippy::too_many_arguments)]
pub fn train(
    cfg: &TrainConfig,
    layout: &Layout,
    stream: &TokenStream,
    valid_docs: &[String],
    state: &mut TrainState,
    threads: usize,
    stop_at: u64,
    checkpoint_path: Option<&Path>,
    mut on_event: impl FnMut(&Event) -> io::Result<()>,
) -> io::Result<TrainSummary> {
    let target = stop_at.min(cfg.steps);
    let span = cfg.model.ctx + 1;
    if stream.len() <= span {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "token stream shorter than one window"));
    }
    let groups = cfg.grad_groups;
    let per_group = cfg.batch_sequences / groups;
    let total = layout.total;
    let mask = decay_mask(layout);
    let mut grads: Vec<Vec<f32>> = (0..groups).map(|_| vec![0f32; total]).collect();
    let mut workspaces: Vec<Workspace> = (0..groups).map(|_| Workspace::new(&cfg.model)).collect();
    let loss_scale = 1.0 / (cfg.batch_sequences * cfg.model.ctx) as f32;
    let tokens_per_step = (cfg.batch_sequences * cfg.model.ctx) as u64;
    let start_step = state.step;
    let started = Instant::now();
    let mut window_started = Instant::now();
    let mut window_tokens = 0u64;
    let mut last_loss = f64::NAN;
    let mut final_valid = None;

    while state.step < target {
        let offsets: Vec<usize> =
            (0..cfg.batch_sequences).map(|_| state.sampler.index(stream.len() - span + 1)).collect();

        // Forward/backward per gradient group.
        let params = &state.params;
        let work: Vec<(&mut Vec<f32>, &mut Workspace)> = grads.iter_mut().zip(workspaces.iter_mut()).collect();
        let losses = par_each(work, threads, |g, (grad, ws)| {
            grad.fill(0.0);
            let mut window = Vec::with_capacity(span);
            let mut nll = 0f64;
            for &start in &offsets[g * per_group..(g + 1) * per_group] {
                stream.window(start, span, &mut window);
                nll += forward_backward(layout, params, grad, ws, &window, loss_scale).0;
            }
            nll
        });
        let loss = losses.iter().sum::<f64>() / tokens_per_step as f64;

        // Sum groups into group 0 and take squared norms, chunk by chunk.
        let (first, rest) = grads.split_first_mut().expect("at least one group");
        let rest: &[Vec<f32>] = rest;
        let sq = par_each(first.chunks_mut(CHUNK).collect(), threads, |c, chunk: &mut [f32]| {
            let base = c * CHUNK;
            let len = chunk.len();
            for other in rest {
                for (a, b) in chunk.iter_mut().zip(&other[base..base + len]) {
                    *a += b;
                }
            }
            chunk.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
        });
        let grad_norm = sq.iter().sum::<f64>().sqrt();
        let clip = if grad_norm > f64::from(cfg.grad_clip) { (f64::from(cfg.grad_clip) / grad_norm) as f32 } else { 1.0 };

        // AdamW (decoupled weight decay), chunk-parallel.
        let lr = cfg.lr_at(state.step);
        let t = (state.step + 1) as i32;
        let bc1 = 1.0 - cfg.beta1.powi(t);
        let bc2 = 1.0 - cfg.beta2.powi(t);
        let grad = &grads[0];
        let chunks: Vec<_> = state
            .params
            .chunks_mut(CHUNK)
            .zip(state.m.chunks_mut(CHUNK))
            .zip(state.v.chunks_mut(CHUNK))
            .collect();
        par_each(chunks, threads, |c, ((p, m), v)| {
            let base = c * CHUNK;
            for i in 0..p.len() {
                let g = grad[base + i] * clip;
                m[i] = cfg.beta1 * m[i] + (1.0 - cfg.beta1) * g;
                v[i] = cfg.beta2 * v[i] + (1.0 - cfg.beta2) * g * g;
                let update = (m[i] / bc1) / ((v[i] / bc2).sqrt() + cfg.eps);
                p[i] -= lr * (update + cfg.weight_decay * mask[base + i] * p[i]);
            }
        });

        state.step += 1;
        last_loss = loss;
        window_tokens += tokens_per_step;
        let step = state.step;
        if step % cfg.log_every.max(1) == 0 || step == target {
            let secs = window_started.elapsed().as_secs_f64();
            on_event(&Event::Step(StepRecord {
                step,
                loss,
                lr,
                grad_norm,
                tokens_per_second: window_tokens as f64 / secs.max(1e-9),
            }))?;
            window_started = Instant::now();
            window_tokens = 0;
        }
        if (cfg.eval_every > 0 && step % cfg.eval_every == 0) || step == target {
            let scorer = ModelScorer { layout, params: &state.params };
            let metrics = language(&scorer, valid_docs, threads);
            on_event(&Event::Valid(ValidRecord { step, english_valid: metrics.clone() }))?;
            final_valid = Some(metrics);
        }
        if let Some(path) = checkpoint_path {
            if (cfg.checkpoint_every > 0 && step % cfg.checkpoint_every == 0) || step == target {
                let digest = save_checkpoint(path, cfg, layout, state)?;
                on_event(&Event::Checkpoint { step, sha256: digest })?;
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let tokens_trained = (state.step - start_step) * tokens_per_step;
    Ok(TrainSummary {
        start_step,
        final_step: state.step,
        parameters: total,
        tokens_trained,
        seconds,
        tokens_per_second: tokens_trained as f64 / seconds.max(1e-9),
        approx_train_flops: cfg.model.train_flops_per_token(layout) * tokens_trained as f64,
        threads,
        final_train_loss: last_loss,
        final_valid,
    })
}

fn rng_hex(rng: &Rng) -> String {
    rng.state().iter().map(|w| format!("{w:016x}")).collect()
}

fn rng_from_hex(s: &str) -> Option<Rng> {
    if s.len() != 64 {
        return None;
    }
    let mut words = [0u64; 4];
    for (i, w) in words.iter_mut().enumerate() {
        *w = u64::from_str_radix(&s[i * 16..(i + 1) * 16], 16).ok()?;
    }
    Some(Rng::from_state(words))
}

/// Serializes the full training state. Parameters are stored under
/// `param/<tensor>`, optimizer moments under `adam_m/` and `adam_v/`.
pub fn checkpoint_bytes(cfg: &TrainConfig, layout: &Layout, state: &TrainState) -> io::Result<Vec<u8>> {
    let mut data: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    for t in &layout.tensors {
        let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        for (prefix, buf) in [("param", &state.params), ("adam_m", &state.m), ("adam_v", &state.v)] {
            data.push((
                format!("{prefix}/{}", t.name),
                shape.clone(),
                safetensors::f32_le_bytes(&buf[t.offset..t.offset + t.len()]),
            ));
        }
    }
    let tensors: BTreeMap<String, TensorRef<'_>> = data
        .iter()
        .map(|(name, shape, bytes)| (name.clone(), TensorRef { dtype: Dtype::F32, shape, data: bytes }))
        .collect();
    let metadata = BTreeMap::from([
        ("format".to_owned(), CHECKPOINT_FORMAT.to_owned()),
        ("format_version".to_owned(), "1".to_owned()),
        ("step".to_owned(), state.step.to_string()),
        ("sampler_state".to_owned(), rng_hex(&state.sampler)),
        ("train_config".to_owned(), serde_json::to_string(cfg).map_err(io::Error::other)?),
    ]);
    safetensors::serialize(&tensors, &metadata).map_err(io::Error::other)
}

/// Atomically replaces `path` (write, fsync, rename, directory fsync).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = dir.join(format!(".{}.tmp", path.file_name().and_then(|n| n.to_str()).unwrap_or("out")));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    fs::File::open(dir)?.sync_all()
}

pub fn save_checkpoint(path: &Path, cfg: &TrainConfig, layout: &Layout, state: &TrainState) -> io::Result<String> {
    let bytes = checkpoint_bytes(cfg, layout, state)?;
    write_atomic(path, &bytes)?;
    Ok(noetaryn_store::Digest::of(&bytes).to_hex())
}

#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    pub config: TrainConfig,
    pub layout: Layout,
    pub state: TrainState,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn load_checkpoint(bytes: &[u8]) -> io::Result<LoadedCheckpoint> {
    let st = Safetensors::parse(bytes).map_err(|e| bad(e.to_string()))?;
    let meta = |k: &str| st.metadata.get(k).cloned().ok_or_else(|| bad(format!("checkpoint lacks metadata {k}")));
    if meta("format")? != CHECKPOINT_FORMAT || meta("format_version")? != "1" {
        return Err(bad("not a noetaryn.g1-checkpoint v1"));
    }
    let config: TrainConfig = serde_json::from_str(&meta("train_config")?).map_err(|e| bad(e.to_string()))?;
    config.validate().map_err(bad)?;
    let layout = Layout::new(config.model);
    let step: u64 = meta("step")?.parse().map_err(|_| bad("invalid step"))?;
    let sampler = rng_from_hex(&meta("sampler_state")?).ok_or_else(|| bad("invalid sampler state"))?;
    let mut bufs = [vec![0f32; layout.total], vec![0f32; layout.total], vec![0f32; layout.total]];
    for t in &layout.tensors {
        for (prefix, buf) in ["param", "adam_m", "adam_v"].iter().zip(bufs.iter_mut()) {
            let name = format!("{prefix}/{}", t.name);
            let values = st.f32(&name).map_err(|e| bad(format!("{name}: {e}")))?;
            let info = &st.tensors[&name];
            if info.shape.iter().map(|&d| d as usize).collect::<Vec<_>>() != t.shape {
                return Err(bad(format!("{name}: shape mismatch")));
            }
            buf[t.offset..t.offset + t.len()].copy_from_slice(&values);
        }
    }
    if st.tensors.len() != 3 * layout.tensors.len() {
        return Err(bad("checkpoint has unexpected tensors"));
    }
    let [params, m, v] = bufs;
    Ok(LoadedCheckpoint { config, layout, state: TrainState { step, params, m, v, sampler } })
}

/// Peak resident set size of this process in bytes (Linux VmHWM).
pub fn peak_rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kib| kib * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::encode_document;

    fn setup(steps: u64) -> (TrainConfig, Layout, TokenStream, Vec<String>) {
        let model = ModelConfig { vocab: 257, ctx: 16, d_model: 16, n_layer: 2, n_head: 2, d_ff: 32 };
        let cfg = TrainConfig {
            model,
            seed: 5,
            steps,
            batch_sequences: 8,
            grad_groups: 4,
            lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 5,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            log_every: 10,
            eval_every: 0,
            checkpoint_every: 0,
        };
        let docs: Vec<Vec<u32>> = (0..200).map(|i| encode_document(&format!("the cat {} sleeps. the dogs sleep.", i % 7))).collect();
        (cfg, Layout::new(model), TokenStream::pack(docs, 5), vec!["the cat 3 sleeps.".to_owned()])
    }

    #[test]
    fn training_learns_and_is_thread_count_invariant() {
        let (cfg, layout, stream, valid) = setup(60);
        let mut runs = Vec::new();
        for threads in [1, 3] {
            let mut state = TrainState::fresh(&layout, cfg.seed);
            let mut first = None;
            let summary = train(&cfg, &layout, &stream, &valid, &mut state, threads, u64::MAX, None, |e| {
                if let Event::Step(s) = e {
                    first.get_or_insert(s.loss);
                }
                Ok(())
            })
            .unwrap();
            assert!(summary.final_train_loss < first.unwrap() * 0.75, "{} vs {:?}", summary.final_train_loss, first);
            runs.push(state.params);
        }
        assert_eq!(runs[0], runs[1], "bitwise identical across thread counts");
    }

    #[test]
    fn checkpoint_resume_continues_the_same_trajectory() {
        let (cfg, layout, stream, valid) = setup(30);
        let mut full = TrainState::fresh(&layout, cfg.seed);
        train(&cfg, &layout, &stream, &valid, &mut full, 2, u64::MAX, None, |_| Ok(())).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ckpt.safetensors");
        let mut state = TrainState::fresh(&layout, cfg.seed);
        train(&cfg, &layout, &stream, &valid, &mut state, 2, 12, Some(&path), |_| Ok(())).unwrap();
        let mut loaded = load_checkpoint(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(loaded.state.step, 12);
        assert_eq!(loaded.state.params, state.params);
        assert_eq!(loaded.config, cfg);
        train(&cfg, &layout, &stream, &valid, &mut loaded.state, 2, u64::MAX, None, |_| Ok(())).unwrap();
        assert_eq!(loaded.state.params, full.params, "resume is bitwise identical");
    }

    #[test]
    fn lr_schedule_shape() {
        let (cfg, ..) = setup(100);
        assert!(cfg.lr_at(0) < cfg.lr_at(4));
        assert!((cfg.lr_at(4) - cfg.lr).abs() < 1e-9);
        assert!((cfg.lr_at(100) - cfg.min_lr).abs() < 1e-7);
        assert!(cfg.lr_at(50) < cfg.lr && cfg.lr_at(50) > cfg.min_lr);
    }
}
