// SPDX-License-Identifier: Apache-2.0
//! The exit rule on the device and the readout of an inference batch.

use crate::compute::cuda::backbone::engine::BackboneEngine;
use crate::compute::cuda::backbone::stack::Ctx;
use crate::compute::cuda::{err, int, Buf, GpuError, A};

/// Per row: the exit step (−1 while active) and, per application of an
/// outer step (`z_0..z_{n−1}`, `y`, coda) and per sublayer, the addresses of
/// that sublayer's input in every outer step, which halted rows repeat.
pub(in crate::compute::cuda::backbone) struct Halt {
    pub exit: Buf<i32>,
    pub held: Vec<Vec<Buf<u64>>>,
    pub threshold: f32,
    readout: Buf<f32>,
}

impl Halt {
    pub(in crate::compute::cuda::backbone) fn new(engine: &mut BackboneEngine, threshold: f64) -> Result<Self, GpuError> {
        let (inner, rows) = (engine.layout.config.recursion.inner, engine.x.rows);
        let steps = engine.outer.len();
        let mut held = Vec::with_capacity(inner + 2);
        for app in 0..inner + 2 {
            let tape = |k: usize| if app <= inner { &engine.core[k * (inner + 1) + app] } else { &engine.outer[k].coda };
            let mut subs = Vec::new();
            for l in 0..tape(0).subs.len() {
                let addresses: Vec<u64> = (0..steps).map(|k| tape(k).subs[l].hn.y.ptr).collect();
                subs.push(addresses);
            }
            held.push(subs);
        }
        let held = held.into_iter().map(|subs| subs.iter().map(|a| engine.dev.upload(a)).collect()).collect::<Result<_, _>>()?;
        Ok(Self { exit: engine.dev.upload(&vec![-1i32; rows])?, held, threshold: threshold as f32, readout: engine.dev.buf(3 * rows)? })
    }
}

/// Per row of an inference batch: its exit step, the exit step's NLL of
/// its target (nats, 0 when ignored), the first arg max of its logits, and
/// its exit margin (as [`crate::backbone::Inference::margin`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Readout {
    pub exits: Vec<usize>,
    pub nll: Vec<f64>,
    pub argmax: Vec<u32>,
    pub margin: Vec<f64>,
}

impl BackboneEngine {
    /// Inference of `windows` (`ctx + 1` tokens; row t predicts token t + 1,
    /// or the given `targets`) under the exit rule of `halt` (synchronizes).
    ///
    /// # Safety
    /// `params` must address a live FP32 device buffer of the layout's total
    /// length on the engine's stream.
    pub(in crate::compute::cuda::backbone) unsafe fn infer(&self, params: u64, halt: &Halt, windows: &[Vec<u32>], targets: Option<&[u32]>) -> Result<Readout, GpuError> {
        let (x, b) = (self.x, &self.batch);
        self.load(windows, targets)?;
        self.dev.write(halt.exit.ptr, &vec![-1i32; x.rows])?;
        self.forward(&Ctx { dev: &self.dev, layout: &self.layout, x, params, grads: 0, meta: &self.meta, recur: &self.recur }, Some(halt))?;
        let args = [A::P(b.logits.ptr), A::P(b.lambda.ptr), A::P(halt.exit.ptr), A::P(b.target.ptr), int(x.rows), int(x.vocab), int(self.outer.len()), A::F(halt.threshold), A::P(halt.readout.ptr)];
        self.dev.rows("exit_readout", x.rows, &args)?;
        let exits = self.dev.stream.clone_dtoh(&halt.exit._slice).map_err(err)?;
        let out = self.dev.stream.clone_dtoh(&halt.readout._slice).map_err(err)?;
        let rows = out.as_chunks::<3>().0;
        Ok(Readout {
            exits: exits.iter().map(|&e| e as usize).collect(),
            nll: rows.iter().map(|r| f64::from(r[0])).collect(),
            argmax: rows.iter().map(|r| r[1] as u32).collect(),
            margin: rows.iter().map(|r| f64::from(r[2])).collect(),
        })
    }
}
