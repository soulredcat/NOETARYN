// SPDX-License-Identifier: Apache-2.0
use noetaryn_learn::compute::cpu::reference::ReferenceStepper;
use noetaryn_learn::model::{Layout, ModelConfig, Steps};
use noetaryn_learn::support::rng::Rng;
use noetaryn_learn::training::{Stepper, TrainState};

use super::inputs::{config, targets, tokens, CheckMode};

#[test]
fn packed_diagnostic_inputs_are_valid_independent_windows() {
    let mode = CheckMode { masked: false, packed: true, validation_sequences: Some(1) };
    let model = ModelConfig { vocab: 300, ctx: 80, d_model: 16, n_layer: 1, n_head: 1, d_ff: 32, steps: Steps::Shared };
    let cfg = config(model, 1, 2, 3, mode);
    cfg.validate().unwrap();
    let layout = Layout::new(model);
    let mut state = TrainState::fresh(&layout, cfg.seed);
    let mut rng = Rng::new(7);
    let windows = tokens(&mut rng, cfg.batch_sequences * (model.ctx + 1), model.vocab);
    let mut stepper = ReferenceStepper::new(&cfg, &layout);
    for phase in 0..3 {
        let target = targets(&windows, model.ctx, model.ctx / 2 + phase, mode);
        assert!(target.scored > 0 && target.scored < cfg.batch_sequences * model.ctx);
        let lr = cfg.lr_at(state.step);
        let (loss, norm) = stepper.step_batch(target.batch(&windows), &mut state, lr).unwrap();
        assert!(loss.is_finite() && norm.is_finite());
        state.step += 1;
    }
}
