// SPDX-License-Identifier: Apache-2.0
//! The working-state gate's part of an exam (docs/research/WORKING-STATE.md):
//! turn tasks under each declared condition and goal-oriented dialogues.

use noetaryn_learn::corpus::gates::{DIALOGUE_TASKS, TURN_TASKS};
use serde::{Deserialize, Serialize};

use super::MAX_ITEMS_PER_FAMILY;

/// Story turns of a condition, and whether story and question share one
/// turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnCondition {
    pub turns: usize,
    pub in_window: bool,
}

impl TurnCondition {
    /// `window<n>` or `turns<n>`.
    pub fn name(&self) -> String {
        format!("{}{}", if self.in_window { "window" } else { "turns" }, self.turns)
    }
}

pub const DIALOGUE_CONDITION: &str = "dialogue";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnExamSpec {
    /// Items per task under each condition.
    pub per_task: usize,
    /// Events per story turn.
    pub events: usize,
    pub conditions: Vec<TurnCondition>,
    /// Dialogues per dialogue task; each of their responses is a prompt.
    pub dialogues_per_task: usize,
}

impl TurnExamSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.per_task == 0 || self.per_task > MAX_ITEMS_PER_FAMILY || self.dialogues_per_task > MAX_ITEMS_PER_FAMILY {
            return Err(format!("working_state: items per task must be 1..={MAX_ITEMS_PER_FAMILY}"));
        }
        if self.events < 3 || self.conditions.is_empty() {
            return Err("working_state: at least three events per turn and one condition".into());
        }
        let c = &self.conditions;
        if c.iter().any(|x| x.turns == 0) || c.iter().enumerate().any(|(i, x)| c[..i].contains(x)) {
            return Err("working_state: conditions need story turns and are declared once".into());
        }
        Ok(())
    }

    /// Whether `working_state.<condition>.<task>` names a proportion.
    pub fn names(&self, condition: &str, task: &str) -> bool {
        if condition == DIALOGUE_CONDITION {
            return self.dialogues_per_task > 0 && (task == "all" || DIALOGUE_TASKS.iter().any(|t| format!("{t:?}") == task));
        }
        self.conditions.iter().any(|c| c.name() == condition) && (task == "all" || TURN_TASKS.iter().any(|t| format!("{t:?}") == task))
    }
}
