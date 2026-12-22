// SPDX-License-Identifier: Apache-2.0
//! The gate dataset against its definition.

use std::collections::BTreeMap;
use std::fs;

use super::gate_data::{control, item, open, write_working_state, WorkingStateData};
use super::gates::TURN_END;
use crate::support::rng::Rng;

const CONFIG: WorkingStateData = WorkingStateData { train_items: 60, valid_items: 8, max_turns: 4, events: 3, in_window_per_mille: 200, dialogue_per_mille: 300 };

/// The control keeps every context and permutes the answers within each
/// task, and the mixture draws every kind of item.
#[test]
fn control_permutes_answers_within_tasks() {
    let mut rng = Rng::new(3);
    let items: Vec<_> = (0..200).map(|_| item(&mut rng, &CONFIG)).collect();
    let shuffled = control(&items, 11);
    let mut kept = 0;
    let mut want: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut got: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for ((task, segments), mixed) in items.iter().zip(&shuffled) {
        assert_eq!(segments.len(), mixed.len());
        for (s, m) in segments.iter().zip(mixed) {
            assert_eq!(s.context, m.context);
            assert!(!s.context.ends_with(TURN_END) && !s.answer.contains(TURN_END));
            want.entry(task).or_default().push(&s.answer);
            got.entry(task).or_default().push(&m.answer);
            kept += usize::from(s.answer == m.answer);
        }
    }
    let tasks: Vec<&str> = want.keys().copied().collect();
    assert_eq!(tasks.len(), 10, "{tasks:?}");
    for (task, mut answers) in want {
        let mut other = got.remove(task).unwrap();
        answers.sort_unstable();
        other.sort_unstable();
        assert_eq!(answers, other, "{task}");
    }
    assert!(kept * 2 < shuffled.iter().map(Vec::len).sum::<usize>(), "{kept}");
}

/// A written directory opens with every digest checked, and a changed
/// file is refused.
#[test]
fn gate_datasets_open_with_their_digests() {
    let dir = tempfile::tempdir().unwrap();
    let record = write_working_state(&CONFIG, 5, 6, dir.path()).unwrap();
    assert_eq!(open(dir.path()).unwrap(), record);
    assert_eq!(record.files.keys().collect::<Vec<_>>(), ["control-train.ntks", "english-valid.txt", "train.ntks"]);
    let valid = fs::read_to_string(dir.path().join("english-valid.txt")).unwrap();
    assert_eq!(valid.lines().count(), CONFIG.valid_items);
    fs::write(dir.path().join("english-valid.txt"), valid.replacen('a', "b", 1)).unwrap();
    assert!(open(dir.path()).is_err());
}
