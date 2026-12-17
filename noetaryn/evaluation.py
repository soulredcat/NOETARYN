# SPDX-License-Identifier: Apache-2.0
"""Open synthetic smoke evaluation, separate from the learner's fitting logic."""
from dataclasses import dataclass
import hashlib
import json
import random
from typing import Any
from .learner import TaskBank

@dataclass(frozen=True)
class Task:
    name: str
    train: tuple[tuple[int, int], ...]
    test: tuple[tuple[int, int], ...]


def make_tasks(seed: int) -> tuple[Task, Task]:
    rng = random.Random(seed)
    tasks = []
    for name, slope in (("positive", rng.randint(2, 9)), ("negative", -rng.randint(2, 9))):
        intercept = rng.randint(-20, 20)
        train_x = rng.sample(list(range(-9, 10)), 4)
        test_x = rng.sample(list(range(-40, -10)) + list(range(11, 41)), 16)
        tasks.append(Task(name, tuple((x, slope*x+intercept) for x in train_x),
                          tuple((x, slope*x+intercept) for x in test_x)))
    return tasks[0], tasks[1]


def digest(report: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(report, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def run_smoke(seed: int = 42) -> dict[str, Any]:
    tasks = make_tasks(seed)
    bank = TaskBank()
    correct = control = count = 0
    per_task = []
    first_predictions = ()
    for i, task in enumerate(tasks):
        bank.learn(task.name, task.train)
        preds = tuple(bank.predict(task.name, x) for x, _ in task.test)
        hits = sum(p == y for p, (_, y) in zip(preds, task.test))
        # Fixed first training output, no access to test labels.
        base = sum(task.train[0][1] == y for _, y in task.test)
        per_task.append({"task": task.name, "candidate_correct": hits,
                         "control_correct": base, "test_count": len(task.test)})
        correct += hits
        control += base
        count += len(task.test)
        if i == 0:
            first_predictions = preds
    retained = first_predictions == tuple(bank.predict(tasks[0].name, x) for x, _ in tasks[0].test)
    rejected = False
    try:
        bank.learn("inconsistent", ((0, 0), (1, 1), (2, 3)))
    except ValueError:
        rejected = True
    report = {"schema_version": 1, "experiment_id": "E000", "seed": seed,
              "scope": "open_synthetic_smoke_not_blind", "model_type": "exact_affine_classical_baseline",
              "candidate_correct": correct, "control_correct": control, "test_count": count,
              "retention_storage_check": retained, "inconsistent_examples_rejected": rejected,
              "per_task": per_task,
              "passed": correct == count and control < correct and retained and rejected,
              "limitations": ["No neural training or natural language evaluation.",
                              "Retention is independent task storage, not continual neural learning.",
                              "Open synthetic fixtures; no independent or AGI qualification."]}
    report["sha256"] = digest(report)
    return report
