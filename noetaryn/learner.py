# SPDX-License-Identifier: Apache-2.0
"""Narrow exact-affine baseline. No tool calls or autonomous execution."""
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

@dataclass(frozen=True)
class AffineRule:
    slope: Fraction
    intercept: Fraction

    @classmethod
    def fit(cls, examples: Iterable[tuple[int, int]]) -> "AffineRule":
        rows = tuple(examples)
        if any(type(x) is not int or type(y) is not int for x, y in rows):
            raise ValueError("integer examples required")
        if len(rows) < 2:
            raise ValueError("at least two examples required")
        x0, y0 = rows[0]
        other = next(((x, y) for x, y in rows[1:] if x != x0), None)
        if other is None:
            raise ValueError("distinct inputs required")
        x1, y1 = other
        slope = Fraction(y1 - y0, x1 - x0)
        rule = cls(slope, Fraction(y0) - slope * x0)
        if any(rule.predict(x) != y for x, y in rows):
            raise ValueError("inconsistent affine examples")
        return rule

    def predict(self, x: int) -> Fraction:
        if type(x) is not int:
            raise ValueError("integer input required")
        return self.slope * x + self.intercept

class TaskBank:
    """Independent rules by task; retention here is storage, not neural retention."""
    def __init__(self) -> None:
        self._rules: dict[str, AffineRule] = {}

    def learn(self, task: str, examples: Iterable[tuple[int, int]]) -> None:
        if not task or task in self._rules:
            raise ValueError("task must be new and nonempty")
        self._rules[task] = AffineRule.fit(examples)

    def predict(self, task: str, x: int) -> Fraction:
        return self._rules[task].predict(x)
