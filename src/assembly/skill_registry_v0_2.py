"""Minimal registry and contract checks for composable functional Skills."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class SkillSpec:
    name: str
    operation: str
    input_contract: tuple[str, ...]
    output_contract: tuple[str, ...]
    guidance: str
    verifier: str
    risk_level: str = "medium"
    dependencies: tuple[str, ...] = field(default_factory=tuple)


class SkillRegistry:
    def __init__(self, skills: Iterable[SkillSpec] = ()):
        self._skills: dict[str, SkillSpec] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: SkillSpec) -> None:
        if skill.name in self._skills:
            raise ValueError(f"duplicate skill: {skill.name}")
        if not skill.input_contract or not skill.output_contract:
            raise ValueError(f"empty contract: {skill.name}")
        self._skills[skill.name] = skill

    def get(self, name: str) -> SkillSpec:
        try:
            return self._skills[name]
        except KeyError as exc:
            raise KeyError(f"unknown skill: {name}") from exc

    def compose(self, names: Iterable[str]) -> tuple[SkillSpec, ...]:
        selected = tuple(self.get(name) for name in names)
        available = {skill.name for skill in selected}
        for skill in selected:
            missing = set(skill.dependencies) - available
            if missing:
                raise ValueError(f"{skill.name} missing dependencies: {sorted(missing)}")
        for before, after in zip(selected, selected[1:]):
            produced = set(before.output_contract) | set(before.input_contract)
            if not set(after.input_contract).issubset(produced):
                raise ValueError(f"contract break: {before.name} -> {after.name}")
        return selected

    def names(self) -> tuple[str, ...]:
        return tuple(self._skills)


DEFAULT_SKILLS = SkillRegistry([
    SkillSpec("judge_table_evidence", "judge", ("table", "statements", "constraints"),
              ("judgment", "evidence"), "Inspect each statement and cite the table field and value.",
              "table_evidence_verifier", "high"),
    SkillSpec("choose_constrained", "choose", ("table", "constraints", "judgment", "evidence"),
              ("decision", "reason"), "Check every constraint, resolve missing values, then choose or abstain.",
              "constraint_decision_verifier", "high"),
    SkillSpec("judge_then_choose", "assembly", ("table", "statements"),
              ("decision", "reason"), "Run evidence judgment before constrained choice; fail closed on a failed preflight.",
              "composed_judge_choose_verifier", "high",
              ("judge_table_evidence", "choose_constrained")),
])
