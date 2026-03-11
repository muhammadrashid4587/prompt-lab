"""A/B testing framework for prompt experiments."""

from __future__ import annotations

import random
import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from prompt_lab.core.prompt import Prompt

logger = logging.getLogger(__name__)


class ExperimentStatus(str, Enum):
    DRAFT = "draft"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass
class Variant:
    name: str
    prompt: Prompt
    weight: float = 0.5
    impressions: int = 0
    successes: int = 0

    @property
    def success_rate(self) -> float:
        return self.successes / self.impressions if self.impressions else 0.0


@dataclass
class Experiment:
    name: str
    variants: list[Variant] = field(default_factory=list)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: float = field(default_factory=time.time)
    min_samples: int = 100
    results: dict[str, Any] = field(default_factory=dict)


class ABTestManager:
    """Manage A/B testing experiments for prompts."""

    def __init__(self):
        self._experiments: dict[str, Experiment] = {}

    def create_experiment(
        self,
        name: str,
        control: Prompt,
        treatment: Prompt,
        split: float = 0.5,
        min_samples: int = 100,
    ) -> Experiment:
        """Create a new A/B test experiment."""
        experiment = Experiment(
            name=name,
            variants=[
                Variant(name="control", prompt=control, weight=1 - split),
                Variant(name="treatment", prompt=treatment, weight=split),
            ],
            min_samples=min_samples,
        )
        self._experiments[name] = experiment
        return experiment

    def start(self, name: str) -> None:
        exp = self._experiments.get(name)
        if exp:
            exp.status = ExperimentStatus.RUNNING

    def select_variant(self, experiment_name: str) -> Variant:
        """Select a variant based on weights."""
        exp = self._experiments.get(experiment_name)
        if not exp or exp.status != ExperimentStatus.RUNNING:
            raise ValueError(f"Experiment '{experiment_name}' not running")

        r = random.random()
        cumulative = 0.0
        for variant in exp.variants:
            cumulative += variant.weight
            if r <= cumulative:
                variant.impressions += 1
                return variant
        # Fallback
        exp.variants[-1].impressions += 1
        return exp.variants[-1]

    def record_success(self, experiment_name: str, variant_name: str) -> None:
        """Record a successful outcome for a variant."""
        exp = self._experiments.get(experiment_name)
        if not exp:
            return
        for variant in exp.variants:
            if variant.name == variant_name:
                variant.successes += 1
                break

        # Auto-complete if enough samples
        total = sum(v.impressions for v in exp.variants)
        if total >= exp.min_samples:
            self._analyze(exp)

    def _analyze(self, experiment: Experiment) -> None:
        """Analyze experiment results."""
        experiment.status = ExperimentStatus.COMPLETED
        winner = max(experiment.variants, key=lambda v: v.success_rate)
        experiment.results = {
            "winner": winner.name,
            "variants": {
                v.name: {
                    "impressions": v.impressions,
                    "successes": v.successes,
                    "success_rate": round(v.success_rate, 4),
                }
                for v in experiment.variants
            },
            "lift": round(
                (experiment.variants[1].success_rate - experiment.variants[0].success_rate)
                / max(experiment.variants[0].success_rate, 0.001),
                4,
            ),
        }
        logger.info(f"Experiment '{experiment.name}' complete: winner={winner.name}")

    def get_results(self, name: str) -> dict[str, Any]:
        exp = self._experiments.get(name)
        if not exp:
            return {}
        return {
            "name": exp.name,
            "status": exp.status.value,
            "variants": {v.name: {"rate": v.success_rate, "n": v.impressions} for v in exp.variants},
            "results": exp.results,
        }

    def list_experiments(self) -> list[str]:
        return list(self._experiments.keys())
