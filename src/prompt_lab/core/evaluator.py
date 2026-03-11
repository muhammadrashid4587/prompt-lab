"""Prompt evaluator — score prompts against test cases."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import anthropic

from prompt_lab.core.prompt import Prompt, EvalExample

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    prompt_name: str
    prompt_version: int
    total_examples: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    per_example: list[dict[str, Any]] = field(default_factory=list)
    overall_score: float = 0.0


class Evaluator:
    """Evaluate prompts against test cases with custom metrics."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = anthropic.AsyncAnthropic()
        self._metrics: dict[str, Callable] = {
            "exact_match": self._exact_match,
            "contains": self._contains,
            "length_ratio": self._length_ratio,
        }

    def register_metric(self, name: str, func: Callable) -> None:
        self._metrics[name] = func

    async def evaluate(
        self,
        prompt: Prompt,
        examples: list[EvalExample],
        metrics: list[str] | None = None,
        max_concurrency: int = 5,
    ) -> EvalResult:
        """Evaluate a prompt against examples."""
        metric_names = metrics or list(self._metrics.keys())
        result = EvalResult(
            prompt_name=prompt.name,
            prompt_version=prompt.version,
            total_examples=len(examples),
        )

        semaphore = asyncio.Semaphore(max_concurrency)
        metric_totals: dict[str, float] = {m: 0.0 for m in metric_names}

        async def eval_one(example: EvalExample) -> dict[str, Any]:
            async with semaphore:
                rendered = prompt.render(example.input_vars)
                response = await self._client.messages.create(
                    model=self.model, max_tokens=1024,
                    messages=[{"role": "user", "content": rendered}],
                )
                output = response.content[0].text
                scores: dict[str, float] = {}
                for metric_name in metric_names:
                    func = self._metrics[metric_name]
                    scores[metric_name] = func(output, example.expected_output)
                return {"input": example.input_vars, "output": output, "expected": example.expected_output, "scores": scores}

        tasks = [eval_one(ex) for ex in examples]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            if isinstance(r, dict):
                result.per_example.append(r)
                for metric_name, score in r["scores"].items():
                    metric_totals[metric_name] += score
            else:
                logger.error(f"Evaluation failed: {r}")

        n = len(result.per_example) or 1
        result.scores = {m: total / n for m, total in metric_totals.items()}
        result.overall_score = sum(result.scores.values()) / len(result.scores) if result.scores else 0
        return result

    async def compare(self, prompts: list[Prompt], examples: list[EvalExample]) -> list[EvalResult]:
        """Compare multiple prompt versions."""
        results: list[EvalResult] = []
        for prompt in prompts:
            result = await self.evaluate(prompt, examples)
            results.append(result)
        results.sort(key=lambda r: r.overall_score, reverse=True)
        return results

    @staticmethod
    def _exact_match(output: str, expected: str) -> float:
        return 1.0 if output.strip() == expected.strip() else 0.0

    @staticmethod
    def _contains(output: str, expected: str) -> float:
        if not expected:
            return 1.0
        return 1.0 if expected.lower() in output.lower() else 0.0

    @staticmethod
    def _length_ratio(output: str, expected: str) -> float:
        if not expected:
            return 1.0
        ratio = len(output) / max(len(expected), 1)
        return max(0, 1 - abs(1 - ratio))
