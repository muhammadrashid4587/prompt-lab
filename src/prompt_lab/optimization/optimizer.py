"""Prompt optimizer — auto-improve prompts using LLM feedback."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import anthropic

from prompt_lab.core.prompt import Prompt, EvalExample
from prompt_lab.core.evaluator import Evaluator, EvalResult

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    original: Prompt
    optimized: Prompt
    original_score: float = 0.0
    optimized_score: float = 0.0
    improvement: float = 0.0
    iterations: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class Optimizer:
    """Auto-improve prompts using LLM-powered optimization."""

    def __init__(self, model: str = "claude-sonnet-4-6", max_iterations: int = 5):
        self.model = model
        self.max_iterations = max_iterations
        self._client = anthropic.AsyncAnthropic()
        self._evaluator = Evaluator(model=model)

    async def optimize(
        self,
        prompt: Prompt,
        examples: list[EvalExample],
        target_score: float = 0.9,
    ) -> OptimizationResult:
        """Iteratively optimize a prompt."""
        result = OptimizationResult(original=prompt, optimized=prompt)

        # Evaluate original
        eval_result = await self._evaluator.evaluate(prompt, examples)
        result.original_score = eval_result.overall_score
        current_prompt = prompt
        current_score = eval_result.overall_score

        for iteration in range(self.max_iterations):
            if current_score >= target_score:
                break

            # Generate improved version
            improved_content = await self._generate_improvement(current_prompt, eval_result, examples)
            improved = Prompt(
                name=prompt.name,
                content=improved_content,
                version=prompt.version + iteration + 1,
            )

            # Evaluate improved version
            new_eval = await self._evaluator.evaluate(improved, examples)
            new_score = new_eval.overall_score

            result.history.append({
                "iteration": iteration + 1,
                "score": new_score,
                "improvement": new_score - current_score,
            })

            if new_score > current_score:
                current_prompt = improved
                current_score = new_score
                eval_result = new_eval
                logger.info(f"Iteration {iteration + 1}: score {current_score:.3f} (+{new_score - result.original_score:.3f})")
            else:
                logger.info(f"Iteration {iteration + 1}: no improvement ({new_score:.3f} vs {current_score:.3f})")

            result.iterations = iteration + 1

        result.optimized = current_prompt
        result.optimized_score = current_score
        result.improvement = current_score - result.original_score
        return result

    async def _generate_improvement(
        self, prompt: Prompt, eval_result: EvalResult, examples: list[EvalExample],
    ) -> str:
        """Use LLM to generate an improved prompt."""
        failures = [e for e in eval_result.per_example if e.get("scores", {}).get("exact_match", 1) < 0.5]
        failure_examples = ""
        for f in failures[:3]:
            failure_examples += f"\nInput: {f['input']}\nExpected: {f['expected']}\nGot: {f['output'][:200]}\n"

        response = await self._client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=(
                "You are a prompt engineering expert. Improve the prompt based on the failure analysis. "
                "Return ONLY the improved prompt text, nothing else."
            ),
            messages=[{
                "role": "user",
                "content": (
                    f"Current prompt:\n{prompt.content}\n\n"
                    f"Current score: {eval_result.overall_score:.3f}\n"
                    f"Metrics: {eval_result.scores}\n\n"
                    f"Failure examples:{failure_examples}\n\n"
                    f"Improve this prompt to get better results."
                ),
            }],
        )
        return response.content[0].text.strip()

    async def bootstrap_few_shot(self, prompt: Prompt, examples: list[EvalExample], n_shots: int = 3) -> Prompt:
        """Add few-shot examples to a prompt."""
        shots: list[str] = []
        for ex in examples[:n_shots]:
            rendered = prompt.render(ex.input_vars)
            shots.append(f"Input: {rendered}\nOutput: {ex.expected_output}")

        few_shot_block = "\n\nExamples:\n" + "\n\n".join(shots)
        new_content = prompt.content + few_shot_block

        return Prompt(
            name=prompt.name, content=new_content,
            version=prompt.version + 1,
            metadata={**prompt.metadata, "few_shot": n_shots},
        )
