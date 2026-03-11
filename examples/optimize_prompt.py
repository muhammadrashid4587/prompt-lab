"""Example: Optimize a classification prompt."""

import asyncio
from prompt_lab.core.prompt import Prompt, EvalExample
from prompt_lab.versioning.store import PromptStore
from prompt_lab.optimization.optimizer import Optimizer


async def main():
    store = PromptStore()

    # Create initial prompt
    prompt = store.create(
        "sentiment",
        "Classify the sentiment of this text as positive, negative, or neutral.\n\nText: {{ text }}\n\nSentiment:",
    )

    # Training examples
    examples = [
        EvalExample(input_vars={"text": "I love this product!"}, expected_output="positive"),
        EvalExample(input_vars={"text": "This is terrible."}, expected_output="negative"),
        EvalExample(input_vars={"text": "It's okay I guess."}, expected_output="neutral"),
        EvalExample(input_vars={"text": "Best purchase ever!"}, expected_output="positive"),
        EvalExample(input_vars={"text": "Waste of money."}, expected_output="negative"),
    ]

    # Optimize
    optimizer = Optimizer(max_iterations=3)
    result = await optimizer.optimize(prompt, examples, target_score=0.9)

    print(f"Original score: {result.original_score:.3f}")
    print(f"Optimized score: {result.optimized_score:.3f}")
    print(f"Improvement: {result.improvement:+.3f}")
    print(f"Iterations: {result.iterations}")
    print(f"\nOptimized prompt:\n{result.optimized.content}")

    # Save optimized version
    store.update("sentiment", result.optimized.content)
    print(f"\nSaved as version {store.get('sentiment').version}")


if __name__ == "__main__":
    asyncio.run(main())
