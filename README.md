# Prompt Lab

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Prompt engineering toolkit** — Version, optimize, A/B test, and evaluate prompts systematically.

## Architecture

```
┌──────────────────────────────────────────────┐
│              Prompt Lab                      │
│  Design │ Version │ Optimize │ Evaluate      │
├──────────────────────────────────────────────┤
│  ┌─────────────┐  ┌───────────────────────┐  │
│  │ Prompt Store│  │ Optimizer             │  │
│  │ Versioning  │  │ Auto-improve prompts  │  │
│  │ Templates   │  │ DSPy-style compile    │  │
│  └─────────────┘  └───────────────────────┘  │
│  ┌─────────────┐  ┌───────────────────────┐  │
│  │ A/B Testing │  │ Evaluator             │  │
│  │ Experiments │  │ Metrics & scoring     │  │
│  │ Statistics  │  │ Regression detection  │  │
│  └─────────────┘  └───────────────────────┘  │
├──────────────────────────────────────────────┤
│  Version Control │ FastAPI │ CLI             │
└──────────────────────────────────────────────┘
```

## Features

- **Prompt Versioning** — Git-like version control for prompts with diff and rollback
- **Auto-Optimization** — LLM-powered prompt improvement with few-shot bootstrapping
- **A/B Testing** — Run controlled experiments comparing prompt variants
- **Evaluation** — Score prompts against test cases with custom metrics
- **Templates** — Jinja2-style prompt templates with variable injection

## Quick Start

```python
from prompt_lab import PromptStore, Optimizer

store = PromptStore()
prompt = store.create("classifier", "Classify the text: {{text}}")
optimized = await Optimizer().optimize(prompt, examples=training_data)
```

## License

MIT
