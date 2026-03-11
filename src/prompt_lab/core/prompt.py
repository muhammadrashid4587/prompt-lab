"""Core prompt and template models."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import jinja2
from pydantic import BaseModel, Field


class Prompt(BaseModel):
    id: str = ""
    name: str
    content: str
    version: int = 1
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = {}
    tags: list[str] = Field(default_factory=list)
    parent_version: int | None = None

    def model_post_init(self, __context: Any) -> None:
        if not self.id:
            self.id = hashlib.md5(f"{self.name}:{self.version}".encode()).hexdigest()[:12]

    def render(self, variables: dict[str, Any] | None = None) -> str:
        """Render the prompt with variables."""
        if not variables:
            return self.content
        template = jinja2.Template(self.content)
        return template.render(**variables)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    def diff(self, other: Prompt) -> str:
        """Generate a simple diff against another prompt version."""
        old_lines = self.content.splitlines()
        new_lines = other.content.splitlines()
        diffs: list[str] = []
        max_lines = max(len(old_lines), len(new_lines))
        for i in range(max_lines):
            old = old_lines[i] if i < len(old_lines) else ""
            new = new_lines[i] if i < len(new_lines) else ""
            if old != new:
                if old:
                    diffs.append(f"- {old}")
                if new:
                    diffs.append(f"+ {new}")
        return "\n".join(diffs) if diffs else "(no changes)"


class PromptTemplate(BaseModel):
    name: str
    template: str
    variables: list[str] = Field(default_factory=list)
    description: str = ""
    examples: list[dict[str, str]] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if not self.variables:
            env = jinja2.Environment()
            ast = env.parse(self.template)
            self.variables = sorted(jinja2.meta.find_undeclared_variables(ast))

    def render(self, **kwargs: Any) -> str:
        template = jinja2.Template(self.template)
        return template.render(**kwargs)

    def validate_variables(self, variables: dict[str, Any]) -> list[str]:
        """Check for missing required variables."""
        return [v for v in self.variables if v not in variables]


class EvalExample(BaseModel):
    input_vars: dict[str, Any]
    expected_output: str = ""
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = {}
