"""Prompt version store — git-like versioning for prompts."""

from __future__ import annotations

import time
import logging
from typing import Any

from prompt_lab.core.prompt import Prompt

logger = logging.getLogger(__name__)


class PromptStore:
    """Version-controlled prompt storage."""

    def __init__(self):
        self._prompts: dict[str, list[Prompt]] = {}  # name -> version history

    def create(self, name: str, content: str, tags: list[str] | None = None, **metadata: Any) -> Prompt:
        """Create a new prompt."""
        prompt = Prompt(name=name, content=content, version=1, tags=tags or [], metadata=metadata)
        self._prompts[name] = [prompt]
        logger.info(f"Created prompt '{name}' v1")
        return prompt

    def update(self, name: str, content: str, **metadata: Any) -> Prompt:
        """Create a new version of a prompt."""
        if name not in self._prompts:
            raise KeyError(f"Prompt '{name}' not found")

        history = self._prompts[name]
        current = history[-1]
        new_version = Prompt(
            name=name, content=content,
            version=current.version + 1,
            parent_version=current.version,
            tags=current.tags,
            metadata={**current.metadata, **metadata},
        )
        history.append(new_version)
        logger.info(f"Updated prompt '{name}' to v{new_version.version}")
        return new_version

    def get(self, name: str, version: int | None = None) -> Prompt:
        """Get a prompt by name and optional version."""
        if name not in self._prompts:
            raise KeyError(f"Prompt '{name}' not found")
        history = self._prompts[name]
        if version is None:
            return history[-1]
        for prompt in history:
            if prompt.version == version:
                return prompt
        raise KeyError(f"Version {version} not found for '{name}'")

    def rollback(self, name: str, to_version: int) -> Prompt:
        """Rollback to a previous version (creates a new version with old content)."""
        old = self.get(name, version=to_version)
        return self.update(name, old.content, rollback_from=self.get(name).version)

    def list_prompts(self) -> list[str]:
        return list(self._prompts.keys())

    def list_versions(self, name: str) -> list[Prompt]:
        if name not in self._prompts:
            raise KeyError(f"Prompt '{name}' not found")
        return list(self._prompts[name])

    def diff(self, name: str, v1: int, v2: int) -> str:
        """Diff two versions of a prompt."""
        p1 = self.get(name, version=v1)
        p2 = self.get(name, version=v2)
        return p1.diff(p2)

    def search(self, query: str) -> list[Prompt]:
        """Search prompts by name or content."""
        results: list[Prompt] = []
        query_lower = query.lower()
        for history in self._prompts.values():
            latest = history[-1]
            if query_lower in latest.name.lower() or query_lower in latest.content.lower():
                results.append(latest)
        return results

    def delete(self, name: str) -> None:
        if name in self._prompts:
            del self._prompts[name]

    @property
    def count(self) -> int:
        return len(self._prompts)
