"""Tests for prompt store, templates, evaluator, and A/B testing."""

import pytest
from prompt_lab.core.prompt import Prompt, PromptTemplate, EvalExample
from prompt_lab.versioning.store import PromptStore
from prompt_lab.optimization.ab_testing import ABTestManager


class TestPrompt:
    def test_render(self):
        p = Prompt(name="test", content="Hello {{ name }}")
        assert p.render({"name": "World"}) == "Hello World"

    def test_fingerprint(self):
        p1 = Prompt(name="a", content="hello")
        p2 = Prompt(name="b", content="hello")
        assert p1.fingerprint == p2.fingerprint

    def test_diff(self):
        p1 = Prompt(name="t", content="line one\nline two")
        p2 = Prompt(name="t", content="line one\nline three")
        diff = p1.diff(p2)
        assert "- line two" in diff
        assert "+ line three" in diff


class TestPromptTemplate:
    def test_auto_detect_vars(self):
        t = PromptTemplate(name="t", template="Hello {{ name }}, your age is {{ age }}")
        assert "name" in t.variables
        assert "age" in t.variables

    def test_render(self):
        t = PromptTemplate(name="t", template="{{ x }} + {{ y }}")
        assert t.render(x=1, y=2) == "1 + 2"

    def test_validate_missing(self):
        t = PromptTemplate(name="t", template="{{ a }} {{ b }}")
        missing = t.validate_variables({"a": 1})
        assert "b" in missing


class TestPromptStore:
    def test_create_and_get(self):
        store = PromptStore()
        store.create("greet", "Hello {{ name }}")
        p = store.get("greet")
        assert p.version == 1

    def test_update_versions(self):
        store = PromptStore()
        store.create("p", "v1")
        store.update("p", "v2")
        assert store.get("p").version == 2
        assert store.get("p", version=1).content == "v1"

    def test_rollback(self):
        store = PromptStore()
        store.create("p", "original")
        store.update("p", "modified")
        store.rollback("p", to_version=1)
        assert store.get("p").content == "original"
        assert store.get("p").version == 3

    def test_diff(self):
        store = PromptStore()
        store.create("p", "hello")
        store.update("p", "world")
        diff = store.diff("p", 1, 2)
        assert "hello" in diff
        assert "world" in diff

    def test_search(self):
        store = PromptStore()
        store.create("classifier", "Classify: {{ text }}")
        store.create("summarizer", "Summarize: {{ text }}")
        results = store.search("classify")
        assert len(results) == 1


class TestABTesting:
    def test_create_experiment(self):
        mgr = ABTestManager()
        control = Prompt(name="p", content="v1")
        treatment = Prompt(name="p", content="v2")
        exp = mgr.create_experiment("test", control, treatment)
        assert len(exp.variants) == 2

    def test_select_variant(self):
        mgr = ABTestManager()
        control = Prompt(name="p", content="v1")
        treatment = Prompt(name="p", content="v2")
        mgr.create_experiment("test", control, treatment)
        mgr.start("test")
        variant = mgr.select_variant("test")
        assert variant.name in {"control", "treatment"}

    def test_record_and_results(self):
        mgr = ABTestManager()
        control = Prompt(name="p", content="v1")
        treatment = Prompt(name="p", content="v2")
        mgr.create_experiment("test", control, treatment, min_samples=4)
        mgr.start("test")
        for _ in range(10):
            v = mgr.select_variant("test")
            if v.name == "treatment":
                mgr.record_success("test", "treatment")
        results = mgr.get_results("test")
        assert results["status"] in {"running", "completed"}
