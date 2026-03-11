"""FastAPI server for Prompt Lab."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from prompt_lab.versioning.store import PromptStore

app = FastAPI(title="Prompt Lab API", version="0.1.0")
store = PromptStore()


class CreatePromptReq(BaseModel):
    name: str
    content: str
    tags: list[str] = []


class UpdatePromptReq(BaseModel):
    content: str


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/prompts")
async def create_prompt(req: CreatePromptReq):
    prompt = store.create(req.name, req.content, tags=req.tags)
    return {"id": prompt.id, "name": prompt.name, "version": prompt.version}


@app.get("/prompts")
async def list_prompts():
    return {"prompts": store.list_prompts(), "count": store.count}


@app.get("/prompts/{name}")
async def get_prompt(name: str, version: int | None = None):
    try:
        prompt = store.get(name, version=version)
        return {"name": prompt.name, "content": prompt.content, "version": prompt.version}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found")


@app.put("/prompts/{name}")
async def update_prompt(name: str, req: UpdatePromptReq):
    try:
        prompt = store.update(name, req.content)
        return {"name": prompt.name, "version": prompt.version}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found")


@app.get("/prompts/{name}/versions")
async def list_versions(name: str):
    try:
        versions = store.list_versions(name)
        return {"versions": [{"version": v.version, "fingerprint": v.fingerprint} for v in versions]}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found")


@app.get("/prompts/{name}/diff")
async def diff_versions(name: str, v1: int, v2: int):
    try:
        return {"diff": store.diff(name, v1, v2)}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
