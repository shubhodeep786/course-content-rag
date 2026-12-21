"""FastAPI service: `uvicorn --factory course_content_rag.main:app`."""

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from .generation.prompt import answer
from .indexing.embed import build
from .ingestion.chunker import chunk
from .ingestion.loader import load
from .retrieval.search import search


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(index, llm=None) -> FastAPI:
    api = FastAPI(title="Course assistant")

    @api.post("/ask")
    def ask(body: Question):
        return answer(body.question, search(index, body.question), llm)

    return api


def index_folder(folder: str):
    # Held in memory and rebuilt at start-up, so it never disagrees with the content.
    return build(chunk(load(folder)), QdrantClient(":memory:"))


def app() -> FastAPI:
    return create_app(index_folder(os.environ.get("CONTENT_DIR", "content")))
