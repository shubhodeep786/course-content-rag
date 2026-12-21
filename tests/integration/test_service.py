"""Real local embedding model, downloaded to .models on first run."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from course_content_rag.generation.prompt import NOT_FOUND
from course_content_rag.main import create_app, index_folder

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import BASELINE, evaluate


@pytest.fixture(scope="module")
def index():
    return index_folder(str(ROOT / "content"))


def test_service_answers_with_a_source_or_says_not_found(index):
    client = TestClient(create_app(index))
    found = client.post("/ask", json={"question": "How long should my resume be?"}).json()
    assert found["sources"] == ["resume-writing#length"]
    off_topic = client.post("/ask", json={"question": "Give me a recipe for tomato soup."}).json()
    assert (off_topic["found"], off_topic["answer"]) == (False, NOT_FOUND)
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_retrieval_is_no_worse_than_the_baseline(index):
    result, baseline = evaluate(index), json.loads(BASELINE.read_text())
    assert all(result[name] >= value for name, value in baseline.items()), result
