from types import SimpleNamespace

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from course_content_rag.generation.prompt import NOT_FOUND, answer, build_prompt
from course_content_rag.ingestion.chunker import chunk
from course_content_rag.ingestion.loader import Document, load

HITS = [NodeWithScore(node=TextNode(text="Fact.", metadata={"source": "c#s"}), score=0.9)]


def llm(reply):
    return SimpleNamespace(complete=lambda prompt: reply)


def test_chunks_keep_titles_and_sources():
    nodes = chunk([Document("c", "# Course\n\n## First Part\n\nOne.\n\n## Second\n\nTwo.\n")])
    assert [n.metadata["source"] for n in nodes] == ["c#first-part", "c#second"]
    assert nodes[0].text == "Course: First Part. One."


def test_long_sections_are_split():
    assert len(chunk([Document("c", "# C\n\n## S\n\n" + "A sentence here. " * 500)])) > 1


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load(tmp_path)


def test_no_passage_means_not_found_and_the_llm_is_not_asked():
    def fail(prompt):
        raise AssertionError("asked")

    assert answer("q", [], SimpleNamespace(complete=fail))["answer"] == NOT_FOUND


def test_answers_must_cite_a_real_passage():
    assert answer("q", HITS, llm("Yes [1] [7]."))["sources"] == ["c#s"]
    assert answer("q", HITS, llm("Trust me."))["found"] is False
    assert answer("q", HITS)["answer"] == "Fact."


def test_prompt_numbers_passages():
    assert "[1] Fact." in build_prompt("q", HITS)
