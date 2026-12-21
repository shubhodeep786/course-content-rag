"""`evaluate.py` compares with the recorded baseline and fails if worse; `--record` saves a new one."""

import json
import statistics
import sys
import time
from pathlib import Path

import yaml

from course_content_rag.main import index_folder
from course_content_rag.retrieval.search import MIN_SCORE, search

ROOT = Path(__file__).parents[1]
BASELINE = ROOT / "config" / "eval" / "baseline.json"


def questions(name: str) -> list:
    return yaml.safe_load((ROOT / "config" / "eval" / f"{name}.yml").read_text())


def evaluate(index, name: str = "questions") -> dict:
    top, cited, declined = 0, 0, 0
    for question, source in questions(name):
        sources = [h.node.metadata["source"] for h in search(index, question)]
        if source is None:
            declined += not sources
        else:
            top += source in sources
            cited += sources[:1] == [source]
    return {"in_top_3": top, "cited_first": cited, "declined": declined}


if __name__ == "__main__":
    index = index_folder(str(ROOT / "content"))
    if "--calibrate" in sys.argv:
        found = {True: [], False: []}
        for question, source in questions("calibration"):
            found[source is not None].append(search(index, question, 1, 0)[0].score)
        low, high = max(found[False]), min(found[True])
        print(f"best unanswerable {low:.3f}, worst answerable {high:.3f}, midpoint {(low + high) / 2:.3f}")
        sys.exit()
    times = []
    for question, _ in questions("questions") * 4:
        start = time.perf_counter()
        search(index, question)
        times.append((time.perf_counter() - start) * 1000)
    result = evaluate(index)
    total = sum(source is not None for _, source in questions("questions"))
    print(f"threshold {MIN_SCORE}: {result} of {total} answerable, {len(questions('questions')) - total} not")
    print(f"retrieval P50 {statistics.median(times):.0f} ms, P95 {statistics.quantiles(times, n=20)[18]:.0f} ms")
    if "--record" in sys.argv:
        BASELINE.write_text(json.dumps(result, indent=2) + "\n")
    elif any(result[k] < v for k, v in json.loads(BASELINE.read_text()).items()):
        sys.exit("worse than the recorded baseline")
