# course-content-rag

A course assistant: it answers learners' questions from course content only, names the section it used, and says
"Not found in the course content." when nothing is close enough. **The course content is invented.**

```
content/*.md -> one chunk per section -> local embeddings -> Qdrant (embedded) -> passages above a floor
             -> quoted passage, or a grounded prompt for an LLM -> FastAPI
```

No API key or server is needed. Without an LLM the best passage is quoted. `create_app(index, llm)` accepts a
LlamaIndex-style LLM; its answer is shown only if it cites a retrieved passage. That path is tested with fakes
only, never a real model. Built with LlamaIndex; LangChain is not used.

## Run

```bash
make setup lint test                                        # first run downloads about 65 MB into .models/
.venv/bin/uvicorn --factory course_content_rag.main:app    # POST /ask {"question": "..."}
.venv/bin/python scripts/evaluate.py                        # fails if worse than config/eval/baseline.json
```

The index is held in memory and rebuilt from `content/` at start-up.

## Measured results

8 courses, 29 sections. Intel Core Ultra 5 225H, Python 3.14, CPU only. 25 test questions.

| Measure | Result |
| --- | --- |
| Answerable questions with the right section in the top 3 | 12 of 15 |
| Right section ranked first | 12 of 15 |
| Unanswerable questions declined | 8 of 10 |
| Retrieval time, without an LLM | P50 9 ms, P95 14 ms |

The threshold (0.635) is halfway between the best unanswerable and worst answerable score on a separate
calibration set, chosen before the test questions were run.

## Limits

- The calibration scores overlapped (0.678 unanswerable, 0.592 answerable), so no threshold is exact:
  some real questions get "not found" and some unanswerable ones get an unrelated passage.
- The content is tiny; the speed and hit rate say nothing about a large library.
- No authentication or rate limits. CI runs lint and tests on Python 3.12; the measured results above come from Python 3.14.
