"""Load course content: one Markdown file per course."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    course_id: str
    text: str


def load(folder: str | Path) -> list[Document]:
    documents = [Document(p.stem, p.read_text()) for p in sorted(Path(folder).glob("*.md"))]
    if not documents:
        raise ValueError(f"no .md files in {folder}")
    return documents
