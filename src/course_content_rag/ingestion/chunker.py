"""One chunk per section, keeping the course and section titles with the text."""

import re

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from .loader import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk(documents: list[Document], size: int = 384) -> list[TextNode]:
    # A sentence pattern instead of the default splitter, which needs NLTK data.
    splitter = SentenceSplitter(chunk_size=size, chunk_overlap=40, chunking_tokenizer_fn=_SENTENCE_END.split)
    nodes = []
    for document in documents:
        head, *sections = re.split(r"^## +", document.text, flags=re.MULTILINE)
        course = head.strip().lstrip("# ").strip() or document.course_id
        for section in sections:
            title, _, body = section.partition("\n")
            source = f"{document.course_id}#{title.strip().lower().replace(' ', '-')}"
            for piece in splitter.split_text(body.strip()):
                nodes.append(
                    TextNode(
                        text=f"{course}: {title.strip()}. {piece}",
                        metadata={"source": source},
                        excluded_embed_metadata_keys=["source"],
                        excluded_llm_metadata_keys=["source"],
                    )
                )
    return nodes
