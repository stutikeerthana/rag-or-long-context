"""
Document handling: PDF -> text, section counting, chunking.
"""
import re

import config


class Document:
    def __init__(self, text: str, title: str = "", num_sections: int | None = None,
                 doc_id: str = ""):
        self.doc_id = doc_id
        self.title = title
        self.text = clean_text(text)
        self.num_sections = num_sections if num_sections is not None else count_sections(text)
        self._chunks = None

    @property
    def chunks(self) -> list[str]:
        if self._chunks is None:
            self._chunks = chunk_text(self.text)
        return self._chunks


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)          # join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z ,\-:&]{2,60}"            # "3.1 Results"
    r"|(?:ABSTRACT|INTRODUCTION|RELATED WORK|BACKGROUND|METHODS?|METHODOLOGY|"
    r"EXPERIMENTS?|RESULTS|DISCUSSION|CONCLUSIONS?|REFERENCES|APPENDIX)\b.*"
    r"|(?:Abstract|Introduction|Related Work|Background|Methods?|Methodology|"
    r"Experiments?|Results|Discussion|Conclusions?|References|Appendix)\s*$)\s*$",
    re.MULTILINE,
)


def count_sections(text: str) -> int:
    """Approximate number of section headings in raw PDF text."""
    return max(1, len(_HEADING_RE.findall(text)))


def chunk_text(text: str, size: int = config.CHUNK_SIZE_WORDS,
               overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def load_pdf(file) -> Document:
    """`file` can be a path or a file-like object (e.g. Streamlit upload)."""
    from pypdf import PdfReader
    reader = PdfReader(file)
    pages = [(p.extract_text() or "") for p in reader.pages]
    text = "\n".join(pages)
    title = ""
    try:
        title = (reader.metadata.title or "") if reader.metadata else ""
    except Exception:
        pass
    if not title or title.strip().lower() in ("untitled", "microsoft word"):
        first = [l.strip() for l in text.splitlines() if l.strip()]
        title = first[0][:120] if first else "Uploaded PDF"
    if len(text.strip()) < 200:
        raise ValueError("Could not extract text from this PDF (is it a scanned image?).")
    return Document(text, title=title)
