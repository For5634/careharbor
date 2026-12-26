"""Explicit Markdown boundaries for curated passages, sliding windows elsewhere."""
import re


def _sections(content: str):
    """Keep delimiter examples in Markdown code fences as literal text."""
    if "<!-- mb:chunk -->" not in content:
        yield content
        return
    start = 0
    offset = 0
    fence = ""
    for line in content.splitlines(keepends=True):
        stripped = line.strip()
        if fence:
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = ""
        elif marker := re.match(r"`{3,}|~{3,}", stripped):
            fence = marker.group()
        elif stripped == "<!-- mb:chunk -->":
            yield content[start:offset]
            start = offset + len(line)
        offset += len(line)
    yield content[start:]


def chunk_text(content: str, size: int, overlap: int) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("invalid chunk size or overlap")
    chunks = []
    for section in _sections(content or ""):
        text = re.sub(r"\s+", " ", section).strip()
        for start in range(0, len(text), size - overlap):
            chunks.append(text[start:start + size])
            if start + size >= len(text):
                break
    return chunks
