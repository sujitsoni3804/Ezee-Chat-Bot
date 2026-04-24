import re
import hashlib
from scripts.config import CHUNK_SIZE, CHUNK_OVERLAP

def _clean_text(text: str) -> str:
    # Collapse excessive blank lines (3+ → 2)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Collapse mid-line whitespace runs
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def _split_into_sentences(text: str) -> list[str]:
    # Protect common abbreviations from being split
    abbrevs = r'(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e|Fig|vol|pp|No)\.'
    text = re.sub(abbrevs, lambda m: m.group().replace('.', '<DOT>'), text)

    # Split on sentence-ending punctuation followed by space + capital letter OR end-of-string
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"])', text)

    # Restore protected dots
    return [s.replace('<DOT>', '.').strip() for s in sentences if s.strip()]


def _split_paragraphs(text: str) -> list[str]:
    """Split on blank lines (\\n\\n) to get natural paragraph boundaries."""
    return [p.strip() for p in re.split(r'\n\n+', text) if p.strip()]


def _fingerprint(text: str) -> str:
    """MD5 fingerprint used as a stable chunk ID for deduplication."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:12]

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    source_name: str = "",
    doc_type: str = "",
) -> list[dict]:
    if not text or not text.strip():
        return []

    try:
        text = _clean_text(text)
        paragraphs = _split_paragraphs(text)

        raw_chunks: list[str] = []  # just the text strings before metadata
        current_chunk = ""
        current_sentences: list[str] = []

        for para_idx, para in enumerate(paragraphs):
            sentences = _split_into_sentences(para)

            for sent in sentences:
                # If adding this sentence stays within budget, accumulate it
                if len(current_chunk) + len(sent) + 1 <= chunk_size:
                    current_sentences.append(sent)
                    current_chunk = " ".join(current_sentences)
                else:
                    # Flush the current chunk if it has content
                    if current_chunk.strip():
                        raw_chunks.append(current_chunk.strip())

                    # --- Sentence-level overlap ---
                    overlap_sentences: list[str] = []
                    overlap_len = 0
                    for s in reversed(current_sentences):
                        if overlap_len + len(s) + 1 <= chunk_overlap:
                            overlap_sentences.insert(0, s)
                            overlap_len += len(s) + 1
                        else:
                            break

                    # Start the new chunk from the overlap
                    current_sentences = overlap_sentences + [sent]
                    current_chunk = " ".join(current_sentences)

            # Paragraph boundary: flush if large enough
            if current_chunk and len(current_chunk) >= chunk_size // 2:
                raw_chunks.append(current_chunk.strip())
                current_sentences = []
                current_chunk = ""

        # Flush any remaining content
        if current_chunk.strip():
            raw_chunks.append(current_chunk.strip())

        # --- Deduplication ---
        seen: set[str] = set()
        deduped: list[str] = []
        for c in raw_chunks:
            fp = _fingerprint(c)
            if fp not in seen:
                seen.add(fp)
                deduped.append(c)

        # --- Attach metadata ---
        total = len(deduped)
        chunks_with_meta: list[dict] = []
        for idx, chunk_text_val in enumerate(deduped):
            meta = {
                "chunk_index": idx,
                "total_chunks": total,
                "chunk_id": _fingerprint(chunk_text_val),
                "position": "start" if idx == 0 else ("end" if idx == total - 1 else "middle"),
                "char_count": len(chunk_text_val),
                "word_count": len(chunk_text_val.split()),
            }
            if source_name:
                meta["source"] = source_name
            if doc_type:
                meta["doc_type"] = doc_type

            chunks_with_meta.append({"text": chunk_text_val, "metadata": meta})

        return chunks_with_meta

    except Exception as e:
        print(f"Error chunking text: {e}")
        return []
