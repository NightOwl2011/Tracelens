
import json
import re
from pathlib import Path

from transformers import AutoTokenizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_CHARS = 800
OVERLAP_CHARS = 120
MAX_TOKENS = 240

RAG_DIR = Path(__file__).resolve().parent
CORPUS_DIR = RAG_DIR / "corpus"

CLEANED_DIR = CORPUS_DIR / "cleaned_text"
MANIFEST_FILE = CLEANED_DIR / "manifest.json"
OUTPUT_DIR = CORPUS_DIR / "chunks"
OUTPUT_FILE = OUTPUT_DIR / "chunks.json"


def count_tokens(text, tokenizer):
    """Count tokens including special tokens."""
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )

    return len(encoded["input_ids"])


def exceeds_limit(
    text,
    tokenizer,
    max_chars=MAX_CHARS,
    max_tokens=MAX_TOKENS,
):
    return (
        len(text) > max_chars
        or count_tokens(text, tokenizer) > max_tokens
    )


def split_long_sentence(
    sentence,
    tokenizer,
    max_chars=MAX_CHARS,
    max_tokens=MAX_TOKENS,
):
    """Split a long sentence at word boundaries."""

    words = sentence.split()

    pieces = []
    current = []

    for word in words:

        candidate = " ".join(current + [word])

        if current and exceeds_limit(
            candidate,
            tokenizer,
            max_chars,
            max_tokens,
        ):
            pieces.append(" ".join(current))
            current = [word]

        else:
            current.append(word)

        if exceeds_limit(
            word,
            tokenizer,
            max_chars,
            max_tokens,
        ):
            raise ValueError(
                f"Individual word exceeds chunk limits: {word}"
            )

    if current:
        pieces.append(" ".join(current))

    return pieces


def get_overlap(
    text,
    overlap_chars=OVERLAP_CHARS,
):
    """Get the final words of a chunk for contextual overlap."""

    overlap = text[-overlap_chars:]

    if " " in overlap:
        overlap = overlap.split(" ", 1)[1]

    return overlap.strip()


def split_into_chunks(
    section_text,
    tokenizer,
    max_chars=MAX_CHARS,
    overlap_chars=OVERLAP_CHARS,
    max_tokens=MAX_TOKENS,
):
    """Create overlapping chunks within one document section."""

    paragraphs = re.split(
        r"\n\s*\n",
        section_text.strip(),
    )

    chunks = []
    current_parts = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            paragraph,
        )

        units = []

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            if exceeds_limit(
                sentence,
                tokenizer,
                max_chars,
                max_tokens,
            ):

                units.extend(
                    split_long_sentence(
                        sentence,
                        tokenizer,
                        max_chars,
                        max_tokens,
                    )
                )

            else:
                units.append(sentence)

        for unit in units:

            candidate_parts = current_parts + [unit]

            candidate = "\n\n".join(candidate_parts)

            if current_parts and exceeds_limit(
                candidate,
                tokenizer,
                max_chars,
                max_tokens,
            ):

                previous = "\n\n".join(current_parts)

                chunks.append(previous)

                overlap = get_overlap(
                    previous,
                    overlap_chars,
                )

                current_parts = (
                    [overlap] if overlap else []
                )

                while current_parts and exceeds_limit(
                    "\n\n".join(current_parts + [unit]),
                    tokenizer,
                    max_chars,
                    max_tokens,
                ):

                    current_parts = current_parts[1:]

                current_parts.append(unit)

            else:
                current_parts.append(unit)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def extract_sections(text):
    """Separate a cleaned document using its Markdown headings."""

    sections = []
    current_section = "Introduction"
    current_lines = []

    for line in text.splitlines():

        if line.startswith("## "):

            if current_lines:
                sections.append({
                    "section": current_section,
                    "text": "\n".join(current_lines).strip()
                })

            current_section = line[3:].strip()
            current_lines = []

        elif line.startswith("# "):
            # The document title is already available in the manifest.
            continue

        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "section": current_section,
            "text": "\n".join(current_lines).strip()
        })

    return [
        section for section in sections
        if section["text"]
        and section["section"].casefold() != "search keywords"
    ]


def main():

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8-sig"
    ) as file:
        manifest = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []

    for document in manifest["documents"]:

        source_id = document["source_id"]

        file_path = CLEANED_DIR / document["cleaned_file"]

        text = file_path.read_text(encoding="utf-8")

        sections = extract_sections(text)

        chunk_number = 0

        for section_data in sections:

            section_chunks = split_into_chunks(
                section_data["text"],
                tokenizer
            )

            for chunk_text in section_chunks:

                token_count = count_tokens(
                    chunk_text,
                    tokenizer
                )

                if token_count > MAX_TOKENS:
                    raise ValueError(
                        f"Chunk exceeds token limit: {source_id}"
                    )

                chunk_number += 1

                chunk_id = (
                    f"{source_id}_chunk_{chunk_number:03d}"
                )

                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source_id": source_id,
                        "title": document["title"],
                        "organization": document["organization"],
                        "version": document["version"],
                        "url": document["url"],
                        "section": section_data["section"],
                        "attribution": document["attribution"],
                        "chunk_index": chunk_number,
                        "token_count": token_count
                    }
                })

        print(
            f"Processed {document['title']}: "
            f"{chunk_number} chunks"
        )

    output = {
        "corpus_name": manifest["corpus_name"],
        "model_name": MODEL_NAME,
        "chunk_size_characters": MAX_CHARS,
        "overlap_characters": OVERLAP_CHARS,
        "max_tokens": MAX_TOKENS,
        "chunk_count": len(all_chunks),
        "chunks": all_chunks
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nChunking completed.")
    print("Total chunks:", len(all_chunks))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
