
import json
import re
from pathlib import Path


# Resolve paths relative to this script.
RAG_DIR = Path(__file__).resolve().parent
CORPUS_DIR = RAG_DIR / "corpus"

SOURCE_DIR = CORPUS_DIR / "source_notes"
METADATA_FILE = CORPUS_DIR / "metadata" / "sources.json"
OUTPUT_DIR = CORPUS_DIR / "cleaned_text"


def load_source_registry():
    """Load registered source metadata."""
    with METADATA_FILE.open("r", encoding="utf-8-sig") as file:
        registry = json.load(file)

    sources = {}

    for source in registry["sources"]:
        sources[source["source_id"]] = source

    return sources


def extract_source_id(text):
    """Extract the source ID from a Markdown document."""
    match = re.search(
        r"(?m)^- Source ID:\s*(\S+)\s*$",
        text
    )

    if not match:
        raise ValueError("Source ID missing from document")

    return match.group(1)


def remove_source_information(text):
    """Remove embedded metadata while preserving document content."""
    lines = text.splitlines()
    cleaned_lines = []

    skipping_metadata = False
    metadata_found = False

    for line in lines:
        stripped = line.strip()

        if stripped == "## Source Information":
            skipping_metadata = True
            metadata_found = True
            continue

        if skipping_metadata:
            if stripped.startswith("## "):
                skipping_metadata = False
            else:
                continue

        cleaned_lines.append(line)

    if not metadata_found:
        raise ValueError("Source Information section missing")

    return "\n".join(cleaned_lines)



def clean_markdown(text):
    """Convert Markdown into clean text while preserving headings."""
    text = remove_source_information(text)

    cleaned_lines = []

    for line in text.splitlines():
        stripped = line.strip()

        # Remove Markdown code-fence markers.
        if stripped.startswith("```"):
            continue

        # Preserve heading levels for section-aware chunking.
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.*)$", line)

        if heading:
            line = f"{heading.group(1)} {heading.group(2).strip()}"
        else:
            # Remove bullet and numbered-list markers.
            line = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", line)

        # Preserve link text, remove link destinations.
        line = re.sub(
            r"\[([^\]]+)\]\([^)]+\)",
            r"\1",
            line
        )

        # Remove inline code formatting.
        line = line.replace("`", "")

        # Normalize whitespace.
        line = re.sub(r"\s+", " ", line).strip()

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



def prepare_corpus():
    """Process source notes and save clean text with metadata."""

    sources = load_source_registry()

    note_files = sorted(SOURCE_DIR.glob("*.md"))

    if not note_files:
        raise FileNotFoundError("No Markdown source notes found")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    documents = []
    seen_source_ids = set()

    for note_file in note_files:

        raw_text = note_file.read_text(encoding="utf-8-sig")

        source_id = extract_source_id(raw_text)

        if source_id not in sources:
            raise ValueError(
                f"Unregistered source ID: {source_id}"
            )

        if source_id in seen_source_ids:
            raise ValueError(
                f"Duplicate source ID: {source_id}"
            )

        seen_source_ids.add(source_id)

        clean_text = clean_markdown(raw_text)

        if not clean_text:
            raise ValueError(
                f"Empty cleaned document: {note_file.name}"
            )

        source = sources[source_id]

        output_file = OUTPUT_DIR / f"{source_id}.txt"

        output_file.write_text(
            clean_text,
            encoding="utf-8"
        )

        documents.append({
            "source_id": source_id,
            "original_file": note_file.name,
            "cleaned_file": output_file.name,
            "title": source["title"],
            "organization": source["organization"],
            "version": source["version"],
            "url": source["url"],
            "sections": source["sections"],
            "attribution": source["attribution"],
            "cleaned_characters": len(clean_text)
        })

        print(
            f"Processed: {note_file.name} "
            f"({len(clean_text)} characters)"
        )

    manifest = {
        "corpus_name": "TraceLens HDFS Troubleshooting Knowledge Base",
        "document_count": len(documents),
        "documents": documents
    }

    manifest_path = OUTPUT_DIR / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nCorpus preparation completed.")
    print(f"Documents processed: {len(documents)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    prepare_corpus()
