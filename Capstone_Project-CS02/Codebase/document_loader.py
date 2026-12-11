"""Load input profiles (.txt / .pdf / .docx) as plain text using LlamaIndex readers."""
from pathlib import Path

from llama_index.core import SimpleDirectoryReader

SUPPORTED = {".txt", ".pdf", ".docx"}


def list_inputs(path: str) -> list[Path]:
    """Return [file] for a file path, or all supported files (sorted) in a folder."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Input path not found: {path}")
    if p.is_file():
        if p.suffix.lower() not in SUPPORTED:
            raise SystemExit(f"Unsupported file type {p.suffix}; use {sorted(SUPPORTED)}")
        files = [p]
    else:
        files = sorted(f for f in p.iterdir()
                       if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No supported files in {path}")
    return files


def load_text(file: Path) -> str:
    """Load ONE file as plain text (PDFs return one Document per page, so they are joined)."""
    docs = SimpleDirectoryReader(input_files=[str(file)]).load_data()
    text = "\n".join(d.text for d in docs).strip()
    if not text:
        raise ValueError(f"No text extracted from {file.name} (scanned PDF?)")
    return text
