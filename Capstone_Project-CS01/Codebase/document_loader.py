"""Load input profiles (.txt / .pdf / .docx) as plain text using LlamaIndex readers."""
import re
import unicodedata
from pathlib import Path

from llama_index.core import SimpleDirectoryReader

# Extensions are compared in lowercase, so .PDF / .Docx / .TXT are accepted too.
SUPPORTED = {".txt", ".pdf", ".docx"}

# Typographic characters that PDF/DOCX exports commonly contain -> plain ASCII.
_CHAR_MAP = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "•": "-", "●": "-", " ": " ",
})


def normalize_text(text: str) -> str:
    """Clean extracted text so parsing and keyword matching are reliable.

    - NFKC folds ligatures and compatibility forms (e.g. 'ﬁ' -> 'fi', 'ﬂ' -> 'fl'),
      so 'Airﬂow' becomes 'Airflow' and matches the keyword 'airflow'.
    - Unicode dashes, smart quotes, bullets and non-breaking spaces become ASCII.
    - Runs of spaces/tabs and 3+ blank lines are collapsed.
    Letter case is preserved here; all matching code lowercases before comparing.
    """
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def list_inputs(path: str) -> list[Path]:
    """Return [file] for a file path, or all supported files (sorted, case-insensitive) in a folder."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Input path not found: {path}")
    if p.is_file():
        if p.suffix.lower() not in SUPPORTED:
            raise SystemExit(f"Unsupported file type {p.suffix}; use {sorted(SUPPORTED)}")
        files = [p]
    else:
        files = sorted((f for f in p.iterdir()
                        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in SUPPORTED),
                       key=lambda f: f.name.lower())
    if not files:
        raise SystemExit(f"No supported files in {path}")
    return files


def load_text(file: Path) -> str:
    """Load ONE file as normalised plain text (PDF pages are joined into one string)."""
    docs = SimpleDirectoryReader(input_files=[str(file)]).load_data()
    text = normalize_text("\n".join(d.text for d in docs))
    if not text:
        raise ValueError(f"No text extracted from {file.name} (scanned PDF?)")
    return text
