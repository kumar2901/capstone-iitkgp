"""Semantic search over the patient notes: split into numbered snippets, encode, retrieve per question.

Encoder (chosen with --encoder):
  biobert  -> Sentence Transformers with a BioBERT sentence model (NOTE_ENCODER_MODEL in config),
              cosine similarity of normalised embeddings. Understands that 'breathing fast' is
              close to 'Respiratory Rate: 42' or 'antibiotic' to 'amoxicillin'.
  lexical  -> TF-IDF cosine in pure Python (no download), used as the fallback.
  auto     -> biobert if sentence-transformers and the model load, else lexical.
Snippets carry IDs [N1], [N2] ... so answers can cite the exact note text they used.
Only de-identified text is indexed.
"""
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

log = logging.getLogger(__name__)

# "Vital Signs:" / "Heart Rate: 138 bpm" -> a label at the start of a line starts a new statement
_LABEL = re.compile(r"^[A-Z][A-Za-z0-9 /()&'\-]{1,40}:")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MAX_SNIPPET_CHARS = 260
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "with",
         "what", "which", "does", "do", "did", "has", "have", "how", "any", "there", "this", "that",
         "patient", "his", "her", "he", "she", "it", "be", "at", "by", "as", "from", "per"}


@dataclass
class Snippet:
    """One retrievable piece of the notes with its citation ID (e.g. 'N3')."""
    id: str
    text: str


def chunk_notes(text: str) -> list[Snippet]:
    """Split notes into statements: one per labelled line or bullet (bullets keep their section
    header, e.g. 'Vital Signs: Heart Rate: 138 bpm'); wrapped lines are joined; long statements
    are split into sentences."""
    statements: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        header, current = "", None
        for line in block.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(("- ", "* ", "• ")):
                if current:
                    statements.append(current)
                current = f"{header} {s[2:].strip()}".strip()
            elif _LABEL.match(s):
                if current:
                    statements.append(current)
                if s.endswith(":"):          # section header only, e.g. "Vital Signs:"
                    header, current = s, None
                else:
                    header, current = "", s
            else:
                current = f"{current} {s}" if current else s
        if current:
            statements.append(current)
    pieces: list[str] = []
    for st in statements:
        pieces.extend(_SENTENCE_END.split(st) if len(st) > MAX_SNIPPET_CHARS else [st])
    return [Snippet(f"N{i}", p.strip()) for i, p in enumerate(pieces, 1) if p.strip()]


_SUFFIXES = ("ations", "ation", "ies", "ing", "ic", "ed", "es", "s", "y")


def _stem(token: str) -> str:
    """Light suffix stripping so 'allergic'/'allergies' -> 'allerg' (keeps stems >= 4 letters)."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _tokens(text: str) -> list[str]:
    """Lower-case, lightly stemmed word tokens without stop words (for the lexical index)."""
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class LexicalIndex:
    """TF-IDF + cosine similarity; no model download needed."""
    name = "lexical TF-IDF"

    def __init__(self, snippets: list[Snippet]):
        """Pre-compute IDF weights and one sparse vector per snippet."""
        self.snippets = snippets
        docs = [Counter(_tokens(s.text)) for s in snippets]
        n = len(docs) or 1
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vectors = [self._vector(d) for d in docs]

    def _vector(self, counts: Counter) -> dict[str, float]:
        """L2-normalised TF-IDF vector for a token Counter (unknown tokens get weight 0)."""
        vec = {t: c * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int) -> list[tuple[Snippet, float]]:
        """Top-k snippets by cosine similarity with the query (snippets sharing no word are dropped)."""
        q = self._vector(Counter(_tokens(query)))
        scored = [(s, sum(w * vec.get(t, 0.0) for t, w in q.items())) for s, vec in zip(self.snippets, self.vectors)]
        return [x for x in sorted(scored, key=lambda x: x[1], reverse=True)[:k] if x[1] > 0]


class EmbeddingIndex:
    """Sentence Transformers (BioBERT sentence model) embeddings + cosine similarity."""
    _models: dict = {}   # loaded once per process, shared by every index

    def __init__(self, snippets: list[Snippet], model_name: str):
        """Load the encoder (cached) and embed every snippet."""
        from sentence_transformers import SentenceTransformer
        if model_name not in self._models:
            log.info("Loading note encoder %s ...", model_name)
            self._models[model_name] = SentenceTransformer(model_name, device="cpu")
        self.model = self._models[model_name]
        self.name = f"BioBERT embeddings ({model_name.split('/')[-1]})"
        self.snippets = snippets
        self.matrix = self.model.encode([s.text for s in snippets], normalize_embeddings=True,
                                        show_progress_bar=False)

    def search(self, query: str, k: int) -> list[tuple[Snippet, float]]:
        """Top-k snippets by cosine similarity (embeddings are unit length -> dot product)."""
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.matrix @ q
        order = scores.argsort()[::-1][:k]
        return [(self.snippets[i], float(scores[i])) for i in order]


def build_index(notes: str, encoder: str, model_name: str):
    """Chunk the notes and build the requested index; 'auto'/'biobert' fall back to lexical on error."""
    snippets = chunk_notes(notes)
    if encoder in ("auto", "biobert") and snippets:
        try:
            return EmbeddingIndex(snippets, model_name)
        except Exception as exc:  # package missing, no network for the first download, ...
            log.warning("BioBERT encoder unavailable (%s); using lexical TF-IDF retrieval", str(exc)[:120])
    return LexicalIndex(snippets)


ATTRIBUTION_THRESHOLD = 0.50   # TF-IDF cosine; calibrated on sample answers: restatements 0.64-0.79,
                               # unrelated sentences <= 0.39 (0.45 let a record title through live)


def _is_title(text: str) -> bool:
    """True for a record/section title line: all capitals with no digits and no ':'."""
    return text.isupper() and ":" not in text and not any(ch.isdigit() for ch in text)


def attribute_sources(answer: str, snippets: list[Snippet]) -> list[tuple[str, Snippet, float]]:
    """Code-side attribution: for each answer sentence, the note snippet it restates ->
    [(sentence, snippet, score)]. Lexical overlap is used on purpose: retrieval needs meaning
    (BioBERT, paraphrased questions) but a restated fact shares its words with the source.
    Works even when the LLM forgets to cite, so every answer can list its note evidence.
    Title lines (all capitals, no digits or ':', e.g. 'PATIENT RECORD - BRAIN MRI EVALUATION') carry
    no fact and are skipped; capitalised facts such as 'BP 120/80' or 'CBC: WNL' are kept."""
    facts = [sn for sn in snippets if not _is_title(sn.text)]
    if not facts:
        return []
    index, matches = LexicalIndex(facts), []
    for sentence in _SENTENCE_END.split(re.sub(r"\s+", " ", answer)):
        if len(sentence) < 25 or "healthcare professional" in sentence.lower():
            continue                                   # skip fragments and the disclaimer
        best = index.search(sentence, 1)
        if best and best[0][1] >= ATTRIBUTION_THRESHOLD:
            matches.append((sentence, best[0][0], best[0][1]))
    return matches


def format_evidence(results: list[tuple[Snippet, float]]) -> str:
    """Retrieved snippets as citation lines: '[N3] (0.71) Respiratory Rate: 42 breaths/min'."""
    return "\n".join(f"[{s.id}] ({score:.2f}) {s.text}" for s, score in results)
