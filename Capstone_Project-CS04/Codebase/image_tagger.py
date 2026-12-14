"""Specialised image model: BiomedCLIP zero-shot tagging (modality, findings, age group).

BiomedCLIP (Microsoft, trained on 15M PubMed figure-caption pairs) embeds an image and short
text labels in the same space; the softmax over image-label similarities ranks the labels.
It runs locally on CPU (~0.8 GB download on first use) and gives the conversation a second,
independent opinion next to the general vision LLM:
  1) modality: chest X-ray / brain MRI / CT / histopathology / skin photo
  2) findings: candidate abnormalities for that modality (plus 'normal')
  3) age group (chest X-ray only): child vs adult, used by the cross-modal check
  4) notes hypothesis check: the finding named in the notes vs 'normal' (binary). On the sample
     X-rays the free multi-class tags confused pediatric pneumonia with cardiomegaly, while
     the binary 'pneumonia vs normal' comparison separated them; the notes supply the hypothesis,
     the image model only has to confirm or reject it.
Probabilities are relative to the fixed label set (zero-shot, not calibrated): they are tags
to be cross-checked, not a diagnosis.
"""
import logging
from dataclasses import dataclass, field

from PIL import Image

log = logging.getLogger(__name__)

PROMPT = "this is a photo of {}"      # template used in the BiomedCLIP paper
MODALITIES = {
    "chest X-ray": "a chest X-ray",
    "brain MRI": "a brain MRI scan",
    "CT scan": "a CT scan",
    "histopathology": "a histopathology slide",
    "skin photo": "a dermoscopy photo of a skin lesion",
}
FINDINGS = {
    "chest X-ray": {
        "normal": "a normal chest X-ray with clear lungs",
        "pneumonia / consolidation": "a chest X-ray showing pneumonia with lung consolidation",
        "pleural effusion": "a chest X-ray showing pleural effusion",
        "cardiomegaly": "a chest X-ray showing cardiomegaly",
        "pneumothorax": "a chest X-ray showing pneumothorax",
        "lung nodule / mass": "a chest X-ray showing a lung nodule or mass",
    },
    "brain MRI": {
        "normal": "a normal brain MRI",
        "brain tumor": "a brain MRI showing a brain tumor",
        "stroke / infarct": "a brain MRI showing an ischemic stroke",
        "hemorrhage": "a brain MRI showing intracranial hemorrhage",
    },
    "CT scan": {
        "normal": "a normal CT scan",
        "mass / tumor": "a CT scan showing a mass or tumor",
        "hemorrhage": "a CT scan showing hemorrhage",
        "fracture": "a CT scan showing a fracture",
    },
}
AGE_GROUPS = {"child": "a pediatric chest X-ray of a young child",
              "adult": "a chest X-ray of an adult"}


@dataclass
class ImageTags:
    """BiomedCLIP output: best modality, ranked findings and (chest X-ray) age group."""
    modality: str
    modality_prob: float
    findings: list[tuple[str, float]] = field(default_factory=list)
    age_group: tuple[str, float] | None = None
    verified: dict[str, float] = field(default_factory=dict)   # notes finding -> P(finding vs normal)

    def top_finding(self) -> tuple[str, float] | None:
        """Most likely finding label and its probability (None if the modality has no label set)."""
        return self.findings[0] if self.findings else None

    def prob(self, label: str) -> float:
        """Probability of one finding label (0 if not scored)."""
        return dict(self.findings).get(label, 0.0)

    def format(self) -> str:
        """Context block, e.g. 'modality = chest X-ray (0.98); findings: pneumonia 0.71, ...'."""
        lines = [f"modality = {self.modality} ({self.modality_prob:.2f})"]
        if self.findings:
            lines.append("findings: " + ", ".join(f"{label} {p:.2f}" for label, p in self.findings))
        if self.age_group:
            lines.append(f"age group: {self.age_group[0]} ({self.age_group[1]:.2f})")
        for finding, p in self.verified.items():
            lines.append(f"notes hypothesis '{finding}' vs normal: {p:.2f}")
        return "; ".join(lines)


class BiomedClipTagger:
    """Loads BiomedCLIP once (open_clip) and scores images against text labels."""

    def __init__(self, model_name: str):
        """Download/load the model, its image preprocessing and tokenizer (CPU)."""
        import open_clip
        import torch
        log.info("Loading BiomedCLIP %s ...", model_name)
        self.torch = torch
        self.model, self.preprocess = open_clip.create_model_from_pretrained(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self._text_cache: dict[tuple[str, ...], object] = {}

    def _text_features(self, prompts: tuple[str, ...]):
        """Normalised text embeddings for the prompts (cached: the label sets are fixed)."""
        if prompts not in self._text_cache:
            with self.torch.no_grad():
                feats = self.model.encode_text(self.tokenizer(list(prompts), context_length=256))
            self._text_cache[prompts] = feats / feats.norm(dim=-1, keepdim=True)
        return self._text_cache[prompts]

    def scores(self, image: Image.Image, labels: dict[str, str]) -> list[tuple[str, float]]:
        """Zero-shot softmax probabilities of `labels` ({short name: description}), highest first."""
        prompts = tuple(PROMPT.format(d) for d in labels.values())
        with self.torch.no_grad():
            img = self.model.encode_image(self.preprocess(image.convert("RGB")).unsqueeze(0))
            img = img / img.norm(dim=-1, keepdim=True)
            logits = self.model.logit_scale.exp() * img @ self._text_features(prompts).T
            probs = logits.softmax(dim=-1)[0].tolist()
        return sorted(zip(labels.keys(), probs), key=lambda x: x[1], reverse=True)

    def tag(self, image: Image.Image) -> ImageTags:
        """Modality first, then that modality's findings (and age group for chest X-rays)."""
        modality, m_prob = self.scores(image, MODALITIES)[0]
        tags = ImageTags(modality, m_prob)
        if modality in FINDINGS:
            tags.findings = self.scores(image, FINDINGS[modality])
        if modality == "chest X-ray":
            tags.age_group = self.scores(image, AGE_GROUPS)[0]
        return tags


_TAGGER: BiomedClipTagger | None = None


def verify_finding(image: Image.Image, tags: ImageTags, finding: str) -> float | None:
    """P(image shows `finding` rather than a normal study), binary zero-shot; stored in tags.verified.
    None if the tagger is not loaded or the finding is not in this modality's label set."""
    labels = FINDINGS.get(tags.modality, {})
    if _TAGGER is None or finding not in labels or finding == "normal":
        return None
    if finding not in tags.verified:
        scores = dict(_TAGGER.scores(image, {finding: labels[finding], "normal": labels["normal"]}))
        tags.verified[finding] = scores[finding]
    return tags.verified[finding]


def tag_image(image: Image.Image, mode: str, model_name: str) -> ImageTags | None:
    """Tag an image with BiomedCLIP. mode: 'none' -> skip, 'auto' -> skip quietly if unavailable,
    'biomedclip' -> required (raises). Returns None when skipped."""
    global _TAGGER
    if mode == "none":
        return None
    try:
        if _TAGGER is None:
            _TAGGER = BiomedClipTagger(model_name)
        return _TAGGER.tag(image)
    except Exception as exc:  # torch/open_clip missing or weights not downloadable
        if mode == "biomedclip":
            raise SystemExit(f"BiomedCLIP unavailable: {exc}. Install requirements or use --tagger none")
        log.warning("BiomedCLIP unavailable (%s); continuing with the vision LLM only", str(exc)[:120])
        return None
