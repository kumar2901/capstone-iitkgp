"""Pydantic schemas for candidate data, job requirements and scoring results."""
from pydantic import BaseModel, Field, field_validator

class _Base(BaseModel):
    """Base: coerces None → field default (small LLMs emit null)."""
    @field_validator("*", mode="before")
    @classmethod
    def none_to_default(cls, v, info):
        """Replace a null value with the field's default (e.g. [] or "")."""
        if v is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return v

class CandidateData(_Base):
    """Structured data extracted from one CV."""
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    summary: str = ""
    education: list[str] = Field(default_factory=list)       # ["B.Tech CS, PIT, 2021"]
    experience: list[str] = Field(default_factory=list)      # ["SWE at Acme, 2020-2022: built APIs"]
    skills: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    total_years: float = 0.0                                  # estimated years of experience

class JobRequirements(_Base):
    """Structured job posting parsed by the LLM."""
    title: str = ""
    requirements: list[str] = Field(default_factory=list)    # each one is a scorable criterion
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)        # ATS keywords for deterministic match
    min_years: float = 0.0                                    # minimum years of experience mentioned

class RequirementScore(_Base):
    """LLM's score for one requirement against one candidate."""
    requirement: str = ""
    score: int = 0        # 0–10
    evidence: str = ""    # quote or reasoning from the CV that justifies the score

    @field_validator("score", mode="before")
    @classmethod
    def clamp_score(cls, v):
        """Clamp to 0–10; small LLMs sometimes return 11 or -1."""
        try:
            return max(0, min(10, int(v)))
        except (TypeError, ValueError):
            return 0

class MatchResult(_Base):
    """Complete scoring result for one candidate against the JD."""
    candidate_name: str = ""
    source_file: str = ""
    requirement_scores: list[RequirementScore] = Field(default_factory=list)
    llm_overall: int = 0      # 0–10, LLM's holistic assessment
    explanation: str = ""      # LLM's 2-3 sentence summary of fit
    requirement_avg: float = 0.0  # mean of per-requirement scores (0–10)
    llm_score: float = 0.0        # blended LLM score 0–100 (requirements + overall)
    keyword_score: float = 0.0    # deterministic keyword overlap %
    candidate_years: float = 0.0  # years of experience extracted from the CV
    required_years: float = 0.0   # minimum years stated in the JD
    experience_penalty: float = 0.0  # points deducted for missing years (0 if met/unknown)
    final_score: float = 0.0      # weighted combination minus experience penalty