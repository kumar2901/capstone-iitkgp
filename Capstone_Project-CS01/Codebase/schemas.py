"""Pydantic schemas: the typed contract passed between all pipeline stages."""
from pydantic import BaseModel, Field, field_validator


class _Base(BaseModel):
    """Base model: converts null values from small LLMs into field defaults."""

    @field_validator("*", mode="before")
    @classmethod
    def none_to_default(cls, v, info):
        """Small LLMs emit null for empty fields; fall back to the field's own default."""
        if v is None:
            return cls.model_fields[info.field_name].get_default(call_default_factory=True)
        return v


class Contact(_Base):
    """Candidate contact details."""
    name: str = ""; email: str = ""; phone: str = ""; location: str = ""
    links: list[str] = Field(default_factory=list)


class Education(_Base):
    """One education entry."""
    degree: str = ""; institution: str = ""; year: str = ""; details: str = ""


class Experience(_Base):
    """One job entry with achievement bullets."""
    title: str = ""; company: str = ""; start: str = ""; end: str = ""
    bullets: list[str] = Field(default_factory=list)


class Project(_Base):
    """One project entry."""
    name: str = ""; description: str = ""; tech: list[str] = Field(default_factory=list)


class ResumeData(_Base):
    """Complete structured resume."""
    contact: Contact = Field(default_factory=Contact)
    summary: str = ""
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)


class JobDescription(_Base):
    """Structured job posting."""
    title: str = ""
    requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
