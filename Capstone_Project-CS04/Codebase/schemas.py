"""Pydantic schemas for the medical entities extracted from patient notes (text LLM output).

Every field has a default, so a model that leaves something out (or returns null) still
produces a valid object; validators clean the values before they are used.
"""
from pydantic import BaseModel, Field, field_validator, model_validator


class Medication(BaseModel):
    """One medicine as written in the notes (dose and frequency are kept verbatim, then normalised)."""
    name: str = ""
    dose: str = ""
    frequency: str = ""


class LabResult(BaseModel):
    """One lab value; flag is 'high', 'low', 'normal' or 'pending' when the notes say so."""
    test: str = ""
    value: str = ""
    unit: str = ""
    flag: str = ""


class MedicalEntities(BaseModel):
    """Key medical entities from one patient record (all optional)."""
    age: str = Field("", description="age with unit, e.g. '4 years' or '9 months'")
    sex: str = Field("", description="male / female / unknown")
    chief_complaint: str = ""
    symptoms: list[str] = Field(default_factory=list, description="current symptoms and exam findings")
    conditions: list[str] = Field(default_factory=list, description="past history and diagnoses")
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    vitals: dict[str, str] = Field(default_factory=dict, description="e.g. {'heart rate': '138 bpm'}")
    labs: list[LabResult] = Field(default_factory=list)
    imaging: list[str] = Field(default_factory=list, description="imaging ordered or reported in the notes")
    assessment: str = ""
    plan: str = ""

    @model_validator(mode="before")
    @classmethod
    def none_to_default(cls, data):
        """Drop null values so the field defaults apply (models often return null for 'missing')."""
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data

    @field_validator("age", "sex", "chief_complaint", "assessment", "plan", mode="before")
    @classmethod
    def join_text(cls, value):
        """Text fields: a list (small models often return the plan as bullets) is joined with '; '."""
        if isinstance(value, list):
            return "; ".join(str(v).strip() for v in value if str(v).strip())
        return "" if value is None else str(value)

    @field_validator("symptoms", "conditions", "allergies", "imaging", mode="before")
    @classmethod
    def clean_list(cls, value):
        """Accept a single string, strip items, drop empties and case-insensitive duplicates."""
        if isinstance(value, str):
            value = [value]
        seen, out = set(), []
        for item in value or []:
            text = str(item).strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                out.append(text)
        return out

    @field_validator("vitals", mode="before")
    @classmethod
    def clean_vitals(cls, value):
        """Vitals as {name: value} strings; a list of {'name','value'} pairs is converted too."""
        if isinstance(value, list):
            value = {str(v.get("name", "")): str(v.get("value", "")) for v in value if isinstance(v, dict)}
        return {str(k).strip().lower(): str(v).strip() for k, v in (value or {}).items() if str(v).strip()}
