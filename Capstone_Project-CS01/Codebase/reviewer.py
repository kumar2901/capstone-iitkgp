"""Stage 5 (Llama): interactive terminal review loop to refine the generated resume."""
import re

from ats import ats_report, format_report
from llm_utils import structured_call
from prompts import REFINE_PROMPT
from schemas import Education, JobDescription, ResumeData
from tailor import lock_facts

HELP = ("Commands:\n"
        "  show                          print the current resume JSON\n"
        "  ats                           ATS keyword score (needs --jd)\n"
        "  edit <section> <instruction>  LLM rewrites one section, e.g. edit summary make it shorter\n"
        "  set <section> <text>          manual replace:\n"
        "      set summary <text> | set skills a, b | set achievements a; b\n"
        "      set contact name: X email: Y phone: Z location: City, Country links: url1, url2\n"
        "      set education degree: B.Tech institution: PIT year: 2021 | degree: MBA institution: IIM year: 2024\n"
        "  done                          finish and write files")


def _list_sections() -> list[str]:
    """Names of editable resume sections."""
    return list(ResumeData.model_fields)


def apply_edit(llm, resume: ResumeData, section: str, instruction: str, retries: int = 3) -> ResumeData:
    """Ask the LLM to rewrite ONE section; every other section is kept from `resume`."""
    refined = structured_call(llm, REFINE_PROMPT, ResumeData,
                              {"section": section, "instruction": instruction,
                               "resume": resume.model_dump_json()}, retries)
    updated = resume.model_copy(deep=True)
    setattr(updated, section, getattr(refined, section))
    # Experience edits may change bullets only; facts (company/title/dates) stay locked.
    return lock_facts(resume, updated) if section == "experience" else updated


_CONTACT_KEYS = {"name": "name", "email": "email", "phone": "phone", "location": "location",
                 "address": "location", "links": "links", "link": "links"}
_EDUCATION_KEYS = {"degree": "degree", "institution": "institution", "college": "institution",
                   "university": "institution", "school": "institution", "year": "year",
                   "details": "details", "detail": "details"}


def parse_pairs(text: str, keymap: dict) -> dict:
    """Parse 'key: value key2: value2' text into {field: value} using `keymap` (alias -> field).

    Only keys present in `text` are returned; commas/semicolons around values are trimmed.
    """
    pattern = r"\b(" + "|".join(keymap) + r")\s*:\s*"
    parts = re.split(pattern, text, flags=re.IGNORECASE)  # [pre, key, value, key, value, ...]
    values = {keymap[k.lower()]: v.strip().strip(",;") for k, v in zip(parts[1::2], parts[2::2])}
    if not values:
        raise ValueError(f"use 'key: value' pairs with keys: {', '.join(keymap)}")
    return values


def parse_contact(text: str) -> dict:
    """Parse contact text (name/email/phone/location|address/links) into Contact fields."""
    values = parse_pairs(text, _CONTACT_KEYS)
    if "links" in values:
        values["links"] = [x for x in re.split(r"[,\s]+", values["links"]) if x]
    return values


def parse_education(text: str) -> list[Education]:
    """Parse education text; separate several entries with '|'.

    Example: 'degree: B.Tech CS institution: PIT year: 2021 | degree: MBA institution: IIM year: 2024'
    """
    return [Education(**parse_pairs(chunk, _EDUCATION_KEYS)) for chunk in text.split("|") if chunk.strip()]


def apply_set(resume: ResumeData, section: str, text: str) -> ResumeData:
    """Manually replace a section (summary, skills, achievements) or update contact fields."""
    updated = resume.model_copy(deep=True)
    if section == "contact":
        updated.contact = updated.contact.model_copy(update=parse_contact(text))
    elif section == "education":
        updated.education = parse_education(text)  # replaces the whole education list
    elif section == "summary":
        updated.summary = text
    elif section in ("skills", "achievements"):
        sep = ";" if section == "achievements" else ","
        setattr(updated, section, [x.strip() for x in text.split(sep) if x.strip()])
    else:
        raise ValueError("set supports: contact, education, summary, skills, achievements (use edit for the rest)")
    return updated


def review_loop(llm, resume: ResumeData, jd: JobDescription | None = None, retries: int = 3) -> ResumeData:
    """Run the interactive review prompt until the user types 'done' (or input ends)."""
    print(HELP)
    while True:
        try:
            cmd = input("review> ").strip()
        except EOFError:
            return resume
        if not cmd:
            continue
        if cmd == "done":
            return resume
        if cmd == "show":
            print(resume.model_dump_json(indent=2))
        elif cmd == "ats":
            print(format_report(ats_report(resume, jd)) if jd else "No job description (--jd) given.")
        elif cmd.startswith(("edit ", "set ")):
            verb, _, rest = cmd.partition(" ")
            section, _, arg = rest.partition(" ")
            if section not in _list_sections() or not arg:
                print(f"Usage: {verb} <section> <text>. Sections: {', '.join(_list_sections())}")
                continue
            try:
                resume = (apply_edit(llm, resume, section, arg, retries) if verb == "edit"
                          else apply_set(resume, section, arg))
                print(f"Updated '{section}'." + (f"  ATS: {ats_report(resume, jd)['score']}%" if jd else ""))
            except Exception as exc:  # keep the loop alive on LLM/validation errors
                print(f"Could not apply change: {exc}")
        else:
            print(HELP)
