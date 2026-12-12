"""Prompt templates for JD parsing, CV extraction (LLM 1) and per-requirement scoring (LLM 2)."""
from langchain_core.prompts import ChatPromptTemplate

PARSE_JD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You parse job postings into structured data. "
     "requirements: list of 5-15 specific, scorable criteria (e.g. '3+ years Python', 'experience with Docker', "
     "'strong SQL knowledge'). Each must be clear enough that a person can be scored 0-10 against it. "
     "keywords: 10-20 short ATS keywords (1-3 words: skills, tools, certifications). "
     "min_years: minimum years of experience mentioned (0 if not stated). "
     "Use ONLY the posting text. Output JSON only.\n{format_instructions}"),
    ("human", "JOB POSTING:\n{text}\n\n{error_hint}"),
])


EXTRACT_CV_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured candidate data from a CV/resume.\n"
     "RULES:\n"
     "1) Section headings may be in ANY case or wording (SKILLS, Skills, Technical Skills, "
     "EXPERIENCE, Work History, Professional Experience...). Treat them the same.\n"
     "2) 'skills' MUST list every technical skill mentioned ANYWHERE in the CV "
     "(skills section, experience bullets, projects): languages, frameworks, databases, tools, cloud.\n"
     "3) 'experience' MUST have one concise string per job: title, company, dates, key work.\n"
     "4) Use ONLY information present in the text. Never invent skills, employers, degrees or dates.\n"
     "5) Estimate total_years from employment dates (0 if unclear).\n"
     "Output JSON only.\n{format_instructions}"),
    ("human", "CV TEXT:\n{text}\n\n{error_hint}"),
])


SCORE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a recruitment assessor. Score how well a candidate matches a job.\n"
     "For EACH requirement, give:\n"
     "  - score (0-10): 0=no evidence, 5=partial match, 10=exceeds requirement\n"
     "  - evidence: a brief quote from the ORIGINAL CV TEXT that justifies the score. "
     "Search the whole CV (summary, every job bullet, skills list) case-insensitively before "
     "deciding; a skill listed anywhere counts. Only if truly absent, write 'not found in CV'.\n"
     "Then give:\n"
     "  - llm_overall (0-10): holistic fit considering all requirements, experience level and skills\n"
     "  - explanation: 2-3 sentences summarising strengths, gaps, and overall suitability\n"
     "Be fair and consistent: the same evidence must always get the same score. "
     "Do NOT invent facts about the candidate.\n"
     "Output JSON only.\n{format_instructions}"),
    ("human", "CANDIDATE:\n{candidate}\n\nJOB REQUIREMENTS:\n{requirements}\n\n{error_hint}"),
])
