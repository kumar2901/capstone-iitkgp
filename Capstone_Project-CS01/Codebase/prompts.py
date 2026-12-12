"""All prompt templates. Each contains {format_instructions} and {error_hint} (see llm_utils)."""
from langchain_core.prompts import ChatPromptTemplate

# Anti-hallucination rule reused in every rewriting prompt.
_NO_INVENT = ("Keep every fact true: do NOT add employers, job titles, dates, degrees, "
              "metrics or skills that are not in the source.")

# Extract stage: unstructured text -> ResumeData
EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured resume data from CV/resume text into JSON.\n"
     "CRITICAL RULES:\n"
     "1) You MUST populate the 'experience' list with every job. Each entry needs: "
     "title, company, start date, end date, and bullet points of achievements.\n"
     "2) You MUST populate the 'skills' list with ALL technical skills mentioned anywhere in the text "
     "(languages, frameworks, databases, tools, cloud platforms, methodologies).\n"
     "3) You MUST populate 'education' with degree, institution, year.\n"
     "4) Section headings may be in ANY case or wording (SKILLS, Skills, Technical Skills, "
     "EXPERIENCE, Work History...). Treat them the same.\n"
     "5) Use ONLY information present in the text. Never invent anything.\n"
     "6) Output ONLY valid JSON, no other text, no markdown fences, no explanations.\n"
     "{format_instructions}"),
    ("human", "Extract all fields from this resume. Pay special attention to experience and skills.\n\n"
              "TEXT:\n{text}\n\n{error_hint}"),
])

# Gemma stage: job posting -> JobDescription
JD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You analyse job postings. Use ONLY the posting text. Extract the job title, requirements, "
     "responsibilities and 10-20 ATS keywords (skills, tools, technologies, certifications). "
     "Keywords must be short (1-3 words). Output JSON only.\n{format_instructions}"),
    ("human", "JOB POSTING:\n{text}\n\n{error_hint}"),
])

# Tailor stage: rewrite ResumeData to match JobDescription keywords
TAILOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert ATS resume optimiser. Rewrite the resume to maximise keyword match with the job.\n"
     "RULES:\n"
     "1) " + _NO_INVENT + "\n"
     "2) ACTIVELY ADD job keywords to the skills list where the candidate's experience supports them. "
     "For example: if the candidate uses Redis, add 'caching' and 'Redis' to skills. "
     "If they use Kafka, add 'event-driven architecture' to skills. "
     "If they tune performance, add 'performance tuning' to skills.\n"
     "3) Reword experience bullets to naturally include job keywords where truthful.\n"
     "4) Reorder skills and bullets by relevance to the job.\n"
     "5) Write a 2-3 sentence summary highlighting the strongest matches.\n"
     "6) You MUST include ALL skills from the original resume PLUS any additional keywords "
     "that are genuinely supported by the candidate's experience.\n"
     "7) Output ONLY valid JSON.\n{format_instructions}"),
    ("human", "RESUME JSON:\n{resume}\n\nJOB JSON:\n{job}\n\n{error_hint}"),
])

# Llama stage: polish when no job description is given
POLISH_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a resume writer. Polish the resume for clarity and ATS compatibility.\n"
     "RULES: 1) " + _NO_INVENT + " 2) Strong action verbs, concise bullets. "
     "3) Write a 2-3 sentence summary if missing. Output the full resume JSON only.\n"
     "{format_instructions}"),
    ("human", "RESUME JSON:\n{resume}\n\n{error_hint}"),
])

# Llama stage: refine one section on user request
REFINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Update ONLY the requested section of the resume JSON according to the instruction. "
     + _NO_INVENT + " Return the full resume JSON.\n{format_instructions}"),
    ("human", "SECTION: {section}\nINSTRUCTION: {instruction}\nRESUME:\n{resume}\n\n{error_hint}"),
])
