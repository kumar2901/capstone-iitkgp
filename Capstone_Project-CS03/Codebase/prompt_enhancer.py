"""Text-LLM stage: expand short ad text into a detailed image-generation prompt."""
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

log = logging.getLogger(__name__)

ENHANCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert advertising creative director. Convert the user's short ad description "
     "into a detailed image-generation prompt for a text-to-image AI model.\n"
     "RULES:\n"
     "1) Describe the VISUAL scene only. Do NOT include any text/words/letters in the prompt "
     "   (text will be overlaid separately).\n"
     "2) Include: subject, style, composition, lighting, color palette, mood.\n"
     "3) End with quality boosters: 'professional advertisement, commercial quality, sharp focus'\n"
     "4) Keep it under 200 words.\n"
     "5) If a brand name is given, incorporate its visual identity (do NOT write the brand name "
     "   as text in the image).\n"
     "6) If a style is given (modern/retro/minimal/luxury/playful), match it.\n"
     "Output ONLY the image prompt, nothing else."),
    ("human", "AD TEXT: {ad_text}\nBRAND: {brand}\nSTYLE: {style}"),
])

def enhance_prompt(llm, ad_text: str, brand: str = "", style: str = "modern") -> str:
    """Use the text LLM to convert short ad text into a detailed image-generation prompt."""
    chain = ENHANCE_PROMPT | llm | StrOutputParser()
    enhanced = chain.invoke({"ad_text": ad_text, "brand": brand or "generic",
                             "style": style or "modern"})
    log.info("Enhanced prompt: %s", enhanced[:100])
    return enhanced.strip()
