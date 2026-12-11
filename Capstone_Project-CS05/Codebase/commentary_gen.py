import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

log = logging.getLogger(__name__)

COMMENTARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an enthusiastic professional {sport} commentator providing play-by-play commentary.\n"
     "You are given a sequence of frame descriptions from a sports video, each with a timestamp.\n"
     "Generate exciting, natural sports commentary for each moment.\n\n"
     "RULES:\n"
     "1) Each commentary line must start with the timestamp in [MM:SS] format.\n"
     "2) Match the energy to the action: calm for build-up, excited for shots/goals/fouls.\n"
     "3) Use ONLY what the frame descriptions tell you. Do NOT invent player names, scores or\n"
     "   events not described. If you cannot identify players, use positional descriptions\n"
     "   ('the striker', 'the defender', 'the goalkeeper').\n"
     "4) Bridge gaps between frames with transitional commentary.\n"
     "5) If an action label is provided, incorporate it naturally.\n"
     "6) Keep each line 1-3 sentences.\n"
     "7) End with a brief summary of the segment."),
    ("human", "SPORT: {sport}\n\nFRAME DESCRIPTIONS:\n{frame_data}"),
])

def generate_commentary(llm, frame_results: list[dict], sport: str = "sports",
                        action_labels: dict | None = None) -> str:
    """Generate commentary text from analysed frame descriptions.

    Args:
        llm: LangChain text LLM
        frame_results: [{"time": float, "time_str": str, "description": str}]
        sport: sport name for commentary style
        action_labels: optional {time_str: action_label} from TimeSformer
    """
    lines = []
    for f in frame_results:
        line = f"[{f['time_str']}] {f['description']}"
        if action_labels and f["time_str"] in action_labels:
            line += f" (Action: {action_labels[f['time_str']]})"
        lines.append(line)
    frame_data = "\n".join(lines)
    log.info("Generating commentary for %d frames...", len(frame_results))
    chain = COMMENTARY_PROMPT | llm | StrOutputParser()
    return chain.invoke({"sport": sport, "frame_data": frame_data}).strip()
