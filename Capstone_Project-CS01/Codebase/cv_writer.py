"""Render a ResumeData as an ATS-friendly (single column, standard headings) DOCX and PDF."""
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from schemas import ResumeData

# A block is (kind, text). kind: title | contact | heading | bold | text | bullet
Block = tuple[str, str]


def _dates(start: str, end: str) -> str:
    """Join non-empty start/end dates with an en dash."""
    return " – ".join(x for x in (start, end) if x)


def build_blocks(r: ResumeData) -> list[Block]:
    """Convert a resume into an ordered list of format-agnostic blocks (used by both writers)."""
    blocks: list[Block] = [("title", r.contact.name or "Name")]
    contact = " | ".join(x for x in [r.contact.email, r.contact.phone, r.contact.location,
                                     *r.contact.links] if x)
    if contact:
        blocks.append(("contact", contact))
    if r.summary:
        blocks += [("heading", "Summary"), ("text", r.summary)]
    if r.experience:
        blocks.append(("heading", "Experience"))
        for e in r.experience:
            blocks.append(("bold", " — ".join(x for x in (e.title, e.company) if x)))
            if _dates(e.start, e.end):
                blocks.append(("text", _dates(e.start, e.end)))
            blocks += [("bullet", b) for b in e.bullets]
    if r.education:
        blocks.append(("heading", "Education"))
        for ed in r.education:
            blocks.append(("bold", ", ".join(x for x in (ed.degree, ed.institution, ed.year) if x)))
            if ed.details:
                blocks.append(("text", ed.details))
    if r.skills:
        blocks += [("heading", "Skills"), ("text", ", ".join(r.skills))]
    if r.projects:
        blocks.append(("heading", "Projects"))
        for p in r.projects:
            blocks.append(("bold", p.name))
            if p.description:
                blocks.append(("text", p.description))
            if p.tech:
                blocks.append(("text", "Technologies: " + ", ".join(p.tech)))
    if r.achievements:
        blocks.append(("heading", "Achievements"))
        blocks += [("bullet", a) for a in r.achievements]
    return blocks


def write_docx(r: ResumeData, path: str) -> None:
    """Write the resume to a DOCX file."""
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    for kind, text in build_blocks(r):
        if kind == "title":
            doc.add_heading(text, 0)
        elif kind == "heading":
            doc.add_heading(text, 1)
        elif kind == "bold":
            doc.add_paragraph().add_run(text).bold = True
        elif kind == "bullet":
            doc.add_paragraph(text, style="List Bullet")
        else:  # contact, text
            doc.add_paragraph(text)
    doc.save(path)


def write_pdf(r: ResumeData, path: str) -> None:
    """Write the resume to a PDF file (reportlab; all LLM text is XML-escaped)."""
    styles = getSampleStyleSheet()
    bullet = ParagraphStyle("bullet", parent=styles["Normal"], leftIndent=14, bulletIndent=4)
    story = []
    for kind, text in build_blocks(r):
        safe = escape(text)
        if kind == "title":
            story.append(Paragraph(safe, styles["Title"]))
        elif kind == "heading":
            story += [Spacer(1, 6), Paragraph(safe, styles["Heading2"])]
        elif kind == "bold":
            story.append(Paragraph(f"<b>{safe}</b>", styles["Normal"]))
        elif kind == "bullet":
            story.append(Paragraph(safe, bullet, bulletText="•"))
        else:  # contact, text
            story.append(Paragraph(safe, styles["Normal"]))
    SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm).build(story)
