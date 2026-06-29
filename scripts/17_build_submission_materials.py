#!/usr/bin/env python3
"""Synchronize final submission documents and update ancillary materials."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"
PAPER = ROOT.parent / "paper"
TITLE = "Recent franchise success and sportsbook–model disagreement in NBA playoff betting markets"
AFFILIATION = "Neuqua Valley High School, Naperville, Illinois, USA"
AI_DECLARATION = (
    "During the preparation of this work, the author used Anthropic's Claude Opus "
    "(exact version not retained) and OpenAI Codex (GPT-5) to assist with manuscript "
    "drafting and code implementation. The research question, hypothesis, variable "
    "definitions, study design, interpretation, and final manuscript decisions were "
    "developed by the author. The author reviewed, edited, and verified the AI-assisted "
    "outputs, reran the replication code, checked the data sources and reported results, "
    "and takes full responsibility for the article."
)
ABSTRACT_OLD = (
    "On identical 2016–2022 games, estimates are 13.76 points for Paine Elo, "
    "13.13 for archived FiveThirtyEight, and 8.25 for a prespecified rolling logit."
)
ABSTRACT_NEW = (
    "On identical 2016–2022 games, estimates are 13.76 for Paine Elo, 13.13 for "
    "archived FiveThirtyEight forecasts (FiveThirtyEight, n.d.), and 8.25 for a "
    "prespecified rolling logit."
)
DISCUSSION_OLD = (
    "Predetermined recent franchise success is associated with systematic "
    "sportsbook–model disagreement in NBA playoff games. The association survives "
    "franchise fixed effects, two-way team-season/game clustering, and a one-row-per- "
    "game design. Its direction persists across three principal forecast families. "
    "Estimates vary across benchmark-period combinations, but much of the apparent "
    "full-sample range reflects calendar coverage. On identical games, one of three "
    "pairwise magnitude differences is borderline under wild-cluster inference, so "
    "the data do not precisely distinguish the magnitudes uniformly. Exploratory "
    "continuous-index evidence is consistent with gradual prominence rather than a "
    "sharp binary onset, without decisively selecting between them."
)
DISCUSSION_NEW = (
    "Predetermined recent franchise success is associated with sportsbook–model "
    "disagreement in NBA playoff games. The association survives franchise fixed "
    "effects, two-way clustering, and a one-row-per-game design, and remains positive "
    "across three forecast families. Much of its variation across benchmark-period "
    "combinations reflects calendar coverage. On identical games, one of three "
    "pairwise differences is borderline under wild-cluster inference, so magnitudes "
    "are not uniformly distinguishable. Exploratory continuous-index evidence favors "
    "gradual prominence over sharp binary onset without decisively separating them."
)


def remove_paragraph(paragraph):
    element = paragraph._element
    element.getparent().remove(element)


def replace_paragraph(doc: Document, old: str, new: str) -> None:
    matches = [paragraph for paragraph in doc.paragraphs if paragraph.text.strip() == old]
    if not matches:
        updated = [paragraph for paragraph in doc.paragraphs if paragraph.text.strip() == new]
        if len(updated) == 1:
            return
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph matching {old!r}; found {len(matches)}")
    matches[0].text = new


def replace_text_fragment(doc: Document, old: str, new: str) -> None:
    matches = [paragraph for paragraph in doc.paragraphs if old in paragraph.text]
    if not matches:
        updated = [paragraph for paragraph in doc.paragraphs if new in paragraph.text]
        if len(updated) == 1:
            return
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph containing {old!r}; found {len(matches)}")
    matches[0].text = matches[0].text.replace(old, new)


def format_table_2(doc: Document) -> None:
    if len(doc.tables) < 2:
        raise ValueError("Expected Table 2 in the manuscript")
    table = doc.tables[1]
    widths = [0.90, 0.50, 0.57, 0.52, 0.39, 0.88, 0.96, 0.89, 0.89]
    if len(table.columns) != len(widths):
        raise ValueError(f"Expected 9 columns in Table 2; found {len(table.columns)}")
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
        for cell in column.cells:
            cell.width = Inches(width)
    table.cell(0, 6).text = "Wild-bootstrap\np"
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)


def patch_docx_xml(path: Path, member: str, old: str, new: str) -> None:
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(path, "r") as source, zipfile.ZipFile(temporary, "w") as target:
            for item in source.infolist():
                payload = source.read(item.filename)
                if item.filename == member:
                    text = payload.decode("utf-8")
                    if text.count(old) == 0 and text.count(new) == 1:
                        target.writestr(item, payload)
                        continue
                    if text.count(old) != 1:
                        raise ValueError(
                            f"Expected one occurrence of {old!r} in {path}:{member}"
                        )
                    payload = text.replace(old, new).encode("utf-8")
                target.writestr(item, payload)
        shutil.move(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_ael_compliance_updates() -> None:
    path = MANUSCRIPT / "EconomicsLetters.docx"
    doc = Document(path)
    replace_paragraph(doc, "Data and design", "Materials and methods")
    replace_paragraph(doc, "Conclusion", "Discussion")
    replace_paragraph(
        doc,
        "Declaration of generative AI and AI-assisted technologies",
        "Declaration of generative AI use",
    )
    replace_text_fragment(doc, ABSTRACT_OLD, ABSTRACT_NEW)
    replace_paragraph(doc, DISCUSSION_OLD, DISCUSSION_NEW)
    format_table_2(doc)
    ai_paragraphs = [
        paragraph for paragraph in doc.paragraphs
        if paragraph.text.startswith("The author used generative AI tools")
        or paragraph.text.startswith("The author used Anthropic Claude Opus")
        or paragraph.text.startswith("The author used OpenAI Codex")
    ]
    if not ai_paragraphs:
        updated = [paragraph for paragraph in doc.paragraphs if paragraph.text == AI_DECLARATION]
        if len(updated) == 1:
            ai_paragraphs = updated
    if len(ai_paragraphs) != 1:
        raise ValueError(f"Expected one AI declaration; found {len(ai_paragraphs)}")
    ai_paragraphs[0].text = AI_DECLARATION
    doc.save(path)
    patch_docx_xml(
        path,
        "word/footnotes.xml",
        "Independent researcher, Naperville, Illinois, USA.",
        f"{AFFILIATION}.",
    )


def build_highlights():
    highlights = [
        "All 18,052 paired games pass complement checks; two-way inference is stable.",
        "The playoff gap is 8.65 points; the franchise-FE estimate is 7.46 points.",
        "On identical games, benchmark estimates are 13.76, 13.13, and 8.25 points.",
        "Much of the original benchmark range reflects sample-period coverage.",
        "Sportsbook forecast loss is lower; the continuous-index evidence is exploratory.",
    ]
    doc = Document()
    heading = doc.add_paragraph("Highlights")
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.runs[0].bold = True
    heading.runs[0].font.size = Pt(14)
    for item in highlights:
        paragraph = doc.add_paragraph(item, style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(6)
    for target in [MANUSCRIPT / "EconomicsLetters_Highlights.docx", PAPER / "EconomicsLetters_Highlights.docx"]:
        doc.save(target)


def build_title_page():
    doc = Document()
    paragraph = doc.add_paragraph(TITLE)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.runs[0].bold = True
    paragraph.runs[0].font.size = Pt(16)
    for text in [
        "Atharva Vaze",
        AFFILIATION,
        "Email: vaze.atharva18@gmail.com",
        "ORCID: 0009-0000-3465-7578",
        "Corresponding author: Atharva Vaze",
    ]:
        line = doc.add_paragraph(text)
        line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.save(PAPER / "EconomicsLetters_TitlePage.docx")


def build_blinded():
    doc = Document(MANUSCRIPT / "EconomicsLetters.docx")
    for paragraph in list(doc.paragraphs):
        if paragraph.text.strip() in {"Atharva Vaze", "2026-06-26"}:
            remove_paragraph(paragraph)
    title = doc.paragraphs[0]
    for run in title.runs:
        run.font.size = Pt(18)
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.save(PAPER / "EconomicsLetters_Blinded.docx")


def build_cover_letter():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.7)
    section.bottom_margin = Inches(.7)
    section.left_margin = Inches(.85)
    section.right_margin = Inches(.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    title = doc.add_paragraph("Cover Letter - Applied Economics Letters")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.runs[0].bold = True
    title.runs[0].font.size = Pt(14)
    for text in [
        f"Atharva Vaze\n{AFFILIATION}\nvaze.atharva18@gmail.com | ORCID 0009-0000-3465-7578",
        "June 28, 2026",
        "To the Editors, Applied Economics Letters",
        f'Please consider the enclosed manuscript, "{TITLE}," for publication.',
        "The paper compares no-vig closing NBA sportsbook probabilities with several pre-game statistical forecasts. The all-playoff estimate is an 8.65-percentage-point sportsbook-minus-Paine-Elo gap for franchises meeting a predetermined recent-success rule. The corresponding franchise-fixed-effects playoff estimate is 7.46 points. An exploratory continuous index also predicts the gap and attenuates the binary interaction, favoring but not decisively establishing a gradual prominence interpretation.",
        "The empirical design contains two complementary team perspectives per game. All 18,052 games pass probability, outcome, gap, and series-identifier checks. Analytic two-way team-season/game clustering leaves the principal inference essentially unchanged. On the same 1,082 playoff team rows from 2016-2022, the Paine Elo, archived FiveThirtyEight, and rolling-logit coefficients are 13.76, 13.13, and 8.25 points. Much of the original full-sample range reflects calendar coverage; formal stacked tests do not distinguish all pairwise magnitudes. Sportsbook probabilities have lower Brier score and log loss. The paper does not claim sportsbook error, causality, bettor sentiment, market inefficiency, or profitability.",
        "The submission includes the manuscript, online appendix, and a fully audited replication package with frozen outputs, machine-readable common-sample results, source-provenance memos, and a claim-to-code consistency report. The manuscript is original, is not under consideration elsewhere, and has not been previously published. I have no conflicts of interest to declare.",
        "Thank you for your consideration.\n\nSincerely,\nAtharva Vaze",
    ]:
        doc.add_paragraph(text)
    doc.save(PAPER / "CoverLetter.docx")
    shutil.copy2(PAPER / "CoverLetter.docx", MANUSCRIPT / "CoverLetter.docx")


def synchronize():
    PAPER.mkdir(exist_ok=True)
    for name in [
        "EconomicsLetters.docx", "EconomicsLetters.pdf", "EconomicsLetters.tex",
        "EconomicsLetters_OnlineAppendix.docx",
        "EconomicsLetters_OnlineAppendix.pdf",
        "EconomicsLetters_OnlineAppendix.tex",
    ]:
        shutil.copy2(MANUSCRIPT / name, PAPER / name)


def main():
    apply_ael_compliance_updates()
    synchronize()
    build_highlights()
    build_title_page()
    build_blinded()
    build_cover_letter()
    print("Synchronized paper/ and rebuilt highlights, title page, blinded manuscript, and cover letter")


if __name__ == "__main__":
    main()
