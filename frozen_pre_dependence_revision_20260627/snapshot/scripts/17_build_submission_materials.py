#!/usr/bin/env python3
"""Synchronize final submission documents and update ancillary materials."""

from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"
PAPER = ROOT.parent / "paper"
TITLE = "Recent franchise success and sportsbook-model disagreement in NBA playoff betting markets"


def remove_paragraph(paragraph):
    element = paragraph._element
    element.getparent().remove(element)


def build_highlights():
    highlights = [
        "The canonical dynasty rule reproduces the published 8.65-point playoff gap.",
        "The within-franchise canonical playoff estimate is 7.46 percentage points.",
        "Continuous recent success fits better than a discrete dynasty threshold.",
        "The gap stays positive across benchmarks but ranges from 4.33 to 13.13 points.",
        "Player-informed forecasts attenuate the gap; sportsbook forecast loss is lower.",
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
        "Independent researcher, Naperville, Illinois, USA",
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
        "Atharva Vaze\nNaperville, Illinois, USA\nvaze.atharva18@gmail.com | ORCID 0009-0000-3465-7578",
        "June 26, 2026",
        "To the Editors, Applied Economics Letters",
        f'Please consider the enclosed manuscript, "{TITLE}," for publication.',
        "The paper compares no-vig closing NBA sportsbook probabilities with several pre-game statistical forecasts. The canonical all-playoff estimate is an 8.65-percentage-point sportsbook-minus-Paine-Elo gap for franchises meeting a predetermined recent-success rule. The corresponding within-franchise playoff estimate is 7.46 points. A continuous index of prior titles, Finals appearances, regular-season performance, playoff depth, and consecutive playoff appearances describes the pattern better than a sharp dynasty threshold.",
        "The final audit directly addresses classification, timing, benchmark choice, player information, and odds-source concerns. The published classification exactly matches the independently reconstructed mechanical rule. The binary gap remains positive against an official archive of FiveThirtyEight forecasts and a prespecified rolling model, although its magnitude ranges from 4.33 to 13.13 points and is attenuated by player-informed forecasts. Sportsbook probabilities have lower Brier score and log loss than the benchmarks. The paper therefore makes a narrow claim about benchmark-dependent forecast disagreement associated with recent franchise prominence; it does not claim sportsbook error, causality, bettor sentiment, market inefficiency, or profitability.",
        "The submission includes a seven-page manuscript, online appendix, and a fully audited replication package with a frozen baseline, machine-readable outputs, source-provenance memos, and a claim-to-code consistency report. The manuscript is original, is not under consideration elsewhere, and has not been previously published. I have no conflicts of interest to declare.",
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
    synchronize()
    build_highlights()
    build_title_page()
    build_blinded()
    build_cover_letter()
    print("Synchronized paper/ and rebuilt highlights, title page, blinded manuscript, and cover letter")


if __name__ == "__main__":
    main()
