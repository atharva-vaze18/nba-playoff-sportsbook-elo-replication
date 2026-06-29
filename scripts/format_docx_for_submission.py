#!/usr/bin/env python3
"""Apply deterministic Word formatting fixes to the submission DOCX files.

Pandoc produces the article content, while this postprocess step applies
Word-native page-break and table-cell formatting that avoids awkward table
continuations in the rendered DOCX/PDF deliverables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.shared import Pt


MAIN_PAGE_BREAK_HEADINGS = set()
MAIN_PAGE_BREAK_CAPTIONS = set()
APPENDIX_PAGE_BREAK_HEADINGS = set()

MAIN_TABLE_CAPTIONS = [
    "Table 1. Main association, timing, and dependence-corrected inference",
    "Table 2. Common-sample forecast-benchmark comparison",
]

MAIN_TABLE_NOTES = [
    "Notes: Estimates are percentage points. The first row uses series clustering and a series wild-bootstrap p-value. Remaining rows use analytic two-way team-season/game clustering. For future qualification, p-values are analytic two-way / Holm-adjusted one-way wild across three horizons. Index specifications are exploratory.",
    "Notes: Adjusted all-playoff binary coefficients on the same 1,082 team rows (541 games; 99 series). Inference clusters by series; all wild-bootstrap p-values use 999 repetitions and the same seed.",
]

APPENDIX_TABLE_CAPTIONS = [
    "Table A1. Dependence-robust panel and one-row-per-game estimates",
    "Table A2. Playoff-interacted event-study coefficients",
    "Table A3. Exploratory binary and continuous recent-success models",
    "Table A4. Full and common-sample benchmark estimates",
    "Table A5. Common-sample benchmark coefficient differences",
    "Table A6. Odds-source and fixed-book sensitivity",
]

APPENDIX_TABLE_NOTES = [
    "Notes: Panel A has 36,104 rows and 444 team-season and 18,052 game clusters, except the future-placebo sample. Panel B has 18,052 games and 15 season clusters. HC1 is the minimum heteroskedasticity-robust specification; season clustering is more conservative but has few clusters.",
    "Notes: Team-season-clustered inference; season -1 is omitted. The three playoff leads have joint p = .325, and the four post-qualification terms have joint p < .001.",
    "Notes: Two-way team-season/game inference. Cross-validation holds out each season. The 0.25 MSE difference between the single-measure models is small.",
    "Notes: Gap is the adjusted all-playoff binary coefficient; inference clusters by series. Common rows are identical across all three benchmarks; the 538 full sample already equals the common period.",
    "Notes: Two-equation stacked models preserve shared sportsbook probabilities, team rows, and series dependence. Wild p-values use a restricted series-cluster bootstrap-t with 999 repetitions and the same base seed.",
    "Notes: Series-clustered all-playoff binary estimates. The Westgate-attributed sample has only 15 series and exactly matches the baseline prices for that season; it is not an independent odds replication.",
]

PANDOC_CAPTION_NOTE_PREFIXES = (
    "Estimates are percentage points.",
    "Adjusted all-playoff binary coefficients",
    "Panel A has 36,104 rows",
    "Team-season-clustered inference.",
    "Two-way team-season/game inference.",
    "Gap is the adjusted all-playoff binary coefficient",
    "Two-equation stacked models preserve shared sportsbook probabilities",
    "Series-clustered all-playoff binary estimates.",
    "Within-franchise transition event study",
)

MAIN_TABLE_WIDTHS = [
    [2600, 600, 600, 1400, 1150, 800, 2210],
    [1400, 750, 850, 600, 600, 1300, 1200, 1330, 1330],
]

APPENDIX_TABLE_WIDTHS = [
    [3000, 900, 1400, 1200, 1400, 1460],
    [1500, 900, 900, 3100, 2960],
    [3000, 700, 1000, 2000, 900, 1760],
    [1300, 2200, 900, 900, 900, 900, 2260],
    [2500, 1100, 800, 1700, 1300, 1960],
    [2200, 900, 1000, 800, 800, 1300, 2360],
]


def set_cell_margins(cell, top=60, start=80, bottom=60, end=80):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths):
    if sum(widths) != 9360:
        raise ValueError(f"Table widths must sum to 9360 DXA: {widths}")
    if len(table.columns) != len(widths):
        raise ValueError(f"Expected {len(widths)} columns, found {len(table.columns)}")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "9360")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    layout = tbl_pr.first_child_found_in("w:tblLayout")
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        row_pr = row._tr.get_or_add_trPr()
        if row_pr.find(qn("w:cantSplit")) is None:
            row_pr.append(OxmlElement("w:cantSplit"))
        grid_index = 0
        for tc in row._tr.tc_lst:
            tc_pr = tc.get_or_add_tcPr()
            span_node = tc_pr.find(qn("w:gridSpan"))
            span = int(span_node.get(qn("w:val"))) if span_node is not None else 1
            width = sum(widths[grid_index:grid_index + span])
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            grid_index += span


def format_tables(doc: Document, appendix: bool) -> None:
    widths_by_table = APPENDIX_TABLE_WIDTHS if appendix else MAIN_TABLE_WIDTHS
    if len(doc.tables) != len(widths_by_table):
        raise ValueError("Table geometry definition count does not match document")
    for table, widths in zip(doc.tables, widths_by_table):
        set_table_geometry(table, widths)
        for row in table.rows:
            for cell_index, cell in enumerate(row.cells):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                set_cell_margins(cell)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT if cell_index == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    )
                    for run in paragraph.runs:
                        run.font.size = Pt(8.5)


def normalize_table_text(doc: Document) -> None:
    replacements = {
        "()": "×",
        "(leq-4)": "≤ -4",
        "(geq+3)": "≥ +3",
    }
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text = cell.text
                normalized = text
                for old, new in replacements.items():
                    normalized = normalized.replace(old, new)
                has_math = bool(cell._tc.xpath(".//m:oMath"))
                if normalized != text or (text == ".060" and has_math):
                    cell.text = normalized


def paragraph_element(text: str, bold: bool = False, italic: bool = False):
    element = OxmlElement("w:p")
    paragraph = Paragraph(element, None)
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(9 if italic else 10)
    paragraph.paragraph_format.space_before = Pt(4 if bold else 2)
    paragraph.paragraph_format.space_after = Pt(2 if bold else 5)
    return element, paragraph


def add_explicit_table_captions(doc: Document, appendix: bool) -> None:
    captions = APPENDIX_TABLE_CAPTIONS if appendix else MAIN_TABLE_CAPTIONS
    notes = APPENDIX_TABLE_NOTES if appendix else MAIN_TABLE_NOTES
    if len(doc.tables) != len(captions):
        raise ValueError(
            f"Expected {len(captions)} tables, found {len(doc.tables)} in {doc.core_properties.title}"
        )
    for table, caption, note in zip(doc.tables, captions, notes):
        caption_element, caption_paragraph = paragraph_element(caption, bold=True)
        caption_paragraph.paragraph_format.keep_with_next = True
        table._tbl.addprevious(caption_element)
        note_element, _ = paragraph_element(note, italic=True)
        table._tbl.addnext(note_element)


def add_figure_caption(doc: Document, appendix: bool) -> None:
    if not appendix:
        return
    for paragraph in doc.paragraphs:
        if paragraph._p.xpath(".//w:drawing"):
            element, caption = paragraph_element(
                "Figure A1. Within-franchise transition event study",
                bold=True,
            )
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph._p.addnext(element)
            break


def remove_pandoc_caption_notes(doc: Document) -> None:
    for paragraph in list(doc.paragraphs):
        text = paragraph.text.strip()
        if text.startswith(PANDOC_CAPTION_NOTE_PREFIXES):
            paragraph._element.getparent().remove(paragraph._element)


def add_page_breaks(doc: Document, appendix: bool) -> None:
    targets = APPENDIX_PAGE_BREAK_HEADINGS if appendix else MAIN_PAGE_BREAK_HEADINGS
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() in targets:
            paragraph.paragraph_format.page_break_before = True
        if not appendix and paragraph.text.strip() in MAIN_PAGE_BREAK_CAPTIONS:
            paragraph.paragraph_format.page_break_before = True


def keep_explicit_table_captions(doc: Document) -> None:
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        prefix, separator, _ = text.partition(".")
        if separator and prefix.startswith("Table ") and prefix[6:].isdigit():
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_after = Pt(2)


def compact_references(doc: Document) -> None:
    in_references = False
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == "References":
            in_references = True
            continue
        if not in_references or not paragraph.text.strip():
            continue
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.0
        for run in paragraph.runs:
            run.font.size = Pt(9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--appendix", action="store_true")
    args = parser.parse_args()

    doc = Document(args.input)
    remove_pandoc_caption_notes(doc)
    add_page_breaks(doc, appendix=args.appendix)
    add_explicit_table_captions(doc, appendix=args.appendix)
    add_figure_caption(doc, appendix=args.appendix)
    keep_explicit_table_captions(doc)
    normalize_table_text(doc)
    format_tables(doc, appendix=args.appendix)
    if not args.appendix:
        compact_references(doc)
    doc.save(args.out)


if __name__ == "__main__":
    main()
