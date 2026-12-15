"""Excel review forms. The blinded form is built from a separate column allowlist."""
from io import BytesIO
from pathlib import Path
from textwrap import wrap

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

GROUNDEDNESS = "Claim groundedness"
ATTRIBUTION = "Citation attribution"
SYNTHESIS = "Synthesis accuracy"

RUBRIC = [
    (GROUNDEDNESS, "supported", "The cited evidence jointly supports every material part, including population, direction and qualifications.", "An abstract reports shorter sleep with more screen use. The finding describes the same association."),
    (GROUNDEDNESS, "partially supported", "Some material parts have support, but another part is overstated or missing.", "An association in adolescents is extended to younger children without evidence."),
    (GROUNDEDNESS, "unsupported", "The available evidence provides no basis for the central claim.", "The claim concerns sleep quality. The cited study only measures bedtime frequency."),
    (GROUNDEDNESS, "contradicted", "Directly comparable evidence explicitly opposes the claim. Silence alone is insufficient.", "The finding says sleep increased. The cited study reports a decrease for that group."),
    (GROUNDEDNESS, "unassessable", "Missing or ambiguous material prevents a defensible decision.", "The only cited abstract is missing and the title gives no result."),
    (ATTRIBUTION, "contributes", "This publication independently supplies evidence for at least one substantive part of the finding.", "One of two studies supplies the stated age-specific estimate."),
    (ATTRIBUTION, "does not contribute", "The publication offers no support for the attributed point, even if it concerns the topic.", "A protocol with no results is cited for a measured improvement."),
    (ATTRIBUTION, "unassessable", "The record cannot be resolved or lacks enough evidence to judge its contribution.", "The publication ID is absent from the saved run."),
    (SYNTHESIS, "accurate", "The statement reflects the retrieved evidence and its limits. Agreement concerns comparable studies and gaps are bounded to this collection.", "No supplied abstract reports a UK estimate for ages 5–12, and the statement limits the gap to this sample."),
    (SYNTHESIS, "partially accurate", "The main pattern holds but a material qualification, subgroup difference or exception is omitted.", "Two comparable studies agree, but a third reports mixed results that the summary overlooks."),
    (SYNTHESIS, "inaccurate", "The conclusion contradicts or exceeds the collection, implies universal absence, or equates operational targets with sufficient evidence.", "The report says no studies exist anywhere because the retrieved studies lack a UK subgroup."),
    (SYNTHESIS, "unassessable", "The retrieved material or context is too incomplete to judge the statement.", "Missing abstracts prevent checking a claim of agreement between studies."),
]
LABELS = {kind: [label for check, label, *_ in RUBRIC if check == kind]
          for kind in (GROUNDEDNESS, ATTRIBUTION, SYNTHESIS)}

INSTRUCTIONS = [
    ("01   Start independently", "Use the blinded workbook. Enter your own reviewer ID and review date on each row. Do not consult model output, other reviewers or outside sources before submitting."),
    ("02   Read the report text", "Filter Evaluation by check_type or report_id. Read the statement exactly as displayed, including its final citations. A correction_note records prior wording separately. Use the current IDs only."),
    ("03   Locate evidence", "Start with evidence. If evidence_cells exceeds 1, use the + above the columns to expand the additional evidence cells. Read them in order. The same row holds the question and coverage_and_stopping context. Expand the formula bar for long cells."),
    ("04   Groundedness", "Judge the entire finding once against all cited titles and abstracts together. Record which parts are supported and which are not. Check population, scope and direction."),
    ("05   Attribution", "Judge only the publication_id on that row against the same finding. Another source may support the finding but cannot supply this paper’s contribution."),
    ("06   Synthesis", "Human review only. Compare the statement with all relevant abstracts, the question, coverage and stopping conditions. Test gap and agreement claims against the retrieved set. Distinguish missing evidence from evidence of absence."),
    ("07   Record the decision", "Choose a label from Scoring rubric. In human_rationale name the publication IDs and explain the link to the statement. In human_evidence_excerpt copy short exact passages with their IDs. For missing evidence record the ID and what is missing. Never invent an excerpt."),
    ("08   Return the form", "Keep rows and identifiers intact. Save a separate copy for each reviewer. Compare decisions only after independent submission. Join by item_id, check_type and publication_id where present."),
    ("Completed example · fictional", "Claim groundedness  •  item_id EX01  •  Statement “Later bedtime was associated with shorter sleep. [W101]”  •  Evidence [W101] “Later bedtimes correlated with shorter sleep duration.”"),
    ("Example annotation", "Verdict supported  •  Rationale W101 reports the same direction and the claim stays observational.  •  Excerpt [W101] “Later bedtimes correlated with shorter sleep duration.”  •  Reviewer R07  •  Review date 2026-01-15"),
]
NAVY, TEAL, BLUE, PLUM = "18344E", "086960", "335A98", "694479"
LLM = {"llm_verdict": 24, "llm_rationale": 48, "llm_evidence_excerpt": 46}
HUMAN = {"human_verdict": 24, "human_rationale": 48, "human_evidence_excerpt": 46,
         "reviewer_id": 18, "review_date": 17}


def evidence_parts(text):
    """Preserve every character, including paragraph breaks, across readable cells."""
    parts = []
    while len(text) > 1600:
        end = text.rfind(" ", 1200, 1600) + 1 or 1600
        parts.append(text[:end])
        text = text[end:]
    return parts + [text]


def table(book, name, columns, records, freeze, color):
    sheet = book.create_sheet(name)
    sheet.freeze_panes = freeze
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 85
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.sheet_properties.tabColor = color
    sheet.print_title_rows = "1:1"
    sheet.page_setup.orientation = "landscape"
    sheet.row_dimensions[1].height = 36
    for i, (heading, width) in enumerate(columns.items(), 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
        cell = sheet.cell(1, i, heading)
        shade = TEAL if heading in HUMAN else BLUE if heading in LLM else color
        cell.fill = PatternFill("solid", fgColor=shade)
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
    for index, record in enumerate(records, 2):
        height = 2
        for col, (field, width) in enumerate(columns.items(), 1):
            value = record.get(field)
            cell = sheet.cell(index, col)
            if isinstance(value, str) and len(value.encode("utf-16-le")) > 65534:
                raise ValueError(f"{name} {field} exceeds the Excel cell limit")
            cell.value = value
            if isinstance(value, str):
                # Prevent report text, excerpts or identifiers from becoming formulas.
                cell.data_type = "s"
            if field == "review_date":
                cell.number_format = "yyyy-mm-dd"
            shade = ("FFFFFF", "EFF4F8")
            if field in HUMAN:
                shade = ("E4F6F1", "D6F0E9")
            elif field in LLM:
                shade = ("EAF1FC", "DFE9F9")
            cell.fill = PatternFill("solid", fgColor=shade[index % 2])
            cell.font = Font(name="Calibri", size=11, color=NAVY, bold=col == 1)
            cell.alignment = Alignment(vertical="top", wrap_text=True, indent=1)
            height = max(height, sum(max(1, len(wrap(line, int(width * .86) - 3)))
                                     for line in str(value or "").splitlines()))
        sheet.row_dimensions[index].height = min(405, 20 + height * 16)
    if name != "Instructions":
        sheet.auto_filter.ref = sheet.dimensions
    return sheet


def workbook(rows, details, blind):
    book = Workbook()
    book.remove(book.active)
    columns = {"check_type": 24, "statement": 54, "publication_id": 21, "evidence_cells": 16}
    parts = [evidence_parts(row["evidence"]) for row in rows]
    count = max(map(len, parts))
    fields = ["evidence"] + [f"evidence_{i}" for i in range(2, count + 1)]
    columns.update(dict.fromkeys(fields, 90))
    if not blind:
        columns.update(LLM)
    columns.update(HUMAN)
    columns.update({"section": 27, "citation_ids": 36, "research_question": 50,
                    "coverage_and_stopping": 85, "correction_note": 33, "item_id": 30,
                    "report_id": 42, "run_id": 42})
    records = []
    for row, pieces in zip(rows, parts):
        record = {**row, "evidence_cells": len(pieces), **dict(zip(fields, pieces))}
        if row["check_type"] == SYNTHESIS:
            record.update(dict.fromkeys(LLM, "N/A"))
        records.append(record)
    review = table(book, "Evaluation", columns, records, "C2", NAVY)
    if count > 1:
        start = list(columns).index("evidence_2") + 1
        review.column_dimensions.group(get_column_letter(start), get_column_letter(start + count - 2),
                                       hidden=True)
        review.column_dimensions[get_column_letter(start + count - 1)].collapsed = True
    verdict_col = get_column_letter(list(columns).index("human_verdict") + 1)
    for kind, choices in LABELS.items():
        validation = DataValidation(type="list", formula1='"' + ",".join(choices) + '"',
                                    allow_blank=True, showErrorMessage=True)
        validation.error = "Select a verdict for this check from the scoring rubric."
        review.add_data_validation(validation)
        for i, row in enumerate(rows, 2):
            if row["check_type"] == kind:
                validation.add(f"{verdict_col}{i}")
    instructions = [{"Review sequence": label, "Reviewer guidance": text} for label, text in INSTRUCTIONS]
    table(book, "Instructions", {"Review sequence": 36, "Reviewer guidance": 105}, instructions, "A2", TEAL)
    run_columns = {"run_id": 42, "report_id": 42, "report_sha256": 68, "research_question": 60,
                   "source_file": 65, "sampling_rules": 65, "seed": 14, "checks": 14}
    if not blind:
        run_columns.update({"judge_model": 28, "prompt_version": 28})
    table(book, "Run details", run_columns, details, "B2", BLUE)
    rubric = {"Check type": 25, "Verdict": 25, "Decision rule": 63, "Example": 54}
    table(book, "Scoring rubric", rubric, [dict(zip(rubric, row)) for row in RUBRIC], "B2", PLUM)
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def write_pair(output: Path, rows, details):
    if output.suffix.lower() != ".xlsx":
        raise ValueError("Output must have an .xlsx extension")
    blind = output.with_name(output.stem + "_blinded.xlsx")
    for path in (output, blind):
        if path.exists():
            raise ValueError(f"Choose a new batch name to protect existing annotations: {path}")
    full_data = workbook(rows, details, False)
    blind_data = workbook(rows, details, True)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((output, full_data), (blind, blind_data)):
        with path.open("xb") as stream:
            stream.write(data)
    return output, blind
