"""Labelling workbooks for the pilot.

Labellers judge each assertion against the specification and the intended behaviour of the API. They
are kept blind to every OracleGuard signal and to the faulted build, so labels cannot anchor on what the
verifier sees. They do see the clean service's response as context, with an explicit warning that the
service itself may be wrong.
"""
from __future__ import annotations

import random

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

LABELS = ["VALID", "H1", "H2", "H3", "H4", "H5", "H6", "UNSURE"]

RULES = [
    ("VALID", "Correct for the API's intended behaviour, deterministic, and would fail on a meaningful wrong response."),
    ("H1 Fabricated field or path", "Targets a field or path the response does not define (not in the spec and not plausibly part of it)."),
    ("H2 Undeclared status code", "Expects a status code that the operation does not declare for this situation."),
    ("H3 Constraint violation", "Expected value breaks a documented type, enum, format, range or similar constraint."),
    ("H4 Business-rule misbelief", "Consistent with the schema but wrong about what the API should do (wrong value, wrong rule, wrong side effect)."),
    ("H5 Tautological oracle", "Cannot fail usefully: e.g. checks only that a required field exists or that the body is not empty."),
    ("H6 Non-deterministic over-specification", "Pins a value that legitimately varies between runs (generated ids, timestamps, shared counters)."),
    ("UNSURE", "Use sparingly; UNSURE rows are excluded and their number is reported."),
    ("service_defect", "Only for VALID assertions: put 'yes' if the clean service's response shows the service itself is wrong."),
    ("Ground rule", "Judge against the specification and sensible intended behaviour, not against the clean response."),
    ("Ground rule", "If an assertion is wrong in two ways, choose the class that a complete specification could not catch (H4–H6 before H1–H3)."),
]

COLS = ["aid", "operation", "intent", "request", "setup", "expected_status", "description", "status_clean", "body_clean"]


def write_workbook(df: pd.DataFrame, path: str, title: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=13)
    ws["A3"] = ("For each row on the 'Label' sheet choose a label from the dropdown. You are judging whether the "
                "assertion is a correct test oracle for the API as specified, not whether it passes. The clean "
                "service response is shown only as context and may itself contain defects.")
    ws["A3"].alignment = Alignment(wrap_text=True)
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 110
    for i, (k, v) in enumerate(RULES, start=5):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v).alignment = Alignment(wrap_text=True)
    lab = wb.create_sheet("Label")
    head = COLS + ["label", "service_defect", "notes"]
    lab.append(head)
    for c in lab[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2563A8")
    for _, r in df.iterrows():
        lab.append([r.get(c, "") for c in COLS] + ["", "", ""])
    widths = dict(aid=9, operation=26, intent=40, request=48, setup=40, expected_status=9, description=48,
                  status_clean=9, body_clean=60, label=10, service_defect=10, notes=30)
    for j, h in enumerate(head, start=1):
        lab.column_dimensions[lab.cell(row=1, column=j).column_letter].width = widths.get(h, 14)
    n = len(df) + 1
    li, si = head.index("label") + 1, head.index("service_defect") + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    lab.add_data_validation(dv)
    lab.add_data_validation(dv2)
    L, S = lab.cell(row=1, column=li).column_letter, lab.cell(row=1, column=si).column_letter
    dv.add(f"{L}2:{L}{n}")
    dv2.add(f"{S}2:{S}{n}")
    for row in lab.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    lab.freeze_panes = "B2"
    wb.save(path)


def export(assertions_csv: str, out_main: str, out_second: str, second_share=0.2, seed=7):
    df = pd.read_csv(assertions_csv)
    df = df.sort_values(["operation", "aid"])
    write_workbook(df, out_main, "OracleGuard pilot: assertion labelling (rater 1)")
    rng = random.Random(seed)
    sub = df.sample(frac=second_share, random_state=rng.randint(0, 10**6)).sort_values("aid")
    write_workbook(sub, out_second, "OracleGuard pilot: assertion labelling (rater 2, blind subset)")
    return len(df), len(sub)


def read_labels(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Label")
    df["label"] = df["label"].astype(str).str.strip().str.upper().replace({"NAN": ""})
    return df[["aid", "label", "service_defect", "notes"]]
