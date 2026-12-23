"""Lexical faithfulness check: does the explanation name the selected component?

For each of R1/R2/R3 (74 incidents) report:
  exact    - explanation contains the full selected component name (e.g. cartservice-1)
  service  - contains the service stem (e.g. cartservice) but not the exact name
  other    - names a different candidate and not the selected one
  none     - names no candidate at all
"Named" = exact or service. Also split by whether the selected answer was correct.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.matching import any_component_match  # noqa: E402
from cross_infra.step2.common import parse_gt, to_bool  # noqa: E402

STEP2 = ROOT / "output" / "cross_infra" / "step2"


def stem(name: str) -> str:
    return re.sub(r"[-_]?\d+$", "", name.lower())


def has(text: str, token: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9-]*\d)" if token[-1].isalpha()
                     else rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text) is not None


def classify(row) -> str:
    text = str(row["explanation"]).lower()
    pred = str(row["predicted_component"]).strip().lower()
    cands = [c.lower() for c in json.loads(row["candidate_names"])]
    if not pred or not text.strip() or text == "nan":
        return "none"
    if has(text, pred):
        return "exact"
    if has(text, stem(pred)):
        return "service"
    if any(has(text, c) or has(text, stem(c)) for c in cands if c != pred):
        return "other"
    return "none"


def main() -> None:
    rows = []
    for cfg in ["R1", "R2", "R3"]:
        df = pd.read_csv(STEP2 / f"{cfg}_results.csv")
        df["cls"] = df.apply(classify, axis=1)
        df["gt"] = df["task_target"].map(lambda _: None)  # placeholder, labels merged below
        gt = pd.read_csv(ROOT / "output" / "cross_infra" / "combined_Exp5_ranked_shap.csv")[
            ["incident_id", "ground_truth_components"]
        ]
        df = df.drop(columns="gt").merge(gt, on="incident_id", how="left")
        df["correct"] = df.apply(
            lambda r: any_component_match(str(r["predicted_component"]).lower(),
                                          parse_gt(r["ground_truth_components"])), axis=1)
        n = len(df)
        named = df["cls"].isin(["exact", "service"])
        rows.append({
            "config": cfg, "n": n,
            "exact": int((df.cls == "exact").sum()),
            "service_only": int((df.cls == "service").sum()),
            "named_total": int(named.sum()),
            "other_candidate": int((df.cls == "other").sum()),
            "none": int((df.cls == "none").sum()),
            "named_when_correct": f"{int((named & df.correct).sum())}/{int(df.correct.sum())}",
            "named_when_wrong": f"{int((named & ~df.correct).sum())}/{int((~df.correct).sum())}",
        })
        df[["incident_id", "predicted_component", "correct", "cls", "explanation"]].to_csv(
            STEP2 / f"faithfulness_{cfg}.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(STEP2 / "faithfulness_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
