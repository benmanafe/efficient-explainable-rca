from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from cross_infra.step2.common import CONFIG_NAMES, STEP2_DIR, llm_client
from cross_infra.step2.run_llm import resolve_result
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("step2_determinism", level="INFO")

DETERMINISM_IDS = [
    "cloudbed-1_2022-03-20_0900",
    "cloudbed-1_2022-03-20_0930",
    "cloudbed-2_2022-03-20_0830",
    "cloudbed-2_2022-03-20_0900",
    "cloudbed-2_2022-03-20_1030",
]


def run() -> None:
    ensure_dir(STEP2_DIR)
    rows: list[dict] = []
    for config_name in CONFIG_NAMES:
        path = STEP2_DIR / f"{config_name}_results.csv"
        if not path.exists():
            logger.warning("Missing %s; skipping determinism for %s", path, config_name)
            continue
        frame = pd.read_csv(path)
        selected = frame[frame["incident_id"].isin(DETERMINISM_IDS)]
        client = llm_client()
        for _, main_row in selected.iterrows():
            row = main_row.to_dict()
            rerun = resolve_result(client, row)
            identical_raw = (
                str(main_row["raw_response_final"]) == str(rerun["raw_response_final"])
            )
            identical_candidate = (
                int(main_row["candidate_number"]) == int(rerun["candidate_number"])
            )
            rows.append({
                "config": config_name,
                "incident_id": main_row["incident_id"],
                "identical_raw": bool(identical_raw),
                "identical_candidate": bool(identical_candidate),
                "main_candidate": int(main_row["candidate_number"]),
                "rerun_candidate": int(rerun["candidate_number"]),
                "main_raw": main_row["raw_response_final"],
                "rerun_raw": rerun["raw_response_final"],
            })
            logger.info(
                "%s %s determinism: raw=%s candidate=%s",
                config_name,
                main_row["incident_id"],
                identical_raw,
                identical_candidate,
            )
    pd.DataFrame(rows).to_csv(
        STEP2_DIR / "determinism_check.csv", index=False
    )


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
