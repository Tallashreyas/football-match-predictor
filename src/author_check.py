"""Summarise the author's hand check of 20 labelled team-news blocks.

The 60 gold-standard blocks were drafted with an AI assistant; this sheet is an independent check by a
person. Open data/labels/author_check_sheet.csv in Excel and, for each row, read block_text and compare
it with the labelled injured / doubtful / suspended / unavailable lists:
  - all_correct: y if every player and status is right, n otherwise
  - corrections: what is wrong (missing player, wrong status, extra name), if anything
  - checked_by:  your name
Save as CSV UTF-8, then run:  python src\\author_check.py
It writes results/author_check.csv and lists the corrections.
"""
import os
import sys

import pandas as pd

from config import RESULTS_DIR, ROOT

SHEET = os.path.join(ROOT, "data", "labels", "author_check_sheet.csv")
OUT = os.path.join(RESULTS_DIR, "author_check.csv")


def summarise(sheet):
    """One-row summary of a filled sheet; raises ValueError while rows are still empty."""
    s = sheet.copy()
    s["all_correct"] = s["all_correct"].fillna("").astype(str).str.strip().str.lower()
    s["checked_by"] = s["checked_by"].fillna("").astype(str).str.strip()
    todo = s[~s["all_correct"].isin(["y", "n"]) | (s["checked_by"] == "")]
    if len(todo):
        raise ValueError(f"{len(todo)} of {len(s)} rows are not filled in yet "
                         "(all_correct must be y or n, and checked_by must be set)")
    n = len(s)
    ok = int((s["all_correct"] == "y").sum())
    return pd.DataFrame([{"blocks_checked": n, "blocks_fully_correct": ok,
                          "share_fully_correct": round(ok / n, 3), "blocks_with_corrections": n - ok,
                          "checked_by": "; ".join(sorted(set(s["checked_by"])))}])


def main():
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str)
    try:
        summary = summarise(sheet)
    except ValueError as err:
        sys.exit(f"Not finished: {err}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary.to_csv(OUT, index=False)
    print(summary.to_string(index=False))
    wrong = sheet[sheet["all_correct"].fillna("").astype(str).str.strip().str.lower() == "n"]
    for _, row in wrong.iterrows():
        print(f"- {row['team']} ({row['Date']}): {row['corrections']}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
