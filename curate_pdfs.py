#!/usr/bin/env python3
"""
Non-destructive PDF curation for a scraped domain folder.

Driven by manifest.csv: decides KEEP vs DROP for each downloaded PDF using
simple deny-substring patterns, moves dropped files into a _dropped/ subfolder
(nothing is deleted, so it is fully reversible), and writes a curated manifest
containing only the kept rows. The original manifest.csv and all .md files are
left untouched.

Reuse per domain by editing the CONFIG block below.
"""

import csv
import shutil
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# CONFIG — edit per domain.                                                    #
# --------------------------------------------------------------------------- #

DATA_DIR = "data/careers"

# Case-insensitive substrings. A PDF filename matching ANY of these is dropped,
# unless its exact name is listed in KEEP_EXCEPTIONS.
DENY_PATTERNS = [
    "bci", "bcid", "aiu", "association-of-indian-universities",
    "annexure", "approval", "consent", "2f-letter",
    "telephone-directory", "directory", "ncc",
    # Staff hiring cruft (job descriptions / recruitment ads, not student data)
    "job-opening", "jd", "recruitment-ad", "outreach", "lab-ass",
    "deputy-", "regional-manager", "admissions-outreach",
]

# Exact filenames to always drop — for files the keyword patterns miss
# (e.g. admission-domain PDFs footer-linked onto every careers page, and
# staff job descriptions scraped from /career/). Exact names take priority.
DENY_FILENAMES = [
    "Fee-Refund-Policy-26-27.pdf",
    "International-Admissions-Brochure-2026-SAARC.pdf",
    "BU-Recruitment-AD-2025-v2_SCSET-December-31-2025-copy-2.pdf",
    "BU-Recruitment-AD-2025-v2_SOD-December-31-2025.pdf",
    "Job-Opening-Finance-Department-29-08-2023.pdf",
    "Job-Opening-Placements-Manager-29-08-2023.pdf",
    "Lab-Assitant-_CSE-Job-Advertisement-23-08-2023.pdf",
    "Regional-Manager-Admissions-Outreach-.pdf",
    "Deputy-Registrar-JD.pdf",
    "Lab-Assistant-%E2%80%93-Biotechnology.pdf",
    "Deputy-Manager-Manager-Admission-Outreach-Gujarat.pdf",
    "Deputy-Manager-Manager-Admission-Outreach-Delhi-NCR.pdf",
    "Deputy-Manager-Manager-Admission-Outreach-Agra.pdf",
    "Deputy-Manager-Manager-Admission-Outreach-Maharashtra.pdf",
    "Deputy-Manager-Manager-Admission-Outreach-Bangalore.pdf",
    "Admissions-Outreach_Bangalore.pdf",
]

# Exact filenames to force-keep even if they match a DENY pattern.
KEEP_EXCEPTIONS = [
    "Career-Counselling-Activities.pdf",
]


# --------------------------------------------------------------------------- #
# Curation                                                                     #
# --------------------------------------------------------------------------- #

def deny_match(filename: str):
    """Return a deny reason: exact-filename match first, then substring patterns."""
    if filename in DENY_FILENAMES:
        return "exact filename deny"
    lower = filename.lower()
    for pat in DENY_PATTERNS:
        if pat.lower() in lower:
            return f"matched '{pat}'"
    return None


def main() -> int:
    data_dir = Path(DATA_DIR)
    manifest_path = data_dir / "manifest.csv"
    curated_path = data_dir / "manifest_curated.csv"
    pdfs_dir = data_dir / "pdfs"
    dropped_dir = pdfs_dir / "_dropped"

    if not manifest_path.exists():
        print(f"ERROR: {manifest_path} not found.", file=sys.stderr)
        return 1

    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    kept_rows = []              # rows to write to curated manifest
    kept_pdfs, dropped_pdfs = [], []   # (filename, reason) for the summary

    for row in rows:
        if row.get("type") != "pdf":
            kept_rows.append(row)          # pages (and anything non-pdf) kept
            continue

        filename = row.get("filename", "")
        deny_reason = deny_match(filename)
        if deny_reason and filename not in KEEP_EXCEPTIONS:
            dropped_pdfs.append((filename, deny_reason))
        else:
            kept_rows.append(row)
            reason = "forced keep" if deny_reason else "no deny match"
            kept_pdfs.append((filename, reason))

    # --- move dropped files (reversible) ------------------------------------
    moved, missing = [], []
    if dropped_pdfs:
        dropped_dir.mkdir(parents=True, exist_ok=True)
    for filename, _ in dropped_pdfs:
        src = pdfs_dir / filename
        if src.exists():
            shutil.move(str(src), str(dropped_dir / filename))
            moved.append(filename)
        else:
            missing.append(filename)

    # --- write curated manifest (original left untouched) -------------------
    with curated_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)

    # --- summary ------------------------------------------------------------
    width = max(
        [len(n) for n, _ in kept_pdfs + dropped_pdfs] + [len("filename")]
    )

    print(f"\nCuration summary for {data_dir}")
    print(f"(deny patterns: {', '.join(DENY_PATTERNS)})")

    print(f"\nKEPT PDFs ({len(kept_pdfs)}):")
    print(f"  {'filename'.ljust(width)}  reason")
    print(f"  {'-' * width}  {'-' * 12}")
    for name, reason in sorted(kept_pdfs):
        print(f"  {name.ljust(width)}  {reason}")

    print(f"\nDROPPED PDFs ({len(dropped_pdfs)}):")
    print(f"  {'filename'.ljust(width)}  reason")
    print(f"  {'-' * width}  {'-' * 12}")
    for name, reason in sorted(dropped_pdfs):
        suffix = "" if name in moved else "  [NOT FOUND on disk]"
        print(f"  {name.ljust(width)}  {reason}{suffix}")

    pages = sum(1 for r in kept_rows if r.get("type") == "page")
    print(
        f"\nTotals: {len(kept_pdfs)} kept, {len(dropped_pdfs)} dropped "
        f"({len(moved)} moved to {dropped_dir}), {pages} page(s) kept."
    )
    if missing:
        print(f"Note: {len(missing)} dropped row(s) had no file on disk "
              f"(already moved?): {', '.join(missing)}")
    print(f"Curated manifest: {curated_path}")
    print(f"Original manifest left untouched: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
