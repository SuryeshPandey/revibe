#!/usr/bin/env python3
"""
RECON step for the "academics" domain: classify the registrar notice-board
inventory (academics_inventory.csv) into KEEP / DENY / REVIEW, download ONLY
the keepers to data/academics/pdfs/, test text-extractability on each, and
write academics_keep_deny.md + data/academics/manifest_draft.csv.

No Azure upload, no index build.
"""

import csv
import io
import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

from scraper import NAV_TIMEOUT, USER_AGENT, VIEWPORT

logging.getLogger("pypdf").setLevel(logging.ERROR)

INVENTORY = "academics_inventory.csv"
OUT_MD = "academics_keep_deny.md"
PDF_DIR = Path("data/academics/pdfs")
MANIFEST_DRAFT = Path("data/academics/manifest_draft.csv")
TEXT_OK_MIN_WORDS = 50
DOWNLOAD_DELAY = 0.5

# --------------------------------------------------------------------------- #
# Classification rules: first match wins. ("~" prefix = regex, else substring  #
# on the lowercased title; "=" prefix = exact lowercase title.)                #
# --------------------------------------------------------------------------- #

RULES = [
    # Year-specific keeps must precede their generic "older year" denies.
    ("academic calendar a.y. 2026-27", "KEEP", "Newest academic calendar (current AY)"),
    ("academic calend", "DENY", "Older academic year (2026-27 kept)"),
    ("scholarship policy ay 2026-27", "KEEP", "Newest scholarship policy"),
    ("sports scholarship policy", "KEEP", "Student-facing scholarship policy"),
    ("scholarship policy ay", "DENY", "Older year (AY 2026-27 kept)"),
    ("refund policy ay 2026-27", "KEEP", "Newest refund policy"),
    ("hostel/sports refund policy for returning students ay 2025-26",
     "KEEP", "Newest hostel/sports refund policy"),
    ("hostel/sports refund policy", "DENY", "Older year (AY 2025-26 kept)"),
    ("refund policy ay", "DENY", "Older year (AY 2026-27 kept)"),

    # Committees / cells / boards: constitutions, not student-facing policy.
    ("committee", "DENY", "Committee constitution"),
    ("cell", "DENY", "Committee/cell constitution"),
    ("advisory board", "DENY", "Board constitution"),
    ("task force", "DENY", "Committee constitution"),
    ("sgrc", "DENY", "Committee constitution"),

    # One-offs / reports.
    ("annual report", "DENY", "Institutional report, not policy"),
    ("appointment of registrar", "DENY", "One-off staffing notification"),

    # Rules / ordinances (student-facing) — KEEP.
    ("examination manual", "KEEP", "Core examination rules"),
    ("minimum attendance", "KEEP", "Attendance criteria for exams"),
    ("academic rules for undergraduate", "KEEP", "UG academic rules (SCSET)"),
    ("academic rules for master", "KEEP", "PG academic rules (SCSET)"),
    ("lateral entry ordinance", "KEEP", "Lateral-entry rules"),
    ("change of stream", "KEEP", "Stream-change rules"),
    ("issue of academic documents", "KEEP", "Transcripts/documents procedure"),
    ("=ufm", "KEEP", "Unfair-means (exam malpractice) rules"),
    ("discipline and conduct", "KEEP", "Student conduct rules"),

    # Student-life policies — KEEP.
    ("anti ragging policy", "KEEP", "Student-safety policy"),
    ("standing orders", "KEEP", "Campus/hostel/library standing orders"),
    ("internship policy", "KEEP", "Student internship rules"),
    ("placement policy", "KEEP", "Placement rules"),
    ("sexual harras", "KEEP", "POSH policy (site spells 'Harrasment')"),
    ("earn while you learn", "KEEP", "Student-facing program"),
    ("value added courses", "KEEP", "Academic course info"),
    ("slow learners", "KEEP", "Academic support policy"),
    ("admission withdrawal form", "KEEP", "Student-facing procedure/form"),
    ("duplicate id card", "KEEP", "Student-facing procedure"),

    # Staff/admin — DENY.
    ("hr manual", "DENY", "Staff-facing"),
    ("employee welfare", "DENY", "Staff-facing"),
    ("training & development", "DENY", "Staff-facing"),
    ("travel policy", "DENY", "Staff-facing"),
    ("consultancy", "DENY", "Staff/research admin"),
    ("professor of practice", "DENY", "Staff hiring policy"),
    ("sponsored research", "DENY", "Research admin"),
    ("code of ethics", "DENY", "Research admin"),
    ("research guide", "DENY", "Research admin"),
    ("phd sponsored candidate", "DENY", "Niche admin guideline"),
    ("disposal", "DENY", "Records admin"),
    ("document retention", "DENY", "Records admin"),
    ("event sponsorship", "DENY", "Admin policy"),
    ("environment health", "DENY", "Admin policy"),
    ("feedback", "DENY", "Admin/QA document"),
    ("~\\bit policy\\b", "DENY", "41MB staff/IT admin doc (per instruction)"),
    ("=circular", "DENY", "Untitled 2022 circular"),

    # 2017–2022-era per-program documents, likely superseded.
    ("=b.tech.", "DENY", "2017-era program doc, likely superseded"),
    ("=m.tech.", "DENY", "2017-era program doc, likely superseded"),
    ("=mba", "DENY", "2017-era program doc, likely superseded"),
    ("=bba", "DENY", "2017-era program doc, likely superseded"),
    ("ba (journalism", "DENY", "2017-era program doc, likely superseded"),
    ("ba liberal arts", "DENY", "2022-era program doc, likely superseded"),
    ("bba llb", "DENY", "2019-era program doc, likely superseded"),

    # Unsure — REVIEW (not downloaded in this step).
    ("phd regulations", "REVIEW", "PhD-student-facing but 14.8MB (likely scanned)"),
    ("=ph.d.", "REVIEW", "Ambiguous title; verify content (6.7MB, 2024)"),
    ("no dues form", "REVIEW", "Form — useful but possibly scanned"),
    ("authorization letter", "REVIEW", "Form — useful but possibly scanned"),
    ("ai & ap policy", "REVIEW", "Ambiguous title; verify content"),
    ("disability policy", "REVIEW", "Student-facing accessibility — likely keep"),
    ("~\\bip policy\\b", "REVIEW", "Affects student research/IP — maybe keep"),
    ("social extension", "REVIEW", "Student activity guideline — maybe keep"),
    ("quries online", "REVIEW", "Query-portal circular; contact info may be stale"),
    ("grievance redressal mechanism", "REVIEW", "Student-facing — likely keep"),
    ("student council policy", "REVIEW", "Student-facing — maybe keep"),
    ("gender equity", "REVIEW", "Student-facing — likely keep"),
    ("mentor mentee", "REVIEW", "Student-facing — maybe keep"),
    ("innovation, incubation", "REVIEW", "For students & faculty — maybe keep"),
    ("sports policy", "REVIEW", "General sports policy — maybe keep"),
]


def classify(title: str, row_type: str):
    if row_type != "pdf":
        return "DENY", "Web page, not part of the PDF set"
    t = title.lower().strip()
    for pat, verdict, reason in RULES:
        if pat.startswith("="):
            hit = t == pat[1:]
        elif pat.startswith("~"):
            hit = bool(re.search(pat[1:], t))
        else:
            hit = pat in t
        if hit:
            return verdict, reason
    return "REVIEW", "Unclassified — needs eyes"


# --------------------------------------------------------------------------- #
# Extraction test                                                              #
# --------------------------------------------------------------------------- #

def extract_stats(path: Path):
    """(pages, words, status) via pypdf, pdfplumber fallback for low yields."""
    from pypdf import PdfReader
    pages, words = 0, 0
    try:
        reader = PdfReader(str(path))
        pages = len(reader.pages)
        text = []
        for pg in reader.pages:
            try:
                text.append(pg.extract_text() or "")
            except Exception:
                pass
        words = len("\n".join(text).split())
    except Exception:
        pass
    if words < TEXT_OK_MIN_WORDS:
        try:
            import pdfplumber
            with pdfplumber.open(str(path)) as pdf:
                pages = pages or len(pdf.pages)
                t2 = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
            words = max(words, len(t2.split()))
        except Exception:
            pass
    status = "TEXT-OK" if words >= TEXT_OK_MIN_WORDS else "IMAGE-ONLY"
    return pages, words, status


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(
            str(r[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    with open(INVENTORY, newline="", encoding="utf-8") as f:
        inv = list(csv.DictReader(f))

    for row in inv:
        row["verdict"], row["reason"] = classify(row["title"], row["type"])

    keep = [r for r in inv if r["verdict"] == "KEEP"]
    deny = [r for r in inv if r["verdict"] == "DENY"]
    review = [r for r in inv if r["verdict"] == "REVIEW"]
    print(f"Classified: {len(keep)} KEEP, {len(deny)} DENY, "
          f"{len(review)} REVIEW (of {len(inv)})")

    # --- download keepers via real browser context ---------------------------
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading {len(keep)} keeper PDF(s) to {PDF_DIR} ...")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        ctx = browser.new_context(user_agent=USER_AGENT, viewport=VIEWPORT)
        page = ctx.new_page()
        page.set_default_navigation_timeout(NAV_TIMEOUT)
        # Visit the site once so the request context carries normal cookies.
        try:
            page.goto("https://www.bennett.edu.in/",
                      wait_until="domcontentloaded")
        except Exception:
            pass
        for r in keep:
            name = urlparse(r["url"]).path.rsplit("/", 1)[-1] or "file.pdf"
            dest = PDF_DIR / name
            r["filename"] = name
            if dest.exists():
                print(f"  exists: {name}")
                continue
            try:
                resp = ctx.request.get(r["url"], timeout=120_000)
                body = resp.body()
                if not (resp.ok and body.startswith(b"%PDF")):
                    print(f"  FAILED (not a PDF / HTTP {resp.status}): {name}")
                    r["filename"] = ""
                    continue
                dest.write_bytes(body)
                print(f"  ok: {name} ({len(body) // 1024}KB)")
            except Exception as exc:
                print(f"  FAILED ({type(exc).__name__}): {name}")
                r["filename"] = ""
            time.sleep(DOWNLOAD_DELAY)
        browser.close()

    # --- extraction test ------------------------------------------------------
    print("\nTesting extractability ...")
    extract_rows = []
    for r in keep:
        if not r.get("filename"):
            extract_rows.append({"filename": "(download failed)",
                                 "title": r["title"], "size": r["size"],
                                 "pages": "-", "words": "-",
                                 "status": "DOWNLOAD-FAILED"})
            continue
        pages, words, status = extract_stats(PDF_DIR / r["filename"])
        r["extract_status"] = status
        extract_rows.append({"filename": r["filename"], "title": r["title"],
                             "size": r["size"], "pages": pages,
                             "words": words, "status": status})
        print(f"  {status:<10} p={pages:<4} w={words:<7} {r['filename'][:70]}")

    # --- write markdown -------------------------------------------------------
    md = [
        "# Academics domain — keep/deny proposal (registrar notice board)",
        "",
        f"Source: `{INVENTORY}` (96 PDFs + 3 pages). Dates in the inventory "
        "are WordPress upload months (`*`), not published dates.",
        "",
        f"## KEEP ({len(keep)})",
        "",
        md_table(keep, ["title", "url", "size", "reason"]),
        "",
        f"## DENY ({len(deny)})",
        "",
        md_table(deny, ["title", "url", "size", "reason"]),
        "",
        f"## REVIEW ({len(review)}) — not downloaded; decide before scraping",
        "",
        md_table(review, ["title", "url", "size", "reason"]),
        "",
        "## Extractability of KEEP files",
        "",
        md_table(extract_rows,
                 ["filename", "size", "pages", "words", "status"]),
        "",
    ]
    Path(OUT_MD).write_text("\n".join(md), encoding="utf-8")

    # --- manifest draft --------------------------------------------------------
    with MANIFEST_DRAFT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "source_url", "type", "extract_status"])
        for r in keep:
            if r.get("filename"):
                w.writerow([r["filename"], r["url"], "pdf",
                            r.get("extract_status", "")])

    ok = sum(1 for e in extract_rows if e["status"] == "TEXT-OK")
    img = sum(1 for e in extract_rows if e["status"] == "IMAGE-ONLY")
    print(f"\nKeepers: {ok} TEXT-OK, {img} IMAGE-ONLY. "
          f"Wrote {OUT_MD} and {MANIFEST_DRAFT}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
