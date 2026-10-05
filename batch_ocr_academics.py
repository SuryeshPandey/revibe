#!/usr/bin/env python3
"""
Assemble the academics domain data set from the 26 keeper PDFs.

- IMAGE-ONLY keepers (per data/academics/manifest_draft.csv): OCR with Azure
  Document Intelligence prebuilt-layout via ocr_pdf.ocr_file(). The
  Scholarship Policy is NOT re-OCR'd — its existing layout output
  (ocr_test_scholarship_layout.txt) is reused to save pages.
- TEXT-OK keepers: extracted locally with pypdf (they extract cleanly; no
  need to spend Document Intelligence pages on them).

Each file becomes data/academics/<stem>.md with the standard YAML
front-matter (source_url, scraped_at, domain: academics), and
data/academics/manifest_curated.csv lists all of them with extract_method.

No Azure Search upload, no index build.
"""

import csv
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from ocr_pdf import ocr_file

logging.getLogger("pypdf").setLevel(logging.ERROR)

DATA_DIR = Path("data/academics")
PDF_DIR = DATA_DIR / "pdfs"
DRAFT = DATA_DIR / "manifest_draft.csv"
CURATED = DATA_DIR / "manifest_curated.csv"
DOMAIN = "academics"

# Already OCR'd with prebuilt-layout in the prototype step — reuse.
REUSE = {
    "Scholarship-Policy-26-27_compressed.pdf":
        DATA_DIR / "ocr_test_scholarship_layout.txt",
}


def front_matter(source_url: str) -> str:
    return ("---\n"
            f"source_url: {source_url}\n"
            f"scraped_at: {datetime.now(timezone.utc).isoformat()}\n"
            f"domain: {DOMAIN}\n"
            "---\n\n")


def pypdf_extract(path: Path):
    """(text, pages, words) via pypdf for TEXT-OK files."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            pass
    text = "\n\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text, len(reader.pages), len(text.split())


def main() -> int:
    with DRAFT.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results, manifest, di_pages = [], [], 0
    for row in rows:
        pdf_name = row["filename"]
        pdf_path = PDF_DIR / pdf_name
        md_name = Path(pdf_name).stem + ".md"
        md_path = DATA_DIR / md_name
        image_only = row["extract_status"] == "IMAGE-ONLY"
        method = "layout" if image_only else "pypdf"
        pages = words = 0
        tables = "-"
        status = "OK"

        try:
            if pdf_name in REUSE and REUSE[pdf_name].exists():
                text = REUSE[pdf_name].read_text(encoding="utf-8")
                pages = 10
                words = len(text.split())
                tables = text.count("<!-- table ")
                method = "layout (reused prototype output)"
            elif image_only:
                text, stats = ocr_file(pdf_path, "prebuilt-layout")
                pages, words = stats["pages"], stats["words"]
                tables = stats["tables"]
                di_pages += pages
            else:
                text, pages, words = pypdf_extract(pdf_path)
        except Exception as exc:
            status = f"FAILED ({type(exc).__name__}: {str(exc)[:80]})"
            text = ""

        if text.strip():
            md_path.write_text(front_matter(row["source_url"]) + text,
                               encoding="utf-8")
            manifest.append({
                "filename": md_name,
                "source_url": row["source_url"],
                "type": "page",
                "extract_method": method.split(" ")[0],
            })
        else:
            status = status if status != "OK" else "FAILED (empty output)"

        results.append({"file": md_name, "pages": pages, "words": words,
                        "tables": tables, "method": method, "status": status})
        print(f"  {status:<10} p={pages:<4} w={words:<7} t={tables!s:<4} "
              f"[{method.split(' ')[0]:<6}] {md_name}")

    with CURATED.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "source_url", "type",
                                          "extract_method"])
        w.writeheader()
        w.writerows(manifest)

    total_words = sum(r["words"] for r in results)
    low = [r for r in results if r["words"] < 100]
    failed = [r for r in results if r["status"] != "OK"]
    print(f"\nTotals: {len(results)} files, {total_words} words, "
          f"{di_pages} pages sent to Document Intelligence this run.")
    if low:
        print("LOW WORD COUNT (<100) — check these:")
        for r in low:
            print(f"  {r['file']}: {r['words']} words ({r['status']})")
    if failed:
        print("FAILED:")
        for r in failed:
            print(f"  {r['file']}: {r['status']}")
    print(f"Manifest: {CURATED} ({len(manifest)} rows)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
