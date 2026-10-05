#!/usr/bin/env python3
"""
OCR a local PDF with Azure Document Intelligence (prebuilt-read).

Usage: python ocr_pdf.py <pdf_path> [-o output.txt]

Reads AZURE_DOC_INTELLIGENCE_ENDPOINT / _KEY from .env. Output is
markdown-ish plain text in reading order (paragraphs when the service
returns them, else per-page lines), with any detected tables rendered as
markdown tables. Note: the "prebuilt-read" model is OCR-only and usually
reports no table structures — "prebuilt-layout" is the table-aware model.
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "prebuilt-read"


def ocr_file(pdf_path: Path, model: str = DEFAULT_MODEL) -> tuple[str, dict]:
    """Return (text, stats) for one PDF."""
    load_dotenv()
    endpoint = os.environ.get("AZURE_DOC_INTELLIGENCE_ENDPOINT")
    key = os.environ.get("AZURE_DOC_INTELLIGENCE_KEY")
    if not endpoint or not key:
        print("ERROR: AZURE_DOC_INTELLIGENCE_ENDPOINT / _KEY missing from "
              ".env.", file=sys.stderr)
        sys.exit(1)

    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential

    client = DocumentIntelligenceClient(endpoint, AzureKeyCredential(key))
    with pdf_path.open("rb") as f:
        try:
            poller = client.begin_analyze_document(
                model, body=f, content_type="application/pdf")
        except TypeError:
            # Older SDK versions use a different parameter name.
            f.seek(0)
            poller = client.begin_analyze_document(
                model, analyze_request=f, content_type="application/pdf")
    result = poller.result()

    tables = getattr(result, "tables", None) or []
    # Character ranges covered by tables: paragraphs inside them are skipped
    # (layout reports table cells as paragraphs too) and the markdown table
    # is emitted at that position instead.
    table_ranges = [(s.offset, s.offset + s.length)
                    for t in tables for s in (t.spans or [])]

    def in_table(offset):
        return any(start <= offset < end for start, end in table_ranges)

    blocks = []  # (text_offset, rendered_text), sorted for reading order

    paragraphs = getattr(result, "paragraphs", None)
    if paragraphs:
        # Service-provided reading order; headings get a markdown prefix.
        for para in paragraphs:
            role = getattr(para, "role", None)
            text = (para.content or "").strip()
            spans = getattr(para, "spans", None) or []
            offset = spans[0].offset if spans else 0
            if not text or in_table(offset):
                continue
            if role in ("title",):
                blocks.append((offset, f"# {text}"))
            elif role in ("sectionHeading",):
                blocks.append((offset, f"## {text}"))
            elif role in ("pageHeader", "pageFooter", "pageNumber"):
                continue  # skip repeating chrome
            else:
                blocks.append((offset, text))
    else:
        pos = 0
        for page in result.pages or []:
            blocks.append((pos, f"<!-- page {page.page_number} -->"))
            for line in page.lines or []:
                spans = getattr(line, "spans", None) or []
                offset = spans[0].offset if spans else pos
                if not in_table(offset):
                    blocks.append((offset, line.content))
                pos = offset + 1

    for i, table in enumerate(tables, 1):
        rows = {}
        for cell in table.cells:
            content = (cell.content or "").replace("\n", " ").replace("|", "\\|")
            # Propagate merged cells (row/column spans) into every covered
            # position so the markdown table is unambiguous row by row.
            for dr in range(getattr(cell, "row_span", None) or 1):
                for dc in range(getattr(cell, "column_span", None) or 1):
                    rows.setdefault(cell.row_index + dr, {}).setdefault(
                        cell.column_index + dc, content)
        md = [f"<!-- table {i} ({table.row_count}x{table.column_count}) -->"]
        for r in sorted(rows):
            md.append("| " + " | ".join(
                rows[r].get(c, "") for c in range(table.column_count)) + " |")
            if r == 0:
                md.append("|" + "|".join(
                    "---" for _ in range(table.column_count)) + "|")
        offset = (table.spans[0].offset if getattr(table, "spans", None)
                  else 10**12 + i)
        blocks.append((offset, "\n".join(md)))

    blocks.sort(key=lambda b: b[0])
    text = "\n\n".join(b[1] for b in blocks).strip() + "\n"
    stats = {
        "pages": len(result.pages or []),
        "paragraphs": len(paragraphs or []),
        "tables": len(tables),
        "words": len(text.split()),
        "chars": len(text),
    }
    return text, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="OCR a PDF with Azure Document "
                                             "Intelligence (prebuilt-read).")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--output", type=Path,
                    help="output text file (default: alongside the PDF)")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL,
                    help="prebuilt-read (OCR only) or prebuilt-layout "
                         "(tables; costs more per page)")
    args = ap.parse_args()
    if not args.pdf.exists():
        print(f"ERROR: {args.pdf} not found.", file=sys.stderr)
        return 1

    print(f"OCR ({args.model}): {args.pdf}")
    text, stats = ocr_file(args.pdf, args.model)
    out = args.output or args.pdf.with_suffix(".ocr.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"pages={stats['pages']} paragraphs={stats['paragraphs']} "
          f"tables={stats['tables']} words={stats['words']} "
          f"chars={stats['chars']}")
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
