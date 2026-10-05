#!/usr/bin/env python3
"""
RECON inventory of the Registrar Office notice board.

Loads the notices page with the same real-browser setup as scraper.py, lists
every link in the main content region (title, url, pdf/page, any visible date
nearby), probes each PDF with HEAD + a tiny ranged GET (Content-Type, %PDF
magic bytes, size) WITHOUT downloading full files, and writes
academics_inventory.csv. Nothing is downloaded in bulk or indexed.
"""

import csv
import re
import sys
import time
from datetime import datetime
from urllib.parse import unquote, urlparse

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

# Reuse the scraper's bot-handling setup (UA, viewport, block detection).
from scraper import (BLOCK_SIGNALS, CONTENT_SELECTORS, NAV_TIMEOUT,
                     USER_AGENT, VIEWPORT)

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

TARGET_URL = "https://www.bennett.edu.in/notices-registrar-office/"
OUTPUT_CSV = "academics_inventory.csv"
PROBE_DELAY = 0.25          # polite pause between PDF probes (s)
HEADLESS = False            # site blocks naive bots

EVERGREEN_KEYWORDS = [
    "calendar", "exam", "datesheet", "schedule", "grading", "revaluation",
    "holiday", "academic", "timetable", "regulation", "ordinance",
]

# --------------------------------------------------------------------------- #
# Date sniffing                                                                #
# --------------------------------------------------------------------------- #

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec")
_M = "|".join(MONTHS)
DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_M})[a-z]*\.?,?\s+\d{{4}}\b",
               re.I),
    re.compile(rf"\b(?:{_M})[a-z]*\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",
               re.I),
]
DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y",
]


def parse_date(raw: str):
    """Best-effort parse of a sniffed date string; None if unparseable."""
    txt = re.sub(r"(\d{1,2})(st|nd|rd|th)", r"\1", raw, flags=re.I)
    txt = txt.replace(",", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(txt, fmt)
        except ValueError:
            continue
    return None


def find_date(*texts):
    """Return (datetime|None, raw string) for the first date found in texts."""
    for text in texts:
        if not text:
            continue
        for pat in DATE_PATTERNS:
            m = pat.search(text)
            if m:
                raw = m.group(0)
                return parse_date(raw), raw
    return None, ""


def human_size(n):
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# --------------------------------------------------------------------------- #
# Probing                                                                      #
# --------------------------------------------------------------------------- #

def probe_pdf(request_ctx, url):
    """HEAD + tiny ranged GET: (real_pdf, size, content_type). No full download."""
    ctype, size = "", None
    try:
        head = request_ctx.head(url, timeout=20_000)
        ctype = (head.headers or {}).get("content-type", "")
        clen = (head.headers or {}).get("content-length", "")
        if clen.isdigit():
            size = int(clen)
    except Exception:
        pass
    magic_ok = False
    try:
        got = request_ctx.get(url, headers={"Range": "bytes=0-15"},
                              timeout=30_000)
        body = got.body()
        magic_ok = body.startswith(b"%PDF")
        if not ctype:
            ctype = (got.headers or {}).get("content-type", "")
        m = re.search(r"/(\d+)\s*$", (got.headers or {}).get("content-range", ""))
        if m:
            size = int(m.group(1))
        elif size is None and got.status == 200:
            size = len(body)  # server ignored Range; body length is the size
    except Exception:
        pass
    real = magic_ok and "application/pdf" in ctype.lower()
    return real, size, ctype


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> int:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=HEADLESS)
        context = browser.new_context(user_agent=USER_AGENT,
                                      viewport=VIEWPORT, locale="en-US")
        page = context.new_page()
        page.set_default_navigation_timeout(NAV_TIMEOUT)
        try:
            resp = page.goto(TARGET_URL, wait_until="networkidle")
        except PWTimeout:
            resp = page.goto(TARGET_URL, wait_until="domcontentloaded")
        status = resp.status if resp else None
        body_text = page.inner_text("body")[:3000].lower()
        if (status and status >= 400) or any(s in body_text
                                             for s in BLOCK_SIGNALS):
            print(f"BLOCKED (HTTP {status}) — aborting recon.")
            browser.close()
            return 1
        print(f"Loaded OK (HTTP {status})")

        # Find the main content region (same selector order as the scraper).
        content_sel = next(
            (s for s in CONTENT_SELECTORS if page.query_selector(s)), None)
        scope = content_sel or "body"
        print(f"Content region: {scope}")

        # Every anchor in the content region. The notice board is a
        # "Subject | Action" table whose links all say "Click Here", so the
        # real title comes from the row's first non-"Click Here" cell.
        links = page.eval_on_selector_all(
            f"{scope} a[href]",
            """els => els.map(e => {
                const tr = e.closest('tr');
                let rowTitle = '';
                if (tr) {
                    const cells = [...tr.children].map(
                        td => td.innerText.trim());
                    rowTitle = cells.find(
                        t => t && !/^click here$/i.test(t)) || '';
                }
                return {
                    text: (e.innerText || e.textContent || '').trim(),
                    rowTitle: rowTitle,
                    href: e.href,
                    context: (tr ? tr.innerText
                              : ((e.closest('li,p,article,div') || {})
                                 .innerText || '')).trim().slice(0, 250),
                };
            })""",
        )
        total_anchors = page.eval_on_selector_all(
            "a[href]", "els => els.length")

        host = urlparse(TARGET_URL).netloc
        rows, seen = [], set()
        for ln in links:
            href = (ln["href"] or "").split("#")[0]
            if not href or href.startswith(("mailto:", "tel:", "javascript:")):
                continue
            if href in seen:
                continue
            seen.add(href)
            is_pdf = urlparse(href).path.lower().endswith(".pdf")
            link_text = ln["text"]
            if re.fullmatch(r"click here", link_text, re.I):
                link_text = ""
            title = (ln["rowTitle"] or link_text
                     or unquote(urlparse(href).path.rsplit("/", 1)[-1]))
            dt, raw = find_date(ln["rowTitle"], ln["text"], ln["context"])
            if dt is None:
                # No visible date — fall back to the WordPress upload path
                # (/uploads/YYYY/MM/), clearly marked as an upload date.
                m = re.search(r"/uploads/(\d{4})/(\d{2})/", href)
                if m:
                    y, mo = int(m.group(1)), int(m.group(2))
                    if 2000 <= y <= 2100 and 1 <= mo <= 12:
                        dt, raw = datetime(y, mo, 1), f"{y}-{mo:02d}*"
            rows.append({
                "title": re.sub(r"\s+", " ", title)[:120],
                "url": href,
                "type": "pdf" if is_pdf else "page",
                "date": raw,
                "_dt": dt,
                "real_pdf": "",
                "size": "",
                "_size": None,
            })

        pdf_rows = [r for r in rows if r["type"] == "pdf"]
        print(f"Links in content region: {len(rows)} "
              f"({len(pdf_rows)} PDFs, {len(rows) - len(pdf_rows)} pages); "
              f"{total_anchors - len(links)} nav/footer anchors outside the "
              f"content region were excluded.")
        print(f"Probing {len(pdf_rows)} PDF link(s) "
              f"(HEAD + 16-byte ranged GET, no full downloads)...")
        for i, r in enumerate(pdf_rows, 1):
            real, size, ctype = probe_pdf(context.request, r["url"])
            r["real_pdf"] = "y" if real else "n"
            r["_size"] = size
            r["size"] = human_size(size)
            r["_ctype"] = ctype
            print(f"  [{i}/{len(pdf_rows)}] {r['real_pdf']} "
                  f"{r['size']:>8}  {r['title'][:60]}", file=sys.stderr)
            time.sleep(PROBE_DELAY)

        browser.close()

    # Sort: dated rows newest first, then undated by title.
    rows.sort(key=lambda r: ((0, -r["_dt"].timestamp()) if r["_dt"]
                             else (1, r["title"].lower())))

    # --- CSV -----------------------------------------------------------------
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["title", "url", "type", "date",
                                          "real_pdf", "size"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # --- table ---------------------------------------------------------------
    print(f"\n{'title':<64} | {'type':<4} | {'date':<10} | rpdf | size")
    print("-" * 100)
    for r in rows:
        print(f"{r['title'][:64]:<64} | {r['type']:<4} | "
              f"{r['date'][:10]:<10} | {r['real_pdf'] or '-':<4} | {r['size']}")

    # --- summary -------------------------------------------------------------
    real = sum(1 for r in pdf_rows if r["real_pdf"] == "y")
    fake = sum(1 for r in pdf_rows if r["real_pdf"] == "n")
    evergreen = [r for r in rows
                 if any(k in r["title"].lower() for k in EVERGREEN_KEYWORDS)]
    print(f"\nSummary: {len(rows)} links | {len(pdf_rows)} PDFs "
          f"({real} real, {fake} fake/HTML-masquerading) | "
          f"{len(rows) - len(pdf_rows)} sub-pages")
    print(f"\nEvergreen candidates ({len(evergreen)}), by keyword "
          f"{EVERGREEN_KEYWORDS}:")
    for r in evergreen:
        print(f"  [{r['type']}] {r['title'][:90]}  "
              f"({r['date'] or 'undated'}, {r['size'] or '-'})")
    print(f"\nSaved: {OUTPUT_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
