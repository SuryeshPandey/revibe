#!/usr/bin/env python3
"""
Ingest the Bennett E-Cell / Innovation Centre pages into a NEW, standalone
Azure AI Search index ("ecell-index").

Purely additive: nothing here touches the admission/careers/academics
containers or indexes, the orchestrator, routing, or the frontend. The domain
stays disconnected until its descriptor (see ecell_domain.py) is wired in.

Pipeline (reuses the repo's existing machinery — imported/invoked, not edited):
  1. Scrape the 4 Innovation Centre pages with scraper.Scraper (same Playwright
     setup, content extraction, markdown cleaning as the other domains), saving
     front-mattered .md files + manifest.csv under data/ecell/.
  2. Upload to blob container "ecell" via the existing upload_to_blob.py
     (run as `upload_to_blob.py --domain ecell`).
  3. Chunk + embed (text-embedding-3-small) + push to "ecell-index" via the
     existing build_index.py (run as `build_index.py --domain ecell`).

If ANY seed page comes back blocked/empty, the script reports exactly which
URLs failed and STOPS before uploading/indexing — nothing partial is pushed.
Fallback for bot-blocked pages: save the page HTML manually as
  <html-dir>/<slug>.html   (slug printed in the failure report)
and re-run with --html-dir <dir>; saved files are extracted with the same
content selectors + cleaning pass as the live scrape.

Secrets come from .env via the reused scripts' own load_dotenv; nothing is
printed or written.
"""

import argparse
import csv
import random
import subprocess
import sys
import time
from pathlib import Path

# Reuse the existing scraper's browser setup, extraction and cleaning.
from scraper import (
    CONTENT_SELECTORS,
    MIN_CONTENT_CHARS,
    PAGE_DELAY,
    REMOVE_SELECTORS,
    Scraper,
    clean_markdown,
    now_iso,
    slug_for,
    to_markdown,
)

DOMAIN = "ecell"
SEED_URLS = [
    "https://www.bennett.edu.in/innovation-centre/about-us/",
    "https://www.bennett.edu.in/innovation-centre/startup-portfolio/",
    "https://www.bennett.edu.in/innovation-centre/mentors/",
    "https://www.bennett.edu.in/innovation-centre/spark-cell/",
]
OUTPUT_DIR = Path("data") / DOMAIN
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"

# Some innovation-centre pages keep their content OUTSIDE <main> (about-us has
# an empty <main>; mentors has none), so the standard selector pass either
# comes up empty or falls back to the whole body with the site's mega-menu
# attached. This deeper chrome list — verified against both pages — removes
# the header/menu/footer blocks so the body fallback yields clean content.
DEEP_REMOVE = REMOVE_SELECTORS + [
    ".wrapper", "#menuOverlay", ".menu-overlay", ".menu-slide",
    ".tabs-container-dyn", ".tab-content-dyn", ".bgfx",
    ".footer-link", ".modal", "form", "iframe",
]
# Everything from the floating "Apply Now" CTA onward is fixed page chrome
# (chat widget, enquiry modal, lightbox error strings) — cut it.
TAIL_MARKER = "[Apply Now](https://applications.bennett.edu.in"


def trim_tail(markdown: str) -> str:
    cut = markdown.find(TAIL_MARKER)
    return markdown[:cut].rstrip() + "\n" if cut != -1 else markdown


def fetch_deep(scraper: Scraper, url: str) -> str:
    """Body-wide extraction with DEEP_REMOVE chrome stripping (headful)."""
    _, context = scraper._context(False)
    page = context.new_page()
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(5_000)
        html = page.evaluate(
            """(removeSelectors) => {
                const clone = document.body.cloneNode(true);
                removeSelectors.forEach(s =>
                    clone.querySelectorAll(s).forEach(n => n.remove()));
                return clone.innerHTML;
            }""", DEEP_REMOVE)
    finally:
        page.close()
    cleaned, _ = clean_markdown(to_markdown(html or ""))
    return cleaned


def save_page(url: str, markdown: str, scraped_at: str) -> dict:
    """Write one page's .md with the same front-matter the other domains use."""
    md_path = OUTPUT_DIR / f"{slug_for(url)}.md"
    front = (
        "---\n"
        f"source_url: {url}\n"
        f"scraped_at: {scraped_at}\n"
        f"domain: {DOMAIN}\n"
        "---\n\n"
    )
    md_path.write_text(front + trim_tail(markdown), encoding="utf-8")
    return {"filename": md_path.name, "source_url": url,
            "type": "page", "scraped_at": scraped_at}


def extract_saved_html(html: str) -> str:
    """Mirror the live extraction for a manually saved HTML file:
    first non-empty content selector, else body with deep chrome removal."""
    from bs4 import BeautifulSoup

    def _render(node, strip):
        node = BeautifulSoup(str(node), "html.parser")
        for sel in ["script", "style"] + strip:
            for tag in node.select(sel):
                tag.decompose()
        cleaned, _ = clean_markdown(to_markdown(node.decode()))
        return cleaned

    soup = BeautifulSoup(html, "html.parser")
    for sel in CONTENT_SELECTORS:
        node = soup.select_one(sel)
        if node is not None:
            cleaned = _render(node, [])
            if len(cleaned) >= MIN_CONTENT_CHARS:
                return cleaned
    return _render(soup.body or soup, DEEP_REMOVE)


def scrape_live():
    """Scrape all seeds; return (manifest_rows, failed: [(url, reason)])."""
    from playwright.sync_api import sync_playwright
    rows, failed = [], []
    with sync_playwright() as pw:
        scraper = Scraper(pw)
        try:
            for url in SEED_URLS:
                print(f"\n=== {url}")
                res = scraper.fetch(url)
                if res.get("blocked"):
                    reason = f"BLOCKED (HTTP status: {res.get('status')})"
                    print(f"    {reason}")
                    failed.append((url, reason))
                    time.sleep(random.uniform(*PAGE_DELAY))
                    continue

                markdown, source = res["markdown"], res["source"]
                if (len(markdown) < MIN_CONTENT_CHARS
                        or source.startswith("body")):
                    # Empty <main> / whole-body cruft — re-extract deep-clean.
                    markdown = fetch_deep(scraper, url)
                    source = "body (deep-clean)"
                if len(markdown) < MIN_CONTENT_CHARS:
                    reason = f"EMPTY ({len(markdown)} chars after cleaning)"
                    print(f"    {reason}")
                    failed.append((url, reason))
                else:
                    print(f"    loaded OK (HTTP {res['status']}, "
                          f"content={len(markdown)} chars, source={source})")
                    rows.append(save_page(url, markdown, now_iso()))
                time.sleep(random.uniform(*PAGE_DELAY))
        finally:
            scraper.close()
    return rows, failed


def ingest_saved(html_dir: Path):
    """Ingest manually saved <slug>.html files instead of live scraping."""
    rows, failed = [], []
    for url in SEED_URLS:
        path = html_dir / f"{slug_for(url)}.html"
        print(f"\n=== {url}\n    file: {path}")
        if not path.exists():
            failed.append((url, f"MISSING saved file {path}"))
            print("    MISSING")
            continue
        markdown = extract_saved_html(path.read_text(encoding="utf-8",
                                                     errors="replace"))
        if len(markdown) < MIN_CONTENT_CHARS:
            failed.append((url, f"EMPTY ({len(markdown)} chars after cleaning)"))
            print("    EMPTY after cleaning")
            continue
        print(f"    extracted {len(markdown)} chars")
        rows.append(save_page(url, markdown, now_iso()))
    return rows, failed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape + index the E-Cell/Innovation Centre domain "
                    "into the standalone ecell-index.")
    parser.add_argument("--html-dir", type=Path,
                        help="ingest manually saved <slug>.html files from "
                             "this directory instead of live scraping")
    parser.add_argument("--scrape-only", action="store_true",
                        help="stop after writing data/ecell/ (no upload/index)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, failed = (ingest_saved(args.html_dir) if args.html_dir
                    else scrape_live())

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "source_url", "type", "scraped_at"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)}/{len(SEED_URLS)} page(s) saved. "
          f"Manifest: {MANIFEST_PATH}")

    if failed:
        print("\nSTOPPING — these URLs could not be ingested "
              "(nothing was uploaded or indexed):")
        for url, reason in failed:
            print(f"  {reason}: {url}")
            print(f"    fallback filename: {slug_for(url)}.html")
        return 2
    if args.scrape_only:
        return 0

    # Reuse the existing per-domain scripts, unmodified, for upload + index.
    for script in ("upload_to_blob.py", "build_index.py"):
        cmd = [sys.executable, script, "--domain", DOMAIN]
        print(f"\n>>> {' '.join(cmd)}")
        if subprocess.run(cmd).returncode != 0:
            print(f"ERROR: {script} failed — stopping.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
