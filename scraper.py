#!/usr/bin/env python3
"""
Playwright web scraper for a university RAG pipeline.

Scrapes a list of seed pages into clean Markdown + downloaded PDFs, laid out so
the output folder can be uploaded straight to Azure Blob Storage for Azure AI
Search ingestion.

Clone this for other domains (academics, careers, campus) by editing the CONFIG
block below — nothing else needs to change.
"""

import csv
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from markdownify import markdownify as md_convert
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

# --------------------------------------------------------------------------- #
# CONFIG  — edit this block to re-target the scraper at another site/section.  #
# --------------------------------------------------------------------------- #

SEED_URLS = [
    "https://www.bennett.edu.in/admission/fee-structure/",  # priority
    "https://www.bennett.edu.in/admission/",
    "https://www.bennett.edu.in/admission/scholarships/",
]

OUTPUT_DIR = Path("./data/admission")   # all output lands here
DOMAIN_LABEL = "admission"              # written into each file's front-matter

# Depth-1 crawl of same-domain /admission/ links. 0 = off (seeds only),
# 1 = also follow links discovered on the seed pages.
MAX_DEPTH = 0
CRAWL_PATH_PREFIX = "/admission/"       # only follow links under this path

# Browser behaviour. This site blocks naive bots, so we default to a real,
# visible browser. If you are confident the target allows headless, flip this
# to True — blocked pages are automatically retried headful regardless.
HEADLESS = False
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
VIEWPORT = {"width": 1366, "height": 768}
PAGE_DELAY = (2.0, 3.0)                  # polite random delay between pages (s)
NAV_TIMEOUT = 60_000                     # per-navigation timeout (ms)

# Main-content selectors, tried in order; first non-empty match wins.
CONTENT_SELECTORS = [
    "main",
    "article",
    ".entry-content",
    ".elementor-widget-container",
    "#content",
]
# Fallback: whole <body> with this chrome stripped out.
REMOVE_SELECTORS = [
    "nav", "header", "footer", "script", "style", ".menu", ".cookie",
]

# Signals that a page is a block / bot-challenge rather than real content.
BLOCK_SIGNALS = [
    "access denied", "are you a human", "verify you are human", "captcha",
    "cloudflare", "checking your browser", "attention required",
    "request unauthorized", "please enable javascript and cookies",
]

PDFS_DIR = OUTPUT_DIR / "pdfs"
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slug_for(url: str) -> str:
    """admission/fee-structure/  ->  admission__fee-structure"""
    path = urlparse(url).path.strip("/")
    if not path:
        return "index"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", path.replace("/", "__"))


def collapse_blank_lines(text: str) -> str:
    """Trim trailing spaces and collapse runs of blank lines to a single one."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip() + "\n"


def to_markdown(html: str) -> str:
    md = md_convert(html, heading_style="ATX", strip=["script", "style"])
    return collapse_blank_lines(md)


# --------------------------------------------------------------------------- #
# Scraper                                                                      #
# --------------------------------------------------------------------------- #

class Scraper:
    """Owns Playwright browser contexts and does per-URL fetch/extract work."""

    def __init__(self, pw):
        self.pw = pw
        self._contexts = {}  # headless(bool) -> (browser, context)

    def _context(self, headless: bool):
        if headless not in self._contexts:
            browser = self.pw.chromium.launch(headless=headless)
            context = browser.new_context(
                user_agent=USER_AGENT,
                viewport=VIEWPORT,
                locale="en-US",
            )
            self._contexts[headless] = (browser, context)
        return self._contexts[headless]

    def _modes(self):
        """Primary mode first; if headless, fall back to headful on a block."""
        return [HEADLESS] if not HEADLESS else [True, False]

    @staticmethod
    def _is_blocked(page, status) -> bool:
        if status is not None and status >= 400:
            return True
        try:
            text = page.inner_text("body")[:3000].lower()
        except Exception:
            text = ""
        if any(sig in text for sig in BLOCK_SIGNALS):
            return True
        return len(text.strip()) < 50  # suspiciously empty = likely blocked

    @staticmethod
    def _extract_content(page) -> tuple[str, str]:
        """Return (html, source) using the first non-empty selector, else body.

        The chosen node is cloned and cleaned (script/style always stripped;
        the fallback also drops nav/header/footer/menu/cookie chrome) so no
        CSS or JS text leaks into the Markdown.
        """
        clean_js = """([selector, removeSelectors]) => {
            const root = selector
                ? document.querySelector(selector)
                : document.body;
            if (!root) return null;
            const clone = root.cloneNode(true);
            ['script', 'style', ...removeSelectors].forEach(s =>
                clone.querySelectorAll(s).forEach(n => n.remove()));
            return clone.innerHTML;
        }"""
        for sel in CONTENT_SELECTORS:
            if not page.query_selector(sel):
                continue
            # Content nodes keep their own chrome; just drop script/style.
            html = page.evaluate(clean_js, [sel, []])
            if html and html.strip():
                return html, sel
        # Fallback: whole body with chrome removed too.
        html = page.evaluate(clean_js, [None, REMOVE_SELECTORS])
        return (html or ""), "body (fallback)"

    @staticmethod
    def _collect_links(page, base_url):
        """Return (pdf_urls, crawl_urls). Browser resolves relative hrefs."""
        hrefs = page.eval_on_selector_all(
            "a[href]", "els => els.map(e => e.href)"
        )
        base_host = urlparse(base_url).netloc
        pdfs, crawl = [], []
        for href in hrefs:
            if not href:
                continue
            parsed = urlparse(href)
            if parsed.path.lower().split("?")[0].endswith(".pdf"):
                pdfs.append(href)
            elif (parsed.netloc == base_host
                  and CRAWL_PATH_PREFIX in parsed.path):
                crawl.append(href.split("#")[0])
        return list(dict.fromkeys(pdfs)), list(dict.fromkeys(crawl))

    def fetch(self, url: str) -> dict:
        """Load, extract and parse a page, retrying headful if blocked."""
        last = None
        for headless in self._modes():
            _, context = self._context(headless)
            page = context.new_page()
            page.set_default_navigation_timeout(NAV_TIMEOUT)
            try:
                try:
                    resp = page.goto(url, wait_until="networkidle")
                except PWTimeout:
                    # networkidle may never settle on heavy sites; take what
                    # we have once the DOM is ready.
                    resp = page.goto(url, wait_until="domcontentloaded")
                status = resp.status if resp else None

                if self._is_blocked(page, status):
                    last = {"blocked": True, "status": status,
                            "headless": headless}
                    continue  # try next mode (headful) if available

                html, source = self._extract_content(page)
                markdown = to_markdown(html)
                pdfs, crawl = self._collect_links(page, url)
                return {
                    "blocked": False,
                    "status": status,
                    "headless": headless,
                    "markdown": markdown,
                    "content_len": len(markdown),
                    "source": source,
                    "pdfs": pdfs,
                    "crawl": crawl,
                }
            finally:
                page.close()
        return last or {"blocked": True, "status": None, "headless": HEADLESS}

    def download_pdf(self, url: str, headless: bool, dest_dir: Path):
        """Download a PDF reusing the browser's session/cookies."""
        _, context = self._context(headless)
        name = os.path.basename(urlparse(url).path) or "download.pdf"
        dest = dest_dir / name
        if dest.exists():
            return name, "skipped (duplicate)"
        try:
            resp = context.request.get(url)
        except Exception as exc:
            return name, f"failed ({exc})"
        if not resp.ok:
            return name, f"failed (HTTP {resp.status})"
        dest.write_bytes(resp.body())
        return name, "ok"

    def close(self):
        for browser, context in self._contexts.values():
            try:
                context.close()
                browser.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PDFS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []          # dicts: filename, source_url, type, scraped_at
    seen_pages, seen_pdfs = set(), set()
    queue = [(u, 0) for u in SEED_URLS]

    with sync_playwright() as pw:
        scraper = Scraper(pw)
        try:
            while queue:
                url, depth = queue.pop(0)
                if url in seen_pages:
                    continue
                seen_pages.add(url)

                print(f"\n=== {url}")
                res = scraper.fetch(url)
                scraped_at = now_iso()

                if res.get("blocked"):
                    print(f"    BLOCKED  (HTTP status: {res.get('status')}) "
                          f"— skipping, continuing with the rest")
                    continue

                # --- save page markdown with YAML front-matter ---------------
                slug = slug_for(url)
                md_path = OUTPUT_DIR / f"{slug}.md"
                front = (
                    "---\n"
                    f"source_url: {url}\n"
                    f"scraped_at: {scraped_at}\n"
                    f"domain: {DOMAIN_LABEL}\n"
                    "---\n\n"
                )
                md_path.write_text(front + res["markdown"], encoding="utf-8")
                print(f"    loaded OK  (HTTP {res['status']}, "
                      f"via {'headless' if res['headless'] else 'headful'}, "
                      f"content={res['content_len']} chars, "
                      f"source={res['source']})")
                print(f"    PDFs found: {len(res['pdfs'])}")
                manifest_rows.append({
                    "filename": md_path.name,
                    "source_url": url,
                    "type": "page",
                    "scraped_at": scraped_at,
                })

                # --- download discovered PDFs --------------------------------
                for pdf_url in res["pdfs"]:
                    if pdf_url in seen_pdfs:
                        continue
                    seen_pdfs.add(pdf_url)
                    name, status = scraper.download_pdf(
                        pdf_url, res["headless"], PDFS_DIR)
                    print(f"      PDF {status}: {name}")
                    if status == "ok":
                        manifest_rows.append({
                            "filename": name,
                            "source_url": pdf_url,
                            "type": "pdf",
                            "scraped_at": now_iso(),
                        })

                # --- optional depth-1 crawl ----------------------------------
                if depth < MAX_DEPTH:
                    for link in res["crawl"]:
                        if link not in seen_pages:
                            queue.append((link, depth + 1))

                time.sleep(random.uniform(*PAGE_DELAY))  # polite delay
        finally:
            scraper.close()

    # --- write manifest ------------------------------------------------------
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "source_url", "type", "scraped_at"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    pages = sum(1 for r in manifest_rows if r["type"] == "page")
    pdfs = sum(1 for r in manifest_rows if r["type"] == "pdf")
    print(f"\nDone. {pages} page(s), {pdfs} PDF(s). "
          f"Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
