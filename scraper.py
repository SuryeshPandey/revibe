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
    "https://www.bennett.edu.in/placements/",
    "https://www.bennett.edu.in/career/",
    "https://www.bennett.edu.in/placement-highlights/",
    "https://www.bennett.edu.in/placements/placements-across-programs/",
    "https://www.bennett.edu.in/placement-test/bennett-finishing-school/",
    "https://www.bennett.edu.in/placements/contact-placement-cell/",
]

OUTPUT_DIR = Path("./data/careers")     # all output lands here
DOMAIN_LABEL = "careers"                # written into each file's front-matter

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

# Markdown cleaning pass (removes breadcrumbs, anchor-nav lists, links-only
# menu lines). Conservative by design: when unsure, a line is KEPT. Tables
# (any line containing "|") and headings are never touched.
MIN_CONTENT_CHARS = 200   # skip saving a page with less cleaned content
NAV_LINE_MIN_LINKS = 3    # a links-only line (no sentence text) with at least
                          # this many links is treated as menu/footer cruft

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


# Images: markdownify emits ![alt](src). Meaningful alt text is kept as
# plain readable text ("[image: <alt>]") so logo-carried information — e.g.
# recruiter/company names on the placements page — isn't lost to retrieval.
# Conservative: empty or decorative alts (icon/logo/banner/digits) are
# dropped entirely, which also removes bare image-URL noise from chunks.
IMG_MD_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
DECORATIVE_ALT_RE = re.compile(
    r"^(?:icon|img|image|logo|banner|spacer|arrow|bullet|photo|picture"
    r"|[\W\d_]*)$", re.I)


def _render_image_alts(md: str) -> str:
    def repl(match):
        alt = match.group(1).strip()
        if DECORATIVE_ALT_RE.fullmatch(alt):
            return ""
        return f"[image: {alt}]"
    return IMG_MD_RE.sub(repl, md)


def to_markdown(html: str) -> str:
    md = md_convert(html, heading_style="ATX", strip=["script", "style"])
    return collapse_blank_lines(_render_image_alts(md))


# Markdown link: [text](target)  — target may include a "title" suffix.
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]*)\)")
# Breadcrumb: a chain of two or more links separated by ">".
BREADCRUMB_RE = re.compile(
    r"\s*(\[[^\]]*\]\([^)]*\)\s*>\s*)+\[[^\]]*\]\([^)]*\)\s*")


def _residual_text(line: str) -> str:
    """What's left of a line after dropping links and separator punctuation."""
    no_links = MD_LINK_RE.sub("", line)
    return re.sub(r"[\s*\-+>•·.,/\\]+", "", no_links)


def clean_markdown(md: str):
    """Remove nav/boilerplate lines; preserve tables, headings and prose.

    A line is dropped ONLY when it is clearly cruft: a breadcrumb chain, a
    line made purely of in-page anchor links (#...), or a links-only menu
    line with NAV_LINE_MIN_LINKS+ links and no sentence text. Anything with
    a "|" (tables) or a leading "#" (headings) always survives, and when in
    doubt the line is kept. Returns (cleaned_markdown, stats).
    """
    kept, removed = [], 0
    for line in md.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        # Tables and headings are never stripped.
        if "|" in line or stripped.startswith("#"):
            kept.append(line)
            continue
        targets = MD_LINK_RE.findall(line)
        if targets and not _residual_text(line):
            # Line is links + separators only — decide which cruft kind.
            if (BREADCRUMB_RE.fullmatch(line)
                    or all(t.startswith("#") for t in targets)
                    or len(targets) >= NAV_LINE_MIN_LINKS):
                removed += 1
                continue
        kept.append(line)
    cleaned = collapse_blank_lines("\n".join(kept))
    stats = {
        "original_chars": len(md),
        "cleaned_chars": len(cleaned),
        "lines_removed": removed,
    }
    return cleaned, stats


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
                markdown, clean_stats = clean_markdown(to_markdown(html))
                pdfs, crawl = self._collect_links(page, url)
                return {
                    "blocked": False,
                    "status": status,
                    "headless": headless,
                    "markdown": markdown,
                    "content_len": len(markdown),
                    "clean_stats": clean_stats,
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

        # Validate it is really a PDF before saving: a .pdf link can resolve to
        # an HTML error page (e.g. transportationfees.pdf returned "<!DOC...").
        # Require BOTH the Content-Type and the "%PDF" magic bytes to agree.
        body = resp.body()
        content_type = (resp.headers or {}).get("content-type", "").lower()
        if "application/pdf" not in content_type or not body.startswith(b"%PDF"):
            return name, "SKIPPED (not a real PDF)"

        dest.write_bytes(body)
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

                cs = res["clean_stats"]
                print(f"    loaded OK  (HTTP {res['status']}, "
                      f"via {'headless' if res['headless'] else 'headful'}, "
                      f"content={res['content_len']} chars, "
                      f"source={res['source']})")
                print(f"    cleaning: {cs['original_chars']} -> "
                      f"{cs['cleaned_chars']} chars, "
                      f"{cs['lines_removed']} line(s) removed")
                print(f"    PDFs found: {len(res['pdfs'])}")

                if res["content_len"] < MIN_CONTENT_CHARS:
                    # Too little real content to be worth indexing. PDFs found
                    # on the page are still harvested below.
                    print(f"    SKIPPED (too little content): {url}")
                else:
                    # --- save page markdown with YAML front-matter -----------
                    slug = slug_for(url)
                    md_path = OUTPUT_DIR / f"{slug}.md"
                    front = (
                        "---\n"
                        f"source_url: {url}\n"
                        f"scraped_at: {scraped_at}\n"
                        f"domain: {DOMAIN_LABEL}\n"
                        "---\n\n"
                    )
                    md_path.write_text(front + res["markdown"],
                                       encoding="utf-8")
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
                    if status.startswith("SKIPPED"):
                        print(f"      PDF {status}: {pdf_url}")
                    else:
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
