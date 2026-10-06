#!/usr/bin/env python3
"""
Add bios to the 8 dean docs in data/leadership/ (currently 0 bio chars).

Flow (strictly bounded — 1 listing page + exactly 8 dean profile pages):
  1. Open the dean-of-schools listing page and read each dean card's
     profile link (the card's "View More" / name link). Exactly 8 expected;
     abort if more are found.
  2. Fetch ONLY those 8 profile pages. No further links are followed.
  3. On each profile page extract ONLY the bio text. Dean profiles use the
     faculty template, so the bio lives in `.profile-discription` (the
     counterpart of the #tp-section leader panel) — publications, education
     tables, nav and programs widgets are ignored. Name, designation and
     photo are read from `.faculty-information` / `.ff-img` only to VERIFY
     against what we already scraped; the existing doc values are kept.
  4. Insert the bio as an "## About" section into the dean's existing doc.
     A dean whose page fails or has no bio is left untouched.

The 13 individual leader docs are not touched.
"""

import random
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

DEANS_URL = "https://www.bennett.edu.in/about-us/leadership/dean-of-schools/"
LEADERSHIP_DIR = Path("./data/leadership")
MAX_PROFILE_PAGES = 8

HEADLESS = False
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
VIEWPORT = {"width": 1366, "height": 768}
PAGE_DELAY = (1.5, 2.5)
NAV_TIMEOUT = 60_000


def goto(page, url: str):
    try:
        page.goto(url, wait_until="networkidle")
    except PWTimeout:
        page.goto(url, wait_until="domcontentloaded")
    page.wait_for_timeout(1500)


# Dean cards on the listing page: name + profile link only.
CARDS_JS = """() => Array.from(document.querySelectorAll(
        '#tp-section .advisory-cmp, .tab-content.new-tab .advisory-cmp'))
    .map(card => ({
        name: card.querySelector('.lead-info h3')?.innerText.trim() || '',
        profile_url: card.querySelector('._morebtn a')?.href
                  || card.querySelector('.lead-info a:not([href^="mailto:"])')?.href
                  || '',
    }))"""

# Faculty profile template: bio paragraphs live in `.profile-discription`
# (sic — the site's own class name). Header block only for verification.
PROFILE_JS = """() => ({
    bio: Array.from(document.querySelectorAll('.profile-discription p'))
        .map(p => p.innerText.replace(/\\s+/g, ' ').trim())
        .filter(Boolean),
    name: document.querySelector('.faculty-information h3')
        ?.innerText.trim() || '',
    designation: document.querySelector('.faculty-information .designation')
        ?.innerText.replace(/\\s+/g, ' ').trim() || '',
    photo: document.querySelector('.ff-img img')?.src || '',
})"""


def find_dean_doc(name: str):
    """Match a dean card's name to its existing doc via `person:` frontmatter."""
    for path in sorted(LEADERSHIP_DIR.glob("leadership-dean-*.md")):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"^person: (.+)$", text, re.M)
        if m and m.group(1).strip() == name:
            return path, text
    return None, None


def insert_bio(doc_text: str, bio_paras) -> str:
    """Add '## About' + bio before the trailing 'Source:' line."""
    about = "## About\n\n" + "\n\n".join(bio_paras) + "\n\n"
    m = re.search(r"^Source: ", doc_text, re.M)
    if not m:
        return doc_text.rstrip() + "\n\n" + about
    i = m.start()
    return doc_text[:i] + about + doc_text[i:]


def main() -> int:
    report = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=HEADLESS)
        context = browser.new_context(user_agent=USER_AGENT,
                                      viewport=VIEWPORT, locale="en-US")
        page = context.new_page()
        page.set_default_navigation_timeout(NAV_TIMEOUT)

        print(f"=== listing: {DEANS_URL}")
        goto(page, DEANS_URL)
        cards = [c for c in page.evaluate(CARDS_JS) if c["name"]]
        print(f"    {len(cards)} dean card(s)")
        if len(cards) > MAX_PROFILE_PAGES:
            print(f"ABORT: {len(cards)} cards found, expected at most "
                  f"{MAX_PROFILE_PAGES} — something is wrong.")
            browser.close()
            return 1

        for card in cards:
            name, url = card["name"], card["profile_url"]
            doc_path, doc_text = find_dean_doc(name)
            row = {"name": name, "bio": 0, "status": ""}
            report.append(row)
            if doc_path is None:
                row["status"] = "FAILED: no existing doc matches this name"
                continue
            if not url:
                row["status"] = "FAILED: no profile link on card — doc left as-is"
                continue
            if "## About" in doc_text:
                row["status"] = "skipped: doc already has a bio"
                row["bio"] = len(doc_text.split("## About", 1)[1])
                continue

            print(f"\n=== {name}: {url}")
            goto(page, url)
            prof = page.evaluate(PROFILE_JS)
            if not prof["bio"]:
                row["status"] = "FAILED: no bio on profile page — doc left as-is"
                continue

            # Verify against what we already have (report only, keep ours).
            checks = []
            if prof["name"] and prof["name"] != name:
                checks.append(f"name differs on profile: {prof['name']!r}")
            doc_photo = re.search(r"^photo_url: (.+)$", doc_text, re.M)
            if (prof["photo"] and doc_photo
                    and prof["photo"] != doc_photo.group(1).strip()):
                checks.append("photo differs on profile (kept ours)")
            doc_desig = re.search(r"^\*\*Designation:\*\* (.+)$", doc_text,
                                  re.M)
            if (prof["designation"] and doc_desig and
                    re.sub(r"\W+", "", prof["designation"].lower()) !=
                    re.sub(r"\W+", "", doc_desig.group(1).lower())):
                checks.append(f"designation differs on profile: "
                              f"{prof['designation']!r}")

            doc_path.write_text(insert_bio(doc_text, prof["bio"]),
                                encoding="utf-8")
            row["bio"] = sum(len(p) for p in prof["bio"])
            row["status"] = ("ok" if not checks
                             else "ok; " + "; ".join(checks))
            print(f"    bio: {row['bio']} chars "
                  f"({len(prof['bio'])} paragraph(s)) -> {doc_path.name}")
            time.sleep(random.uniform(*PAGE_DELAY))

        browser.close()

    print("\nname | new bio chars | status")
    print("-" * 90)
    for r in report:
        print(f"{r['name']} | {r['bio']} | {r['status']}")
    failed = sum(1 for r in report if r["status"].startswith("FAILED"))
    print(f"\nDone. {len(report)} dean(s), {failed} failure(s). "
          f"Docs NOT indexed — review first.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
