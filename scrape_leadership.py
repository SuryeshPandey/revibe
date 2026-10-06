#!/usr/bin/env python3
"""
Playwright scraper for the Bennett University leadership pages.

Fetches EXACTLY the 14 leadership URLs listed below — no crawling, no
link-following (depth 0). One person per URL, except "dean-of-schools",
a listing page from which each dean's card (name + school + designation +
photo) is extracted — still without following any links.

Per page it extracts ONLY what is on that page: the person's name, their
role/designation, the bio text, and the portrait <img src> (absolute URL,
recorded as metadata; the image file is also downloaded to
data/leadership/images/ named by the person).

Output:
  data/leadership/<slug>.md        one clean markdown doc per person
  data/leadership/images/          downloaded portrait images
  data/leadership/manifest.csv     upload_to_blob-compatible manifest

Same bot-evasion approach as scraper.py: real headful Chromium, desktop UA,
polite delays. Run, then review the docs BEFORE uploading/indexing.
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

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

BASE = "https://www.bennett.edu.in/about-us/leadership"

# role label -> page URL. EXACT list; nothing else is fetched.
ROLE_PAGES = [
    ("Chancellor", f"{BASE}/chancellor/mr-vineet-jain"),
    ("Pro Chancellor", f"{BASE}/pro-chancellor/ms-revati-jain"),
    ("Vice Chancellor", f"{BASE}/vice-chancellor/dr-raj-singh/"),
    ("Chief Operating Officer", f"{BASE}/chief-operating-officer/mr-senthil"),
    ("Registrar", f"{BASE}/registrar/prof-dr-ajay-kumar-yadav/"),
    ("Director CIE", f"{BASE}/director-cie/prof-sidharth-shankar-tripathy/"),
    ("Head-IQAC & Dean Academic Affairs",
     f"{BASE}/dean-academic-affairs/prof-dr-alka-munjal/"),
    ("Controller of Examinations",
     f"{BASE}/controller-of-examinations/dr-vineet-dahiya/"),
    ("Chief Financial Officer",
     f"{BASE}/chief-financial-officer/mr-s-chandramouli/"),
    ("Dean R&D", f"{BASE}/dean-rd/prof-saurabh-kulshrestha/"),
    ("VP & Head HR", f"{BASE}/vp-head-hr/ms-preeti-shah/"),
    ("VP Admissions", f"{BASE}/vp-admissions-marketing/ms-hitankshi-thukral/"),
    ("VP Placements", f"{BASE}/vp-placements/dr-rakesh-k-singh/"),
]
DEANS_URL = f"{BASE}/dean-of-schools/"   # listing page: one card per dean

# Common short names students use for each school; added to the dean docs so
# "Dean of SCSET"-style queries embed close to the right chunk.
SCHOOL_ALIASES = {
    "School of Computer Science Engineering and Technology": "SCSET",
    "School of Engineering and Applied Sciences": "SEAS",
    "School of Law": "SOL",
    "School of AI": "SoAI (School of Artificial Intelligence)",
    "Times School of Media": "TSOM",
    "School of Liberal Arts": "SOLA",
    "School of Design": "SOD",
    "School of Management": "SOM",
}

OUTPUT_DIR = Path("./data/leadership")
IMAGES_DIR = OUTPUT_DIR / "images"
DOMAIN_LABEL = "academics"              # existing domain — no new domain
DOC_TYPE = "leadership-profile"

HEADLESS = False          # the site blocks naive bots; use a real browser
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
VIEWPORT = {"width": 1366, "height": 768}
PAGE_DELAY = (1.5, 2.5)
NAV_TIMEOUT = 60_000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def goto(page, url: str):
    try:
        page.goto(url, wait_until="networkidle")
    except PWTimeout:
        page.goto(url, wait_until="domcontentloaded")
    page.wait_for_timeout(1500)


# --------------------------------------------------------------------------- #
# In-page extractors.                                                          #
# The leadership panel is `#tp-section .tab-pane` (h3 name, h4 designation,    #
# figure img portrait, p bio). IMPORTANT: scope to #tp-section — the first     #
# `.tab-pane` on the page can be an unrelated programs widget (that is what    #
# produced the bogus "artificial intelligence" doc in the aborted run).        #
# --------------------------------------------------------------------------- #

LEADER_JS = """() => {
    const pane = document.querySelector('#tp-section .tab-pane')
              || document.querySelector('.tab-content.new-tab .tab-pane');
    if (!pane) return null;
    const name = pane.querySelector('h3')?.innerText.trim() || '';
    const designation = pane.querySelector('h4')?.innerText.trim() || '';
    const img = pane.querySelector('figure img, img.bd-img');
    const email = pane.querySelector('a[href^="mailto:"]')
        ?.getAttribute('href')?.replace('mailto:', '').trim() || '';
    const paras = Array.from(pane.querySelectorAll('p'))
        .map(p => p.innerText.replace(/\\s+/g, ' ').trim())
        .filter(t => t && !/^email\\s*:/i.test(t));
    return {name, designation, photo: img ? img.src : '', email,
            bio: paras};
}"""

# Dean-of-schools listing: one `.advisory-cmp` card per dean (inside the same
# #tp-section pane). Cards only — no links are followed.
DEANS_JS = """() => Array.from(document.querySelectorAll(
        '#tp-section .advisory-cmp, .tab-content.new-tab .advisory-cmp'))
    .map(card => {
        const img = card.querySelector('figure img');
        const name = card.querySelector('.lead-info h3')?.innerText.trim() || '';
        const paras = Array.from(card.querySelectorAll('.lead-info p'))
            .map(p => p.innerText.replace(/\\s+/g, ' ').trim());
        const designation = paras.find(t => t && !/^email\\s*:/i.test(t)) || '';
        const email = card.querySelector('a[href^="mailto:"]')
            ?.getAttribute('href')?.replace('mailto:', '').trim() || '';
        return {name, designation, email, photo: img ? img.src : ''};
    })"""


# --------------------------------------------------------------------------- #
# Output                                                                       #
# --------------------------------------------------------------------------- #

def download_photo(context, photo_url: str, person: str) -> str:
    """Save the portrait into images/ named by the person. Returns status."""
    if not photo_url:
        return "no photo URL"
    ext = os.path.splitext(urlparse(photo_url).path)[1] or ".jpg"
    dest = IMAGES_DIR / f"{slugify(person)}{ext}"
    try:
        resp = context.request.get(photo_url)
    except Exception as exc:
        return f"download failed ({exc})"
    if not resp.ok:
        return f"download failed (HTTP {resp.status})"
    body = resp.body()
    ctype = (resp.headers or {}).get("content-type", "").lower()
    if "image" not in ctype:
        return f"download skipped (not an image: {ctype})"
    dest.write_bytes(body)
    return f"saved {dest.name} ({len(body)} bytes)"


def write_doc(path: Path, *, role, name, designation, email, photo,
              source_url, bio_paras, school=None, alias=None):
    scraped_at = now_iso()
    front = (
        "---\n"
        f"source_url: {source_url}\n"
        f"scraped_at: {scraped_at}\n"
        f"domain: {DOMAIN_LABEL}\n"
        f"doc_type: {DOC_TYPE}\n"
        f"person: {name}\n"
        f"role: {role}\n"
        f"photo_url: {photo}\n"
        "---\n\n"
    )
    lines = [f"# {role} of Bennett University: {name}", ""]
    lines += [f"**Name:** {name}",
              f"**Role:** {role}, Bennett University",
              f"**Designation:** {designation}"]
    if school:
        label = f"{school} ({alias})" if alias else school
        lines.append(f"**School:** {label}")
        if alias:
            short = alias.split(" (")[0]
            lines.append(
                f"{name} is the Dean of {short} — the {school} "
                f"at Bennett University.")
    if email:
        lines.append(f"**Email:** {email}")
    lines += [f"**Photo:** {photo}", ""]
    if bio_paras:
        lines += ["## About", ""]
        for p in bio_paras:
            lines += [p, ""]
    lines += [f"Source: {source_url}", ""]
    path.write_text(front + "\n".join(lines), encoding="utf-8")
    return scraped_at


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    manifest, report = [], []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=HEADLESS)
        context = browser.new_context(user_agent=USER_AGENT,
                                      viewport=VIEWPORT, locale="en-US")
        page = context.new_page()
        page.set_default_navigation_timeout(NAV_TIMEOUT)

        # --- 13 single-leader pages --------------------------------------- #
        for role, url in ROLE_PAGES:
            print(f"\n=== {role}: {url}")
            goto(page, url)
            data = page.evaluate(LEADER_JS)
            if not data or not data["name"]:
                print("    ! leadership panel not found — SKIPPED")
                report.append({"role": role, "name": "(EXTRACTION FAILED)",
                               "designation": "", "photo": "n", "bio": 0})
                continue
            print(f"    {data['name']} — {data['designation']}")
            photo_status = download_photo(context, data["photo"],
                                          data["name"])
            print(f"    photo: {photo_status}")
            fname = f"leadership-{slugify(role)}-{slugify(data['name'])}.md"
            scraped_at = write_doc(
                OUTPUT_DIR / fname, role=role, name=data["name"],
                designation=data["designation"] or role,
                email=data["email"], photo=data["photo"], source_url=url,
                bio_paras=data["bio"])
            manifest.append({"filename": fname, "source_url": url,
                             "type": "page", "scraped_at": scraped_at})
            report.append({"role": role, "name": data["name"],
                           "designation": data["designation"] or role,
                           "photo": "y" if data["photo"] else "n",
                           "bio": sum(len(p) for p in data["bio"])})
            time.sleep(random.uniform(*PAGE_DELAY))

        # --- dean-of-schools listing page (cards only, no links) ----------- #
        print(f"\n=== Dean of Schools (listing): {DEANS_URL}")
        goto(page, DEANS_URL)
        deans = page.evaluate(DEANS_JS)
        print(f"    {len(deans)} dean card(s) found")

        for dean in deans:
            school = next((s for s in SCHOOL_ALIASES
                           if s.lower() in dean["designation"].lower()), None)
            alias = SCHOOL_ALIASES.get(school) if school else None
            role = (f"Dean, {school}" if school
                    else dean["designation"] or "School Dean")
            print(f"    {dean['name']} — {dean['designation']}")
            photo_status = download_photo(context, dean["photo"],
                                          dean["name"])
            print(f"    photo: {photo_status}")
            fname = f"leadership-dean-{slugify(school or dean['name'])}.md"
            scraped_at = write_doc(
                OUTPUT_DIR / fname, role=role, name=dean["name"],
                designation=dean["designation"], email=dean["email"],
                photo=dean["photo"], source_url=DEANS_URL,
                bio_paras=[], school=school, alias=alias)
            manifest.append({"filename": fname, "source_url": DEANS_URL,
                             "type": "page", "scraped_at": scraped_at})
            report.append({"role": role, "name": dean["name"],
                           "designation": dean["designation"],
                           "photo": "y" if dean["photo"] else "n",
                           "bio": 0})

        browser.close()

    with (OUTPUT_DIR / "manifest.csv").open("w", newline="",
                                            encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "source_url", "type", "scraped_at"])
        writer.writeheader()
        writer.writerows(manifest)

    # --- review table ------------------------------------------------------ #
    print("\nrole | name | designation | photo | bio chars")
    print("-" * 100)
    for r in report:
        print(f"{r['role']} | {r['name']} | {r['designation'][:60]} | "
              f"{r['photo']} | {r['bio']}")
    print(f"\nDone. {len(manifest)} doc(s) in {OUTPUT_DIR} "
          f"(manifest.csv included). Review before uploading/indexing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
