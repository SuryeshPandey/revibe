# University RAG scraper

A small Playwright scraper that turns a list of seed pages into clean Markdown
plus downloaded PDFs, laid out so the output folder can be uploaded straight to
Azure Blob Storage for Azure AI Search ingestion.

Currently configured for the Bennett University **admission** section, but the
config block at the top of `scraper.py` makes it reusable for other sections
(academics, careers, campus) — just change the seeds and output dir.

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium        # one-time browser download
```

## Run

```bash
python scraper.py
```

The site blocks naive bots, so the scraper defaults to a **visible** browser
(`HEADLESS = False`) with a realistic user-agent and viewport. A window will
open and drive itself — that's expected. If you set `HEADLESS = True` and a page
is blocked, it is automatically retried with a visible browser.

## Output

Everything is written under `./data/admission/` (set by `OUTPUT_DIR`):

```
data/admission/
├── admission__fee-structure.md     # page content as Markdown + YAML front-matter
├── admission.md
├── admission__scholarships.md
├── pdfs/                            # every discovered .pdf, original filenames
└── manifest.csv                    # filename, source_url, type (page|pdf), scraped_at
```

Each `.md` file starts with a front-matter block:

```yaml
---
source_url: https://www.bennett.edu.in/admission/fee-structure/
scraped_at: 2026-10-02T12:00:00+00:00
domain: admission
---
```

Per URL, the run logs whether the page loaded OK or was blocked (with HTTP
status), the extracted content length, and how many PDFs were found.

## Configuring for another section

Edit the `CONFIG` block at the top of `scraper.py`:

| Setting             | What it controls                                             |
|---------------------|-------------------------------------------------------------|
| `SEED_URLS`         | Pages to scrape.                                            |
| `OUTPUT_DIR`        | Where files are written.                                   |
| `DOMAIN_LABEL`      | `domain:` value in each file's front-matter.               |
| `MAX_DEPTH`         | `0` = seeds only; `1` = also follow same-domain links.     |
| `CRAWL_PATH_PREFIX` | Path prefix a link must contain to be crawled.             |
| `HEADLESS`          | `False` for blocking sites; blocked pages retry headful.   |
| `CONTENT_SELECTORS` | Main-content selectors, tried in order.                    |

## Dependencies

Only two: `playwright` (Chromium browser automation) and `markdownify`
(HTML → Markdown).
