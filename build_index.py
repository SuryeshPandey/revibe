#!/usr/bin/env python3
"""
Build an Azure AI Search vector index from the Bennett admission blobs.

Pipeline: list blobs -> extract text (.md / .pdf) -> chunk -> embed each chunk
with Azure OpenAI -> upload one search document per chunk (with its embedding)
to an Azure AI Search index configured for vector (HNSW) search.

All config is read from .env. Secrets are never hardcoded and never printed;
startup only reports "loaded ✓" / "MISSING" per env var.
"""

import argparse
import os
import re
import sys
from urllib.parse import unquote

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# CONFIG — per-domain values derive from --domain:                             #
#   CONTAINER = <domain>, INDEX_NAME = <domain>-index.                         #
#   --fresh deletes the existing index before recreating it.                   #
# --------------------------------------------------------------------------- #

DEFAULT_DOMAIN = "admission"
INDEX_NAME = f"{DEFAULT_DOMAIN}-index"   # overridden by --domain in main()
CONTAINER = DEFAULT_DOMAIN
EMBED_DIM = 1536
CHUNK_SIZE = 1000          # characters
CHUNK_OVERLAP = 150
OPENAI_API_VERSION = "2024-10-21"

UPLOAD_BATCH = 100

REQUIRED_ENV = [
    "AZURE_STORAGE_CONNECTION_STRING",
    "AZURE_SEARCH_ENDPOINT",
    "AZURE_SEARCH_ADMIN_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_KEY",
    "AZURE_OPENAI_EMBED_DEPLOYMENT",   # = text-embedding-3-small
]


# --------------------------------------------------------------------------- #
# Env validation                                                               #
# --------------------------------------------------------------------------- #

def load_and_check_env() -> dict:
    load_dotenv()
    print("Environment variables:")
    env, missing = {}, []
    for name in REQUIRED_ENV:
        val = os.environ.get(name)
        if val:
            env[name] = val
            print(f"  {name}: loaded ✓")
        else:
            missing.append(name)
            print(f"  {name}: MISSING")
    if missing:
        print("\nERROR: missing required env var(s): "
              + ", ".join(missing)
              + "\nAdd them to your .env file and re-run.", file=sys.stderr)
        sys.exit(1)
    return env


# --------------------------------------------------------------------------- #
# Text extraction + chunking                                                   #
# --------------------------------------------------------------------------- #

def extract_text(name: str, data: bytes) -> str:
    """Return plain text for a blob; .md decoded, .pdf text-extracted."""
    lower = name.lower()
    if lower.endswith(".md"):
        return data.decode("utf-8", errors="replace")
    if lower.endswith(".pdf"):
        import io
        from pypdf import PdfReader
        text_parts = []
        try:
            reader = PdfReader(io.BytesIO(data))
        except Exception as exc:
            print(f"    ! could not open PDF {name}: "
                  f"{type(exc).__name__}: {exc}")
            return ""
        for i, page in enumerate(reader.pages):
            try:
                text_parts.append(page.extract_text() or "")
            except Exception as exc:
                print(f"    ! skipped page {i} of {name}: "
                      f"{type(exc).__name__}: {exc}")
        return "\n".join(text_parts)
    # Unknown type: best-effort decode.
    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int, overlap: int):
    """Split into ~size-char chunks on whitespace, overlapping by `overlap`."""
    words = text.split()
    chunks, current, length = [], [], 0
    for word in words:
        add = len(word) + (1 if current else 0)
        if length + add > size and current:
            chunks.append(" ".join(current))
            # Rebuild the tail for overlap (by character budget).
            tail, tail_len = [], 0
            for w in reversed(current):
                wl = len(w) + (1 if tail else 0)
                if tail_len + wl > overlap:
                    break
                tail.insert(0, w)
                tail_len += wl
            current, length = tail[:], tail_len
        current.append(word)
        length += add
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


# ---- Calendar-aware chunking (academic calendar files ONLY) ---------------
# The calendar is a day-by-day table; plain chunking separates dates from
# their semester identity and flattens line breaks, letting adjacent rows
# blur (a "Fall semester" question once got an EVEN-semester date, then a
# holiday row's date). The calendar path therefore (1) reformats the table
# to one "YYYY-MM-DD (Day): event" line per dated event, dropping empty day
# rows, (2) chunks line-wise so rows stay intact, and (3) prepends a
# semester context header (with the Fall/Spring aliases students use).
CAL_ROW_RE = re.compile(
    r"^(\d{2})-(\d{2})-(\d{4})\s+([A-Za-z]+day)\b\s*(.*)$")
CAL_NOISE_RE = re.compile(r"^date\s+day\s+type\s+event\s*$", re.I)
OVERVIEW_HEADER = ("[Academic Calendar overview. Fall/Autumn = Odd Semester "
                   "(July-December); Spring = Even Semester (January-June)]")


def _reformat_calendar(text: str):
    """Return (preamble_lines, [(year, month, formatted_event_line), ...])."""
    preamble, events = [], []
    current = None  # (year, month, "YYYY-MM-DD", day)
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or CAL_NOISE_RE.match(line):
            continue
        m = CAL_ROW_RE.match(line)
        if m:
            d, mo, y, day, rest = m.groups()
            current = (int(y), int(mo), f"{y}-{mo}-{d}", day)
            rest = rest.strip()
            if rest.lower().startswith("teaching day"):
                rest = rest[len("teaching day"):].strip()  # noise type column
            if rest:  # empty/placeholder day rows are dropped
                events.append([*current, rest])
        elif current is None:
            preamble.append(line)  # front-matter / title block
        elif line.startswith("(") and events and events[-1][2] == current[2]:
            events[-1][4] += " " + line  # parenthetical continues the event
        else:
            events.append([*current, line])  # extra event on the same day
    lines = [(y, mo, f"{date} ({day}): {ev.rstrip(',').strip()}")
             for y, mo, date, day, ev in events]
    return preamble, lines


def _chunk_lines(lines, size, overlap):
    """Chunk whole lines (never splitting one), overlapping by ~overlap chars."""
    chunks, cur, cur_len = [], [], 0
    for ln in lines:
        add = len(ln) + 1
        if cur and cur_len + add > size:
            chunks.append("\n".join(cur))
            tail, tlen = [], 0
            for prev in reversed(cur):
                if tlen + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tlen += len(prev) + 1
            cur, cur_len = tail, tlen
        cur.append(ln)
        cur_len += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_calendar(text: str, size: int, overlap: int):
    """One-event-per-line calendar chunks, each under a semester header."""
    preamble, dated = _reformat_calendar(text)
    chunks = []
    if preamble:
        body = max(size - len(OVERVIEW_HEADER) - 1, 200)
        for piece in _chunk_lines(preamble, body, overlap):
            chunks.append(f"{OVERVIEW_HEADER}\n{piece}")

    # Key-dates chunk: the verbatim commencement lines regrouped, so
    # "when does the semester start?" retrieves them all in one chunk
    # (individually they sit mid-chunk among admin rows and rank poorly).
    key_lines = [ln for _, _, ln in dated
                 if "commencement of classes" in ln.lower()]
    if key_lines:
        chunks.append(
            "[Academic Calendar - KEY DATES: semester start / commencement "
            "of classes. Fall/Autumn = Odd Semester (July-December); "
            "Spring = Even Semester (January-June)]\n" + "\n".join(key_lines))

    groups, cur_key = [], None  # consecutive events in the same semester
    for year, month, line in dated:
        key = ("Odd", year) if month >= 7 else ("Even", year)
        if key != cur_key:
            cur_key = key
            groups.append((key, []))
        groups[-1][1].append(line)

    for (sem, year), lines in groups:
        months = "July-December" if sem == "Odd" else "January-June"
        alias = "Fall/Autumn" if sem == "Odd" else "Spring"
        header = (f"[Academic Calendar - {sem} Semester, {months} {year} "
                  f"(also called the {alias} semester)]")
        body = max(size - len(header) - 1, 200)
        for piece in _chunk_lines(lines, body, overlap):
            chunks.append(f"{header}\n{piece}")
    return chunks


_KEY_RE = re.compile(r"[^A-Za-z0-9_\-=]")


def sanitize_key(name: str) -> str:
    """Azure Search keys allow only letters, digits, _, -, =."""
    return _KEY_RE.sub("_", name)


# --------------------------------------------------------------------------- #
# Index creation                                                               #
# --------------------------------------------------------------------------- #

def ensure_index(env: dict, fresh: bool = False):
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(name="title", type=SearchFieldDataType.String,
                    searchable=False, retrievable=True),
        SearchField(name="source_url", type=SearchFieldDataType.String,
                    searchable=False, retrievable=True, filterable=True),
        SearchField(name="doc_type", type=SearchFieldDataType.String,
                    searchable=False, filterable=True),
        SearchField(name="domain", type=SearchFieldDataType.String,
                    searchable=False, filterable=True),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBED_DIM,
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        profiles=[VectorSearchProfile(
            name="hnsw-profile",
            algorithm_configuration_name="hnsw-config",
        )],
    )

    from azure.search.documents.indexes.models import SearchIndex
    index = SearchIndex(name=INDEX_NAME, fields=fields,
                        vector_search=vector_search)

    client = SearchIndexClient(
        endpoint=env["AZURE_SEARCH_ENDPOINT"],
        credential=AzureKeyCredential(env["AZURE_SEARCH_ADMIN_KEY"]),
    )
    if fresh:
        try:
            client.delete_index(INDEX_NAME)
            print(f"Deleted existing index '{INDEX_NAME}' ✓")
        except Exception:
            print(f"No existing index '{INDEX_NAME}' to delete.")
    client.create_or_update_index(index)
    print(f"Index '{INDEX_NAME}' created/updated ✓")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> int:
    global INDEX_NAME, CONTAINER
    parser = argparse.ArgumentParser(
        description="Build an Azure AI Search vector index from a domain's blobs.")
    parser.add_argument("--domain", default=DEFAULT_DOMAIN,
                        help="domain name (container <domain>, index <domain>-index)")
    parser.add_argument("--fresh", action="store_true",
                        help="delete the existing index before recreating it")
    args = parser.parse_args()
    INDEX_NAME = f"{args.domain}-index"
    CONTAINER = args.domain

    env = load_and_check_env()

    from azure.core.credentials import AzureKeyCredential
    from azure.storage.blob import BlobServiceClient
    from azure.search.documents import SearchClient
    from openai import AzureOpenAI

    # --- index ---
    try:
        ensure_index(env, fresh=args.fresh)
    except Exception as exc:
        print(f"ERROR creating index: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    # --- clients ---
    blob_service = BlobServiceClient.from_connection_string(
        env["AZURE_STORAGE_CONNECTION_STRING"])
    container = blob_service.get_container_client(CONTAINER)

    search_client = SearchClient(
        endpoint=env["AZURE_SEARCH_ENDPOINT"],
        index_name=INDEX_NAME,
        credential=AzureKeyCredential(env["AZURE_SEARCH_ADMIN_KEY"]),
    )

    openai_client = AzureOpenAI(
        azure_endpoint=env["AZURE_OPENAI_ENDPOINT"],
        api_key=env["AZURE_OPENAI_KEY"],
        api_version=OPENAI_API_VERSION,
    )
    embed_model = env["AZURE_OPENAI_EMBED_DEPLOYMENT"]

    def embed(text: str):
        return openai_client.embeddings.create(
            model=embed_model, input=text).data[0].embedding

    # --- process blobs ---
    blobs_processed = chunks_created = docs_uploaded = failures = 0
    pending = []

    def flush():
        nonlocal docs_uploaded, failures
        if not pending:
            return
        try:
            results = search_client.upload_documents(documents=pending)
            ok = sum(1 for r in results if r.succeeded)
            docs_uploaded += ok
            failures += len(results) - ok
        except Exception as exc:
            failures += len(pending)
            print(f"  ! upload batch failed: {type(exc).__name__}: {exc}")
        pending.clear()

    try:
        blob_list = list(container.list_blobs())
    except Exception as exc:
        print(f"ERROR listing blobs: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    for blob in blob_list:
        name = blob.name
        print(f"\n- {name}")
        try:
            downloader = container.download_blob(name)
            data = downloader.readall()
            props = container.get_blob_client(name).get_blob_properties()
            meta = props.metadata or {}
        except Exception as exc:
            print(f"    ! download failed: {type(exc).__name__}: {exc}")
            failures += 1
            continue

        source_url = unquote(meta.get("source_url", ""))
        doc_type = meta.get("doc_type", "")
        domain = meta.get("domain", "")
        title = re.sub(r"\.[^.]+$", "", os.path.basename(name))

        text = extract_text(name, data)
        if not text.strip():
            print("    (no extractable text — skipped)")
            blobs_processed += 1
            continue

        if "academic-calendar" in name.lower():
            chunks = chunk_calendar(text, CHUNK_SIZE, CHUNK_OVERLAP)
            print("    (calendar-aware chunking: semester context headers)")
        else:
            chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"    {len(text)} chars -> {len(chunks)} chunk(s)")
        blobs_processed += 1

        base_key = sanitize_key(name)
        for idx, chunk in enumerate(chunks):
            try:
                vector = embed(chunk)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"    ! embedding failed (chunk {idx}): {msg}")
                if "404" in str(exc):
                    print("      HINT: AZURE_OPENAI_ENDPOINT should be the base "
                          "https://<resource>.openai.azure.com with NO /openai "
                          "path — trim it if present.")
                failures += 1
                continue
            chunks_created += 1
            pending.append({
                "id": f"{base_key}-{idx}",
                "content": chunk,
                "title": title,
                "source_url": source_url,
                "doc_type": doc_type,
                "domain": domain,
                "content_vector": vector,
            })
            if len(pending) >= UPLOAD_BATCH:
                flush()

    flush()

    print("\n==================== SUMMARY ====================")
    print(f"  Blobs processed: {blobs_processed}")
    print(f"  Chunks created:  {chunks_created}")
    print(f"  Docs uploaded:   {docs_uploaded}")
    print(f"  Failures:        {failures}")
    print("=================================================")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
