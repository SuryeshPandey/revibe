#!/usr/bin/env python3
"""
Upload a curated domain folder to Azure Blob Storage for RAG ingestion.

Each blob carries metadata (source_url, doc_type, domain) so Azure AI Search
can surface accurate citations back to the original page/PDF URL.

Reuse per domain by editing the CONFIG block. The storage connection string is
read from the environment (loaded from .env) and never hardcoded.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# CONFIG — per-domain values derive from --domain:                             #
#   CONTAINER = <domain>, DATA_DIR = data/<domain>, metadata domain=<domain>.  #
# --------------------------------------------------------------------------- #

DEFAULT_DOMAIN = "admission"
MANIFEST = "manifest_curated.csv"   # falls back to manifest.csv if missing
OVERWRITE = True

# Connection string comes from the environment (loaded from .env). Never commit
# this value — .env is gitignored.
CONN_ENV_VAR = "AZURE_STORAGE_CONNECTION_STRING"


def content_type_for(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".md"):
        return "text/markdown"
    if lower.endswith(".pdf"):
        return "application/pdf"
    return "application/octet-stream"


def local_path_for(data_dir: Path, row: dict) -> Path:
    """pages live at DATA_DIR/<file>; pdfs at DATA_DIR/pdfs/<file>."""
    if row.get("type") == "pdf":
        return data_dir / "pdfs" / row["filename"]
    return data_dir / row["filename"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload a curated domain folder to Azure Blob Storage.")
    parser.add_argument("--domain", default=DEFAULT_DOMAIN,
                        help="domain name (container, data/<domain>, metadata)")
    parser.add_argument("--clear", action="store_true",
                        help="delete ALL existing blobs in the container first")
    args = parser.parse_args()
    domain = args.domain
    container_name = domain
    data_dir = Path("data") / domain

    load_dotenv()  # pull AZURE_STORAGE_CONNECTION_STRING from .env

    conn_str = os.environ.get(CONN_ENV_VAR)
    if not conn_str:
        print(
            f"ERROR: environment variable {CONN_ENV_VAR} is not set.\n"
            f"Add it to a .env file in the project root, e.g.:\n"
            f'  {CONN_ENV_VAR}="DefaultEndpointsProtocol=https;AccountName=...;'
            f'AccountKey=...;EndpointSuffix=core.windows.net"',
            file=sys.stderr,
        )
        return 1

    # Imported here so a missing conn string fails fast with a clear message
    # before we require the SDK to be present.
    from azure.storage.blob import BlobServiceClient, ContentSettings

    manifest_path = data_dir / MANIFEST
    if not manifest_path.exists():
        fallback = data_dir / "manifest.csv"
        if fallback.exists():
            print(f"Note: {manifest_path.name} not found; "
                  f"falling back to {fallback.name}.")
            manifest_path = fallback
        else:
            print(f"ERROR: no manifest found at {manifest_path} "
                  f"or {fallback}.", file=sys.stderr)
            return 1

    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    service = BlobServiceClient.from_connection_string(conn_str)
    container = service.get_container_client(container_name)
    try:
        container.create_container()
        print(f"Created container '{container_name}'.")
    except Exception:
        pass  # already exists (or no create permission) — proceed to upload

    if args.clear:
        deleted = 0
        for blob in container.list_blobs():
            container.delete_blob(blob.name)
            deleted += 1
        print(f"Cleared container '{container_name}': "
              f"{deleted} existing blob(s) deleted.")

    print(f"\nUploading {len(rows)} item(s) from {manifest_path} "
          f"to container '{container_name}' (overwrite={OVERWRITE})\n")

    uploaded, failed = 0, 0
    for row in rows:
        filename = row.get("filename", "")
        source_url = row.get("source_url", "")
        doc_type = row.get("type", "")
        path = local_path_for(data_dir, row)

        # Blob name keeps PDFs under a pdfs/ prefix, pages at the root.
        blob_name = f"pdfs/{filename}" if doc_type == "pdf" else filename

        if not path.exists():
            print(f"  {filename} -> {blob_name}  FAILED (missing: {path})")
            failed += 1
            continue

        # Blob metadata values must be ASCII (HTTP header safe). source_url can
        # contain non-ASCII / reserved chars, so URL-encode it; consumers
        # decode it back to the original URL for citations.
        metadata = {
            "source_url": quote(source_url, safe=""),
            "doc_type": doc_type,
            "domain": domain,
        }
        try:
            with path.open("rb") as data:
                container.upload_blob(
                    name=blob_name,
                    data=data,
                    overwrite=OVERWRITE,
                    metadata=metadata,
                    content_settings=ContentSettings(
                        content_type=content_type_for(filename)),
                )
            print(f"  {filename} -> {blob_name}  OK")
            uploaded += 1
        except Exception as exc:
            print(f"  {filename} -> {blob_name}  FAILED ({exc})")
            failed += 1

    print(f"\nDone. {uploaded} uploaded, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
