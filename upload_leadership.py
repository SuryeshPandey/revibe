#!/usr/bin/env python3
"""
Upload the 21 leadership docs (data/leadership/*.md) into the EXISTING
`academics` blob container under a `leadership/` prefix, so the regular
`build_index.py --domain academics` run embeds them into the EXISTING
academics-index. No new container, no new index, no new domain.

Each blob carries metadata source_url, doc_type, domain — matching
upload_to_blob.py conventions — plus photo_url (the leader's portrait URL,
read from the doc's front-matter). Metadata values are URL-encoded to stay
ASCII/header-safe; consumers decode for citations.

The images/ folder stays local only (photo URLs are recorded as metadata).
"""

import csv
import re
import sys
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
import os

CONTAINER = "academics"            # existing container — same as the index
PREFIX = "leadership/"
DATA_DIR = Path("data/leadership")
DOC_TYPE = "leadership-profile"
DOMAIN = "academics"


def main() -> int:
    load_dotenv()
    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not conn_str:
        print("ERROR: AZURE_STORAGE_CONNECTION_STRING not set (.env).",
              file=sys.stderr)
        return 1

    from azure.storage.blob import BlobServiceClient, ContentSettings

    manifest = DATA_DIR / "manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    service = BlobServiceClient.from_connection_string(conn_str)
    container = service.get_container_client(CONTAINER)

    print(f"Uploading {len(rows)} leadership doc(s) to container "
          f"'{CONTAINER}' under '{PREFIX}'\n")
    uploaded, failed = 0, 0
    for row in rows:
        path = DATA_DIR / row["filename"]
        if not path.exists():
            print(f"  {row['filename']}  FAILED (missing)")
            failed += 1
            continue
        text = path.read_text(encoding="utf-8")
        photo = re.search(r"^photo_url: (.*)$", text, re.M)
        metadata = {
            "source_url": quote(row["source_url"], safe=""),
            "doc_type": DOC_TYPE,
            "domain": DOMAIN,
            "photo_url": quote(photo.group(1).strip(), safe="")
                         if photo else "",
        }
        blob_name = PREFIX + row["filename"]
        try:
            with path.open("rb") as data:
                container.upload_blob(
                    name=blob_name, data=data, overwrite=True,
                    metadata=metadata,
                    content_settings=ContentSettings(
                        content_type="text/markdown"))
            print(f"  {row['filename']} -> {blob_name}  OK")
            uploaded += 1
        except Exception as exc:
            print(f"  {row['filename']} -> {blob_name}  FAILED ({exc})")
            failed += 1

    print(f"\nDone. {uploaded} uploaded, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
