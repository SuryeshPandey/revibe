#!/usr/bin/env python3
"""
Numbered-citation helpers shared by the three RAG agents and the orchestrator.

The agents already feed the chat model numbered chunks ([1], [2], ...). This
module turns those same chunks into a structured source map aligned to the
numbers the model cites:

    [{"n": 1, "title": "Fee Structure", "url": "https://..."}, ...]

so the frontend can render every inline [n] as a clickable link. One entry
per retrieved chunk, in chunk order — two chunks of the same document yield
two entries with the same title/url, keeping n aligned with the prompt.
"""

import re
import sys

# Tokens kept uppercase when humanizing a slug into a title.
_ACRONYMS = {
    "ai", "scset", "seas", "sol", "soai", "som", "tsom", "sola", "sod",
    "vp", "hr", "cfo", "coo", "cie", "iqac", "ug", "pg", "posh", "ufm",
    "vac", "id", "scholarship26", "ay",
}
# Words kept lowercase mid-title.
_SMALL_WORDS = {"of", "and", "the", "for", "in", "to", "a", "an", "on"}

# Chunking whitespace-flattens the docs, so front-matter keys sit inline
# ("... person: Prof. X role: Dean, SoAI photo_url: ..."): capture up to the
# next known key rather than to end-of-line.
_FRONT_PERSON_RE = re.compile(r"person:\s*(.+?)\s+role:")
_FRONT_ROLE_RE = re.compile(r"role:\s*(.+?)\s+photo_url:")
_MARKER_RE = re.compile(r"\[(\d{1,3})\]")


def _humanize(slug: str) -> str:
    """'Scholarship-Policy-26-27_compressed' -> 'Scholarship Policy 26 27'."""
    slug = re.sub(r"\.(pdf|md|html?)$", "", slug, flags=re.I)
    slug = re.sub(r"_compressed$", "", slug, flags=re.I)
    # "__" encodes a URL path separator (see scraper.slug_for): the last
    # segment is the page name ("admission__admission-process" -> the
    # "admission-process" part), the rest is breadcrumb noise.
    slug = slug.split("__")[-1]
    words = [w for w in re.split(r"[-_\s]+", slug) if w]
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in _ACRONYMS:
            out.append(w.upper())
        elif i > 0 and lw in _SMALL_WORDS:
            out.append(lw)
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


def _title_for(chunk: dict) -> str:
    """Readable per-chunk title: person/role for leadership docs, else the
    doc title slug, else the last URL path segment."""
    content = chunk.get("content", "") or ""
    if (chunk.get("doc_type") or "") == "leadership-profile":
        person = _FRONT_PERSON_RE.search(content)
        role = _FRONT_ROLE_RE.search(content)
        if person and role:
            return f"{role.group(1).strip()} — {person.group(1).strip()}"
        # Later chunks of the doc carry no front-matter; fall back to the
        # slug minus its "leadership" prefix.
        slug = (chunk.get("title") or "").removeprefix("leadership-")
        if slug:
            return _humanize(slug)
    title = chunk.get("title") or ""
    if title:
        return _humanize(title)
    url = chunk.get("source_url") or ""
    last = url.rstrip("/").rsplit("/", 1)[-1] if url else ""
    return _humanize(last) if last else (url or "source")


def build_sources(chunks) -> list:
    """Numbered source map aligned to the prompt's [1]..[k] chunk numbers."""
    return [
        {"n": i, "title": _title_for(c), "url": c.get("source_url", "") or ""}
        for i, c in enumerate(chunks, start=1)
    ]


# When the answer cites nothing, show at most this many retrieved sources.
UNCITED_SOURCE_CAP = 3

# Immediately repeated identical markers left by URL-deduping ("[1][1]",
# "[1] [1]") collapse to one.
_REPEAT_MARKER_RE = re.compile(r"(\[(\d+)\])(?:\s*\[\2\])+")


def finalize(answer: str, chunks, agent: str = ""):
    """Post-process an answer's citations into a clean numbered source map.

    The LLM cites the prompt's chunk numbers [1..k]; several chunks often
    come from the same page, and most retrieved chunks go uncited. This
    keeps ONLY the cited sources, DEDUPES them by URL, renumbers both the
    inline [n] markers and the source map to match, and collapses markers
    made adjacent-identical by the dedupe ("[1][2]" on one page -> "[1]").
    A citation outside 1..k is logged and left as plain text (the frontend
    renders an unmatched [n] as text, never a broken link). An answer that
    cites nothing falls back to the top UNCITED_SOURCE_CAP retrieved
    sources, deduped. Returns (answer, sources).
    """
    answer = answer or ""
    k = len(chunks)
    cited = [int(m) for m in _MARKER_RE.findall(answer)]
    valid = [n for n in cited if 1 <= n <= k]
    bad = sorted(set(cited) - set(valid))
    if bad:
        print(f"[{agent}] note: answer cites source number(s) {bad} "
              f"outside the provided 1..{k}; left as plain text",
              file=sys.stderr)

    # Chunk numbers to keep: cited ones in first-use order, else top-ranked.
    order = (list(dict.fromkeys(valid)) if valid
             else list(range(1, min(k, UNCITED_SOURCE_CAP) + 1)))

    sources, by_url, old_to_new = [], {}, {}
    for old in order:
        chunk = chunks[old - 1]
        url = chunk.get("source_url", "") or ""
        key = url or f"(chunk {old})"       # URL-less chunks never merge
        title = _title_for(chunk)
        if key in by_url:
            idx = by_url[key]
            # Prefer the richer "Role — Person" title over a slug one.
            if "—" in title and "—" not in sources[idx]["title"]:
                sources[idx]["title"] = title
        else:
            by_url[key] = len(sources)
            sources.append({"n": len(sources) + 1, "title": title,
                            "url": url})
        old_to_new[old] = by_url[key] + 1

    def _renumber(match):
        n = int(match.group(1))
        return f"[{old_to_new[n]}]" if n in old_to_new else match.group(0)

    answer = _MARKER_RE.sub(_renumber, answer)
    answer = _REPEAT_MARKER_RE.sub(r"\1", answer)
    return answer, sources


def shift_markers(answer: str, offset: int) -> str:
    """Shift every [n] marker by `offset` (fan-out merge renumbering)."""
    if not offset:
        return answer
    return _MARKER_RE.sub(lambda m: f"[{int(m.group(1)) + offset}]", answer)


def shift_sources(sources: list, offset: int) -> list:
    """Renumber a source map by `offset`, preserving order."""
    return [{**s, "n": s["n"] + offset} for s in sources]


def normalize(sources) -> list:
    """Coerce any legacy flat URL list into the structured numbered form.

    Structured lists pass through unchanged; anything else (e.g. the faculty
    adapter's plain URL strings) is wrapped so /ask always returns one shape.
    """
    out = []
    for i, s in enumerate(sources or [], start=1):
        if isinstance(s, dict) and "url" in s:
            out.append({"n": s.get("n", i), "title": s.get("title", ""),
                        "url": s["url"]})
        elif isinstance(s, str) and s:
            last = s.rstrip("/").rsplit("/", 1)[-1]
            out.append({"n": i, "title": _humanize(last) if last else s,
                        "url": s})
    return out
