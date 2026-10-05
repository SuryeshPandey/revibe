#!/usr/bin/env python3
"""
Revibe orchestrator — STEP 1: LLM-classifier routing with a three-band policy.

answer(question) classifies the question against the domain registry
(domains.py) with gpt-4.1-mini, then:
  confidence >= ROUTE_THRESHOLD  -> ROUTE to that specialist
  CLARIFY_THRESHOLD..ROUTE       -> ask a clarifying question (no specialist)
  below CLARIFY / domain "none"  -> general fallback listing what Revibe covers

Returns the same shape specialists use, extended for the frontend:
  {answer, specialist, confidence, sources, route_reason}

Config comes from .env; secrets are never hardcoded.
"""

import json
import os
import re
import sys

from dotenv import load_dotenv

from domains import DOMAINS, get_domain

# --------------------------------------------------------------------------- #
# CONFIG — tune the bands here.                                                #
# --------------------------------------------------------------------------- #

ROUTE_THRESHOLD = 0.70     # >= : call the specialist
CLARIFY_THRESHOLD = 0.45   # >= (but < ROUTE): ask a clarifying question
OPENAI_API_VERSION = "2024-10-21"

REQUIRED_ENV = [
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_KEY",
    "AZURE_OPENAI_CHAT_DEPLOYMENT",
]

_env = None
_client = None


def _load_env() -> dict:
    global _env
    if _env is not None:
        return _env
    load_dotenv()
    missing = [n for n in REQUIRED_ENV if not os.environ.get(n)]
    if missing:
        print("ERROR: missing required env var(s): " + ", ".join(missing),
              file=sys.stderr)
        sys.exit(1)
    _env = {n: os.environ[n] for n in REQUIRED_ENV}
    return _env


def _openai():
    global _client
    if _client is None:
        from openai import AzureOpenAI
        env = _load_env()
        _client = AzureOpenAI(
            azure_endpoint=env["AZURE_OPENAI_ENDPOINT"],
            api_key=env["AZURE_OPENAI_KEY"],
            api_version=OPENAI_API_VERSION,
        )
    return _client


# --------------------------------------------------------------------------- #
# Routing                                                                      #
# --------------------------------------------------------------------------- #

def _routing_prompt() -> str:
    lines = ["You route student questions to Bennett University assistant "
             "domains. The domains are:\n"]
    for d in DOMAINS:
        lines.append(f"- key: {d['key']} ({d['display_name']})")
        lines.append(f"  covers: {d['description']}")
        lines.append("  examples: " + " | ".join(d["examples"]))
    lines.append(
        "\nClassify the user's question. Distinguish FOUR situations:\n"
        "1. The question clearly maps to ONE domain, even if details like "
        "the program or year are unspecified (e.g. \"tell me about fees\" "
        "is clearly the admission domain). Then: domain=<that key>, "
        "candidates=[<that key>], multi_domains=[], confidence HIGH "
        "(0.75-0.95). Detail-vagueness alone must NOT lower confidence; "
        "the specialists handle it.\n"
        "2. The question is plausibly about university matters but is "
        "domain-AMBIGUOUS - it could fit MORE THAN ONE domain and you "
        "cannot tell which (e.g. \"what are the requirements?\" could mean "
        "admission eligibility or academic/scholarship criteria). Then: "
        "domain=<your best guess>, candidates=[the 2-3 plausible domain "
        "keys], multi_domains=[], confidence MEDIUM (0.5-0.65).\n"
        "3. The question GENUINELY NEEDS MORE THAN ONE domain to answer "
        "fully - it contains distinct sub-questions across domains (e.g. "
        "\"what is the fee AND what scholarships can reduce it\", "
        "\"placement stats AND the CSE fee\"). Then: domain=<the first "
        "needed key>, candidates=[], multi_domains=[the 2 (max 3) domain "
        "keys needed], confidence HIGH (>=0.70). BE CONSERVATIVE: set "
        "multi_domains ONLY when there are genuinely separate information "
        "needs across domains. A single topic that merely touches two "
        "areas (e.g. \"what CGPA to keep my scholarship\" is ONE academics "
        "question) is situation 1, with multi_domains=[].\n"
        "4. The question is clearly out of scope (weather, sports, "
        "chit-chat, anything outside university matters). Then: "
        "domain=\"none\", candidates=[], multi_domains=[], confidence LOW "
        "(<=0.3).\n"
        "Respond with STRICT JSON ONLY, no other text:\n"
        '{"domain": "<key or none>", "candidates": ["<key>", ...], '
        '"multi_domains": ["<key>", ...], "confidence": <0.0-1.0>, '
        '"reason": "<one short sentence>"}')
    return "\n".join(lines)


def _parse_routing(raw: str) -> dict:
    """Extract the routing JSON even if stray text surrounds it."""
    def _valid_keys(value):
        if not isinstance(value, list):
            return []
        keys = [str(v).lower().strip() for v in value]
        return [k for k in dict.fromkeys(keys) if get_domain(k)]

    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {"domain": "none", "candidates": [], "multi_domains": [],
                "confidence": 0.0,
                "reason": f"unparseable router output: {raw[:80]!r}"}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"domain": "none", "candidates": [], "multi_domains": [],
                "confidence": 0.0,
                "reason": f"invalid router JSON: {raw[:80]!r}"}
    return {
        "domain": str(data.get("domain", "none")).lower().strip(),
        "candidates": _valid_keys(data.get("candidates", [])),
        "multi_domains": _valid_keys(data.get("multi_domains", []))[:3],
        "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
        "reason": str(data.get("reason", "")),
    }


def classify(question: str) -> dict:
    """LLM classification of a question -> {domain, confidence, reason}."""
    from openai import OpenAIError
    try:
        completion = _openai().chat.completions.create(
            model=_load_env()["AZURE_OPENAI_CHAT_DEPLOYMENT"],
            temperature=0,
            messages=[
                {"role": "system", "content": _routing_prompt()},
                {"role": "user", "content": question},
            ],
        )
        return _parse_routing(completion.choices[0].message.content or "")
    except OpenAIError as exc:
        print(f"[openai error during routing: {type(exc).__name__}]",
              file=sys.stderr)
        return {"domain": "none", "candidates": [], "multi_domains": [],
                "confidence": 0.0,
                "reason": f"router API error: {type(exc).__name__}"}


def _merge_answers(question: str, parts) -> str:
    """Merge labeled specialist answers into one grounded response.

    parts: [(display_name, answer_text)]. On a merge-API error, falls back
    to the labeled answers concatenated — still fully grounded.
    """
    from openai import OpenAIError
    labeled = "\n\n".join(
        f"### {name}\n{text}" for name, text in parts)
    merge_system = (
        "Combine these grounded answers into one coherent response "
        "addressing all parts of the user's question. Keep all facts and "
        "figures exactly as given. Do NOT add any information not in the "
        "provided answers. Preserve citations. If one of the answers says "
        "no information was found for its part, state that honestly."
    )
    try:
        completion = _openai().chat.completions.create(
            model=_load_env()["AZURE_OPENAI_CHAT_DEPLOYMENT"],
            temperature=0,
            messages=[
                {"role": "system", "content": merge_system},
                {"role": "user",
                 "content": (f"User's question: {question}\n\n"
                             f"Specialist answers:\n{labeled}")},
            ],
        )
        return completion.choices[0].message.content or labeled
    except OpenAIError as exc:
        print(f"[openai error during merge: {type(exc).__name__}]",
              file=sys.stderr)
        return labeled


def _domain_overview() -> str:
    return "\n".join(f"- {d['display_name']}: e.g. \"{d['examples'][0]}\""
                     for d in DOMAINS)


def answer(question: str) -> dict:
    """Route a question through the three-band policy."""
    routing = classify(question)
    domain = get_domain(routing["domain"])
    conf = routing["confidence"]

    candidates = routing["candidates"]
    multi = routing["multi_domains"]

    # FAN-OUT: the question needs several domains. Each specialist gets the
    # ORIGINAL question (their domain-scoped retrieval naturally answers
    # their part; router-generated sub-questions were skipped as needless
    # contract complexity). Calls run sequentially, then one grounded merge.
    if len(multi) >= 2 and conf >= ROUTE_THRESHOLD:
        parts, sources = [], []
        for key in multi:
            d = get_domain(key)
            result = d["answer_fn"](question)
            parts.append((d["display_name"], result["answer"]))
            sources.extend(result.get("sources", []))
        names = [get_domain(k)["display_name"] for k in multi]
        return {
            "answer": _merge_answers(question, parts),
            "specialist": "Multi: " + " + ".join(names),
            "confidence": conf,
            "sources": list(dict.fromkeys(sources)),
            "route_reason": routing["reason"],
            "candidates": [],
            "multi_domains": multi,
        }

    if domain and conf >= ROUTE_THRESHOLD:
        result = domain["answer_fn"](question)
        return {
            "answer": result["answer"],
            "specialist": domain["display_name"],
            "confidence": conf,
            "sources": result.get("sources", []),
            "route_reason": routing["reason"],
            "candidates": candidates,
            "multi_domains": multi,
        }

    if domain and conf >= CLARIFY_THRESHOLD:
        cand_domains = [get_domain(c) for c in candidates] or [domain]
        names = [d["display_name"] for d in cand_domains if d]
        if len(names) > 1:
            listed = ", ".join(names[:-1]) + f", or {names[-1]}"
            prompt_line = f"Do you mean {listed}, or something else?"
        else:
            prompt_line = (f"Do you mean {names[0]}, or something else? "
                           f"For example: \"{(cand_domains[0] or domain)['examples'][0]}\"")
        return {
            "answer": ("I want to make sure I point you to the right "
                       f"place. {prompt_line}"),
            "specialist": "Clarify",
            "confidence": conf,
            "sources": [],
            "route_reason": routing["reason"],
            "candidates": candidates,
            "multi_domains": multi,
        }

    return {
        "answer": (
            "I'm not sure that falls within what I can help with. Revibe "
            "covers these areas for Bennett University:\n"
            f"{_domain_overview()}\n"
            "Could you rephrase your question around one of these?"
        ),
        "specialist": "General",
        "confidence": conf,
        "sources": [],
        "route_reason": routing["reason"],
        "candidates": candidates,
        "multi_domains": multi,
    }


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def main() -> int:
    _load_env()
    print("Revibe orchestrator. Type 'quit' to exit.")
    while True:
        try:
            question = input("\nAsk Revibe (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        try:
            result = answer(question)
            print(f"\n[{result['specialist']} | "
                  f"confidence {result['confidence']:.2f} | "
                  f"{result['route_reason']}]")
            print("\n" + result["answer"])
            if result["sources"]:
                print("\nSources:")
                for url in result["sources"]:
                    print(f"  - {url}")
        except Exception as exc:
            print(f"\n[error] {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
