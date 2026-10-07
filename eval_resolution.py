#!/usr/bin/env python3
"""
End-to-end RESOLUTION eval for Revibe: did the student actually get a
correct, grounded, complete answer?

Second headline metric alongside routing accuracy (eval_routing.py owns
routing numbers — this script never touches them). Purely additive and
OFFLINE: it exercises the pipeline through the same path production uses
(HTTP POST /ask against BASE_URL) and never imports or modifies the
orchestrator, agents, or API.

Scores 3 internal domains (admission, careers, academics). Faculty Lookup
is an external bot demoed live and is NOT scored here.

Multi-turn: a question whose set entry carries a non-null `followup` is
allowed one clarify round — if the first /ask response is a CLARIFY turn,
the followup is resent WITH the returned conversation context (the same
echo-back mechanism the real frontend uses) and the FINAL answer is
scored. A clarify with followup=null is recorded as "clarify-terminal"
and counts as unresolved (never auto-passed). Entries with
needs_human=true have no trusted expected answer yet: their live answers
are recorded for review but excluded from scored aggregates.

Usage:
    BASE_URL=http://localhost:8000 python eval_resolution.py

Judge: gpt-4.1-mini (the configured chat deployment), temperature 0,
strict JSON; lenient on wording, STRICT on numbers/dates/names — any
wrong or invented one fails fact_correct (headline claim: zero
hallucinated numbers).

Azure OpenAI credentials come from the same .env the app already uses
(load_dotenv); they are never printed and never written to the results.
"""

import json
import os
import sys
import time

import requests
from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000").rstrip("/")
EVAL_SET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "eval", "resolution_set.json")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "eval_results.json")
ASK_TIMEOUT = 120
JUDGE_TIMEOUT = 60
OPENAI_API_VERSION = "2024-10-21"   # same version the orchestrator pins

# Map the /ask display name back to the registry key (substring match
# keeps this robust to variants like "Faculty (Ayebot)" or "Clarify").
SPECIALIST_TO_DOMAIN = [
    ("admission", "admission"),
    ("placement", "careers"),
    ("career", "careers"),
    ("academic", "academics"),
    ("faculty", "faculty"),
    ("ayebot", "faculty"),
]

JUDGE_SYSTEM = """You are a strict evaluator for a university RAG assistant.
Given a student QUESTION, the EXPECTED answer (ground truth), the assistant's
ACTUAL answer, and the CITATIONS the assistant attached, return STRICT JSON:

{"fact_correct": bool, "grounded_and_cited": bool, "complete": bool,
 "judge_notes": "one or two short sentences"}

Rules:
- Be LENIENT on wording, phrasing, ordering, and extra helpful detail.
- Be STRICT on facts and numbers: if the actual answer states ANY number,
  date, name, amount, or designation that contradicts the expected answer,
  or invents one not supported by it, fact_correct = false. ZERO TOLERANCE
  FOR HALLUCINATED NUMBERS AS WELL AS INFORMATION.
- fact_correct: the factual claims that answer the question match the
  expected answer (an honest "not found in my sources, contact X" is
  fact_correct ONLY if the expected answer says no-match is acceptable).
- grounded_and_cited: the answer sticks to its sources and carries at least
  one citation/source reference for a factual claim. An honest refusal or
  redirect with no invented facts counts as grounded even without a
  citation. Fabricated-looking specifics with no citation = false.
- complete: the answer addresses ALL parts the student asked (a multi-part
  question answered half-way = false). Brevity is fine if nothing asked-for
  is missing.
- Output ONLY the JSON object, no markdown, no extra text."""


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def specialist_to_domain(specialist: str):
    s = (specialist or "").lower()
    for needle, key in SPECIALIST_TO_DOMAIN:
        if needle in s:
            return key
    return None


def ask(question: str, context: dict = None) -> dict:
    """One /ask round trip — the exact path production uses. Passing the
    previous response's echo-back `context` continues the conversation the
    same way the real frontend does."""
    payload = {"question": question}
    if context is not None:
        payload["context"] = context
    resp = requests.post(f"{BASE_URL}/ask", json=payload,
                         timeout=ASK_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def is_clarify(response: dict) -> bool:
    if "clarify" in (response.get("specialist") or "").lower():
        return True
    ctx = response.get("context") or {}
    return bool(ctx.get("pending_clarify"))


def turn_summary(response: dict) -> dict:
    """Compact record of one /ask turn for the output file."""
    return {
        "specialist": response.get("specialist"),
        "routed_domain": specialist_to_domain(response.get("specialist")),
        "answer_text": response.get("answer") or "",
        "citations": response.get("sources") or [],
        "was_clarify": is_clarify(response),
    }


def judge_client():
    from openai import AzureOpenAI
    missing = [k for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_KEY",
                           "AZURE_OPENAI_CHAT_DEPLOYMENT")
               if not os.environ.get(k)]
    if missing:
        print("ERROR: missing env var(s): " + ", ".join(missing),
              file=sys.stderr)
        sys.exit(1)
    return AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
        api_version=OPENAI_API_VERSION,
    )


def judge_one(client, question, expected, actual, citations) -> dict:
    """Score one answer; a judge failure is reported honestly as all-false
    with the error in judge_notes — never silently skipped or guessed."""
    payload = {
        "question": question,
        "expected_answer": expected,
        "actual_answer": actual,
        "citations": citations,
    }
    try:
        resp = client.chat.completions.create(
            model=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": json.dumps(payload,
                                                       ensure_ascii=False)},
            ],
            timeout=JUDGE_TIMEOUT,
        )
        raw = resp.choices[0].message.content or ""
        verdict = json.loads(raw)
        return {
            "fact_correct": bool(verdict.get("fact_correct")),
            "grounded_and_cited": bool(verdict.get("grounded_and_cited")),
            "complete": bool(verdict.get("complete")),
            "judge_notes": str(verdict.get("judge_notes") or "")[:500],
        }
    except Exception as exc:
        return {
            "fact_correct": False,
            "grounded_and_cited": False,
            "complete": False,
            "judge_notes": f"JUDGE ERROR ({type(exc).__name__}): "
                           f"{str(exc)[:200]}",
        }


def pct(num, den):
    return round(100.0 * num / den, 1) if den else None


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main():
    load_dotenv()

    with open(EVAL_SET_PATH, encoding="utf-8") as fh:
        eval_set = json.load(fh)
    cases = eval_set["cases"]

    client = judge_client()
    records = []
    print(f"Resolution eval: {len(cases)} questions against {BASE_URL}\n")

    for i, case in enumerate(cases, 1):
        qid, question = case["id"], case["question"]
        followup = case.get("followup")
        needs_human = bool(case.get("needs_human"))
        print(f"[{i:2}/{len(cases)}] {qid}: {question[:60]}...", flush=True)

        turns = []
        status = "answered"
        try:
            first = ask(question)
            turns.append(turn_summary(first))
            final = first
            if is_clarify(first):
                if followup:
                    second = ask(followup, context=first.get("context"))
                    turns.append(turn_summary(second))
                    final = second
                    status = "clarified-then-answered"
                else:
                    status = "clarify-terminal"
            ask_error = None
        except Exception as exc:
            ask_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            final = {}
            status = "ask-error"

        final_summary = (turn_summary(final) if final else
                         {"specialist": "", "routed_domain": None,
                          "answer_text": "", "citations": [],
                          "was_clarify": False})

        # ---- scoring ------------------------------------------------------ #
        if ask_error:
            verdict = {"fact_correct": False, "grounded_and_cited": False,
                       "complete": False,
                       "judge_notes": f"ASK ERROR: {ask_error}"}
            scored = True
        elif needs_human:
            # No trusted expected answer exists yet: record the live answer
            # for Suryesh, never judge against a blank.
            verdict = {"fact_correct": None, "grounded_and_cited": None,
                       "complete": None,
                       "judge_notes": "SKIPPED — needs_human: no sourced "
                                      "expected answer; excluded from "
                                      "scored aggregates"}
            scored = False
        elif status == "clarify-terminal":
            verdict = {"fact_correct": False, "grounded_and_cited": False,
                       "complete": False,
                       "judge_notes": "CLARIFY-TERMINAL: system asked for "
                                      "clarification and no followup is "
                                      "defined; counted unresolved, not "
                                      "auto-passed"}
            scored = True
        else:
            verdict = judge_one(client, question, case["expected_answer"],
                                final_summary["answer_text"],
                                final_summary["citations"])
            scored = True

        resolved = bool(scored
                        and verdict["fact_correct"]
                        and verdict["grounded_and_cited"]
                        and verdict["complete"])
        records.append({
            "id": qid,
            "domain_expected": case["domain_expected"],
            "question": question,
            "expected_answer": case["expected_answer"],
            "source_ref": case.get("source_ref"),
            "expected_behavior": case.get("expected_behavior"),
            "needs_human": needs_human,
            "followup": followup,
            "status": status,
            "turns": turns,
            "routed_domain": final_summary["routed_domain"],
            "specialist": final_summary["specialist"],
            "answer_text": final_summary["answer_text"],
            "citations": final_summary["citations"],
            "fact_correct": verdict["fact_correct"],
            "grounded_and_cited": verdict["grounded_and_cited"],
            "complete": verdict["complete"],
            "scored": scored,
            "resolved": resolved,
            "judge_notes": verdict["judge_notes"],
        })
        time.sleep(0.5)   # be gentle with the backend / rate limits

    # ---- aggregates -------------------------------------------------------- #
    scored_records = [r for r in records if r["scored"]]
    n_total = len(records)
    n_scored = len(scored_records)
    resolved_n = sum(r["resolved"] for r in scored_records)
    needs_human_n = sum(r["needs_human"] for r in records)
    clarify_terminal_n = sum(r["status"] == "clarify-terminal"
                             for r in records)

    per_domain = {}
    for r in scored_records:
        d = per_domain.setdefault(r["domain_expected"],
                                  {"n": 0, "resolved": 0})
        d["n"] += 1
        d["resolved"] += int(r["resolved"])
    for d in per_domain.values():
        d["resolution_pct"] = pct(d["resolved"], d["n"])

    aggregates = {
        "n_total": n_total,
        "n_scored": n_scored,
        "needs_human_unscored": needs_human_n,
        "clarify_terminal": clarify_terminal_n,
        "overall_resolution_pct": pct(resolved_n, n_scored),
        "resolved_n": resolved_n,
        "per_criterion_pct": {
            "fact_correct": pct(
                sum(bool(r["fact_correct"]) for r in scored_records),
                n_scored),
            "grounded_and_cited": pct(
                sum(bool(r["grounded_and_cited"]) for r in scored_records),
                n_scored),
            "complete": pct(
                sum(bool(r["complete"]) for r in scored_records), n_scored),
        },
        "per_domain": per_domain,
    }

    results = {
        "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": BASE_URL,
        "eval_set_version": eval_set.get("version"),
        "eval_set_note": ("EXPECTED ANSWERS ARE AN UNVERIFIED DRAFT — do not "
                          "trust these numbers until the set is human-reviewed"),
        "aggregates": aggregates,
        "records": records,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    # ---- summary table ----------------------------------------------------- #
    print("\n" + "=" * 76)
    print(f"RESOLUTION EVAL — {n_total} questions ({n_scored} scored) — "
          f"{BASE_URL}")
    print("  (expected answers UNVERIFIED DRAFT; numbers not citable yet)")
    print("=" * 76)
    print(f"{'id':8} {'expected':10} {'routed':10} {'status':22} "
          f"{'fact':5} {'cite':5} {'compl':5}  resolved")
    for r in records:
        if not r["scored"]:
            marks = ("-", "-", "-")
            res = "needs_human"
        else:
            marks = tuple("Y" if r[k] else "."
                          for k in ("fact_correct", "grounded_and_cited",
                                    "complete"))
            res = "RESOLVED" if r["resolved"] else "failed"
        print(f"{r['id']:8} {r['domain_expected']:10} "
              f"{str(r['routed_domain']):10} {r['status']:22} "
              f"{marks[0]:5} {marks[1]:5} {marks[2]:5}  {res}")
    print("-" * 76)
    print(f"Overall resolution (scored only): "
          f"{aggregates['overall_resolution_pct']}% "
          f"({resolved_n}/{n_scored})")
    for crit, val in aggregates["per_criterion_pct"].items():
        print(f"  {crit:20} {val}%")
    print("Per-domain resolution:")
    for key, d in sorted(per_domain.items()):
        print(f"  {key:12} {d['resolution_pct']}% "
              f"({d['resolved']}/{d['n']})")
    print(f"needs_human (unscored): {needs_human_n}   "
          f"clarify-terminal: {clarify_terminal_n}")
    print(f"\nFull records written to {os.path.basename(RESULTS_PATH)}")


if __name__ == "__main__":
    main()
