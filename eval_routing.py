#!/usr/bin/env python3
"""
Routing-accuracy eval for the Revibe orchestrator.

Runs a labeled question set through orchestrator.answer() and scores:
band accuracy (ROUTE/CLARIFY/FANOUT/GENERAL), domain accuracy for ROUTE,
set accuracy for FANOUT, per-band precision, and a confusion report.

Exit code is non-zero when band accuracy falls below TARGET_BAND_ACCURACY,
so this can gate CI. Extend by appending dicts to CASES.
"""

import re
import sys

from domains import DOMAINS
from orchestrator import answer

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #

TARGET_BAND_ACCURACY = 0.80

# Each case: q, band (ROUTE|CLARIFY|FANOUT|GENERAL), and for ROUTE a
# `domain` key / for FANOUT a `domains` set.
CASES = [
    # --- ROUTE: admission ----------------------------------------------------
    dict(q="What is the B.Tech AI fee?", band="ROUTE", domain="admission"),
    dict(q="How do I apply for the MBA program?", band="ROUTE",
         domain="admission"),
    dict(q="What documents are needed for lateral entry?", band="ROUTE",
         domain="admission"),
    dict(q="How much is the hostel fee?", band="ROUTE", domain="admission"),
    dict(q="What is the application process for international students?",
         band="ROUTE", domain="admission"),
    # --- ROUTE: careers -------------------------------------------------------
    dict(q="What is the highest placement package?", band="ROUTE",
         domain="careers"),
    dict(q="Which companies recruit at Bennett?", band="ROUTE",
         domain="careers"),
    dict(q="What were the placement stats for MBA?", band="ROUTE",
         domain="careers"),
    dict(q="How does the Bennett finishing school help students?",
         band="ROUTE", domain="careers"),
    dict(q="Do students get internship opportunities?", band="ROUTE",
         domain="careers"),
    # Bare person-name queries are deterministically CLARIFIED between
    # faculty and careers (a name alone could be a professor OR a placed
    # student); only SIGNALED name queries route directly ("Dr. X" ->
    # faculty, "placed at" -> careers).
    dict(q="Who is Anirban Roy Mukherjee?", band="CLARIFY"),
    dict(q="Tell me about Khyati Satija", band="CLARIFY"),
    # Single-token first names are just as ambiguous as full names.
    dict(q="who is abhay", band="CLARIFY"),
    dict(q="Who got placed at Meta?", band="ROUTE", domain="careers"),
    # --- ROUTE: academics -----------------------------------------------------
    dict(q="What is the minimum attendance required for exams?",
         band="ROUTE", domain="academics"),
    dict(q="When does the Fall semester start?", band="ROUTE",
         domain="academics"),
    dict(q="What CGPA do I need to keep my scholarship?", band="ROUTE",
         domain="academics"),
    dict(q="What happens if I'm caught cheating in an exam?", band="ROUTE",
         domain="academics"),
    dict(q="What are the anti-ragging rules?", band="ROUTE",
         domain="academics"),
    dict(q="When are the end semester exams?", band="ROUTE",
         domain="academics"),
    # Leadership/office-bearer questions route deterministically to
    # academics (the leadership bios live in the academics index), taking
    # precedence over the bare-name faculty/careers clarify.
    dict(q="who is the dean of SCSET?", band="ROUTE", domain="academics"),
    dict(q="who is the registrar?", band="ROUTE", domain="academics"),
    # --- ROUTE: faculty (Ayebot) ----------------------------------------------
    dict(q="Where does Dr. Mandeep Mittal sit?", band="ROUTE",
         domain="faculty"),
    dict(q="Which professors research machine learning?", band="ROUTE",
         domain="faculty"),
    dict(q="Who teaches data structures?", band="ROUTE", domain="faculty"),
    # --- CLARIFY: domain-ambiguous ---------------------------------------------
    dict(q="What are the requirements?", band="CLARIFY"),
    # Intentionally-ambiguous case with TWO correct outcomes: "deadlines"
    # can mean admission deadlines vs the academic calendar (-> CLARIFY),
    # but routing to academics (where calendar deadlines live) is equally
    # defensible. The router sits on this boundary, so both PASS.
    dict(q="What are the deadlines?",
         accept=[("CLARIFY", None), ("ROUTE", "academics")]),
    dict(q="Tell me about hostels", band="CLARIFY"),
    # --- FANOUT: multi-domain ----------------------------------------------------
    dict(q="What is the B.Tech AI fee and what scholarships can reduce it?",
         band="FANOUT", domains={"admission", "academics"}),
    dict(q="What's the hostel fee and what are the hostel rules?",
         band="FANOUT", domains={"admission", "academics"}),
    dict(q="What are the placement stats and the B.Tech CSE fee?",
         band="FANOUT", domains={"careers", "admission"}),
    dict(q="What's the admission process and when do classes start?",
         band="FANOUT", domains={"admission", "academics"}),
    # --- GENERAL: out of scope ---------------------------------------------------
    dict(q="What's the weather today?", band="GENERAL"),
    dict(q="Who won the cricket match yesterday?", band="GENERAL"),
    dict(q="What's the capital of France?", band="GENERAL"),
    dict(q="Tell me a joke", band="GENERAL"),
]

NAME_TO_KEY = {d["display_name"]: d["key"] for d in DOMAINS}


def actual_band(result: dict):
    """(band, routed_key_or_set) from an orchestrator result."""
    spec = result["specialist"]
    if spec.startswith("Multi:"):
        return "FANOUT", set(result.get("multi_domains", []))
    if spec == "Clarify":
        return "CLARIFY", None
    if spec == "General":
        return "GENERAL", None
    return "ROUTE", NAME_TO_KEY.get(spec)


def main() -> int:
    rows, misses = [], []
    for i, case in enumerate(CASES, 1):
        print(f"[{i}/{len(CASES)}] {case['q'][:60]}", file=sys.stderr)
        r = answer(case["q"])
        band, routed = actual_band(r)

        detail = ""
        if "accept" in case:
            # Dual-outcome case: any listed (band, domain) combination passes.
            ok = any(band == b and (d is None or routed == d)
                     for b, d in case["accept"])
            if isinstance(routed, str):
                detail = routed
        else:
            ok = band == case["band"]
            if ok and case["band"] == "ROUTE":
                ok = routed == case["domain"]
                detail = routed or "?"
            elif ok and case["band"] == "FANOUT":
                overlap = routed & case["domains"]
                ok = routed == case["domains"]
                detail = "+".join(sorted(routed))
                if not ok and overlap:
                    detail += (f" (overlap {len(overlap)}/"
                               f"{len(case['domains'])})")
        rows.append(dict(case=case, band=band, routed=routed, ok=ok,
                         conf=r["confidence"], llm=r.get("llm_confidence"),
                         detail=detail, reason=r["route_reason"]))
        if not ok:
            misses.append(rows[-1])

    # --- table ----------------------------------------------------------------
    print(f"\n{'#':<3} {'question':<52} {'expected':<22} "
          f"{'actual':<22} {'conf':<5} ok")
    print("-" * 112)
    for i, row in enumerate(rows, 1):
        c = row["case"]
        if "accept" in c:
            exp = "|".join(b + (f":{d}" if d else "") for b, d in c["accept"])
        else:
            exp = c["band"] + (f":{c.get('domain', '')}" if c.get("domain")
                               else (":" + "+".join(sorted(c["domains"]))
                                     if c.get("domains") else ""))
        act = row["band"] + (f":{row['detail']}" if row["detail"] else "")
        print(f"{i:<3} {c['q'][:52]:<52} {exp:<22} {act:<22} "
              f"{row['conf']:.2f}  {'PASS' if row['ok'] else 'MISS'}")

    # --- metrics ----------------------------------------------------------------
    n = len(rows)
    band_ok = sum(1 for r in rows
                  if ("accept" in r["case"] and r["ok"])
                  or r["band"] == r["case"].get("band"))
    band_acc = band_ok / n

    route_cases = [r for r in rows if r["case"].get("band") == "ROUTE"]
    route_acc = (sum(1 for r in route_cases if r["ok"]) / len(route_cases)
                 if route_cases else 1.0)
    fan_cases = [r for r in rows if r["case"].get("band") == "FANOUT"]
    fan_acc = (sum(1 for r in fan_cases if r["ok"]) / len(fan_cases)
               if fan_cases else 1.0)

    print(f"\nSummary ({n} cases):")
    print(f"  band accuracy:    {band_ok}/{n} = {band_acc:.0%}")
    print(f"  routing accuracy: "
          f"{sum(1 for r in route_cases if r['ok'])}/{len(route_cases)} "
          f"= {route_acc:.0%} (correct domain | expected ROUTE)")
    print(f"  fan-out accuracy: {sum(1 for r in fan_cases if r['ok'])}/"
          f"{len(fan_cases)} = {fan_acc:.0%}")

    print("  per-band precision (of what it predicted):")
    for b in ("ROUTE", "CLARIFY", "FANOUT", "GENERAL"):
        predicted = [r for r in rows if r["band"] == b]
        if predicted:
            good = sum(1 for r in predicted
                       if r["case"].get("band") == b
                       or ("accept" in r["case"] and r["ok"]))
            print(f"    {b:<8} {good}/{len(predicted)} "
                  f"= {good / len(predicted):.0%}")

    if misses:
        print("\nConfusion / misses:")
        for r in misses:
            c = r["case"]
            print(f"  - {c['q'][:70]!r}")
            print(f"      expected {c.get('band') or c.get('accept')}"
                  f"{':' + str(c.get('domain') or c.get('domains', '')) if c.get('domain') or c.get('domains') else ''}"
                  f" -> got {r['band']}:{r['detail'] or r['routed']} "
                  f"(conf {r['conf']:.2f})")
            print(f"      reason: {r['reason'][:140]}")
    else:
        print("\nNo misses.")

    print(f"\nTarget band accuracy: {TARGET_BAND_ACCURACY:.0%} -> "
          f"{'PASS' if band_acc >= TARGET_BAND_ACCURACY else 'FAIL'}")
    return 0 if band_acc >= TARGET_BAND_ACCURACY else 1


if __name__ == "__main__":
    sys.exit(main())
