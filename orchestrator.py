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

import citations
from domains import DOMAINS, active_domains, get_active_domain, get_domain

# --------------------------------------------------------------------------- #
# CONFIG — tune the bands here.                                                #
# --------------------------------------------------------------------------- #

ROUTE_THRESHOLD = 0.70     # >= : call the specialist
CLARIFY_THRESHOLD = 0.45   # >= (but < ROUTE): ask a clarifying question
OPENAI_API_VERSION = "2024-10-21"
ROUTER_SEED = 42           # best-effort determinism: temp=0 alone is not
                           # deterministic on Azure; borderline questions
                           # were flipping bands across identical runs

# Confidence fusion: fused = LLM_WEIGHT*llm_conf + SIM_WEIGHT*normalized_sim.
# Similarity is normalized on a FIXED scale (not per-query min-max, which
# would inflate off-topic questions whose best match is still weak):
# cosine SIM_FLOOR maps to 0.0 and SIM_CEIL to 1.0, clipped.
# Tuned via eval_routing.py: paraphrased in-domain questions score raw
# cosine ~0.35-0.45 against the domain profiles (near-verbatim registry
# examples ~0.6), so the ceiling sits at 0.50; and the LLM carries more
# weight because the embedding signal is a sanity check, not the primary
# classifier (0.5/0.5 demoted correct, embedding-AGREEING routes).
FUSE_LLM_WEIGHT = 0.7
FUSE_SIM_WEIGHT = 0.3
SIM_FLOOR = 0.15
SIM_CEIL = 0.50
# When the embedding's top domain disagrees with the router's choice
# (tolerantly: with the chosen domain, candidates and multi_domains), the
# fused confidence is multiplied by this penalty — disagreement is where
# mis-routes hide, so it drags borderline cases into CLARIFY.
DISAGREEMENT_PENALTY = 0.85
# Agreement floor: similarity MAGNITUDE is uninformative for queries built
# around unknown proper nouns ("Who is <student>?" scores cosine ~0.2 even
# though the embedding's TOP domain agrees with the router). When both
# signals pick the same domain AND the router is highly confident AND the
# question looks like a proper-noun/person query (_looks_like_person_query;
# that scoping keeps topic-vague questions like "tell me about hostels"
# subject to the normal drag -> CLARIFY), fused is floored just below the
# router's confidence. The disagreement penalty stays global.
AGREEMENT_FLOOR_LLM_CONF = 0.85
AGREEMENT_FLOOR_MARGIN = 0.10   # fused >= llm_conf - this margin
# Context-gated follow-ups ("yes", "tell me more" after a specialist answer)
# skip classification and return to the previous specialist.
FOLLOWUP_CONFIDENCE = 0.75
# Answering a CLARIFY by naming one of its candidate domains ("faculty",
# "placements") is a deterministic user choice, not a classification —
# the original question is re-run against the chosen domain at this
# confidence.
CLARIFY_ANSWER_CONFIDENCE = 0.90
# A bare person-name query ("who is <name>?" with no faculty or placement
# signal) is GENUINELY ambiguous — professor vs placed student — so it is
# forced into the CLARIFY band with both candidates, deterministically
# (no LLM call). This confidence sits inside the clarify band.
BARE_NAME_CLARIFY_CONF = 0.55
# Leadership/authority queries ("who is the dean of SCSET?") route
# deterministically to academics, where the leadership data lives. This
# must be deterministic: the LLM router classifies dean/registrar/VC
# questions as faculty (~0.85-0.90) and the embedding agrees, so without
# an override they either mis-route to Ayebot or fall into the bare-name
# clarify ("dean"/"scset" are out-of-vocabulary, so the name heuristic
# reads them as a person's name). Sits inside the ROUTE band.
LEADERSHIP_ROUTE_CONF = 0.90
# Few-shot feedback memory (feedback_store.py): user-confirmed
# {question, domain} examples nudge routing when a NEW question is close
# enough (cosine of raw question embeddings, question-to-question).
# Thresholds were calibrated EMPIRICALLY on text-embedding-3-small with
# real campus questions: paraphrases of the same question score 0.51-0.81
# ("minimum attendance?" vs "attendance requirement for exams?" = 0.51;
# "B.Tech AI fee?" vs "how much does btech ai cost?" = 0.81) while
# different questions score 0.08-0.41 even with shared vocabulary
# ("B.Tech AI fee" vs "hostel fee" = 0.41, cross-domain max ~0.28).
# Below SIM: no effect, reported honestly in the trace. At or above SIM
# with the SAME domain the router chose: reinforcement boost. At or
# above OVERRIDE with a DIFFERENT domain: the user's correction wins
# (near-duplicate territory). Between the two with a different domain:
# the confirmed domain is only ADDED as a clarify candidate — a weak
# match never overrides the classifier.
FEWSHOT_SIM_THRESHOLD = 0.45
FEWSHOT_OVERRIDE_SIM = 0.70
FEWSHOT_BOOST = 0.10        # added to fused confidence on reinforcement
FEWSHOT_CONF_CAP = 0.97     # boosted confidence never claims certainty

REQUIRED_ENV = [
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_KEY",
    "AZURE_OPENAI_CHAT_DEPLOYMENT",
    "AZURE_OPENAI_EMBED_DEPLOYMENT",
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
    for d in active_domains():  # disabled domains are invisible to the router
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
        return [k for k in dict.fromkeys(keys) if get_active_domain(k)]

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
    """LLM classification of a question -> {domain, confidence, reason}.

    One retry on transient API errors (rate limits etc.); a repeat failure
    falls back to "none"/0.0, which the band policy turns into GENERAL.
    """
    import time
    from openai import OpenAIError
    last_exc = None
    for attempt in range(2):
        try:
            completion = _openai().chat.completions.create(
                model=_load_env()["AZURE_OPENAI_CHAT_DEPLOYMENT"],
                temperature=0,
                seed=ROUTER_SEED,
                messages=[
                    {"role": "system", "content": _routing_prompt()},
                    {"role": "user", "content": question},
                ],
            )
            return _parse_routing(completion.choices[0].message.content or "")
        except OpenAIError as exc:
            last_exc = exc
            print(f"[openai error during routing "
                  f"(attempt {attempt + 1}): {type(exc).__name__}]",
                  file=sys.stderr)
            time.sleep(1.5)
    return {"domain": "none", "candidates": [], "multi_domains": [],
            "confidence": 0.0,
            "reason": f"router API error: {type(last_exc).__name__}"}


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
        "provided answers. Preserve the bracketed citation markers like "
        "[3] EXACTLY as they appear — never renumber, merge, or invent "
        "them. If one of the answers says no information was found for "
        "its part, state that honestly."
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
                     for d in active_domains())


# --------------------------------------------------------------------------- #
# Proper-noun / person-query detection (scopes the agreement floor)            #
# --------------------------------------------------------------------------- #

_vocab_cache = None
_desc_vocab_cache = None

_STOPWORDS = {
    "the", "a", "an", "me", "my", "i", "is", "are", "was", "were", "who",
    "whom", "what", "when", "where", "which", "how", "tell", "about", "of",
    "for", "at", "in", "on", "to", "and", "or", "do", "does", "did", "get",
    "got", "please", "you", "can", "could", "their", "his", "her", "s",
}


def _domain_vocab(include_examples: bool = True) -> set:
    """Words appearing in the registry. With include_examples=False the
    examples are left out — they contain illustrative person NAMES, which
    must not count as known topic words for bare-name detection."""
    global _vocab_cache, _desc_vocab_cache
    if include_examples:
        if _vocab_cache is None:
            words = set()
            for d in DOMAINS:
                text = " ".join(
                    [d["display_name"], d["description"], *d["examples"]])
                words.update(re.findall(r"[a-z]+", text.lower()))
            _vocab_cache = words
        return _vocab_cache
    if _desc_vocab_cache is None:
        words = set()
        for d in DOMAINS:
            text = " ".join([d["display_name"], d["description"]])
            words.update(re.findall(r"[a-z]+", text.lower()))
        _desc_vocab_cache = words
    return _desc_vocab_cache


def _in_vocab(token: str) -> bool:
    vocab = _domain_vocab()
    return (token in vocab or token.rstrip("s") in vocab
            or token + "s" in vocab)


def _looks_like_person_query(question: str) -> bool:
    """Conservative: does the question revolve around a proper noun/name?

    True when (a) it has 2+ consecutive Capitalized words, (b) it matches
    "who is X"/"tell me about X" with a multi-token X whose words are
    mostly OUTSIDE the registry vocabulary (users type lowercase names), or
    (c) it is short and dominated by out-of-vocabulary tokens. Topic words
    ("hostels", "fees") live in the registry vocabulary, so topic-vague
    questions stay False and keep the normal similarity drag.
    """
    q = question.strip()
    # (a) "Anirban Roy Mukherjee" style capitalization
    if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+", q):
        return True
    toks_of = lambda s: [t for t in re.findall(r"[a-z]+", s.lower())
                         if t not in _STOPWORDS]
    # (b) who-is / tell-me-about pattern with an OOV multi-token subject
    m = re.match(r"(?i)^(?:who\s+is|tell\s+me\s+about|about)\s+(.+?)\??$", q)
    if m:
        subject = toks_of(m.group(1))
        if len(subject) >= 2:
            oov = [t for t in subject if not _in_vocab(t)]
            if len(oov) / len(subject) >= 0.5:
                return True
    # (c) short query dominated by tokens the registry has never seen
    content = toks_of(q)
    if len(content) >= 2 and len(re.findall(r"[a-z]+", q.lower())) <= 8:
        oov = [t for t in content if not _in_vocab(t)]
        if len(oov) >= 2 and len(oov) / len(content) >= 0.6:
            return True
    return False


# --------------------------------------------------------------------------- #
# Leadership/authority detection (routes to academics, PRE-EMPTS bare-name)   #
# --------------------------------------------------------------------------- #
# University office-bearer ROLES. A question that names one of these is about
# who holds a position, not about a professor's research (faculty) or a
# placed student (careers) — the leadership bios live in the academics index.
# Checked BEFORE _bare_name_query so "who is the dean of SCSET?" never falls
# into the faculty/careers clarify. A bare chancellor/dean word match is
# deliberate: "is Mandeep Mittal the dean of School of AI?" must also come
# here (to be corrected from the data), and "chancellor" alone covers
# vice/pro chancellor. "head of" is constrained to school/department-shaped
# objects (plus Bennett school acronyms) so phrases like "head of placements
# cell" don't get captured.
_LEADERSHIP_ROLE_RE = re.compile(
    r"\b(?:"
    r"deans?"                        # dean of SCSET / R&D dean / dean of academic affairs
    r"|registrar"
    r"|chancellors?"                 # also matches vice/pro chancellor
    r"|provost"
    r"|hod|h\.o\.d\.?"
    r"|heads?\s+of\s+(?:the\s+)?(?:\w+[\s-]+){0,4}(?:school|department|dept|institution)"
    r"|heads?\s+of\s+(?:soai|scset|sod|seas|sol|sola|som|tsom)"
    r"|controller\s+of\s+exam\w*"
    r"|cfo|chief\s+financial\s+officer"
    r"|coo|chief\s+operating\s+officer"
    r"|director[\s,-]*(?:of\s+)?\(?cie\)?(?!\w)|cie\s+director"
    r"|vice[\s-]*president|vp"
    r"|iqac"
    r"|office\s+bearers?"
    r"|university\s+leadership"
    r"|leadership\s+(?:team|of\s+(?:the\s+)?(?:university|bennett))"
    r")\b", re.I)


def _leadership_query(question: str) -> bool:
    """True when the question mentions a university leadership role."""
    return bool(_LEADERSHIP_ROLE_RE.search(question))


# --------------------------------------------------------------------------- #
# Bare person-name detection (forces CLARIFY between faculty and careers)     #
# --------------------------------------------------------------------------- #
# Disambiguating signals: when present, the query routes normally instead of
# clarifying. Faculty-ish words send "Dr. X" / "X's cabin/research" to the
# router (which routes faculty); careers-ish words keep "who got placed at
# Meta" on the careers path.
_FACULTY_SIGNAL_RE = re.compile(
    r"\b(dr\.?|prof(?:essor)?s?|sir|ma'?am|cabin|office|sit|sits|research|"
    r"department|school|teach\w*|faculty|supervis\w*|email|contact)\b", re.I)
_CAREERS_SIGNAL_RE = re.compile(
    r"\b(placed|placements?|package|ctc|lpa|compan\w+|recruit\w*|salary|"
    r"intern\w*|student)\b", re.I)
_NAME_QUERY_RE = re.compile(
    r"(?i)^(?:who\s+is|tell\s+me\s+(?:all\s+)?about|about)\s+(.+?)\??$")


def _bare_name_query(question: str) -> bool:
    """True for "who is X"/"tell me about X" where X looks like a person's
    name (outside the registry vocabulary — single first names like "who
    is abhay" count too) and NOTHING in the message says whether X is a
    professor (faculty) or a placed student (careers). Those queries are
    genuinely ambiguous and must clarify.

    Deliberately stays a TWO-chip clarify (faculty/careers) even though a
    bare name could also be a dean: leadership queries that actually name
    a role are intercepted by _leadership_query before this runs, and a
    third "Academics & Policies" chip on every stray name would read as
    policy, not people, and mislead for ordinary student/professor names."""
    q = question.strip()
    if _FACULTY_SIGNAL_RE.search(q) or _CAREERS_SIGNAL_RE.search(q):
        return False
    m = _NAME_QUERY_RE.match(q)
    if not m:
        return False
    subject = [t for t in re.findall(r"[a-z]+", m.group(1).lower())
               if t not in _STOPWORDS]
    if not subject:
        return False
    vocab = _domain_vocab(include_examples=False)
    oov = [t for t in subject
           if not (t in vocab or t.rstrip("s") in vocab or t + "s" in vocab)]
    return len(oov) / len(subject) >= 0.5


_AFFIRMATIONS = {
    "yes", "yeah", "yep", "sure", "ok", "okay", "please", "yes please",
    "please do", "go on", "go ahead", "continue", "tell me more", "more",
    "why", "how", "how so", "and then", "what else",
}
_CONTINUATION_LEADS = (
    "what about", "how about", "and ", "also ", "it ", "they ", "them ",
    "their ", "he ", "she ", "his ", "her ", "that ", "those ", "this ",
)


# Back-reference pronouns: with conversation context, these usually point at
# the previous turn's subject ("tell me all about him").
_BACKREF_RE = re.compile(
    r"\b(him|her|hers|them|his|their|theirs|it|its|he|she|they"
    r"|that|this|those)\b", re.I)
# GUARDRAIL: words that signal a NEW topic owned by some domain. A message
# containing any of these re-classifies normally even if it has a pronoun
# ("what is the B.Tech fee?" after a faculty turn must go to admission).
# Deliberately omits "research"/"teach" so faculty follow-ups like "what
# about his research?" stay follow-ups. When in doubt, prefer
# re-classification: the pronoun rule also caps length, since long
# sentences read as standalone questions.
_NEW_TOPIC_RE = re.compile(
    r"\b(fee|fees|tuition|cost|hostel|admission|apply|application|"
    r"eligib\w+|lateral|placement|package|ctc|recruit\w*|internship|"
    r"salary|attendance|exams?|cgpa|scholarship|calendar|semester|"
    r"timetable|ragging|polic(?:y|ies)|refund|ordinance|professor|"
    r"faculty|dr\.)\b", re.I)
_PRONOUN_FOLLOWUP_MAX_WORDS = 12


def _followup_kind(question: str):
    """Classify a message as a follow-up ("short"/"pronoun") or None.

    "short": bare affirmations/continuations ("yes", "tell me more").
    "pronoun": contains a back-reference pronoun, names no new domain
    topic (guardrail above), and is short enough not to read as a
    standalone question. Callers only use this WITH conversation context.
    """
    q = question.strip().lower().rstrip("!.?")
    words = q.split()
    if q in _AFFIRMATIONS:
        return "short"
    # The new-topic guardrail applies to every rule below: a message that
    # names another domain's subject re-classifies normally.
    if _NEW_TOPIC_RE.search(q):
        return None
    if (_BACKREF_RE.search(q)
            and len(words) <= _PRONOUN_FOLLOWUP_MAX_WORDS):
        return "pronoun"
    if len(words) <= 5 and any(
            q.startswith(lead) for lead in _CONTINUATION_LEADS):
        return "short"
    return None


def _fanout_followup(question: str) -> bool:
    """Continuation-shaped message after a FAN-OUT turn.

    Deliberately looser than _followup_kind: the new-topic guardrail is
    NOT applied, because a fan-out follow-up is re-CLASSIFIED rather
    than pinned to a domain — topic words like "fees" just steer the
    router while the composed text keeps the referent. The word cap
    keeps standalone questions out."""
    q = question.strip().lower().rstrip("!.?")
    words = q.split()
    if not words or len(words) > _PRONOUN_FOLLOWUP_MAX_WORDS:
        return False
    return (q in _AFFIRMATIONS
            or any(q.startswith(lead) for lead in _CONTINUATION_LEADS)
            or bool(_BACKREF_RE.search(q))
            or bool(_FRAGMENT_LEAD_RE.match(q)))


_FOLLOWUP_RESOLVER_PROMPT = (
    "You resolve conversational follow-ups for a university campus "
    "assistant. Given the user's PREVIOUS question and their NEW message, "
    "decide whether the new message continues the previous question's "
    "topic (asks for more detail, or omits a referent that the previous "
    "question supplies).\n"
    "Reply with ONLY a JSON object:\n"
    '{"is_followup": true/false, "standalone_question": "..."}\n'
    "- If is_followup is true, standalone_question must restate the new "
    "message as one full self-contained question carrying the missing "
    "referent from the previous question (program names, events, people). "
    "Never add facts that appear in neither message.\n"
    "- If the new message is already self-contained or changes topic, set "
    "is_followup to false and copy the new message unchanged."
)


def _resolve_followup_llm(question: str, last_question: str):
    """LLM follow-up resolver — context-gated, never called cold.

    Catches natural continuations the fast detectors miss ("give me the
    breakdown of the fees" after a CSE fee answer) and rewrites them as
    standalone questions with the referent baked in; the rewrite then
    goes through NORMAL classification. Returns {"is_followup",
    "standalone_question"} or None on any API/parse failure (caller
    falls back to fresh classification)."""
    from openai import OpenAIError
    try:
        completion = _openai().chat.completions.create(
            model=_load_env()["AZURE_OPENAI_CHAT_DEPLOYMENT"],
            temperature=0,
            seed=ROUTER_SEED,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _FOLLOWUP_RESOLVER_PROMPT},
                {"role": "user",
                 "content": (f"Previous question: {last_question}\n"
                             f"New message: {question}")},
            ],
        )
        data = json.loads(completion.choices[0].message.content or "")
        return {"is_followup": bool(data.get("is_followup")),
                "standalone_question":
                    str(data.get("standalone_question") or "").strip()}
    except (OpenAIError, json.JSONDecodeError, ValueError) as exc:
        print(f"[followup resolver error: {type(exc).__name__}]",
              file=sys.stderr)
        return None


# The three stateless RAG domains. Context-gated follow-ups to these
# stitch the previous question into the query (they have no session, so
# the referent must travel inside the question text). Faculty keeps its
# session-based path.
_RAG_KEYS = {"admission", "careers", "academics"}

# Fragment-shaped continuations that name no referent at all ("from when
# till when?", "how long?", "which company?"). Only meaningful WITH a
# prior RAG turn — answer() gates this on last_specialist being a RAG
# domain, so cold-start routing never sees it.
_FRAGMENT_LEAD_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:from|till|until|since|by)\s+(?:when|what|which)\b"
    r"|how\s+(?:long|many|much)\b"
    r"|which\s+\w+"
    r"|the\s+next\s+one\b"
    r"|more\s+on\s+that\b"
    r"|what\s+time\b"
    r"|when\s+(?:till|until|to|does\s+it)\b"
    r")")
_FRAGMENT_FOLLOWUP_MAX_WORDS = 8


def _rag_fragment_followup(question: str) -> bool:
    """Short referent-free fragment that continues the previous RAG turn.

    The new-topic guardrail wins: "which scholarships?" names a domain
    subject and re-classifies normally. When in doubt, prefer
    re-classification (the word cap keeps full sentences out)."""
    q = question.strip().lower().rstrip("!.?")
    # The guardrail regex lists singular topic words; also check a
    # de-pluralized copy so "which scholarships?" re-classifies too.
    singular = re.sub(r"s\b", "", q)
    if _NEW_TOPIC_RE.search(q) or _NEW_TOPIC_RE.search(singular):
        return False
    return (len(q.split()) <= _FRAGMENT_FOLLOWUP_MAX_WORDS
            and bool(_FRAGMENT_LEAD_RE.match(q)))


# Ayebot (faculty) asks its OWN numbered follow-ups ("Multiple professors
# match 'Abhay' — 1. ... 2. ... Which did you mean?") and expects a short
# selection reply. The WHOLE message must be the selection ("2", "first",
# "the first one", "number 2", "option 1") — anchored full-match, so any
# message with real content ("2 lakh fee?") re-classifies normally.
# answer() applies this ONLY when the previous turn was faculty WITH a
# live Ayebot session: no other specialist asks numbered questions, so a
# bare number without that context still classifies (-> GENERAL) as
# before.
_SELECTION_REPLY_RE = re.compile(
    r"(?i)^\s*(?:the\s+)?(?:number|no\.?|option|choice)?\s*"
    r"(?:\d{1,2}|first|second|third|fourth|fifth|"
    r"1st|2nd|3rd|4th|5th|last)"
    r"(?:\s+(?:one|option|choice))?\s*[.!]?\s*$")
# The reply is forwarded to Ayebot VERBATIM. Ayebot has two mutually
# incompatible selection parsers (conversational mode wants ordinal
# words, strict list mode wants bare digits), so any rewrite that helps
# one mode sabotages the other; on a format mismatch Ayebot re-prompts
# gracefully by itself.


def _clarify_choice(message: str, candidates):
    """Which clarify candidate (domain key) does this message pick, if any?

    Matches a SHORT reply against each candidate's key and display name,
    so "faculty", "faculty lookup", "placements", "Placements & Careers"
    all pick their domain. Every content word of the reply must belong to
    one candidate's aliases — longer messages (or ones adding new words)
    are new questions, never clarify answers."""
    words = [w for w in re.findall(r"[a-z]+", message.lower())
             if w not in _STOPWORDS]
    if not words or len(words) > 4:
        return None
    norm = {w.rstrip("s") for w in words}
    for key in candidates or []:
        domain = get_active_domain(key)
        if not domain:
            continue
        aliases = {key.rstrip("s")} | {
            w.rstrip("s")
            for w in re.findall(r"[a-z]+", domain["display_name"].lower())}
        if norm <= aliases:
            return key
    return None


def _fuse(question: str, routing: dict):
    """Fuse LLM confidence with the embedding-similarity signal.

    Returns (fused_confidence, top_sim_raw, note, sim_ranked) where
    sim_ranked is the embedding's [(domain, sim), ...] sorted descending
    (None when the signal is unavailable) — the CLARIFY band uses it to
    offer the embedding's dissenting domain as a second chip. On an
    embedding API error, falls back to the raw LLM confidence.
    """
    from openai import OpenAIError
    from routing_confidence import domain_similarities, question_embedding

    llm_conf = routing["confidence"]
    chosen = routing["domain"]
    if not get_active_domain(chosen):
        # "none"/invalid/disabled: nothing to fuse (a disabled domain is
        # also absent from the filtered similarity dict)
        return llm_conf, None, "", None, {
            "llm": llm_conf, "sim_norm": None, "agreement": None}

    try:
        # The raw question embedding is computed ONCE and reused for both
        # the domain-similarity signal and the feedback few-shot match
        # (carried out via fuse_detail["q_emb"]) — no extra API call.
        q_emb = question_embedding(
            question, _openai(), _load_env()["AZURE_OPENAI_EMBED_DEPLOYMENT"])
        sims = domain_similarities(
            question, _openai(), _load_env()["AZURE_OPENAI_EMBED_DEPLOYMENT"],
            q_emb=q_emb)
    except OpenAIError as exc:
        print(f"[openai error during similarity: {type(exc).__name__}]",
              file=sys.stderr)
        return (llm_conf, None,
                "sim signal unavailable; using LLM conf only", None, {
                    "llm": llm_conf, "sim_norm": None, "agreement": None})

    sim_top = max(sims, key=sims.get)
    raw = sims[chosen]
    norm = max(0.0, min(1.0, (raw - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)))
    fused = FUSE_LLM_WEIGHT * llm_conf + FUSE_SIM_WEIGHT * norm

    agree_set = {chosen, *routing["candidates"], *routing["multi_domains"]}
    note = f"sim({chosen})={raw:.2f}, top-sim={sim_top}"
    agreement = "agree"
    if sim_top not in agree_set:
        agreement = "disagree"
        fused *= DISAGREEMENT_PENALTY
        note += (f" — DISAGREEMENT: embedding favors '{sim_top}' "
                 f"({sims[sim_top]:.2f}); penalty applied")
    elif (sim_top == chosen and llm_conf >= AGREEMENT_FLOOR_LLM_CONF
          and _looks_like_person_query(question)):
        floored = llm_conf - AGREEMENT_FLOOR_MARGIN
        if floored > fused:
            fused = floored
            note += " — agreement floor applied (low-sim proper-noun query)"
    return fused, raw, note, sorted(sims.items(), key=lambda kv: -kv[1]), {
        "llm": llm_conf, "sim_norm": norm, "agreement": agreement,
        "q_emb": q_emb}


# A clarify-band question is "genuinely cross-domain" when the embedding
# ranks a DIFFERENT domain first than the router chose, or ranks its own
# top two within this margin of each other. Tight (0.015) on purpose:
# at 0.05 the near-tie rule surfaced weak pairs like hostels -> careers
# (gap 0.020); real cross-domain pairs come from LLM-vs-embedding
# disagreement, which this margin does not gate.
SIM_CLOSE_MARGIN = 0.015


def _enrich_clarify_candidates(routing, candidates, sim_ranked):
    """CLARIFY band only: add the embedding's dissenting/tied domain so
    the chips cover both plausible readings ("refund policy" -> admission
    AND academics). Single-candidate clarifies stay single when only one
    domain is plausible. Never touches ROUTE behavior."""
    base = list(dict.fromkeys(candidates or [routing["domain"]]))
    if not sim_ranked:
        return base
    top_key, top_sim = sim_ranked[0]
    extra = None
    if top_key != routing["domain"]:
        extra = top_key
    elif (len(sim_ranked) > 1
          and top_sim - sim_ranked[1][1] <= SIM_CLOSE_MARGIN):
        extra = sim_ranked[1][0]
    if extra and extra not in base and get_active_domain(extra):
        base.append(extra)
    return base


def _confidence_detail(fused, llm_conf=None, sim_norm=None, agreement=None,
                       note=""):
    """The /ask `confidence_detail` payload: the fused score plus the two
    signals it was fused FROM, and whether they agreed. Values that don't
    apply on a given path (deterministic rules, follow-ups, faculty) stay
    null with agreement "n/a" — the UI then shows only the fused number."""
    return {
        "fused": round(fused, 3) if fused is not None else None,
        "llm_confidence": (round(llm_conf, 3)
                           if llm_conf is not None else None),
        "embedding_similarity": (round(sim_norm, 3)
                                 if sim_norm is not None else None),
        "agreement": agreement if agreement in ("agree", "disagree") else "n/a",
        "note": note,
    }


def _fused_note(agreement, band: str) -> str:
    """Human-readable one-liner for the confidence popout."""
    if agreement == "disagree":
        return ("Signals disagreed — clarified instead of guessing"
                if band == "clarify"
                else "Signals disagreed — confidence penalized")
    if agreement == "agree":
        return "LLM and meaning-match agree"
    return "Single-signal routing (no fusion on this path)"


# --------------------------------------------------------------------------- #
# Live learning from feedback — few-shot example memory                        #
# --------------------------------------------------------------------------- #

def _apply_feedback_learning(route_question, routing, conf, fuse_detail,
                             trace):
    """Consult the confirmed-feedback store and nudge routing when a
    genuinely similar confirmed example exists. Returns the (possibly
    boosted/overridden) confidence; mutates routing/trace in place.

    HONEST by construction: every call appends a "Learned from feedback"
    trace step with the real nearest match (or the real reason none
    applied). With an empty store, or no match above FEWSHOT_SIM_THRESHOLD,
    routing is untouched — identical behavior to before this feature.
    Never raises: any failure degrades to "no learning applied".
    """
    try:
        import feedback_store

        q_emb = (fuse_detail or {}).get("q_emb")
        if q_emb is None:
            # Fusion didn't run (domain "none" or embedding error) — embed
            # here so corrections can still rescue misrouted questions.
            try:
                from routing_confidence import question_embedding
                q_emb = question_embedding(
                    route_question, _openai(),
                    _load_env()["AZURE_OPENAI_EMBED_DEPLOYMENT"])
            except Exception:
                q_emb = None
        if q_emb is None:
            trace.append(_trace_step(
                "Learned from feedback",
                "Could not compare against past feedback (embedding "
                "unavailable) — routing unchanged",
                {"applied": False, "reason": "embedding unavailable"}))
            return conf

        match = feedback_store.best_match(q_emb)
        if match is None:
            trace.append(_trace_step(
                "Learned from feedback",
                "No confirmed feedback stored yet — routing ran purely on "
                "the live signals",
                {"applied": False,
                 "reason": "no similar confirmed feedback yet"}))
            return conf

        sim = match["similarity"]
        base = {"matched_question": match["question"],
                "confirmed_domain": match["domain"],
                "similarity": round(sim, 3)}
        if sim < FEWSHOT_SIM_THRESHOLD:
            trace.append(_trace_step(
                "Learned from feedback",
                f"Nearest confirmed example ('{match['question']}', "
                f"{match['domain']}) is only sim {sim:.2f} < "
                f"{FEWSHOT_SIM_THRESHOLD:.2f} — not similar enough, "
                "routing unchanged",
                {**base, "applied": False,
                 "reason": "no similar confirmed feedback "
                           f"(nearest sim {sim:.2f} below threshold "
                           f"{FEWSHOT_SIM_THRESHOLD:.2f})"}))
            return conf

        chosen = routing["domain"]
        name = (get_domain(match["domain"]) or {}).get(
            "display_name", match["domain"])
        if not get_active_domain(match["domain"]):
            # The confirmed example points at a DISABLED domain — noted
            # honestly, but feedback must never route to a disconnected
            # domain. Re-enabling the domain makes the example live again.
            trace.append(_trace_step(
                "Learned from feedback",
                f"A confirmed example matched ('{match['question']}', "
                f"{match['domain']}, sim {sim:.2f}) but that domain is "
                "currently disabled — not applied, routing unchanged",
                {**base, "applied": False,
                 "reason": f"confirmed domain '{match['domain']}' is "
                           "disabled"}))
            return conf
        if match["domain"] == chosen:
            boosted = min(FEWSHOT_CONF_CAP, conf + FEWSHOT_BOOST)
            trace.append(_trace_step(
                "Learned from feedback",
                f"Matched a past confirmed example "
                f"('{match['question']}', rated correct for "
                f"{match['domain']}, sim {sim:.2f}) → reinforced "
                f"{match['domain']} (confidence {conf:.2f} → "
                f"{boosted:.2f})",
                {**base, "applied": True, "effect": "reinforced",
                 "confidence_before": round(conf, 3),
                 "confidence_after": round(boosted, 3)}))
            routing["reason"] += (f" [feedback: reinforced by confirmed "
                                  f"example sim {sim:.2f}]")
            return boosted
        if sim >= FEWSHOT_OVERRIDE_SIM:
            # Near-duplicate of a question the user explicitly confirmed
            # for a DIFFERENT domain — the human correction wins.
            new_conf = max(conf, ROUTE_THRESHOLD + 0.05)
            trace.append(_trace_step(
                "Learned from feedback",
                f"A near-identical question ('{match['question']}', sim "
                f"{sim:.2f}) was confirmed for {name} — followed the "
                f"user's correction over the classifier's "
                f"'{chosen}'",
                {**base, "applied": True, "effect": "overrode",
                 "classifier_domain": chosen,
                 "confidence_before": round(conf, 3),
                 "confidence_after": round(new_conf, 3)}))
            routing["domain"] = match["domain"]
            routing["candidates"] = [match["domain"]]
            routing["multi_domains"] = []
            routing["reason"] += (f" [feedback: overrode '{chosen}' with "
                                  f"confirmed '{match['domain']}' "
                                  f"(sim {sim:.2f})]")
            return new_conf
        # Similar-but-not-near-duplicate with a different domain: too weak
        # to override, strong enough to surface as a clarify candidate.
        if match["domain"] not in routing["candidates"]:
            routing["candidates"] = (routing["candidates"]
                                     + [match["domain"]])
        trace.append(_trace_step(
            "Learned from feedback",
            f"A similar question ('{match['question']}', sim {sim:.2f}) "
            f"was confirmed for {name} — added it as a candidate, but "
            f"sim < {FEWSHOT_OVERRIDE_SIM:.2f} so the classifier's "
            f"'{chosen}' stands",
            {**base, "applied": True, "effect": "added_candidate",
             "classifier_domain": chosen}))
        routing["reason"] += (f" [feedback: confirmed '{match['domain']}' "
                              f"added as candidate (sim {sim:.2f})]")
        return conf
    except Exception as exc:  # learning must never break answering
        print(f"[feedback learning error: {type(exc).__name__}: {exc}]",
              file=sys.stderr)
        trace.append(_trace_step(
            "Learned from feedback",
            "Feedback memory unavailable — routing unchanged",
            {"applied": False, "reason": "feedback store error"}))
        return conf


# --------------------------------------------------------------------------- #
# Reasoning trace — the REAL pipeline steps behind each answer                 #
# --------------------------------------------------------------------------- #
# answer() appends a step every time the pipeline actually does something,
# so the /ask `reasoning_trace` is a faithful record, never a script: paths
# that skip classification (greetings, follow-ups, deterministic rules)
# produce traces without a classify step. Each step pairs a short human
# `detail` with a `data` object carrying the raw values.

def _trace_step(step: str, detail: str, data: dict = None) -> dict:
    entry = {"step": step, "detail": detail}
    if data is not None:
        entry["data"] = data
    return entry


def _index_name(key: str):
    """The Azure Search index a RAG specialist queries (None for faculty)."""
    d = get_domain(key)
    if d and d.get("index_name"):  # custom (factory-built) domains carry it
        return d["index_name"]
    mod = sys.modules.get(d["answer_fn"].__module__) if d else None
    return getattr(mod, "INDEX_NAME", None)


def _specialist_trace_steps(key: str, result: dict, query: str) -> list:
    """Retrieve/answer steps for ONE specialist call, from its real result."""
    d = get_domain(key)
    name = d["display_name"] if d else key
    if key == "faculty":
        return [
            _trace_step(
                "Faculty lookup (external)",
                "Called the external Ayebot faculty service",
                {"service": "Ayebot", "specialist": name, "query": query,
                 "session_id": result.get("ayebot_session_id"),
                 "card_returned": bool(result.get("faculty_card")),
                 "matches_returned": len(result.get("faculty_matches")
                                         or [])}),
            _trace_step(
                "Answer",
                "Answer composed by Ayebot from its faculty directory",
                {"sources": len(result.get("sources") or [])}),
        ]
    index = _index_name(key)
    return [
        _trace_step(
            "Retrieve",
            f"Hybrid search (BM25 keyword + vector) on {index or key}",
            {"specialist": name, "index": index, "query": query,
             "chunks_retrieved": result.get("chunks_retrieved")}),
        _trace_step(
            "Answer",
            "Grounded generation at temperature 0 — cites only the "
            "retrieved chunks",
            {"specialist": name,
             "sources_cited": len(result.get("sources") or [])}),
    ]


# --------------------------------------------------------------------------- #
# Greeting detection (pre-routing)                                             #
# --------------------------------------------------------------------------- #
# A message that is ONLY a greeting/thanks gets a warm hello instead of the
# GENERAL domain-list fallback. Context-gated by construction: every token
# must come from the greeting vocabulary, so "hi what's the B.Tech fee?"
# ("what's", "fee" are not greeting words) routes normally.
_GREETING_CORE = {
    "hello", "hi", "hey", "heya", "hiya", "yo", "namaste", "greetings",
    "morning", "afternoon", "evening", "thanks", "thank", "thankyou",
    "thx", "ty", "welcome",
}
_GREETING_FILLER = {
    "good", "you", "there", "all", "team", "revibe", "bot", "dear", "very",
    "much", "a", "lot", "so", "and", "bye", "goodbye", "ok", "okay",
}
_THANKS_WORDS = {"thanks", "thank", "thankyou", "thx", "ty"}

GREETING_REPLY = (
    "Hey! I'm Revibe, your campus assistant. I can help with admissions & "
    "fees, placements & careers, academics & policies, and faculty lookup. "
    "What would you like to know?"
)
THANKS_REPLY = (
    "You're welcome! If there's anything else — admissions & fees, "
    "placements & careers, academics & policies, or faculty — just ask."
)


def _greeting_kind(question: str):
    """'greeting' / 'thanks' when the message is ONLY pleasantries, else None."""
    tokens = re.findall(r"[a-z']+", question.lower())
    if not tokens or len(tokens) > 6:
        return None
    toks = {t.strip("'") for t in tokens}
    if not toks & _GREETING_CORE:
        return None
    if not toks <= (_GREETING_CORE | _GREETING_FILLER):
        return None
    return "thanks" if toks & _THANKS_WORDS else "greeting"


def answer(question: str, context: dict = None) -> dict:
    """Public entry point: _answer_impl plus the closing "Feedback" trace
    step — EVERY answer invites a rating, and the step carries the real
    size of the confirmed-example store (0 until someone actually rates)."""
    result = _answer_impl(question, context)
    try:
        import feedback_store
        stored = feedback_store.confirmed_count()
    except Exception:
        stored = None
    result.setdefault("reasoning_trace", []).append(_trace_step(
        "Feedback",
        "Rate this answer to improve routing — a thumbs-up confirms this "
        "route; a thumbs-down lets you name the right domain. Confirmed "
        "examples steer future similar questions.",
        {"confirmed_examples_stored": stored}))
    return result


def _answer_impl(question: str, context: dict = None) -> dict:
    """Route a question through the band policy, on fused confidence.

    `context` (optional) carries {last_specialist, last_ayebot_session_id}
    from the caller's previous turn. A short continuation ("yes", "tell me
    more") WITH such context goes straight back to that specialist — for
    faculty, reusing Ayebot's own session so it resolves the reference.
    Without context, behavior is exactly the stateless path.

    `context` may also carry `pending_clarify` ({original_question,
    candidates}) from a previous CLARIFY turn: a reply that merely names
    one of those candidates re-runs the ORIGINAL question against the
    chosen domain instead of classifying the bare domain word.
    """
    context = context or {}
    trace = [_trace_step(
        "Understand", "Received the question and checked conversation "
        "context",
        {"query": question,
         "has_context": bool(context.get("last_specialist")
                             or context.get("last_question")
                             or context.get("pending_clarify"))})]

    # Greetings/thanks short-circuit BEFORE routing: a pleasantry gets a
    # warm reply, not the GENERAL domain-list fallback. Conversation
    # context (last specialist/question/session) is passed through
    # untouched so "thanks" mid-thread doesn't break follow-ups.
    greet = _greeting_kind(question)
    if greet:
        trace.append(_trace_step(
            "Greeting detected",
            f"Message is only a pleasantry ({greet}) — replied directly, "
            "no routing or retrieval ran",
            {"kind": greet}))
        return {
            "reasoning_trace": trace,
            "answer": THANKS_REPLY if greet == "thanks" else GREETING_REPLY,
            "specialist": "General",
            "confidence": 1.0,
            "sources": [],
            "route_reason": f"{greet} — pre-routing pleasantry reply",
            "candidates": [],
            "multi_domains": [],
            "llm_confidence": None,
            "top_sim": None,
            "confidence_detail": _confidence_detail(
                1.0, note="Greeting — no routing needed"),
            "faculty_card": None,
            "faculty_matches": [],
            "last_specialist": context.get("last_specialist"),
            "last_question": context.get("last_question"),
            "last_domains": context.get("last_domains"),
            "ayebot_session_id": context.get("last_ayebot_session_id"),
        }

    # Answering a CLARIFY in text ("faculty", "faculty lookup",
    # "placements") — recover the question that triggered the clarify.
    pending = context.get("pending_clarify") or {}
    original_q = (pending.get("original_question") or "").strip()
    choice = (_clarify_choice(question, pending.get("candidates"))
              if original_q else None)
    if choice:
        chosen = get_domain(choice)
        kwargs = {}
        if choice == "faculty" and context.get("last_ayebot_session_id"):
            kwargs["session_id"] = context["last_ayebot_session_id"]
        trace.append(_trace_step(
            "Clarify answered",
            f"User picked '{chosen['display_name']}' — re-ran the original "
            "question against that domain (no re-classification)",
            {"chosen_domain": choice, "original_question": original_q,
             "confidence": CLARIFY_ANSWER_CONFIDENCE}))
        result = chosen["answer_fn"](original_q, **kwargs)
        trace.extend(_specialist_trace_steps(choice, result, original_q))
        return {
            "reasoning_trace": trace,
            "answer": result["answer"],
            "specialist": chosen["display_name"],
            "confidence": CLARIFY_ANSWER_CONFIDENCE,
            "confidence_detail": _confidence_detail(
                CLARIFY_ANSWER_CONFIDENCE,
                note="Clarify answered — routed to the chosen domain"),
            "sources": result.get("sources", []),
            "route_reason": (f"clarify-answer -> {choice}; re-ran "
                             f"original question {original_q!r}"),
            "candidates": [],
            "multi_domains": [],
            "llm_confidence": None,
            "top_sim": None,
            "faculty_card": result.get("faculty_card"),
            "faculty_matches": result.get("faculty_matches", []),
            "last_specialist": choice,
            "last_question": original_q,
            "ayebot_session_id": result.get("ayebot_session_id"),
        }

    last_key = context.get("last_specialist")
    last_domain = get_active_domain(last_key) if last_key else None
    followup_kind = _followup_kind(question) if last_domain else None
    # RAG-only: fragment continuations ("from when till when?") that the
    # general detector misses. Gated on a prior RAG turn.
    if (not followup_kind and last_key in _RAG_KEYS
            and _rag_fragment_followup(question)):
        followup_kind = "fragment"
    # Faculty-only: a selection reply to Ayebot's own numbered question
    # goes back to the SAME Ayebot session for it to resolve.
    if (not followup_kind and last_key == "faculty"
            and context.get("last_ayebot_session_id")
            and _SELECTION_REPLY_RE.match(question)):
        followup_kind = "selection"
    if followup_kind:
        kwargs = {}
        if last_key == "faculty" and context.get("last_ayebot_session_id"):
            kwargs["session_id"] = context["last_ayebot_session_id"]
        reply = question
        reason = (f"follow-up({followup_kind}) -> {last_key}"
                  if followup_kind in ("pronoun", "selection", "fragment")
                  else f"follow-up -> {last_key}")
        # RAG specialists are stateless: stitch the previous question in
        # so their retrieval + grounded prompt have the referent. Faculty
        # keeps its session-based path (Ayebot holds the referent).
        last_q = (context.get("last_question") or "").strip()
        if last_key in _RAG_KEYS and last_q:
            reply = (f"Earlier the user asked: '{last_q}'. "
                     f"Follow-up question: '{question}'. "
                     f"Answer the follow-up using that context.")
            reason += " [stitched previous question]"
        trace.append(_trace_step(
            "Follow-up detected",
            f"Continuation ({followup_kind}) of the previous turn — "
            f"returned to {last_domain['display_name']} without "
            "re-classifying",
            {"kind": followup_kind, "previous_specialist": last_key,
             "previous_question": last_q or None,
             "stitched_query": reply if reply != question else None}))
        result = last_domain["answer_fn"](reply, **kwargs)
        trace.extend(_specialist_trace_steps(last_key, result, reply))
        return {
            "reasoning_trace": trace,
            "answer": result["answer"],
            "specialist": last_domain["display_name"],
            "confidence": FOLLOWUP_CONFIDENCE,
            "confidence_detail": _confidence_detail(
                FOLLOWUP_CONFIDENCE,
                note="Follow-up — continued with the previous specialist"),
            "sources": result.get("sources", []),
            "route_reason": reason,
            "candidates": [],
            "multi_domains": [],
            "llm_confidence": None,
            "top_sim": None,
            "faculty_card": result.get("faculty_card"),
            "faculty_matches": result.get("faculty_matches", []),
            "last_specialist": last_key,
            # Keep the ANCHOR question across a follow-up chain so "and
            # after that?" still stitches against the original referent.
            "last_question": last_q or question,
            "ayebot_session_id": result.get("ayebot_session_id"),
        }

    # FAN-OUT follow-ups: a fan-out has no single last_specialist, so the
    # follow-up path above cannot fire. When the previous turn was a
    # fan-out and this message is continuation-shaped, compose the
    # previous question in and re-run NORMAL classification — the
    # composed text carries the referent ("B.Tech AI"), so whichever
    # domain wins retrieves the specific answer instead of a generic one.
    route_question = question
    reason_suffix = ""
    last_q = (context.get("last_question") or "").strip()
    if not followup_kind and last_q:
        if context.get("last_domains") and _fanout_followup(question):
            route_question = (f"Earlier the user asked: '{last_q}'. "
                              f"Follow-up question: '{question}'. "
                              f"Answer the follow-up using that context.")
            reason_suffix = (" [fan-out follow-up: composed with previous "
                             "question]")
        else:
            # Fast detectors missed; let the LLM resolver decide. A
            # non-follow-up (or any resolver failure) falls through to
            # fresh classification of the original message.
            resolved = _resolve_followup_llm(question, last_q)
            if (resolved and resolved["is_followup"]
                    and resolved["standalone_question"]):
                route_question = resolved["standalone_question"]
                reason_suffix = (" [LLM follow-up resolver rewrote: "
                                 f"{route_question!r}]")
    if route_question != question:
        trace.append(_trace_step(
            "Resolve follow-up",
            "Carried the previous turn's referent into a standalone "
            "question before routing",
            {"original_message": question,
             "routed_question": route_question}))

    if _leadership_query(route_question):
        # Deterministic route: leadership/office-bearer questions go to
        # academics (where the leadership bios live). Takes precedence
        # over the bare-name clarify — "who is the dean of SCSET?" is a
        # role question, not an ambiguous person name.
        routing = {
            "domain": "academics",
            "candidates": ["academics"],
            "multi_domains": [],
            "confidence": LEADERSHIP_ROUTE_CONF,
            "reason": ("leadership/authority query — university "
                       "leadership and office-bearer data lives in "
                       "academics" + reason_suffix),
        }
        llm_conf, conf, top_sim = None, LEADERSHIP_ROUTE_CONF, None
        sim_ranked, fuse_detail = None, None  # deterministic: no fusion
        trace.append(_trace_step(
            "Deterministic rule: leadership",
            "Question names a university leadership role — routed to "
            "Academics & Policies (where the leadership bios live), "
            "pre-empting the LLM classifier and the bare-name clarify",
            {"matched_role":
                 _LEADERSHIP_ROLE_RE.search(route_question).group(0),
             "domain": "academics", "confidence": LEADERSHIP_ROUTE_CONF}))
    elif _bare_name_query(question):
        # Deterministic clarify: a bare name could be a professor OR a
        # placed student; the clarify band offers both as chips.
        # Checked against the ORIGINAL message, not the resolver rewrite:
        # the rewrite re-shapes any follow-up into "tell me about X ..."
        # with program names the registry vocabulary lacks, which made
        # this rule misfire on e.g. "tell me about the refund policy"
        # asked after a fee question. The leadership rule above stays on
        # route_question because it keys on role WORDS, not shape.
        routing = {
            "domain": "faculty",      # placeholder so the clarify band fires
            "candidates": ["faculty", "careers"],
            "multi_domains": [],
            "confidence": BARE_NAME_CLARIFY_CONF,
            "reason": ("bare person-name query — could be a professor "
                       "(faculty) or a placed student (careers)"),
        }
        llm_conf, conf, top_sim = None, BARE_NAME_CLARIFY_CONF, None
        sim_ranked, fuse_detail = None, None  # deterministic: no fusion
        trace.append(_trace_step(
            "Deterministic rule: bare name",
            "A bare person name with no professor or placement signal — "
            "genuinely ambiguous, so forced into the clarify band",
            {"candidates": ["faculty", "careers"],
             "confidence": BARE_NAME_CLARIFY_CONF}))
    else:
        routing = classify(route_question)
        llm_conf = routing["confidence"]
        trace.append(_trace_step(
            "Classify domain (LLM)",
            f"GPT-4.1-mini router → {routing['domain']} "
            f"(confidence {llm_conf:.2f})",
            {"domain": routing["domain"], "llm_confidence": llm_conf,
             "candidates": routing["candidates"],
             "multi_domains": routing["multi_domains"],
             "router_reason": routing["reason"]}))
        conf, top_sim, fuse_note, sim_ranked, fuse_detail = _fuse(
            route_question, routing)
        if sim_ranked:
            trace.append(_trace_step(
                "Meaning-match (embeddings)",
                "Cosine similarity of the question against each domain's "
                f"profile — top match: {sim_ranked[0][0]}",
                {k: round(v, 3) for k, v in sim_ranked}))
        elif get_domain(routing["domain"]):
            trace.append(_trace_step(
                "Meaning-match (embeddings)",
                "Embedding signal unavailable — fell back to the LLM "
                "confidence alone"))
        if fuse_detail and get_domain(routing["domain"]):
            trace.append(_trace_step(
                "Fuse confidence",
                f"{FUSE_LLM_WEIGHT:g}·LLM + {FUSE_SIM_WEIGHT:g}·"
                f"meaning-match, then agreement check → "
                f"{'signals agree' if fuse_detail['agreement'] == 'agree' else 'DISAGREEMENT penalty applied' if fuse_detail['agreement'] == 'disagree' else 'no fusion'}",
                {"llm_confidence": fuse_detail["llm"],
                 "embedding_similarity_normalized":
                     (round(fuse_detail["sim_norm"], 3)
                      if fuse_detail["sim_norm"] is not None else None),
                 "weights": {"llm": FUSE_LLM_WEIGHT,
                             "embedding": FUSE_SIM_WEIGHT},
                 "agreement": fuse_detail["agreement"],
                 "disagreement_penalty": (DISAGREEMENT_PENALTY
                                          if fuse_detail["agreement"]
                                          == "disagree" else None),
                 "fused_confidence": round(conf, 3)}))
        # Live learning: a genuinely similar user-confirmed example can
        # reinforce, add a candidate, or (near-duplicates only) override.
        # Appends an HONEST "Learned from feedback" trace step either way.
        conf = _apply_feedback_learning(route_question, routing, conf,
                                        fuse_detail, trace)
        if fuse_note:
            routing["reason"] += f" [{fuse_note}]"
        if reason_suffix:
            routing["reason"] += reason_suffix
    domain = get_active_domain(routing["domain"])

    candidates = routing["candidates"]
    multi = routing["multi_domains"]

    # FAN-OUT: the question needs several domains. Each specialist gets the
    # ORIGINAL question (their domain-scoped retrieval naturally answers
    # their part; router-generated sub-questions were skipped as needless
    # contract complexity). Calls run sequentially, then one grounded merge.
    if len(multi) >= 2 and conf >= ROUTE_THRESHOLD:
        trace.append(_trace_step(
            "Decide band",
            f"Question needs {len(multi)} domains and fused "
            f"{conf:.2f} ≥ {ROUTE_THRESHOLD:.2f} → FAN-OUT to "
            + " + ".join(get_domain(k)["display_name"] for k in multi),
            {"band": "fanout", "domains": multi,
             "fused_confidence": round(conf, 3),
             "route_threshold": ROUTE_THRESHOLD}))
        parts, sources = [], []
        faculty_card, faculty_matches, fan_session = None, [], None
        for key in multi:
            d = get_domain(key)
            result = d["answer_fn"](route_question)
            trace.extend(_specialist_trace_steps(key, result,
                                                 route_question))
            # Each specialist numbers its own sources [1..k]; shift this
            # part's inline markers and source map past the sources already
            # accumulated so numbers stay unique across the merged answer.
            part_sources = citations.normalize(result.get("sources", []))
            offset = len(sources)
            parts.append((d["display_name"],
                          citations.shift_markers(result["answer"], offset)))
            sources.extend(citations.shift_sources(part_sources, offset))
            # A faculty branch carries its card/matches through the merge.
            faculty_card = faculty_card or result.get("faculty_card")
            faculty_matches = faculty_matches or result.get(
                "faculty_matches", [])
            fan_session = fan_session or result.get("ayebot_session_id")
        names = [get_domain(k)["display_name"] for k in multi]
        merged = _merge_answers(route_question, parts)
        trace.append(_trace_step(
            "Merge",
            "Combined the specialist answers into one grounded response "
            "(facts and citation numbers preserved)",
            {"parts": names, "total_sources": len(sources)}))
        return {
            "reasoning_trace": trace,
            "answer": merged,
            "specialist": "Multi: " + " + ".join(names),
            "confidence": conf,
            "confidence_detail": _confidence_detail(
                conf, **(fuse_detail and {
                    "llm_conf": fuse_detail["llm"],
                    "sim_norm": fuse_detail["sim_norm"],
                    "agreement": fuse_detail["agreement"]} or {}),
                note=_fused_note(
                    fuse_detail and fuse_detail["agreement"], "route")),
            # Already globally renumbered; duplicates are kept so every
            # inline [n] resolves (two chunks of one doc = two entries).
            "sources": sources,
            "route_reason": routing["reason"],
            "candidates": [],
            "multi_domains": multi,
            "llm_confidence": llm_conf,
            "top_sim": top_sim,
            "faculty_card": faculty_card,
            "faculty_matches": faculty_matches,
            "last_specialist": None,   # merged answer: no single referent
            # A fan-out still anchors follow-ups: the question plus the
            # set of domains that answered it.
            "last_question": question,
            "last_domains": multi,
            "ayebot_session_id": fan_session,
        }

    if domain and conf >= ROUTE_THRESHOLD:
        trace.append(_trace_step(
            "Decide band",
            f"Fused {conf:.2f} ≥ {ROUTE_THRESHOLD:.2f} → ROUTE to "
            f"{domain['display_name']}",
            {"band": "route", "domain": routing["domain"],
             "fused_confidence": round(conf, 3),
             "route_threshold": ROUTE_THRESHOLD}))
        result = domain["answer_fn"](route_question)
        trace.extend(_specialist_trace_steps(routing["domain"], result,
                                             route_question))
        return {
            "reasoning_trace": trace,
            "answer": result["answer"],
            "specialist": domain["display_name"],
            "confidence": conf,
            "confidence_detail": _confidence_detail(
                conf, **(fuse_detail and {
                    "llm_conf": fuse_detail["llm"],
                    "sim_norm": fuse_detail["sim_norm"],
                    "agreement": fuse_detail["agreement"]} or {}),
                note=("Deterministic rule — leadership/role query"
                      if fuse_detail is None else
                      _fused_note(fuse_detail["agreement"], "route"))),
            "sources": result.get("sources", []),
            "route_reason": routing["reason"],
            "candidates": candidates,
            "multi_domains": multi,
            "llm_confidence": llm_conf,
            "top_sim": top_sim,
            # Faculty extras: present for the Ayebot specialist, None/[]
            # for the three RAG specialists.
            "faculty_card": result.get("faculty_card"),
            "faculty_matches": result.get("faculty_matches", []),
            "last_specialist": routing["domain"],
            # Round-tripped so the NEXT turn can stitch a stateless-RAG
            # follow-up against this question.
            "last_question": question,
            "ayebot_session_id": result.get("ayebot_session_id"),
        }

    if domain and conf >= CLARIFY_THRESHOLD:
        # Cross-domain enrichment: offer the embedding's dissenting or
        # tied domain as a second chip (clarify band only).
        candidates = _enrich_clarify_candidates(routing, candidates,
                                                sim_ranked)
        cand_domains = [get_domain(c) for c in candidates] or [domain]
        names = [d["display_name"] for d in cand_domains if d]
        # Popout detail: with 2+ chips the two signals read the question
        # differently (hard disagreement or an embedding near-tie) — that
        # IS the disagreement we surface. One chip = just low confidence.
        if fuse_detail is None:
            clarify_agreement = None
            clarify_note = "Ambiguous name — asked which kind of person"
        elif len(candidates) > 1:
            clarify_agreement = "disagree"
            clarify_note = "Signals disagreed — clarified instead of guessing"
        else:
            clarify_agreement = fuse_detail["agreement"]
            clarify_note = "Low confidence — asked before guessing"
        if len(names) > 1:
            listed = ", ".join(names[:-1]) + f", or {names[-1]}"
            prompt_line = f"Do you mean {listed}, or something else?"
        else:
            prompt_line = (f"Do you mean {names[0]}, or something else? "
                           f"For example: \"{(cand_domains[0] or domain)['examples'][0]}\"")
        trace.append(_trace_step(
            "Decide band",
            f"{CLARIFY_THRESHOLD:.2f} ≤ fused {conf:.2f} < "
            f"{ROUTE_THRESHOLD:.2f} → CLARIFY instead of guessing — "
            f"offered: {', '.join(names)}",
            {"band": "clarify", "candidates": candidates,
             "fused_confidence": round(conf, 3),
             "clarify_threshold": CLARIFY_THRESHOLD,
             "route_threshold": ROUTE_THRESHOLD,
             "why": clarify_note}))
        return {
            "reasoning_trace": trace,
            "answer": ("I want to make sure I point you to the right "
                       f"place. {prompt_line}"),
            "specialist": "Clarify",
            "confidence": conf,
            "confidence_detail": _confidence_detail(
                conf,
                llm_conf=fuse_detail["llm"] if fuse_detail else None,
                sim_norm=fuse_detail["sim_norm"] if fuse_detail else None,
                agreement=clarify_agreement,
                note=clarify_note),
            "sources": [],
            "route_reason": routing["reason"],
            "candidates": candidates,
            "multi_domains": multi,
            "llm_confidence": llm_conf,
            "top_sim": top_sim,
            "faculty_card": None,
            "faculty_matches": [],
            "last_specialist": None,
            "ayebot_session_id": None,
            # Round-tripped via /ask `context` so the NEXT message can
            # answer this clarify by just naming a candidate domain.
            "pending_clarify": {
                "original_question": question,
                "candidates": [d["key"] for d in cand_domains if d],
            },
        }

    trace.append(_trace_step(
        "Decide band",
        (f"Fused {conf:.2f} < {CLARIFY_THRESHOLD:.2f}"
         if domain else "No campus domain matched")
        + " → GENERAL fallback (listed what Revibe covers)",
        {"band": "general", "domain": routing["domain"] or None,
         "fused_confidence": round(conf, 3),
         "clarify_threshold": CLARIFY_THRESHOLD}))
    return {
        "reasoning_trace": trace,
        "answer": (
            "I'm not sure that falls within what I can help with. Revibe "
            "covers these areas for Bennett University:\n"
            f"{_domain_overview()}\n"
            "Could you rephrase your question around one of these?"
        ),
        "specialist": "General",
        "confidence": conf,
        "confidence_detail": _confidence_detail(
            conf, **(fuse_detail and {
                "llm_conf": fuse_detail["llm"],
                "sim_norm": fuse_detail["sim_norm"],
                "agreement": fuse_detail["agreement"]} or {}),
            note="Out of scope — no campus domain matched"),
        "sources": [],
        "route_reason": routing["reason"],
        "candidates": candidates,
        "multi_domains": multi,
        "llm_confidence": llm_conf,
        "top_sim": top_sim,
        "faculty_card": None,
        "faculty_matches": [],
        "last_specialist": None,
        "ayebot_session_id": None,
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
                for s in citations.normalize(result["sources"]):
                    print(f"  [{s['n']}] {s['title']} — {s['url']}")
        except Exception as exc:
            print(f"\n[error] {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
