#!/usr/bin/env python3
"""
STANDALONE routing descriptor for the E-Cell / Innovation Centre domain.

NOT CONNECTED: nothing imports this file yet. The ecell-index (47 chunks from
the 4 innovation-centre pages, built by ingest_ecell.py) sits ready; to go
live later, build an ecell agent (clone careers_agent.py pointing at
INDEX_NAME below), set "answer_fn" here, and append ECELL_DOMAIN to
domains.DOMAINS. Until then the orchestrator is untouched.

Boundary notes (same spirit as domains.py):
- Mentors here are faculty acting as STARTUP MENTORS; "who is Dr. <name>"
  with no startup/mentoring context stays with the faculty domain.
- Placements, packages and recruiters stay with careers; this domain is
  startups, incubation and entrepreneurship.
"""

INDEX_NAME = "ecell-index"
CONTAINER = "ecell"

ECELL_DOMAIN = {
    "key": "ecell",
    "display_name": "E-Cell & Innovation Centre",
    "description": (
        "Bennett's Centre for Innovation & Entrepreneurship (CIE, set up "
        "with Babson College), startup incubation and the startup "
        "ecosystem: the incubated STARTUP PORTFOLIO (startup names, "
        "founders, sectors like fintech/ed-tech/clean-tech and what each "
        "startup does), startup MENTORS (technical and business mentors "
        "and their areas of expertise IN A MENTORING/STARTUP context), "
        "SPARK the student E-cell and its events (E-Summit, entrepreneur "
        "talks, startup visits, Startup Mahakumbh), and how students get "
        "entrepreneurship support: ideation, team formation, market "
        "analysis, prototyping, incubation. NOT placements or salary "
        "packages (careers), NOT 'who teaches course X' (faculty)."
    ),
    "examples": [
        "What startups have come out of Bennett's incubator?",
        "Who are the mentors at the Innovation Centre?",
        "What is Spark E-cell and what events does it run?",
        "How does Bennett support students who want to start a startup?",
        "What does the startup Savart do?",
    ],
    # Set when the domain goes live, e.g.: ecell_agent.answer_question
    "answer_fn": None,
}
