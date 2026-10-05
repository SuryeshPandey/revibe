#!/usr/bin/env python3
"""
Domain registry for the Revibe orchestrator.

Each descriptor tells the router what a specialist covers (description +
examples are what routing keys off) and how to call it (answer_fn).

Deliberate boundary to preserve: fee AMOUNTS (how much something costs)
belong to admission; scholarship CRITERIA/policy and CGPA rules belong to
academics.
"""

import academics_agent
import admission_agent
import careers_agent

DOMAINS = [
    {
        "key": "admission",
        "display_name": "Admissions & Fees",
        "description": (
            "Admissions process, eligibility and selection criteria, "
            "applications, lateral entry and migration, and ALL fee AMOUNTS: "
            "tuition fee structure, hostel fees, transport fees, refund "
            "amounts. Any question about how much a program or service "
            "costs belongs here."
        ),
        "examples": [
            "What is the B.Tech AI fee?",
            "How do I apply for BBA at Bennett?",
            "How much is the hostel fee?",
            "What are the eligibility criteria for lateral entry?",
        ],
        "answer_fn": admission_agent.answer_question,
    },
    {
        "key": "careers",
        "display_name": "Placements & Careers",
        "description": (
            "Placements and placement statistics, salary packages/CTC, "
            "recruiters and companies, internships and internship "
            "opportunities, career counselling, and the Bennett finishing "
            "school."
        ),
        "examples": [
            "What is the highest placement package?",
            "Which companies recruit at Bennett?",
            "How does the finishing school prepare students?",
            "What were the placement stats for MBA?",
        ],
        "answer_fn": careers_agent.answer_question,
    },
    {
        "key": "academics",
        "display_name": "Academics & Policies",
        "description": (
            "Academic calendar and semester dates, exam schedules and exam "
            "rules, attendance requirements, CGPA and grading, scholarship "
            "ELIGIBILITY and CRITERIA (which scholarships exist, who "
            "qualifies, CGPA needed to keep one - NOT fee amounts), and "
            "university policies and ordinances: anti-ragging, discipline "
            "and conduct, hostel standing orders, unfair means, internship "
            "policy rules."
        ),
        "examples": [
            "What is the minimum attendance for exams?",
            "When does the Fall semester start?",
            "What CGPA do I need to keep my scholarship?",
            "What happens if I'm caught using unfair means?",
        ],
        "answer_fn": academics_agent.answer_question,
    },
]


def get_domain(key: str):
    """Return the descriptor for a key, or None."""
    return next((d for d in DOMAINS if d["key"] == key), None)
