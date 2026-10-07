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
import ayebot_adapter
import careers_agent
import domain_state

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
            "school. Also questions about specific placed students BY NAME "
            "and their achievements: 'who is <person>' or 'tell me about "
            "<person>' queries where the person is (or may be) a student — "
            "their placement company, package, or spotlight story. A bare "
            "person-name question about a student belongs here."
        ),
        # The two name examples use ILLUSTRATIVE generic names (not real
        # students) so name-shaped queries embed close to this profile.
        "examples": [
            "What is the highest placement package?",
            "Which companies recruit at Bennett?",
            "Who is Priya Sharma and where was she placed?",
            "Tell me about Rahul Verma's placement package",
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
            "qualifies, CGPA needed to keep one - NOT fee amounts), "
            "university policies and ordinances: anti-ragging, discipline "
            "and conduct, hostel standing orders, unfair means, internship "
            "policy rules. Also UNIVERSITY LEADERSHIP and office bearers - "
            "who holds which role or designation: the chancellor, vice "
            "chancellor, pro chancellor, registrar, deans of schools, "
            "heads of departments, provost, CFO, COO, controller of "
            "examinations, vice presidents, and their profiles and "
            "backgrounds."
        ),
        "examples": [
            "What is the minimum attendance for exams?",
            "When does the Fall semester start?",
            "What CGPA do I need to keep my scholarship?",
            "What happens if I'm caught using unfair means?",
            "Who is the dean of SCSET?",
            "Who is the vice chancellor of Bennett?",
        ],
        "answer_fn": academics_agent.answer_question,
    },
    {
        "key": "faculty",
        "display_name": "Faculty Lookup",
        "description": (
            "PROFESSORS and faculty members: who teaches a course, a "
            "professor's research areas / papers / expertise, a professor's "
            "cabin or office location, which department/school a faculty "
            "member belongs to, 'who is Dr. <name>' or 'who is Prof. "
            "<name>' (a name WITH an academic title is faculty), 'which "
            "professors work on <topic>', and how to contact or find a "
            "professor. NOT admissions, NOT placements (a bare student "
            "name asked about a placement/package is careers, not "
            "faculty), NOT academic policies."
        ),
        "examples": [
            "Where does Dr. Mandeep Mittal sit?",
            "Which professors research machine learning?",
            "Who teaches data structures?",
            "What is Dr. Prashant Gupta's research area?",
        ],
        "answer_fn": ayebot_adapter.answer_question,
    },
]


def get_domain(key: str):
    """Return the descriptor for a key, or None."""
    return next((d for d in DOMAINS if d["key"] == key), None)


# ---- enabled-flag view (additive) ---------------------------------------- #
# The registry above is the full catalogue; these helpers are the LIVE view
# routing uses. domain_state reads its JSON per call, so connecting or
# disconnecting a domain takes effect on the next query — no restart.

def active_domains() -> list:
    """The registry filtered to currently-enabled domains."""
    return [d for d in DOMAINS if domain_state.is_enabled(d["key"])]


def get_active_domain(key: str):
    """Like get_domain(), but None for a DISABLED domain too — so every
    routing read point treats a disconnected domain as nonexistent."""
    d = get_domain(key)
    return d if d and domain_state.is_enabled(key) else None
