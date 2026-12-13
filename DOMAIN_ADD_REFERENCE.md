# Domain Add-Form Reference (demo cheat sheet)

> **Note:** the 4 built-ins (admission, careers, academics, faculty) pre-fill automatically
> via the **restore chip** in the Add domain form after removal — you never retype them.
> Only **ecell** is typed fresh (it's a custom domain, not in the restore catalog).
> No secrets appear below or in the form: index credentials stay in server settings.

---

## admission — restore chip pre-fills (typed values must match exactly if entered manually)

- Domain type: **RAG domain (search index)**
- Display name: `Admissions & Fees`
- Key: `admission`
- Description:
  > Admissions process, eligibility and selection criteria, applications, lateral entry and migration, and ALL fee AMOUNTS: tuition fee structure, hostel fees, transport fees, refund amounts. Any question about how much a program or service costs belongs here.
- Example questions:
  - What is the B.Tech AI fee?
  - How do I apply for BBA at Bennett?
  - How much is the hostel fee?
  - What are the eligibility criteria for lateral entry?
- Index name: `admission-index`

## careers — restore chip pre-fills

- Domain type: **RAG domain (search index)**
- Display name: `Placements & Careers`
- Key: `careers`
- Description:
  > Placements and placement statistics, salary packages/CTC, recruiters and companies, internships and internship opportunities, career counselling, and the Bennett finishing school. Also questions about specific placed students BY NAME and their achievements: 'who is <person>' or 'tell me about <person>' queries where the person is (or may be) a student — their placement company, package, or spotlight story. A bare person-name question about a student belongs here.
- Example questions:
  - What is the highest placement package?
  - Which companies recruit at Bennett?
  - Who is Priya Sharma and where was she placed?
  - Tell me about Rahul Verma's placement package
- Index name: `careers-index`

## academics — restore chip pre-fills

- Domain type: **RAG domain (search index)**
- Display name: `Academics & Policies`
- Key: `academics`
- Description:
  > Academic calendar and semester dates, exam schedules and exam rules, attendance requirements, CGPA and grading, scholarship ELIGIBILITY and CRITERIA (which scholarships exist, who qualifies, CGPA needed to keep one - NOT fee amounts), university policies and ordinances: anti-ragging, discipline and conduct, hostel standing orders, unfair means, internship policy rules. Also UNIVERSITY LEADERSHIP and office bearers - who holds which role or designation: the chancellor, vice chancellor, pro chancellor, registrar, deans of schools, heads of departments, provost, CFO, COO, controller of examinations, vice presidents, and their profiles and backgrounds.
- Example questions:
  - What is the minimum attendance for exams?
  - When does the Fall semester start?
  - What CGPA do I need to keep my scholarship?
  - What happens if I'm caught using unfair means?
  - Who is the dean of SCSET?
  - Who is the vice chancellor of Bennett?
- Index name: `academics-index`
  (restored agent runs at its original top_k = 8 automatically)

## faculty — restore chip pre-fills

- Domain type: **Legacy adapter (endpoint)**
- Display name: `Faculty Lookup`
- Key: `faculty`
- Description:
  > PROFESSORS and faculty members: who teaches a course, a professor's research areas / papers / expertise, a professor's cabin or office location, which department/school a faculty member belongs to, 'who is Dr. <name>' or 'who is Prof. <name>' (a name WITH an academic title is faculty), 'which professors work on <topic>', and how to contact or find a professor. NOT admissions, NOT placements (a bare student name asked about a placement/package is careers, not faculty), NOT academic policies.
- Example questions:
  - Where does Dr. Mandeep Mittal sit?
  - Which professors research machine learning?
  - Who teaches data structures?
  - What is Dr. Prashant Gupta's research area?
- Endpoint URL: `https://api.ayebot.in/api/chat`
- Protocol: `ayebot-sse` (Ayebot-style SSE stream)

## ecell — typed fresh (custom domain; no restore chip)

- Domain type: **RAG domain (search index)**
- Display name: `E-Cell & Innovation Centre`
- Key: `ecell`
- Description:
  > Bennett's Centre for Innovation & Entrepreneurship (CIE, set up with Babson College), startup incubation and the startup ecosystem: the incubated STARTUP PORTFOLIO (startup names, founders, sectors like fintech/ed-tech/clean-tech and what each startup does), startup MENTORS (technical and business mentors and their areas of expertise IN A MENTORING/STARTUP context), SPARK the student E-cell and its events (E-Summit, entrepreneur talks, startup visits, Startup Mahakumbh), and how students get entrepreneurship support: ideation, team formation, market analysis, prototyping, incubation. NOT placements or salary packages (careers), NOT 'who teaches course X' (faculty).
- Example questions:
  - What startups have come out of Bennett's incubator?
  - Who are the mentors at the Innovation Centre?
  - What is Spark E-cell and what events does it run?
  - How does Bennett support students who want to start a startup?
  - What does the startup Savart do?
- Index name: `ecell-index`

---

**Demo question suggestions:** admission → "What is the B.Tech CSE fee?" · careers → "What is
the highest placement package?" · academics → "What is the minimum attendance for exams?" ·
faculty → "Where does Dr. Mandeep Mittal sit?" · ecell → "What does the startup Savart do?"
(gives a specific cited answer; the generic "what startups came from the incubator" gets an
honest "sources don't name them" reply).
