"""MCP server with the assistant's three tools. assistant.py starts it over stdio.

The tools only read data: they search the regulations index and look up student and
course records. Unknown ids or course codes get a clear message instead of an error.
"""

import json
import logging
import re

from langchain_core.vectorstores import InMemoryVectorStore
from mcp.server.fastmcp import FastMCP

import config
from embeddings import get_embeddings

mcp = FastMCP("harbor")
logging.getLogger("mcp").setLevel(logging.WARNING)  # keep request logs out of the chat window

DAY_NAMES = {"M": "Monday", "T": "Tuesday", "W": "Wednesday", "R": "Thursday", "F": "Friday"}

# ---------------------------------------------------------------- data, loaded once at start

STUDENTS = {s["student_id"]: s for s in json.loads(config.STUDENTS_FILE.read_text(encoding="utf-8"))["students"]}
_courses = json.loads(config.COURSES_FILE.read_text(encoding="utf-8"))
TERM = _courses["term"]
COURSES = {c["code"]: c for c in _courses["courses"]}

try:
    STORE = InMemoryVectorStore.load(str(config.VECTOR_STORE_FILE), get_embeddings())
except FileNotFoundError:
    STORE = None


# ---------------------------------------------------------------- helpers

def _student_id(raw: str) -> str:
    """'s1003', 'S 1003', '1003' -> 'S-1003'."""
    digits = re.sub(r"\D", "", raw or "")
    return f"S-{digits}" if digits else (raw or "").strip().upper()


def _course_code(raw: str) -> str:
    """'cs 301', 'CS-301' -> 'CS301'."""
    return re.sub(r"[\s\-_]", "", raw or "").upper()


def _days(code: str) -> str:
    return ", ".join(DAY_NAMES.get(c, c) for c in code)


STOPWORDS = {"the", "and", "for", "can", "what", "how", "does", "with", "that", "this", "are", "from",
             "into", "about", "many", "much", "when", "which", "will", "have", "get", "you", "your"}
CODE_RE = re.compile(r"\b([A-Za-z]{2,5})\s?-?(\d{3})\b")


def _codes(text: str) -> set[str]:
    return {(a + b).upper() for a, b in CODE_RE.findall(text)}


def _words(text: str) -> set[str]:
    """Lower-case words without stopwords, with a plural "s" removed (prerequisites -> prerequisite)."""
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words if w not in STOPWORDS}


def _hybrid_search(query: str, k: int):
    """Embedding similarity plus a bonus for query words and course codes found in the passage.
    The embedding model alone ranks passages with the right course code poorly."""
    scored = STORE.similarity_search_with_score(query, k=len(STORE.store))
    q_words, q_codes = _words(query), _codes(query)
    ranked = []
    for doc, sim in scored:
        text = doc.page_content
        score = sim
        if q_words:
            score += config.KEYWORD_WEIGHT * len(q_words & _words(text)) / len(q_words)
        if q_codes:
            score += config.CODE_WEIGHT * len(q_codes & _codes(text)) / len(q_codes)
        ranked.append((score, doc))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:k]]


# ---------------------------------------------------------------- tools

@mcp.tool()
def search_regulations(query: str) -> str:
    """Search Harbor University's rules: the Academic Regulations, the Registration
    Handbook (deadlines, add/drop, waitlists, holds, refunds) and the Course Catalogue
    (prerequisites, restrictions, class standing). Use it for any question about a rule.
    Returns the most relevant passages, each headed by its document and page to cite."""
    if STORE is None:
        return "The regulations index is missing. Run `uv run python index.py` first."
    if config.HYBRID_SEARCH:
        docs = _hybrid_search(query, config.SEARCH_K)
    else:
        docs = STORE.similarity_search(query, k=config.SEARCH_K)
    if not docs:
        return "No passages found."
    return "\n\n".join(
        f"[Source: {d.metadata['document']}, page {d.metadata['page']}]\n{d.page_content.strip()}" for d in docs
    )


@mcp.tool()
def get_student_record(student_id: str) -> str:
    """Get one student's record, e.g. student_id "S-1003". Returns the program, completed
    courses with term and grade, this term's sections with meeting times, current and
    earned credits, cumulative GPA and holds."""
    sid = _student_id(student_id)
    s = STUDENTS.get(sid)
    if s is None:
        return f"No student with id '{student_id}'. Known ids look like S-1001."
    lines = [
        f"Student {s['student_id']}: {s['name']}",
        f"Program (major): {s['program']}",
        f"Cumulative GPA: {s['cumulative_gpa']}",
        f"Earned credits: {s['earned_credits']}",
        f"Holds: {'none' if not s['holds'] else ''}",
    ]
    for h in s["holds"]:
        lines.append(f"  - {h.get('type', 'unknown')} hold placed {h.get('placed', '?')}: {h.get('note', '')}")
    lines.append(f"Registered this term ({s['current_term']}), in progress and NOT completed: "
                 f"{s['current_credits']} credits")
    for e in s["current_enrollment"]:
        lines.append(f"  - {e['course']} section {e['section']} ({e['title']}), {e['credits']} credits, meets {e['meeting']}")
    lines.append("Completed courses with final grades (course, credits, term, grade):")
    for c in s["completed_courses"]:
        lines.append(f"  - {c['course']} {c['title']}, {c['credits']} credits, {c['term']}, grade {c['grade']}")
    return "\n".join(lines)


@mcp.tool()
def get_course_sections(course_code: str) -> str:
    """Get every section of a course this term, e.g. course_code "CS301". Returns meeting
    days and times, instructor, capacity, free seats and waitlist for each section.
    Prerequisites and restrictions are not here; search the regulations for those."""
    code = _course_code(course_code)
    c = COURSES.get(code)
    if c is None:
        return f"Course '{course_code}' is not on the {TERM} schedule. Courses offered: {', '.join(COURSES)}."
    lines = [f"{c['code']} {c['title']}, {c['credits']} credits, {TERM}"]
    for s in c["sections"]:
        full = "FULL" if s["free_seats"] <= 0 else f"{s['free_seats']} free seats"
        wl_full = " (waitlist full)" if s["waitlisted"] >= s["waitlist_capacity"] else ""
        lines.append(
            f"  - Section {s['section']}: {s['days']} ({_days(s['days'])}) {s['start']}-{s['end']}, "
            f"{s['room']}, {s['instructor']}; capacity {s['capacity']}, enrolled {s['enrolled']}, {full}; "
            f"waitlist {s['waitlisted']} of {s['waitlist_capacity']}{wl_full}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")