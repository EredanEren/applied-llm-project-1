"""MCP server that provides the assistant's three tools.

The assistant starts this server itself, over stdio, and loads the tools through
an MCP client; it contains no tool code itself. You don't run this file yourself.

Tools (all read-only; no tool may register a student or change a record):
- search_regulations(query): search the vector store built by index.py and
  return the most relevant passages, each with its document and page.
  Load the store (InMemoryVectorStore.load) once, when the server starts, not
  on every search.
- get_student_record(student_id): the student's whole record from
  data/students.json: program, completed courses with grades, current
  enrollment with each section's meeting times, current and earned credits,
  cumulative GPA and holds.
- get_course_sections(course_code): every section of the course this term,
  from data/courses.json: meeting days and times, capacity, enrolled, free
  seats, waitlisted and waitlist capacity.

The model reads each tool's docstring to decide when to call it, so say there
what the tool returns.

Each tool should handle bad input (an unknown student id or course code) by
returning a clear message, not by crashing.
"""

import config  # noqa: F401  (model names and paths)

raise NotImplementedError("mcp_server.py: define and run the MCP server")
