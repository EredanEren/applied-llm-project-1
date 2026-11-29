# Harbor University registration assistant

**Demo video:** https://youtu.be/cwJrpdzwC3o

A local registration assistant for the fictional Harbor University. It answers students'
registration questions from the regulation PDFs (rules) and the student and course records
(facts), and gives its reasons and sources. Everything runs on Ollama (`llama3.2:3b` for chat,
`nomic-embed-text` for embeddings), and the assistant only reads data.

## Setup

```
ollama pull llama3.2:3b
ollama pull nomic-embed-text
uv sync
uv run python check_setup.py
```

## Run

**1. Index the documents** (once; running it again rebuilds the index):
```
uv run python index.py
```
Reads the PDFs in `data/regulations/`, splits each page into passages (800 characters,
150 overlap), embeds them and saves `vectorstore.json`. Every passage keeps its document
name and the page number from the "Page n of N" footer.

**2. Chat mode** (one student; remembers earlier turns and streams the replies):
```
uv run python chat.py
```
A progress line is printed before each tool call. Type `quit` to end the session and see
its input and output tokens.

**3. Batch mode:**
```
uv run python batch.py data/questions.csv
uv run python score.py
```
Writes `answers.jsonl` and prints the total tool calls, tokens and the cost estimate at the
commercial prices in `prices.json`. It also writes `answers_trace.jsonl` (git-ignored) with
every message of every question, which I used for the failure analysis.

## Design

| File | Role |
|---|---|
| `config.py` | Model names, paths, model settings, retrieval settings, today's date and term |
| `embeddings.py` | `nomic-embed-text` with its `search_document:` / `search_query:` prefixes, shared by indexing and search |
| `index.py` | PDFs -> passages -> `InMemoryVectorStore`, saved with `dump()` |
| `mcp_server.py` | FastMCP server with the three read-only tools; loads the vector store once at start |
| `assistant.py` | System prompt, one MCP session over stdio, the tool loop and the verification step |
| `chat.py`, `batch.py` | Input and output only; both use the same `Assistant` |

**Tools** (all in `mcp_server.py`, all read-only):
- `search_regulations(query)`: the 4 best passages, each headed `[Source: <document>, page <n>]`.
  The score is the embedding similarity plus a bonus for query words and course codes found in
  the passage (hybrid search), because the embedding model alone ranked the right catalogue
  entry for a course code (e.g. CS301) too low.
- `get_student_record(student_id)`: program, completed courses with grades, this term's
  sections (marked as in progress), credits, GPA and holds.
- `get_course_sections(course_code)`: each section's days and times, room, instructor,
  capacity, free seats and waitlist.

**Tool loop** (`Assistant.ask`): the messages are the system prompt, the earlier turns and the
question. The model is called with the tools bound and its reply is added to the messages. A
reply without tool calls is the answer. If the model still asks for tools on call `MAX_ROUNDS`,
the loop stops and says so. Otherwise every tool call of the reply is run through the MCP client
(`await tool.ainvoke(call)`), the `ToolMessage` results are added, and the model is called again.
Token usage is summed over all calls of a question. If the model writes a tool call as JSON text
instead of calling the tool, the loop turns it into a real call.
It also repairs a common argument mistake: the model often reuses `query` for the other tools
(e.g. `get_student_record({"query": "S-1003"})`), so when a tool takes one argument and gets it
under another name, the value is passed under the right name. A call repeated with the same
arguments in one question is not run again.

**Planned first calls:** when the question (or, in chat, an earlier turn) names a student id, the code makes the first round of tool calls itself instead of the model: the student's record always; for each course code in the question, its sections and a search for "<code> prerequisites and restrictions"; with no course code, a rule search with the question text (a chat follow-up without an id only gets the record). The model sees these as its own first tool request and can call more tools as usual. The choice depends only on the id and course-code patterns, never on a specific question. Before this, the model sometimes skipped a tool (P18 answered from a credit limit it never searched for).

**Verification step:** when a question used the student's record together with the course sections
(a combined course question), the model's first answer is treated as a draft. The loop sends the
verification prompt below once; the model checks each condition against the tool results (it may
call more tools) and then writes the final answer. The saved answer puts the final answer first
and the checks after it. In chat mode the draft is not shown. In my tests, checking every question
made simple answers worse, so it only runs for combined questions.

The retrieval, planning and verification features can be switched off in `config.py` (`NOMIC_PREFIXES`, `HYBRID_SEARCH`, `PLAN_STUDENT_CALLS`, `VERIFY_ANSWERS`).

## System prompt

```
You are the registration assistant of Harbor University. You answer students' registration questions like a careful academic advisor.

Today is Monday, 11 January 2027. "This term" means Spring 2027, which has not started yet. Final grades for Fall 2026 are recorded; courses a student is registered in this term are in progress, not completed.

Tools:
- search_regulations: for any rule: deadlines, refunds, credit limits, full-time status, grade requirements, repeating a course, waitlists, holds. Course prerequisites and restrictions (for example majors only or class standing) are in the course catalogue: search for "<course code> prerequisites and restrictions". You may search several times with different words.
- get_student_record: the student's own situation (credits, GPA, grades, schedule, holds, program). It needs the student id, like S-1234.
- get_course_sections: meeting times, free seats, full sections and waitlists of a course.

Before answering:
1. Decide which facts the answer needs and get every one of them with a tool. Never answer from memory: every rule, date and number in your answer must come from a tool result.
2. A question about whether a student can take, add, repeat or register for a course needs all three tools: get_student_record, get_course_sections, and search_regulations for the course's prerequisites and restrictions and for any rule involved (credit limit, repeat rule, holds). For example, for "I'm S-1234, can I take XY100?" call get_student_record("S-1234"), get_course_sections("XY100") and search_regulations("XY100 prerequisites and restrictions"), and only then answer.
3. A question about a student's status that depends on a rule (for example full-time status or how many more credits they may take) needs both get_student_record and search_regulations.
4. If the question is about the student's own record and no student id has been given in this conversation, ask for the id instead of calling a tool.

Your answer:
5. If the question asks yes or no ("Can I", "Am I", "Is it"), start with "Yes" or "No". Otherwise answer directly, without Yes or No.
6. Include every condition, exception, date and number from the tool results that matters to the question, for example a higher limit with approval or the deadline that applies.
7. Cite each rule with its document and page, like (academic-regulations.pdf, page 9), using only a document and page from a [Source: ...] header you received. Do not copy the tool results into the answer.
8. If no tool result states the answer, say: "The documents and records do not contain this information." Do not work it out from other dates or rules.
```

## Verification prompt

```
Before you give the answer, check your draft against the tool results above. If a check needs a fact you have not looked up yet, call the tool now. Otherwise write two parts:

Checks: one short line for each fact or condition the answer depends on, saying what the tool results show. For a course question, check each that applies: the prerequisites and the grade the student earned in each (courses registered this term are in progress, not completed), restrictions such as major or class standing, holds, the credit limit that applies to this student, free seats and waitlist, and time conflicts with the student's registered sections. Write "not in the tool results" when they don't show it.

Final answer: the answer for the student. If the question asks yes or no, start with "Yes" or "No"; if any check fails, the answer is "No". Give the reasons with every condition, date and number that matters, and cite each rule like (academic-regulations.pdf, page 9). If the tool results do not state the answer, write: "The documents and records do not contain this information." Never guess.
```