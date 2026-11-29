"""The assistant shared by chat.py and batch.py.

Holds the system prompt, opens one MCP session for the whole run and runs the tool
loop: call the model, run the tools it asks for, add the results and repeat until it
answers or MAX_ROUNDS is reached. Returns the answer with its tools, sources and tokens.
"""

import json
import re
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, message_chunk_to_message
from langchain_core.messages.tool import ToolMessage, tool_call
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_ollama import ChatOllama

import config

SYSTEM_PROMPT = f"""You are the registration assistant of Harbor University. You answer students' registration questions like a careful academic advisor.

Today is {config.TODAY}. "This term" means {config.CURRENT_TERM}, which has not started yet. Final grades for Fall 2026 are recorded; courses a student is registered in this term are in progress, not completed.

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
8. If no tool result states the answer, say: "The documents and records do not contain this information." Do not work it out from other dates or rules."""

VERIFY_PROMPT = """Before you give the answer, check your draft against the tool results above. If a check needs a fact you have not looked up yet, call the tool now. Otherwise write two parts:

Checks: one short line for each fact or condition the answer depends on, saying what the tool results show. For a course question, check each that applies: the prerequisites and the grade the student earned in each (courses registered this term are in progress, not completed), restrictions such as major or class standing, holds, the credit limit that applies to this student, free seats and waitlist, and time conflicts with the student's registered sections. Write "not in the tool results" when they don't show it.

Final answer: the answer for the student. If the question asks yes or no, start with "Yes" or "No"; if any check fails, the answer is "No". Give the reasons with every condition, date and number that matters, and cite each rule like (academic-regulations.pdf, page 9). If the tool results do not state the answer, write: "The documents and records do not contain this information." Never guess."""

FINAL_RE = re.compile(r"\**\s*final answer\s*:?\s*\**\s*:?", re.IGNORECASE)

SOURCE_RE = re.compile(r"\[Source: ([^,\]]+), page (\d+)\]")
STUDENT_RE = re.compile(r"\bS-?\s?(\d{4})\b", re.IGNORECASE)
COURSE_RE = re.compile(r"\b([A-Z]{2,5})\s?-?(\d{3})\b")
INTRO_RE = re.compile(r"\b(?:I'm|I am)\s+S-?\s?\d{4}\b[.,]?\s*", re.IGNORECASE)

@dataclass
class Result:
    answer: str
    tools_used: list[str] = field(default_factory=list)
    sources: list[tuple[str, int]] = field(default_factory=list)
    tool_calls: int = 0
    rounds: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    streamed: bool = False  # True when the final answer was already sent to on_text
    messages: list = field(default_factory=list)


def text_of(content) -> str:
    """Message content as plain text (MCP results may be a list of content blocks)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict):
            parts.append(block.get("text", ""))
        else:
            parts.append(str(block))
    return "\n".join(parts)


def final_answer(text: str) -> str:
    """Put the "Final answer" part of a verified reply first and the checks after it,
    so the answer starts with the verdict and still shows the reasoning."""
    parts = FINAL_RE.split(text, maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        return text.strip()
    checks = re.sub(r"^[\s*#]*checks[\s*]*:?[\s*]*", "", parts[0].strip(), flags=re.IGNORECASE).strip()
    answer = parts[1].strip()
    return f"{answer}\n\nChecks:\n{checks}" if checks else answer


def needs_check(tools_used: list[str]) -> bool:
    """Only course questions about a student are checked: in our tests, checking simple
    questions made the model call needless tools and lose facts it had right."""
    return "get_student_record" in tools_used and "get_course_sections" in tools_used


def plan_calls(question: str, history: list) -> list[dict]:
    """The first tool calls for a question about a student, chosen by code instead of the model.

    The small model often skipped a tool (P18 never searched the rule it answered from), so when
    the question names a student id, the record is always read; a course code adds the course's
    sections and its prerequisites; no course code adds a rule search for the question itself.
    A chat follow-up without an id takes the id from an earlier turn and only reads the record.
    Questions without a student id are left to the model."""
    ids = STUDENT_RE.findall(question)
    follow_up = not ids
    if follow_up:  # take the id from the latest earlier user turn that has one
        for turn in reversed(history):
            if turn.get("role") == "user":
                ids = STUDENT_RE.findall(turn.get("content", ""))
                if ids:
                    break
    if not ids:
        return []
    calls = [("get_student_record", {"student_id": f"S-{ids[0]}"})]
    codes = list(dict.fromkeys(a + b for a, b in COURSE_RE.findall(question)))[:2]
    for code in codes:
        calls.append(("get_course_sections", {"course_code": code}))
        calls.append(("search_regulations", {"query": f"{code} prerequisites and restrictions"}))
    if not codes and not follow_up:
        query = STUDENT_RE.sub("", INTRO_RE.sub("", question)).strip(" .,")
        calls.append(("search_regulations", {"query": query or question}))
    return [tool_call(name=name, args=args, id=f"planned_{i}") for i, (name, args) in enumerate(calls)]

def describe_call(call: dict) -> str:
    """A short progress line for one tool call (requirement 9)."""
    args = call.get("args") or {}
    name = call.get("name")
    if name == "search_regulations":
        return f"… searching the regulations: {args.get('query', '')}"
    if name == "get_student_record":
        return f"… reading the record of {args.get('student_id', '?')}"
    if name == "get_course_sections":
        return f"… looking up the sections of {args.get('course_code', '?')}"
    return f"… calling {name} {args}"


class Assistant:
    def __init__(self):
        self._stack = AsyncExitStack()
        self.tools = {}
        self.model = None

    async def __aenter__(self):
        client = MultiServerMCPClient({
            "harbor": {
                "command": sys.executable,
                "args": [str(config.ROOT / "mcp_server.py")],
                "transport": "stdio",
            }
        })
        # One session for the whole run, so the server (and its vector store) starts once.
        session = await self._stack.enter_async_context(client.session("harbor"))
        tools = await load_mcp_tools(session)
        self.tools = {t.name: t for t in tools}
        llm = ChatOllama(
            model=config.CHAT_MODEL,
            base_url=config.OLLAMA_URL,
            num_ctx=config.NUM_CTX,
            num_predict=config.NUM_PREDICT,
            temperature=config.TEMPERATURE,
        )
        self.model = llm.bind_tools(tools)
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    # ------------------------------------------------------------ one model call

    async def _call_model(self, messages, on_text):
        if on_text is None:
            return await self.model.ainvoke(messages), False
        gathered, printed = None, False
        async for chunk in self.model.astream(messages):
            if chunk.content and not chunk.tool_call_chunks:
                on_text(text_of(chunk.content))
                printed = True
            gathered = chunk if gathered is None else gathered + chunk
        return message_chunk_to_message(gathered), printed

    def _recover_tool_calls(self, reply: AIMessage) -> AIMessage:
        """llama3.2 sometimes writes a tool call as JSON text instead of calling the tool.
        If the whole reply is such a call to one of our tools, turn it into a real call."""
        if reply.tool_calls:
            return reply
        text = text_of(reply.content).strip().strip("`").removeprefix("json").strip()
        if not text.startswith("{"):
            return reply
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return reply
        if not isinstance(data, dict) or data.get("name") not in self.tools:
            return reply
        args = data.get("parameters", data.get("arguments", {}))
        if not isinstance(args, dict):
            return reply
        call = tool_call(name=data["name"], args=args, id=f"recovered_{id(reply)}")
        return AIMessage(content="", tool_calls=[call], usage_metadata=reply.usage_metadata)

    def _repair_args(self, call: dict) -> dict:
        """llama3.2 often reuses the argument name of search_regulations ("query") for the other
        tools, e.g. get_student_record({"query": "S-1003"}). When a tool takes one argument and the
        call gives one argument under another name, pass the value under the right name."""
        tool = self.tools.get(call["name"])
        args = call.get("args") or {}
        try:
            params = list(tool.args) if tool is not None else []
        except Exception:
            return call
        if len(params) == 1 and len(args) == 1 and params[0] not in args:
            return {**call, "args": {params[0]: next(iter(args.values()))}}
        return call

    # ------------------------------------------------------------ the tool loop

    async def ask(self, question: str, history: list | None = None, on_tool=None, on_text=None) -> Result:
        """Answer one question, with earlier turns from history if given.
        on_tool receives a progress line before each tool call and on_text the reply
        text as it streams; batch mode passes neither."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += history or []
        messages.append({"role": "user", "content": question})
        result = Result(answer="", messages=messages)

        verified = False
        done = set()  # (tool, arguments) already run for this question
        planned = plan_calls(question, history or []) if config.PLAN_STUDENT_CALLS else []
        if planned:  # shown to the model as its own first tool request, then the loop goes on as usual
            messages.append(AIMessage(content="", tool_calls=planned))
            await self._run_calls(planned, messages, result, done, on_tool)
        for round_no in range(1, config.MAX_ROUNDS + 1):
            # Combined questions (the student's record plus a rule or a course) get their draft
            # checked once before the answer; the draft itself is not streamed.
            drafting = config.VERIFY_ANSWERS and not verified and needs_check(result.tools_used)
            reply, printed = await self._call_model(messages, None if drafting else on_text)
            reply = self._recover_tool_calls(reply)
            messages.append(reply)  # the reply that requests tools goes in before their results
            result.rounds = round_no
            usage = reply.usage_metadata or {}
            result.input_tokens += usage.get("input_tokens", 0)
            result.output_tokens += usage.get("output_tokens", 0)

            if not reply.tool_calls:  # no tool calls: this is the answer
                text = text_of(reply.content).strip()
                if drafting and round_no < config.MAX_ROUNDS:  # corrective step: check the draft once
                    messages.append({"role": "user", "content": VERIFY_PROMPT})
                    verified = True
                    continue
                result.answer = (final_answer(text) if verified else text) or "Sorry, I could not produce an answer."
                result.streamed = printed and bool(text)
                return result

            if round_no == config.MAX_ROUNDS:  # still asking for tools on the last allowed call
                result.answer = (f"I stopped after {config.MAX_ROUNDS} model calls without finishing, "
                                 "so I can't give a reliable answer to this question.")
                return result

            await self._run_calls(reply.tool_calls, messages, result, done, on_tool)
        return result  # not reached

    async def _run_calls(self, calls, messages, result, done, on_tool):
        """Run tool calls through the MCP client and add their results to the messages."""
        for call in calls:
            call = self._repair_args(call)
            key = (call["name"], json.dumps(call["args"], sort_keys=True))
            if key in done:  # the same call again: don't run it, point to the earlier result
                messages.append(ToolMessage(content="This exact call was already made; use its result above.",
                                            tool_call_id=call["id"], name=call["name"]))
                continue
            done.add(key)
            if on_tool:
                on_tool(describe_call(call))
            result.tool_calls += 1
            if call["name"] not in result.tools_used:
                result.tools_used.append(call["name"])
            tool = self.tools.get(call["name"])
            try:
                if tool is None:
                    raise ValueError(f"unknown tool {call['name']}")
                tool_msg = await tool.ainvoke(call)  # whole call -> ToolMessage linked by id
            except Exception as e:  # bad arguments etc.: tell the model instead of crashing
                tool_msg = ToolMessage(content=f"Tool error: {e}", tool_call_id=call["id"], name=call["name"])
            messages.append(tool_msg)
            if call["name"] == "search_regulations":
                for doc, page in SOURCE_RE.findall(text_of(tool_msg.content)):
                    if (doc, int(page)) not in result.sources:
                        result.sources.append((doc, int(page)))


def messages_to_dicts(messages) -> list[dict]:
    """Messages as plain dicts, so batch mode can save every step to the trace file."""
    out = []
    for m in messages:
        if isinstance(m, dict):
            out.append(m)
            continue
        d = {"role": m.type, "content": text_of(m.content)}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
        if isinstance(m, ToolMessage):
            d["tool"] = m.name
        out.append(d)
    return out