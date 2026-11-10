"""The assistant, shared by chat.py and batch.py (requirement 1).

What this module must do:
- Hold the system prompt.
- Start your MCP server over stdio, keep one session open for the whole run
  and load the three tools from it (see the "Keep one MCP session open" tip).
- Run the tool loop yourself, as in the flowchart in PROJECT.md (requirement 2):
  bind the tools to ChatOllama (with NUM_CTX, NUM_PREDICT and TEMPERATURE from config.py),
  call the model, run the tool calls it asks for, and repeat until a reply has
  no tool calls or MAX_ROUNDS is reached (then the answer says it stopped).
  No create_agent or other ready-made agent.
- Let chat mode print a progress line before each tool call (requirement 9),
  and stream the reply if you do the bonus.
- Give batch mode, for each question: the answer, the tools used, the sources
  (document and page of every passage search_regulations returned) and the tokens.

The design is up to you: one class, a few functions, or more modules.
"""

import config  # noqa: F401  (model names, paths and settings)

raise NotImplementedError("assistant.py: write the assistant and its tool loop")
