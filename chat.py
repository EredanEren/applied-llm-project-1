"""Chat mode: a conversation with one student.

    python chat.py

What this script must do:
- Use the assistant from assistant.py, the same one batch.py uses (no logic
  duplicated between the two).
- Before each tool call, print a short progress line (for example
  "… searching the regulations: drop deadline").
- Bonus: stream each reply as it is written (see PROJECT.md).
- Remember earlier turns within the session.
- If a question is about the student's own record and no student id has been
  given, ask for it.
- On quit, print the total input and output tokens for the session.
"""

import config  # noqa: F401  (model names and paths)

raise NotImplementedError("chat.py: implement chat mode")
