"""Batch mode: answer every question in a CSV file.

    uv run python batch.py data/questions.csv

The graders run it exactly like this, with the CSV file as the only argument,
and read answers.jsonl from the repository folder.

What this script must do:
- Use the assistant from assistant.py, the same one chat.py uses (no logic
  duplicated between the two).
- Answer each question in the file (columns: question_id, question).
- Write answers.jsonl: one JSON object per line, validated by a Pydantic
  schema. At least these fields, in this shape, so that score.py can read it:

    {"question_id": "P01",
     "answer": "The last day to drop ...",
     "sources": [{"document": "registration-handbook.pdf", "page": 3}],
     "tools_used": ["search_regulations"]}

  "sources" lists the document and page of every passage search_regulations
  returned for the question; "page" is the page number printed in the
  PDF footer (pages counted from 1). "tools_used" lists the tools the assistant called. You may add
  more fields (for example token counts).
- At the end, print the total input and output tokens and what the run would
  cost at a commercial model's prices (prices.json).
"""

import config  # noqa: F401  (model names and paths)

raise NotImplementedError("batch.py: implement batch mode")
