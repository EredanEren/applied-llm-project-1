"""Project configuration: every model name and path lives here.

Switching models must be a one-line change in this file. Add your own
settings (chunk size, number of passages, ...) here too, not in other files.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Models served by the local Ollama server (pull them first, see README).
CHAT_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"  # embeddings only; chat models can't embed
OLLAMA_URL = "http://localhost:11434"

# Model and tool-loop settings: safe starting values; change them if you have a reason.
# Pass NUM_CTX, NUM_PREDICT and TEMPERATURE to ChatOllama; MAX_ROUNDS is for your tool loop (requirement 2).
NUM_CTX = 8192      # context window in tokens. Ollama's default is much smaller (often 4096;
                    # see it with "ollama ps"), and a prompt that doesn't fit is cut off from the start without warning.
NUM_PREDICT = 1024  # most tokens in one reply; stops a small model that keeps generating without end.
TEMPERATURE = 0     # 0 = always the most likely next word, so reruns give nearly the same answers.
MAX_ROUNDS = 10     # most model calls for one question; then the tool loop stops and says so.

# Retrieval settings (used by index.py and mcp_server.py)
CHUNK_SIZE = 800     # characters per passage
CHUNK_OVERLAP = 150  # characters shared by neighbouring passages
SEARCH_K = 4         # passages returned by one search_regulations call
NOMIC_PREFIXES = True  # embed with nomic's "search_document:" / "search_query:" prefixes (re-run index.py after changing)
HYBRID_SEARCH = True   # add a keyword and course-code bonus to the embedding score
KEYWORD_WEIGHT = 0.3   # weight of the share of query words found in a passage
CODE_WEIGHT = 0.3      # weight of the course codes (CS301, ...) found in a passage

# For combined questions (student record + another tool), make the model check its
# draft against the tool results before the final answer
VERIFY_ANSWERS = True
# For questions that name a student id, the code makes the first tool calls itself
PLAN_STUDENT_CALLS = True

# Today and this term, as seen by the assistant (the data is a snapshot)
TODAY = "Monday, 11 January 2027"
CURRENT_TERM = "Spring 2027"

# Data
DATA_DIR = ROOT / "data"
REGULATIONS_DIR = DATA_DIR / "regulations"
STUDENTS_FILE = DATA_DIR / "students.json"
COURSES_FILE = DATA_DIR / "courses.json"
QUESTIONS_FILE = DATA_DIR / "questions.csv"
EXPECTED_FILE = DATA_DIR / "expected.csv"

# Outputs
VECTOR_STORE_FILE = ROOT / "vectorstore.json"  # InMemoryVectorStore saved with dump()
ANSWERS_FILE = ROOT / "answers.jsonl"

# Commercial price list for the cost estimate in batch mode.
PRICES_FILE = ROOT / "prices.json"
PRICE_MODEL = None  # None = the "default" model in prices.json