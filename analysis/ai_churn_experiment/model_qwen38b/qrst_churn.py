import json
import random
import time
from pathlib import Path
from datetime import datetime
from urllib import request, error

# =========================
# CONFIG
# =========================
BASE_DIR = Path(r"D:\ollama\qrst_ai_churn")
CORPUS_DIR = BASE_DIR / "AI_CORPUS_EXPORT" / "ai_ready"
OUTPUT_DIR = BASE_DIR / "churn_output"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen3:8b"   # change this to whatever local model you have installed
TEMPERATURE = 0.9
NUM_CTX = 8192

SLEEP_SECONDS = 2
CHUNKS_PER_LOOP = 3
ROLLING_MEMORY_MAX_CHARS = 12000
RAW_LOG_MAX_ENTRY_CHARS = 8000

# Set to None for endless until Ctrl+C
MAX_LOOPS = None

# =========================
# FILES
# =========================
STATE_FILE = OUTPUT_DIR / "current_state.txt"
RUN_LOG_FILE = OUTPUT_DIR / "run_log.txt"
IDEAS_FILE = OUTPUT_DIR / "ideas_log.txt"
CRITIQUE_FILE = OUTPUT_DIR / "self_critique_log.txt"
ARCHIVE_FILE = OUTPUT_DIR / "archivist_log.txt"
ERROR_FILE = OUTPUT_DIR / "errors_log.txt"

# =========================
# HELPERS
# =========================
def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return f"[ERROR READING {path.name}: {e}]"

def write_text(path: Path, content: str):
    path.write_text(content, encoding="utf-8")

def append_text(path: Path, content: str):
    with path.open("a", encoding="utf-8") as f:
        f.write(content)

def trim_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]

def load_corpus_files():
    files = sorted(CORPUS_DIR.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {CORPUS_DIR}")
    return files

def sample_chunks(files, n=3):
    chosen = random.sample(files, min(n, len(files)))
    chunks = []
    for fp in chosen:
        chunks.append({
            "filename": fp.name,
            "content": read_text(fp)[:5000]  # hard cap per chunk
        })
    return chunks

def ollama_generate(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX
        }
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with request.urlopen(req, timeout=300) as resp:
            result = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return result.get("response", "").strip()
    except error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {e.code}: {body}")
    except Exception as e:
        raise RuntimeError(f"Ollama request failed: {e}")

def build_context_block(chunks):
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"\n--- CHUNK {i}: {chunk['filename']} ---\n{chunk['content']}\n"
        )
    return "\n".join(parts)

def load_state():
    if STATE_FILE.exists():
        return read_text(STATE_FILE)
    return (
        "Rolling memory is empty.\n"
        "Preserve interesting ideas, contradictions, analogies, and recurring themes.\n"
        "Do not assume correctness. Curiosity matters more than truth here.\n"
    )

def save_state(text: str):
    write_text(STATE_FILE, trim_text(text, ROLLING_MEMORY_MAX_CHARS))

def log_section(path: Path, title: str, body: str):
    append_text(
        path,
        f"\n{'='*80}\n[{now()}] {title}\n{'='*80}\n{trim_text(body, RAW_LOG_MAX_ENTRY_CHARS)}\n"
    )

# =========================
# PROMPTS
# =========================
def explorer_prompt(state: str, chunk_block: str, loop_num: int) -> str:
    return f"""
You are EXPLORER in an iterative speculative AI sandbox.
Your job is NOT to be correct. Your job is to produce interesting possibilities.

Project context:
- This corpus is about QRST (Quantum Reservoir Spacetime Theory).
- Treat it as speculative material from a curious independent thinker.
- Do not pretend mainstream physics agrees.
- Separate what appears to come from the QRST corpus from your own new speculation.

Current loop: {loop_num}

Rolling memory:
{state}

Fresh corpus excerpts:
{chunk_block}

Output format exactly:

1. NEW QUESTIONS
- three sharp questions

2. HYPOTHESES
- two interesting possible connections or ideas

3. ANALOGIES
- one cross-domain analogy (machine / fluid / circuitry / control system / geometry / etc.)

4. WEIRD BUT INTERESTING
- one unusual thought worth preserving even if probably wrong

5. SOURCE VS SPECULATION
- brief note distinguishing corpus ideas from your new guesses
""".strip()

def skeptic_prompt(state: str, explorer_text: str, chunk_block: str, loop_num: int) -> str:
    return f"""
You are SKEPTIC in an iterative speculative AI sandbox.
Your job is to attack weak reasoning, point out drift, and identify overreach.

Current loop: {loop_num}

Rolling memory:
{state}

Fresh corpus excerpts:
{chunk_block}

Explorer output to critique:
{explorer_text}

Output format exactly:

1. STRONGEST WEAKNESSES
- three weaknesses or failure modes

2. POSSIBLE MISREADS
- two ways the explorer may have misinterpreted the corpus

3. REPETITION / DRIFT CHECK
- note whether ideas seem repetitive, self-reinforcing, or detached from source

4. WHAT STILL SURVIVES
- one or two ideas worth keeping despite criticism

5. CONFIDENCE SNAPSHOT
- low / medium / high and why
""".strip()

def archivist_prompt(state: str, explorer_text: str, skeptic_text: str, chunk_block: str, loop_num: int) -> str:
    return f"""
You are ARCHIVIST in an iterative speculative AI sandbox.
Your job is to preserve the most interesting useful output in a compact readable way.

Current loop: {loop_num}

Rolling memory:
{state}

Fresh corpus excerpts:
{chunk_block}

Explorer output:
{explorer_text}

Skeptic output:
{sceptic_text if False else skeptic_text}

Output format exactly:

1. RETAINED IDEAS
- up to five bullet points

2. OPEN QUESTIONS FOR NEXT LOOP
- up to three bullets

3. CONTRADICTIONS OR TENSIONS
- up to three bullets

4. MEMORY UPDATE
- one compact paragraph summarizing what should be remembered for future loops

5. TAGS
- a short comma-separated list of themes
""".strip()

# =========================
# MAIN
# =========================
def main():
    ensure_dirs()
    files = load_corpus_files()

    print(f"[{now()}] Loaded {len(files)} corpus files from: {CORPUS_DIR}")
    print(f"[{now()}] Output folder: {OUTPUT_DIR}")
    print(f"[{now()}] Model: {MODEL}")
    print(f"[{now()}] Starting churn... Press Ctrl+C to stop.\n")

    loop_num = 1

    while True:
        if MAX_LOOPS is not None and loop_num > MAX_LOOPS:
            print(f"[{now()}] Reached MAX_LOOPS={MAX_LOOPS}. Stopping.")
            break

        try:
            state = load_state()
            chunks = sample_chunks(files, CHUNKS_PER_LOOP)
            chunk_block = build_context_block(chunks)

            file_list = ", ".join(c["filename"] for c in chunks)
            print(f"[{now()}] Loop {loop_num} | chunks: {file_list}")

            explorer = ollama_generate(explorer_prompt(state, chunk_block, loop_num))
            skeptic = ollama_generate(skeptic_prompt(state, explorer, chunk_block, loop_num))
            archivist = ollama_generate(archivist_prompt(state, explorer, skeptic, chunk_block, loop_num))

            # logs
            log_section(RUN_LOG_FILE, f"LOOP {loop_num} | CHUNKS: {file_list}", chunk_block)
            log_section(IDEAS_FILE, f"LOOP {loop_num} | EXPLORER", explorer)
            log_section(CRITIQUE_FILE, f"LOOP {loop_num} | SKEPTIC", skeptic)
            log_section(ARCHIVE_FILE, f"LOOP {loop_num} | ARCHIVIST", archivist)

            # update rolling memory
            new_state = trim_text(
                state
                + f"\n\n[Loop {loop_num} | {now()}]\n"
                + archivist,
                ROLLING_MEMORY_MAX_CHARS
            )
            save_state(new_state)

            loop_num += 1
            time.sleep(SLEEP_SECONDS)

        except KeyboardInterrupt:
            print(f"\n[{now()}] Stopped by user.")
            break
        except Exception as e:
            msg = f"[{now()}] ERROR in loop {loop_num}: {e}\n"
            print(msg)
            append_text(ERROR_FILE, msg)
            time.sleep(5)

if __name__ == "__main__":
    main()