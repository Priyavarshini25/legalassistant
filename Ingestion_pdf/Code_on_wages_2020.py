
import pdfplumber
import re
import uuid
import os
import time
import subprocess
import threading
import gc
from typing import Dict, List
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

def start_ollama():
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

thread = threading.Thread(target=start_ollama)
thread.start()
print("Waiting for Ollama to boot...")
time.sleep(8)   # give it time before any LLM call
os.system("ollama pull qwen2.5")
print("Ollama ready.")

# ==========================================
# 1. CONFIGURATION  — edit these
# ==========================================
QDRANT_CLUSTER_URL = "https://fe1fd6fc-890b-437d-9452-928ac9e6a255.us-east4-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY     = os.getenv("QDRANT_API_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.5IKrFXvEkshVT9VzI6B5HygBblurjq6zhk_Aof5Vau4")
COLLECTION_NAME    = "labor_DB"

OLLAMA_MODEL       = "qwen2.5"
EMBED_MODEL_NAME   = "nomic-ai/nomic-embed-text-v1.5"

# Claude model for enrichment (haiku = fast + cheap; swap to sonnet for higher quality)
#ANTHROPIC_MODEL    = "claude-haiku-4-5-20251001"

FILES_TO_PROCESS = [
    {
        "path":     "The Code on Wages, 2019.pdf",   # update path if needed
        "act_name": "The Code on Wages, 2019",
    }
]

# ==========================================
# 2. CLIENTS & MODELS
# ==========================================
qdrant_client = QdrantClient(url=QDRANT_CLUSTER_URL, api_key=QDRANT_API_KEY)

print("Loading Embedding Model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME, trust_remote_code=True)


print(f"Connecting to Ollama ({OLLAMA_MODEL})...")
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
print("Models ready.")


def setup_collection(collection_name: str, vector_size: int) -> None:
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if collection_name in existing:
        info    = qdrant_client.get_collection(collection_name)
        vec_cfg = info.config.params.vectors
        if isinstance(vec_cfg, dict) and "legal_text_vec" in vec_cfg:
            print(f"    ✓ Collection '{collection_name}' exists with dual-vector schema.")
            return
        else:
            print(f"    ⚠ Incompatible schema — recreating '{collection_name}'...")
            qdrant_client.delete_collection(collection_name)

    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "legal_text_vec": VectorParams(size=vector_size, distance=Distance.COSINE),
            "query_vec":      VectorParams(size=vector_size, distance=Distance.COSINE),
        },
    )
    print(f"    ✓ Created '{collection_name}' with dual named vectors.")


# ==========================================
# 4. TEXT EXTRACTION
# ==========================================
def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract full text from PDF, strip front-matter/back-matter.
    Uses basic extract_text() — no crop heuristic needed for CoW 2019
    since the PDF has clean page-level text.
    """
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            full_text += (page.extract_text() or "") + "\n"

    start_marker = "BE it enacted by Parliament"
    if start_marker in full_text:
        full_text = full_text.split(start_marker, 1)[1]

    end_marker = "STATEMENT OF OBJECTS AND REASONS"
    if end_marker in full_text:
        full_text = full_text.split(end_marker, 1)[0]

    return full_text


# ==========================================
# 5. SECTION PARSING 
# ==========================================

_SECTION_PATTERN = re.compile(r'(?m)^(\d+)\s*\.[ \t]*(?=[A-Za-z\(])')

def _clean_artefacts(text: str) -> str:
    # Remove lines that are purely a page number (1–3 digit integer alone)
    return re.sub(r'(?m)^\d{1,3}\n', '', text)


def _split_title_body(content: str):
    """
    Split section content into (title, body).
    Priority:
      1. Em-dash variants (.—  —  .-): standard Indian legal separator
      2. First newline (title on first line, ≤120 chars)
      3. No separator: whole content = title, body = ""
    Never uses '\.\s' (breaks abbreviations like 'Govt. Establishments')
    """
    # Priority 1: em-dash
    m = re.search(r'\.—|—|\.–|\.—', content)
    if m:
        return content[: m.start()].strip(), content[m.end():].strip()

    # Priority 2: first newline with sane title length
    if '\n' in content:
        idx   = content.index('\n')
        title = content[:idx].strip()
        body  = content[idx:].strip()
        if len(title) <= 120:
            return title, body

    # Priority 3: no separator
    return content.strip(), ""


def build_chapter_map(full_text: str) -> list:
    chapter_map = []
    for m in re.finditer(r'(CHAPTER\s+[IVXLCDM]+)\s*\n([A-Z\s,\-]+)(?=\n)', full_text):
        clean = m.group(2).replace('\n', ' ').strip()
        chapter_map.append({"start": m.start(), "name": f"{m.group(1)}: {clean}"})
    return chapter_map


def get_chapter_name(idx: int, chapter_map: list) -> str:
    curr = "Unknown Chapter"
    for chap in chapter_map:
        if idx >= chap["start"]:
            curr = chap["name"]
        else:
            break
    return curr


def parse_sections(full_text: str, chapter_map: list) -> List[dict]:
    
    cleaned = _clean_artefacts(full_text)
    matches = [
        m for m in _SECTION_PATTERN.finditer(cleaned)
        if 1 <= int(m.group(1)) <= 200          # ignore footnote/subsection numbers
    ]

    sections = []
    for i, m in enumerate(matches):
        start   = m.start()
        end     = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        raw     = cleaned[start:end].strip()
        sec_num = m.group(1)

        # Strip leading "NN." or "NN ." prefix
        content = re.sub(r'^\d+\s*\.\s*', '', raw, count=1)
        title, body = _split_title_body(content)

        sections.append({
            "number":  sec_num,
            "title":   title,
            "chapter": get_chapter_name(start, chapter_map),
            "text":    body,
        })

    return sections


# ==========================================
# 6. CHUNKING
# ==========================================
def chunk_section_semantically(sec_text: str, sec_title: str,
                                word_limit: int = 800) -> List[tuple]:
    """Greedy subsection accumulator with 200-word overlap."""
    parts       = re.split(r'(\(\d+\))', sec_text)
    subsections = []
    temp        = parts[0]

    for i in range(1, len(parts), 2):
        marker  = parts[i]
        content = parts[i + 1] if i + 1 < len(parts) else ""
        if temp.strip():
            subsections.append(temp)
        temp = f"{marker} {content}"
    if temp.strip():
        subsections.append(temp)

    final_chunks, current = [], ""
    for sub in subsections:
        sw = len(sub.split())
        cw = len(current.split())
        if sw > word_limit:
            if current:
                final_chunks.append((current, sec_title))
                current = ""
            words   = sub.split()
            overlap = 200
            for k in range(0, len(words), word_limit - overlap):
                final_chunks.append((" ".join(words[k: k + word_limit]),
                                     f"{sec_title} (Part)"))
        elif cw + sw <= word_limit:
            current = (current + " " + sub).strip()
        else:
            if current:
                final_chunks.append((current, sec_title))
            current = sub
    if current:
        final_chunks.append((current, sec_title))
    return final_chunks


_QUOTE_CHARS   = '\u0022\u2018\u2019\u201c\u201d\u00ab\u00bb\u201a\u201e\u201f'
_OPEN_QUOTE_RE = re.compile(
    r'(\([a-z0-9]+\)'
    r'\s*'
    r'[' + _QUOTE_CHARS + r'])'
)
_ANY_QUOTE_RE = re.compile('[' + _QUOTE_CHARS + ']')


def chunk_definitions_section(text: str) -> List[tuple]:
    """Split Section 2 (Definitions) into one chunk per defined term."""
    normalized = re.sub(r'\s+', ' ', text)
    splits     = _OPEN_QUOTE_RE.split(normalized)
    chunks     = []
    curr_def   = ""

    for part in splits:
        if _OPEN_QUOTE_RE.fullmatch(part):
            curr_def = part
        elif curr_def:
            full_def  = curr_def + part
            first_q   = _ANY_QUOTE_RE.search(full_def)
            if first_q:
                after_open = full_def[first_q.end():]
                close      = _ANY_QUOTE_RE.search(after_open)
                term_name  = after_open[: close.start()].strip() if close else "Definition"
            else:
                term_name = "Definition"
            chunks.append((full_def.strip(), f"Definition of '{term_name}'"))
            curr_def = ""
        else:
            stripped = part.strip()
            if len(stripped) > 20:
                chunks.append((stripped, "Definitions Preamble"))

    return chunks


# ==========================================
# 7. LLM ENRICHMENT  — FIX-B: Anthropic API
# ==========================================
SYSTEM_PROMPT = """\
You are an Expert Legal Data Specialist for Indian labour law (Code on Wages, 2019).
Analyze the input legal text and respond ONLY in this exact format — no other text:

DOMAIN: Labor
SUB_DOMAIN: <Wages & Overtime | Bonus | Deductions | Compliance | Wage Liability & Payment Responsibility | Legal Definitions | General>
TYPE: <Definition | Right | Rule | Penalty | Procedure>
INTENT: <ONE value only: Calculation | Draft_Notice | Check_Compliance | Informational>
SUMMARY: <one plain English sentence, no quotes>
Q1: <search query a worker would type>
Q2: <search query a worker would type>
Q3: <search query an HR manager or employer would type>
Q4: <search query an HR manager or employer would type>
Q5: <search query a lawyer would type>"""


def _parse_llm_response(raw: str) -> dict:
    """Parse structured LLM output; always takes first pipe-separated token."""
    result = {
        "sub_domain":            "General Labor Rule",
        "clause_type":           "Rule",
        "actionable_intent":     "Informational",
        "plain_english_summary": "",
        "user_search_queries":   [],
    }
    queries     = []
    seen_intent = False

    for line in raw.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key       = key.strip().upper()
        val       = val.strip().strip("\"'")
        first_val = val.split("|")[0].strip()

        if   key == "SUB_DOMAIN":               result["sub_domain"]            = first_val
        elif key == "TYPE":                     result["clause_type"]           = first_val
        elif key == "INTENT" and not seen_intent:
            result["actionable_intent"] = first_val
            seen_intent = True
        elif key == "SUMMARY":                  result["plain_english_summary"] = val
        elif key in ("Q1", "Q2", "Q3", "Q4", "Q5") and val:
            queries.append(val)

    result["user_search_queries"] = queries
    return result


SAFETY_NET_QUERIES: Dict[str, List[str]] = {
    "2":  ["Definition of employee under Code on Wages",
           "Do interns get minimum wage?",
           "Are apprentices covered?"],
    "17": ["When will I get full and final settlement?",
           "F&F payment time limit after resignation",
           "Salary after termination rules"],
    "18": ["Maximum deduction limit from salary India",
           "Can boss cut more than 50% salary?",
           "Total deduction cap rules"],
    "43": ["Who pays if company has no money?",
           "Director liability for unpaid wages",
           "Can I ask owner to pay salary?"],
    "50": ["Is salary slip mandatory India?",
           "Can employer refuse payslip?",
           "Wage slip rules"],
    "54": ["Can employer go to jail for not paying salary?",
           "Criminal penalty wage non-payment",
           "Imprisonment for employer India"],
}

_STATIC_RULES = {
    "definition":     ("Legal Definitions", "Definition", "Informational",
                       "Defines key legal terms used throughout the Code on Wages."),
    "short title":    ("General",           "Rule",       "Informational",
                       "States when this law starts and who it applies to."),
    "commencement":   ("General",           "Rule",       "Informational",
                       "States when this law starts and who it applies to."),
    "inspector":      ("Compliance",        "Procedure",  "Check_Compliance",
                       "Describes the powers of government Inspectors-cum-Facilitators."),
    "advisory board": ("Compliance",        "Procedure",  "Check_Compliance",
                       "Describes the constitution and powers of the advisory board."),
}


def get_smart_metadata(text: str, title: str, sec_num: str) -> dict:
    title_lower = title.lower()

    # Fast path: static rules
    for keyword, (domain, ctype, intent, summary) in _STATIC_RULES.items():
        if keyword in title_lower:
            return {
                "sub_domain":            domain,
                "clause_type":           ctype,
                "actionable_intent":     intent,
                "plain_english_summary": summary,
                "user_search_queries":   SAFETY_NET_QUERIES.get(sec_num, []),
            }

    # FIX-B: Use Anthropic Claude instead of Ollama
    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Section {sec_num} — {title}\n\n{text[:800]}"),
        ])
        meta = _parse_llm_response(response.content)

        # Merge safety-net queries (deduplicated)
        manual_q = SAFETY_NET_QUERIES.get(sec_num, [])
        seen     = set(manual_q)
        merged   = list(manual_q)
        for q in meta["user_search_queries"]:
            if q and q not in seen:
                merged.append(q)
                seen.add(q)
        meta["user_search_queries"] = merged
        return meta

    except Exception as e:
        print(f"    ⚠ LLM failed for sec {sec_num}: {e}")
        return {
            "sub_domain":            "General Labor Rule",
            "clause_type":           "Rule",
            "actionable_intent":     "Informational",
            "plain_english_summary": "Legal provision under the Code on Wages, 2019.",
            "user_search_queries":   SAFETY_NET_QUERIES.get(sec_num, []),
        }


# ==========================================
# 8. DUAL-VECTOR POINT BUILDER
# ==========================================
def build_point(txt: str, title: str, sec: dict,
                act_name: str, meta: dict) -> PointStruct:
    legal_input = "search_document: " + txt
    query_input = "search_document: " + " | ".join(p for p in [
        " | ".join(meta["user_search_queries"]),
        meta.get("plain_english_summary", ""),
        meta.get("sub_domain", ""),
    ] if p)

    legal_vec = embed_model.encode(legal_input, normalize_embeddings=True).tolist()
    query_vec = embed_model.encode(query_input, normalize_embeddings=True).tolist()

    payload = {
        "act_name":              act_name,
        "chapter":               sec["chapter"],
        "section_number":        sec["number"],
        "section_title":         sec["title"],
        "text":                  txt,
        "sub_domain":            meta.get("sub_domain", ""),
        "clause_type":           meta.get("clause_type", ""),
        "actionable_intent":     meta.get("actionable_intent", ""),
        "plain_english_summary": meta.get("plain_english_summary", ""),
        "user_search_queries":   " | ".join(meta["user_search_queries"]),
    }
    return PointStruct(
        id     = str(uuid.uuid4()),
        vector = {"legal_text_vec": legal_vec, "query_vec": query_vec},
        payload= payload,
    )


# ==========================================
# 9. SEARCH HELPER
# ==========================================
def search(query: str, top_k: int = 5) -> list:
    from qdrant_client.models import Prefetch, FusionQuery, Fusion
    q_vec = embed_model.encode(
        "search_query: " + query, normalize_embeddings=True
    ).tolist()
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=q_vec, using="legal_text_vec", limit=top_k * 2),
            Prefetch(query=q_vec, using="query_vec",      limit=top_k * 2),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
    )
    return results.points


# ==========================================
# 10. MAIN PIPELINE
# ==========================================
for entry in FILES_TO_PROCESS:
    pdf_path = entry["path"]
    act_name = entry["act_name"]

    if not os.path.exists(pdf_path):
        print(f"File '{pdf_path}' not found. Skipping.")
        continue

    print(f"\n{'='*62}")
    print(f" Processing: {act_name}")
    print(f"{'='*62}")

    # ── A. Extract text ───────────────────────────────────────
    print("[1/4] Extracting text...")
    full_text = extract_text_from_pdf(pdf_path)

    # ── B. Build chapter map ──────────────────────────────────
    chapter_map = build_chapter_map(full_text)
    print(f"    → {len(chapter_map)} chapters detected: "
          + ", ".join(c["name"].split(":")[0] for c in chapter_map))

    # ── C. Parse sections (FIX-A) ─────────────────────────────
    print("[2/4] Parsing sections...")
    sections_data = parse_sections(full_text, chapter_map)
    print(f"    → {len(sections_data)} sections extracted")
    found_nums = sorted(int(s["number"]) for s in sections_data)
    all_expected = set(range(1, 70))
    missing = sorted(all_expected - set(found_nums))
    if missing:
        print(f"    ⚠ Missing section numbers: {missing}")
    else:
        print(f"    ✓ All 69 sections captured correctly!")

    # ── D. Setup Qdrant ───────────────────────────────────────
    print("[3/4] Setting up Qdrant collection...")
    vec_size = embed_model.get_sentence_embedding_dimension()
    setup_collection(COLLECTION_NAME, vec_size)

    # ── E. Chunk → Enrich → Embed → Upload ───────────────────
    print("[4/4] Chunking, enriching, and uploading (dual-vector)...")
    points = []

    for sec in sections_data:
        if sec["number"] == "2":
            chunks = chunk_definitions_section(sec["text"])
            if not chunks:
                print(f"    ⚠ Sec 2: def splitter found 0 chunks — using semantic chunker")
                chunks = chunk_section_semantically(sec["text"], sec["title"])
        else:
            chunks = chunk_section_semantically(sec["text"], sec["title"])

        for txt, title in chunks:
            if len(txt.strip()) < 10:
                continue

            meta  = get_smart_metadata(txt, title, sec["number"])
            point = build_point(txt, title, sec, act_name, meta)
            points.append(point)

            is_static = any(kw in title.lower() for kw in _STATIC_RULES)
            source    = "STATIC" if is_static else "LLM"
            print(f"    § {sec['number']:>3} ({source}) | "
                  f"{meta.get('actionable_intent'):<22} | {title[:45]}")

    # Batch upload
    BATCH_SIZE = 50
    for start in range(0, len(points), BATCH_SIZE):
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start: start + BATCH_SIZE]
        )

    print(f"\n    ✓ Uploaded {len(points)} dual-vector points to '{COLLECTION_NAME}'")


# ==========================================
# 11. SMOKE TEST
# ==========================================
print("\n── Smoke-test queries ──────────────────────────────────────────")
test_queries = [
    "boss cut my salary illegally",
    "when will I get full and final settlement after resignation",
    "can employer go to jail for not paying wages",
    "maximum deduction allowed from salary",
    "overtime pay calculation rules",
    "minimum wage for construction workers",
    "is salary slip mandatory",
    "who is responsible for wages if contractor defaults",
]

for q in test_queries:
    hits = search(q, top_k=2)
    print(f"\n  Q: {q!r}")
    for h in hits:
        p = h.payload
        print(f"    [§{p['section_number']}] {p['section_title'][:55]}  "
              f"(score={h.score:.3f})")

print("\n✓ Pipeline finished successfully.")