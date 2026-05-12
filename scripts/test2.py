import os
import json
import time
import csv
import re
import pickle
import random
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import numpy as np
from collections import Counter
from sklearn.metrics import classification_report, accuracy_score

# ── Imports RAG / index hybride ──────────────────────────────────────────────
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ── Imports pour ROUGE ──────────────────────────────────────────────────────
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("[!] rouge_score non installé. La similarité ROUGE sera remplacée par cosinus BGE.")

# ── Imports CrewAI / LangChain ────────────────────────────────────────────────
from crewai import Agent, Task, Crew, Process, LLM

# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION GLOBALE
# ════════════════════════════════════════════════════════════════════════════════

OPENROUTER_API_KEY = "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"
HF_TOKEN           = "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"
os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN
if not OPENROUTER_API_KEY:
    raise EnvironmentError("[FATAL] OPENROUTER_API_KEY non définie.")
if not HF_TOKEN:
    raise EnvironmentError("[FATAL] HF_TOKEN non définie.")

# ── Chemins base vectorielle BM25 + FAISS (nouvelle structure) ────────────────
HYBRID_INDEX_DIR = r"C:\Users\bfk\Desktop\FAISS-BM25\base vectorielle\data\base_faiss_BM25"
FAISS_INDEX_PATH = os.path.join(HYBRID_INDEX_DIR, "faiss_index.bin")
BM25_INDEX_PATH  = os.path.join(HYBRID_INDEX_DIR, "bm25_index.pkl")
METADATA_PATH    = os.path.join(HYBRID_INDEX_DIR, "metadata.pkl")

# ── Données de test ────────────────────────────────────────────────────────────
FAMILIES    = ["Emotet", "njRAT", "Lokibot", "Trickbot"]
LABELS_FILE = r"C:\Users\bfk\Desktop\FAISS-BM25\base vectorielle\data\public_labels.csv"
TEST_DIR    = r"C:\Users\bfk\Desktop\FAISS-BM25\base vectorielle\data\test-cleaning2"
OUTPUT_DIR  = "resultat"

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
RRF_K           = 60

_RUN_TIMESTAMP       = time.strftime("%Y%m%d_%H%M%S")
GLOBAL_CSV_OUTPUT    = os.path.join(OUTPUT_DIR, f"evaluation_globale_{_RUN_TIMESTAMP}.csv")
HALLUCINATION_LOG    = os.path.join(OUTPUT_DIR, "hallucinations.txt")
AGENT5_STATS_CSV     = os.path.join(OUTPUT_DIR, "agent5_statistics.csv")
PREDICTIONS_CSV      = os.path.join(OUTPUT_DIR, "predictions_details.csv")
REPORTS_DIR          = os.path.join(OUTPUT_DIR, "forensic_reports_bulk")
CHECKPOINT_FILE      = os.path.join(OUTPUT_DIR, "checkpoint.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════════
# LLMs
# ════════════════════════════════════════════════════════════════════════════════

llm_owl_alpha = LLM(
    model      = "openrouter/owl-alpha",
    api_key    = OPENROUTER_API_KEY,
    base_url   = "https://openrouter.ai/api/v1",
    extra_headers = {
        "HTTP-Referer": "http://localhost:3000",
        "X-Title"     : "AgenticRAG Malware Lab",
    },
)

llm_llama_70b = LLM(
    model      = "openai/gpt-oss-120b:free",
    api_key    = OPENROUTER_API_KEY,
    base_url   = "https://openrouter.ai/api/v1",
    extra_headers = {
        "HTTP-Referer": "http://localhost:3000",
        "X-Title"     : "AgenticRAG Malware Lab",
    },
)

# ════════════════════════════════════════════════════════════════════════════════
# PROMPT ANALYST — 5 SECTIONS (inchangé)
# ════════════════════════════════════════════════════════════════════════════════
ANALYST_PROMPT_5SEC = """
You are a senior malware analyst. Given this sandbox JSON report,
write a 5-section report in plain text, no markdown.

ABSOLUTE RULES:
- NEVER mention the malware family name anywhere in the report.
  Do not reference the "family" field from the JSON at all.
- NEVER use your external knowledge — every claim must come
  from the JSON data alone.
- NEVER use markdown (no ##, no **, no #, no bullets).
- NEVER use these terms: "process hollowing", "reflective loading",
  "DGA", "C2", "shellcode", "beacon", "dropper", "stager",
  "sandbox evasion" — unless that exact term appears in the JSON.
- Frame all inferences as: "One hypothesis is..."
- For anything not in the JSON: write "not observed in this telemetry"
- Titles as: "1. Executive Overview", "2. Behavioral Analysis", etc.
- Full prose paragraphs only. All 5 sections must always be complete.
- The COMPLETE report must remain under 500 words total.

SECTIONS:

1. Executive Overview
   SHA256, PE anomalies, checksum values, signed status,
   suspicious sections, imports count, general execution summary.

2. Behavioral Analysis
   Commands executed, API tags (EVASION/INJECTION/DISCOVERY/EXECUTION),
   mutexes, services started/created, notable file paths exactly
   as observed in the JSON.

3. System and Network Interaction
   Network-related APIs, domains, URIs, DLLs, host interaction
   artifacts strictly from the JSON.
   If network activity is absent, explicitly state it.

4. Persistence and Execution Assessment
   Services, registry keys, commands, or files related to persistence
   explicitly present in the JSON.
   If persistence is absent, provide cautious hypotheses only.

5. Uncertainty and Observational Limits
   Missing telemetry, unresolved ambiguities, limitations of the
   observed execution window. What remains unknown and which
   additional techniques would clarify those gaps.

JSON DATA:
{json_payload}
"""

# ════════════════════════════════════════════════════════════════════════════════
# CHARGEMENT UNIQUE DE L'INDEX HYBRIDE (FAISS + BM25 + MÉTADONNÉES)
# ════════════════════════════════════════════════════════════════════════════════

print("[*] Chargement de l'index hybride FAISS + BM25...")

_FAISS_INDEX  = None
_BM25_INDEX   = None
_METADATA     = None
_EMBED_MODEL  = None

try:
    _FAISS_INDEX = faiss.read_index(FAISS_INDEX_PATH)
    print(f"[+] FAISS : {_FAISS_INDEX.ntotal} vecteurs dim={_FAISS_INDEX.d}")
except Exception as e:
    print(f"[-] Erreur chargement FAISS : {e}")

try:
    with open(BM25_INDEX_PATH, "rb") as f:
        _BM25_INDEX = pickle.load(f)
    print("[+] BM25 : index chargé")
except Exception as e:
    print(f"[-] Erreur chargement BM25 : {e}")

try:
    with open(METADATA_PATH, "rb") as f:
        _METADATA = pickle.load(f)
    print(f"[+] Métadonnées : {len(_METADATA)} entrées")
except Exception as e:
    print(f"[-] Erreur chargement métadonnées : {e}")

try:
    print(f"[*] Chargement du modèle BGE-Large ({EMBEDDING_MODEL})...")
    _EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL)
    print("[+] Modèle d'embedding prêt")
except Exception as e:
    print(f"[-] Erreur chargement SentenceTransformer : {e}")

# ════════════════════════════════════════════════════════════════════════════════
# HELPERS — EMBEDDING (local)
# ════════════════════════════════════════════════════════════════════════════════

def _embed_text_local(text: str, prefix: str = "") -> np.ndarray | None:
    if _EMBED_MODEL is None or not text.strip():
        return None
    try:
        vec = _EMBED_MODEL.encode(
            prefix + text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)
    except Exception as e:
        print(f"   [-] Embedding error : {e}")
        return None

def embed_query(text: str) -> np.ndarray | None:
    return _embed_text_local(text, prefix="Represent this sentence for searching relevant passages: ")

def embed_passage(text: str) -> np.ndarray | None:
    return _embed_text_local(text, prefix="Represent this malware analysis passage: ")

def embed_long_json(json_text: str, max_chars: int = 1500) -> np.ndarray | None:
    text = str(json_text)
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end < len(text):
            cut = text.rfind(" ", start, end)
            cut = cut if cut != -1 else end
        else:
            cut = len(text)
        chunks.append(text[start:cut])
        start = cut + 1
    vectors = [v for c in chunks if (v := embed_query(c)) is not None]
    if not vectors:
        return None
    mean_vec = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean_vec)
    return (mean_vec / norm) if norm > 0 else mean_vec

# ════════════════════════════════════════════════════════════════════════════════
# RECHERCHE HYBRIDE (BM25 + FAISS) – top_k = 30
# ════════════════════════════════════════════════════════════════════════════════

def hybrid_search(query_text: str, top_k: int = 10, rrf_k: int = RRF_K) -> tuple[str, list[str]]:
    if _FAISS_INDEX is None or _BM25_INDEX is None or _METADATA is None:
        return "[-] Index hybride non chargé.", []

    n_candidates = min(top_k * 3, len(_METADATA))
    q_vec = embed_long_json(query_text)
    if q_vec is None:
        faiss_ranked = []
    else:
        q_np = q_vec.reshape(1, -1)
        _, ids = _FAISS_INDEX.search(q_np, n_candidates)
        faiss_ranked = [int(i) for i in ids[0] if i >= 0]

    tokens = query_text.lower().split()
    bm25_scores = _BM25_INDEX.get_scores(tokens)
    bm25_ranked = np.argsort(bm25_scores)[::-1][:n_candidates].tolist()

    rrf: dict[int, float] = {}
    for rank, idx in enumerate(faiss_ranked):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ranked):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    top_ids = sorted(rrf, key=lambda x: rrf[x], reverse=True)[:top_k]

    family_chunks: dict[str, list[str]] = {}
    for idx in top_ids:
        m = _METADATA[idx]
        family = m.get("family", "Unknown")
        text = m.get("text", "")
        family_chunks.setdefault(family, []).append(text)

    if not family_chunks:
        return "Aucune correspondance trouvée.", []

    primary_family = max(family_chunks, key=lambda k: len(family_chunks[k]))
    primary_texts = family_chunks[primary_family]
    full_profile = "\n\n[CHUNK CONTINUATION]\n\n".join(primary_texts)

    context_block = (
        f"=== VDB RECONSTRUCTED FULL REPORT FOR DETECTION ===\n"
        f"ASSOCIATED MALWARE FAMILY LABEL: {primary_family}\n"
        f"RECONSTRUCTED BEHAVIORAL PROFILE FROM CHUNKS:\n{full_profile}\n"
        f"==================================================\n"
    )
    secondary_summary = ""
    for fam, texts in family_chunks.items():
        if fam != primary_family:
            secondary_summary += f"\n--- Secondary family candidate: {fam} ({len(texts)} chunks) ---\n" + texts[0][:500] + "...\n"
    if secondary_summary:
        context_block += f"\n=== SECONDARY FAMILY CANDIDATES ===\n{secondary_summary}"

    raw_texts = [t for texts in family_chunks.values() for t in texts]
    return context_block, raw_texts

def query_faiss_vector_db(json_text: str, top_k: int = 30) -> tuple[str, list[str]]:
    return hybrid_search(json_text, top_k=top_k)

# ════════════════════════════════════════════════════════════════════════════════
# SIMILARITÉ SÉMANTIQUE (ROUGE par défaut, fallback cosinus)
# ════════════════════════════════════════════════════════════════════════════════

def calculate_semantic_similarity(text1: str, text2: str) -> float:
    if not text1.strip() or not text2.strip():
        return 0.0
    v1 = embed_passage(text1[:4000])
    v2 = embed_passage(text2[:4000])
    if v1 is None or v2 is None:
        return 0.0
    # Les vecteurs sont normalisés (normalize_embeddings=True)
    cosine_sim = float(np.dot(v1, v2))
    # On clamp dans [0,1] pour rester cohérent avec l'ancienne plage ROUGE-L
    return max(0.0, min(1.0, cosine_sim))
# ════════════════════════════════════════════════════════════════════════════════
# HELPERS GÉNÉRAUX
# ════════════════════════════════════════════════════════════════════════════════

def safe_kickoff(crew, min_length: int = 200, max_retries: int = 3, retry_delay: int = 15) -> str:
    last = ""
    for attempt in range(max_retries):
        try:
            res = crew.kickoff()
            text = res.raw if hasattr(res, "raw") else str(res)
            if len(text.strip()) >= min_length:
                return text
            print(f"   [⚠] Réponse courte ({len(text.strip())} < {min_length}), tentative {attempt+1}/{max_retries}")
            last = text
            time.sleep(retry_delay * (attempt + 1))
        except Exception as e:
            print(f"   [⚠] Erreur kickoff tentative {attempt+1}/{max_retries} : {e}")
            time.sleep(retry_delay * (attempt + 1))
    print("   [-] safe_kickoff : toutes tentatives épuisées.")
    return last

def extract_predicted_family(text: str) -> str:
    m = re.search(r"FINAL\s+VERDICT\s*[:\-]\s*\[?([a-zA-Z0-9_\-]+)\]?", text, re.IGNORECASE)
    if m:
        val = m.group(1).strip()
        for fam in FAMILIES:
            if val.lower() == fam.lower():
                return fam
    tail = text[-500:]
    for fam in FAMILIES:
        if fam.lower() in tail.lower():
            return fam
    for fam in FAMILIES:
        if fam.lower() in text.lower():
            return fam
    return "Unknown"

def save_checkpoint(idx, filename, predicted, ground_truth, is_correct):
    cp = {
        "last_idx": idx, "last_file": filename, "predicted": predicted,
        "ground_truth": ground_truth, "is_correct": is_correct,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
            json.dump(cp, f, indent=2)
    except Exception as e:
        print(f"   [-] Checkpoint save error : {e}")

def load_checkpoint() -> int:
    if not os.path.exists(CHECKPOINT_FILE):
        return -1
    try:
        with open(CHECKPOINT_FILE) as f:
            return json.load(f).get("last_idx", -1)
    except Exception:
        return -1

def clear_checkpoint():
    try:
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION TRIPLE (Agent 3) - MODIFIÉE POUR ACCEPTER full_json_str
# ════════════════════════════════════════════════════════════════════════════════

def triple_classification(verified_report: str, vector_db_context: str,
                           agent_classifier, log_fn=print,
                           max_extra_rounds: int = 3,
                           full_json_str: str = "") -> tuple[str, str]:
    classification_log = ""
    all_votes: list[str] = []

    def _run_one(round_num: int, context_extra: str = "") -> str:
        extra_block = f"\n\nPREVIOUS VOTES (for reference only): {context_extra}\n" if context_extra else ""
        json_block = f"\n\nFULL JSON DATA (original sandbox report):\n{full_json_str}\n" if full_json_str.strip() else ""
        prompt = f"""
You are a senior threat intelligence expert specializing in behavioral attribution.
Your task is to assign exactly ONE malware family from the list: {FAMILIES}.

Instructions:
- Base your decision on the verified forensic report, the VDB context blocks, and the FULL JSON DATA if provided.
- Do not mention any family that is not in the list.
- Do not use external knowledge.
- Output the final verdict on the very last line exactly as: FINAL VERDICT: [FamilyName]
- Do not add any extra text after that line.

Example of valid output:
...
FINAL VERDICT: Emotet

VERIFIED FORENSIC REPORT:
{verified_report}

VDB CONTEXT BLOCKS:
{vector_db_context}
{json_block}
{extra_block}
        """.strip()
        t = Task(description=prompt, expected_output="Attribution analysis ending with FINAL VERDICT: [Family]", agent=agent_classifier)
        crew = Crew(agents=[agent_classifier], tasks=[t], process=Process.sequential)
        raw = safe_kickoff(crew, min_length=50)
        fam = extract_predicted_family(raw)
        log_fn(f"   [A3] Round {round_num} → {fam}  (raw tail: {raw[-120:].strip()})")
        return fam

    for i in range(1, 4):
        fam = _run_one(i)
        all_votes.append(fam)
        classification_log += f"Round {i}: {fam}\n"
        time.sleep(5)

    counts = Counter(all_votes)
    distinct = len(set(all_votes))

    if distinct == 1:
        final = all_votes[0]
        classification_log += f"→ Consensus parfait (3/3) : {final}\n"
        log_fn(f"   [A3] Consensus 3/3 → {final}")
        return final, classification_log

    most_common, most_count = counts.most_common(1)[0]
    if most_count >= 2:
        classification_log += f"→ Majorité 2/3 : {most_common}\n"
        log_fn(f"   [A3] Majorité 2/3 → {most_common}")
        return most_common, classification_log

    log_fn(f"   [A3] Désaccord total ({counts}) — relances supplémentaires...")
    classification_log += f"Désaccord total {dict(counts)} — relances...\n"

    for extra in range(1, max_extra_rounds + 1):
        prev_str = ", ".join(f"Round{i+1}={v}" for i, v in enumerate(all_votes))
        fam = _run_one(3 + extra, context_extra=prev_str)
        all_votes.append(fam)
        classification_log += f"Extra round {extra}: {fam}\n"
        time.sleep(5)
        counts = Counter(all_votes)
        most_common, most_count = counts.most_common(1)[0]
        total_votes = len(all_votes)
        if most_count > total_votes / 2:
            classification_log += f"→ Consensus atteint après extra round {extra} : {most_common} ({most_count}/{total_votes})\n"
            log_fn(f"   [A3] Consensus extra {extra} → {most_common}")
            return most_common, classification_log

    final = counts.most_common(1)[0][0]
    classification_log += f"→ Fallback (vote le plus fréquent après {len(all_votes)} rounds) : {final}\n"
    log_fn(f"   [A3] Fallback → {final}")
    return final, classification_log

# ════════════════════════════════════════════════════════════════════════════════
# AGENTS CREWAI
# ════════════════════════════════════════════════════════════════════════════════

agent_1_reporter = Agent(
    role      = "Forensic Technical Writer",
    goal      = (
        "Generate a plain text behavioral report with exactly 5 structural sections, "
        "strictly without any markdown, headers, or bold tags. You MUST explain the "
        "malware's behavior: why it performs certain actions and how it achieves them."
    ),
    backstory = (
        "You are an expert static and dynamic report writer. Your reports must contain "
        "the following sections: 1. Executive Summary, 2. Detailed Behavioral Analysis, "
        "3. Indicators of Compromise (IoCs), 4. Why and How of Key Behaviors, 5. Conclusion. "
        "Never use markdown or list formatting. Write in full prose paragraphs."
    ),
    llm         = llm_owl_alpha,
    temperature = 0.1,
    verbose     = True,
)

agent_2_validator = Agent(
    role      = "Forensic Report Cross-Validation Auditor",
    goal      = (
        "Strictly cross-examine the generated forensic report against the source cleaned "
        "JSON to detect any hallucinations, missing behaviors, or unverified facts."
    ),
    backstory = (
        "You are a meticulous forensic auditor. Compare the text report with the raw JSON. "
        "Ensure every statement is 100% supported by the JSON and no major indicator is omitted."
    ),
    llm     = llm_llama_70b,
    verbose = True,
)

agent_3_classifier = Agent(
    role      = "Advanced Behavioral Attribution Expert",
    goal      = (
        f"Correlate the verified forensic report, the VDB context, and the FULL JSON DATA "
        f"to assign the correct malware family strictly from: {FAMILIES}."
    ),
    backstory = (
        "Senior cyber threat intelligence expert specialized in Trojan and Botnet discrimination. "
        "You always analyze the raw JSON report to uncover subtle indicators that may be missing "
        "from the summarized forensic report."
    ),
    llm     = llm_llama_70b,
    verbose = True,
)

agent_4_evaluator = Agent(
    role      = "Classification Evaluator & Quality Assessor",
    goal      = (
        "Evaluate the pipeline results, cross-reference ground truth data, and interpret "
        "performance metrics like precision, recall, and F1-score."
    ),
    backstory = "A strict quality assurance and data science evaluation agent.",
    llm     = llm_llama_70b,
    verbose = True,
)

# ════════════════════════════════════════════════════════════════════════════════
# INTERFACE GRAPHIQUE TKINTER
# ════════════════════════════════════════════════════════════════════════════════

class MalwareLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AgenticRAG Malware Lab — Hybrid BM25+FAISS v4.0")
        self.root.geometry("1440x880")
        self.root.configure(bg="#0F172A")
        self.selected_json_data = None
        self.selected_file_path = ""
        self.extracted_sha256 = ""
        self.ground_truth_family = "Unknown"
        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background="#0F172A", foreground="#E2E8F0", font=("Segoe UI", 10))
        style.configure("TFrame", background="#0F172A")
        style.configure("TLabel", background="#0F172A", foreground="#E2E8F0")
        style.configure("Notebook", background="#1E293B", borderwidth=0)
        style.configure("Notebook.Tab", background="#1E293B", foreground="#94A3B8", padding=[15,5], font=("Segoe UI",10,"bold"))
        style.map("Notebook.Tab", background=[("selected","#334155")], foreground=[("selected","#38BDF8")])

        hdr = tk.Frame(self.root, bg="#1E293B", height=70)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)
        tk.Label(hdr, text="⚡ AgenticRAG — BM25+FAISS Hybrid v4.0", bg="#1E293B", fg="#38BDF8", font=("Segoe UI",15,"bold")).pack(side=tk.LEFT, padx=20, pady=15)
        self.file_label = tk.Label(hdr, text="📂 No JSON file loaded", bg="#1E293B", fg="#64748B", font=("Consolas",10))
        self.file_label.pack(side=tk.LEFT, padx=15)
        btn_frame = tk.Frame(hdr, bg="#1E293B")
        btn_frame.pack(side=tk.RIGHT, padx=20)
        tk.Button(btn_frame, text="Load Sandbox JSON", bg="#0284C7", fg="white", font=("Segoe UI",10,"bold"), bd=0, padx=12, pady=6, cursor="hand2", command=self.load_json_file).pack(side=tk.LEFT, padx=5)
        self.run_button = tk.Button(btn_frame, text="▶ Run Pipeline", bg="#16A34A", fg="white", font=("Segoe UI",10,"bold"), bd=0, padx=12, pady=6, cursor="hand2", state=tk.DISABLED, command=self.start_analysis_thread)
        self.run_button.pack(side=tk.LEFT, padx=5)
        self.bulk_button = tk.Button(btn_frame, text="▶ Run Bulk Test", bg="#7C3AED", fg="white", font=("Segoe UI",10,"bold"), bd=0, padx=12, pady=6, cursor="hand2", command=self.start_bulk_test_thread)
        self.bulk_button.pack(side=tk.LEFT, padx=5)

        self.status_frame = ttk.Frame(self.root, padding=10)
        self.status_frame.pack(fill=tk.X, padx=15, pady=5)
        self.agent_boxes = {}
        agents_def = [("VDB","Hybrid BM25+FAISS"), ("A1","Report Generator"), ("A2","Forensic Validator"), ("A3","Triple Classifier"), ("A4","Metrics Evaluator")]
        for code, name in agents_def:
            box = tk.Frame(self.status_frame, bg="#1E293B", highlightbackground="#334155", highlightthickness=1)
            box.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5, pady=5)
            tk.Label(box, text=f"{code} • {name}", bg="#1E293B", fg="#94A3B8", font=("Segoe UI",9,"bold")).pack(anchor=tk.W, padx=10, pady=5)
            lbl = tk.Label(box, text="IDLE", bg="#1E293B", fg="#64748B", font=("Segoe UI",11,"bold"))
            lbl.pack(anchor=tk.W, padx=10, pady=2)
            self.agent_boxes[code] = lbl

        vf = tk.Frame(self.root, bg="#0F172A")
        vf.pack(fill=tk.X, padx=20, pady=5)
        self.lbl_gt = tk.Label(vf, text="Ground Truth: --", font=("Segoe UI",11,"bold"), fg="#FB923C", bg="#0F172A")
        self.lbl_gt.pack(side=tk.LEFT, padx=10)
        self.lbl_pred = tk.Label(vf, text="Predicted: --", font=("Segoe UI",11,"bold"), fg="#38BDF8", bg="#0F172A")
        self.lbl_pred.pack(side=tk.LEFT, padx=30)
        self.lbl_match = tk.Label(vf, text="Match: --", font=("Segoe UI",11,"bold"), fg="#E2E8F0", bg="#0F172A")
        self.lbl_match.pack(side=tk.LEFT, padx=10)
        self.lbl_bulk = tk.Label(vf, text="", font=("Segoe UI",11,"bold"), fg="#E2E8F0", bg="#0F172A")
        self.lbl_bulk.pack(side=tk.LEFT, padx=30)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        self.log_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.log_frame, text=" 🖥️ Terminal ")
        self.log_text = tk.Text(self.log_frame, bg="#020617", fg="#38BDF8", font=("Consolas",10), bd=0, padx=10, pady=10)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.report_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.report_frame, text=" 📄 Forensic Report ")
        self.report_text = tk.Text(self.report_frame, bg="#1E293B", fg="#F8FAFC", font=("Segoe UI Text",11), bd=0, padx=15, pady=15, wrap=tk.WORD)
        self.report_text.pack(fill=tk.BOTH, expand=True)
        self.eval_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.eval_frame, text=" 📊 Evaluation & Loops ")
        self.eval_text = tk.Text(self.eval_frame, bg="#0F172A", fg="#F1F5F9", font=("Consolas",11), bd=0, padx=15, pady=15)
        self.eval_text.pack(fill=tk.BOTH, expand=True)
        self.class_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.class_frame, text=" 🔍 A3 Triple Classification ")
        self.class_text = tk.Text(self.class_frame, bg="#0F172A", fg="#A5F3FC", font=("Consolas",11), bd=0, padx=15, pady=15)
        self.class_text.pack(fill=tk.BOTH, expand=True)

    def update_agent_status(self, code, status, color):
        self.agent_boxes[code].config(text=status, fg=color)
    def append_log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
    def append_class_log(self, msg):
        self.class_text.insert(tk.END, msg + "\n")
        self.class_text.see(tk.END)

    def _extract_hash_from_json(self, data) -> str:
        paths = [
            ["target", "file", "sha256"], ["meta", "sha256"], ["info", "sha256"], ["sha256"],
            ["target", "file", "md5"], ["md5"], ["file", "sha256"], ["file", "md5"]
        ]
        for path in paths:
            cur = data
            for key in path:
                if isinstance(cur, dict):
                    cur = cur.get(key)
                else:
                    break
            if isinstance(cur, str) and len(cur.strip()) > 0:
                candidate = cur.strip().lower()
                if len(candidate) in (32,40,64) and all(c in "0123456789abcdef" for c in candidate):
                    return candidate
        def recursive_search(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(k, str) and ("hash" in k.lower() or "sha" in k.lower()):
                        if isinstance(v, str) and len(v) in (32,40,64) and all(c in "0123456789abcdef" for c in v.lower()):
                            return v.lower()
                    res = recursive_search(v)
                    if res:
                        return res
            elif isinstance(obj, list):
                for item in obj:
                    res = recursive_search(item)
                    if res:
                        return res
            return None
        deep_hash = recursive_search(data)
        return deep_hash if deep_hash else ""

    def lookup_ground_truth(self, file_hash: str) -> str:
        if not os.path.exists(LABELS_FILE):
            return "Unknown"
        target = file_hash.strip().lower()
        if not target:
            return "Unknown"
        try:
            with open(LABELS_FILE, encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if row and len(row) >= 2 and row[0].strip().lower() == target:
                        return row[1].strip()
        except Exception:
            pass
        return "Unknown"

    def load_json_file(self):
        path = filedialog.askopenfilename(filetypes=[("JSON Files", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.selected_json_data = data
            self.selected_file_path = path
            fname = os.path.basename(path)
            hash_val = self._extract_hash_from_json(data)
            if hash_val:
                self.extracted_sha256 = hash_val
            else:
                self.extracted_sha256 = os.path.splitext(fname)[0].lower()
            self.ground_truth_family = self.lookup_ground_truth(self.extracted_sha256)
            self.file_label.config(text=f"📂 {fname}", fg="#38BDF8")
            self.lbl_gt.config(text=f"Ground Truth: {self.ground_truth_family}", fg="#FB923C")
            self.run_button.config(state=tk.NORMAL)
            self.append_log(f"[+] Loaded : {fname}  hash={self.extracted_sha256}  gt={self.ground_truth_family}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ── Validation loops (reçoit le JSON complet) ─────────────────────────────
    def execute_validation_loops(self, initial_report, full_json_str, sample_id="unknown"):
        """
        Boucle de validation améliorée avec comptage des hallucinations,
        omissions et violations de règles. Reçoit le JSON complet (non compressé).
        """
        current_report = initial_report
        loop_logs = ""
        total_h = total_o = 0
        loop_number = 0
        MAX_EXTRA_LOOPS = 10

        while True:
            loop_number += 1
            self.append_log(f"   [→] A2 — Loop {loop_number}...")

            prompt_validation = f"""
You are the Forensic Report Cross-Validation Auditor.
You have the FULL JSON data (no compression) and the generated report to audit.

FULL JSON DATA:
{full_json_str}

CURRENT REPORT TEXT:
{current_report}

AUDIT TASKS:
1. Find every statement NOT supported by the JSON → Hallucinations.
2. Find every critical indicator in the JSON MISSING from the report → Omissions.
3. Find any RULE VIOLATIONS: forbidden terms (process hollowing, C2, shellcode,
   reflective loading, DGA, beacon, dropper, stager, sandbox evasion),
   markdown symbols (**, ##, *, #, bullets), or family name mentioned.
4. Rewrite the full corrected 5-section report fixing all issues.
   Plain text only, no markdown, under 500 words.

OUTPUT FORMAT (plain text, no markdown):
[CRITICAL METRICS]
HALLUCINATIONS: <integer>
OMISSIONS: <integer>
RULE_VIOLATIONS: <integer>
[END METRICS]

[HALLUCINATION DETAILS]
<exact quote — reason — correction>
[END HALLUCINATION DETAILS]

[REVISED VERIFIED REPORT]
<Full corrected 5-section plain text report>
"""
            t_val = Task(description=prompt_validation,
                         expected_output="Audit metrics and corrected 5-section report.",
                         agent=agent_2_validator)
            crew_val = Crew(agents=[agent_2_validator], tasks=[t_val], process=Process.sequential)
            val_result = safe_kickoff(crew_val, min_length=100)

            h_match = re.search(r'HALLUCINATIONS:\s*(\d+)', val_result, re.IGNORECASE)
            o_match = re.search(r'OMISSIONS:\s*(\d+)', val_result, re.IGNORECASE)
            v_match = re.search(r'RULE_VIOLATIONS:\s*(\d+)', val_result, re.IGNORECASE)
            h_count = int(h_match.group(1)) if h_match else 0
            o_count = int(o_match.group(1)) if o_match else 0
            v_count = int(v_match.group(1)) if v_match else 0

            total_h += h_count
            total_o += o_count
            loop_logs += (f"--- LOOP {loop_number} ---\n"
                          f"Hallucinations: {h_count} | Omissions: {o_count} | "
                          f"Rule violations: {v_count}\n\n")

            hall_match = re.search(r'\[HALLUCINATION DETAILS\](.*?)\[END HALLUCINATION DETAILS\]',
                                   val_result, re.DOTALL | re.IGNORECASE)
            hall_details = hall_match.group(1).strip() if hall_match else ""

            if h_count > 0 or v_count > 0:
                self._save_hallucination_log(sample_id, loop_number, h_count, o_count,
                                             hall_details, total_h, total_o)
                self.append_log(f"   [⚠] Loop {loop_number}: {h_count} hall, "
                                f"{o_count} omit, {v_count} rule violations → corrigés.")

            report_split = re.split(r'\[REVISED VERIFIED REPORT\]', val_result, flags=re.IGNORECASE)
            if len(report_split) > 1:
                current_report = report_split[1].strip()

            if loop_number >= 3:
                if h_count == 0 and v_count == 0:
                    self.append_log(f"   [✅] Rapport VALIDE après {loop_number} boucle(s).")
                    break
                elif loop_number >= (3 + MAX_EXTRA_LOOPS):
                    self.append_log(f"   [⚠] Limite {3+MAX_EXTRA_LOOPS} boucles atteinte.")
                    break

        is_valid = (h_count == 0 and v_count == 0)
        validity_label = "VALIDE ✅" if is_valid else f"NON-VALIDE ❌ ({h_count} hall, {v_count} violations)"
        loop_logs += (f"\n{'='*60}\n"
                      f"TOTAL HALLUCINATIONS : {total_h}\n"
                      f"TOTAL OMISSIONS      : {total_o}\n"
                      f"BOUCLES EFFECTUÉES   : {loop_number}\n"
                      f"TAUX HALL/BOUCLE     : {total_h/loop_number:.2f}\n"
                      f"STATUT FINAL         : {validity_label}\n"
                      f"{'='*60}\n")

        self._save_hallucination_summary(sample_id, loop_number, total_h, total_o, is_valid)
        clean_loops = loop_number - min(loop_number, total_h)
        coverage_score = max(0.0, min(1.0, clean_loops / loop_number if loop_number > 0 else 0.0))
        return current_report, loop_logs, total_h, total_o, coverage_score, loop_number, is_valid

    # ── Hallucination persistence ──────────────────────────────────────────────
    def _save_hallucination_log(self, sample_id, loop_num, h, o, details, cum_h, cum_o):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(HALLUCINATION_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*70}\n[{ts}] Sample={sample_id} Loop={loop_num} H={h} O={o} cumH={cum_h} cumO={cum_o}\n")
            f.write(details or "(no details)")
            f.write(f"\n{'='*70}\n")
    def _save_hallucination_summary(self, sample_id, loops, total_h, total_o, is_valid):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(HALLUCINATION_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n{'#'*70}\n[SUMMARY {ts}] {sample_id} loops={loops} H={total_h} O={total_o} valid={'YES' if is_valid else 'NO'}\n{'#'*70}\n")

    # ── Pipeline (single file) – JSON complet envoyé ──────────────────────────
    def start_analysis_thread(self):
        threading.Thread(target=self.run_analysis_pipeline, daemon=True).start()

    def run_analysis_pipeline(self):
        self.append_log("\n[*] === Pipeline AgenticRAG v4.0 Hybrid ===")
        # JSON complet (non compressé)
        full_json_str = json.dumps(self.selected_json_data, indent=2, ensure_ascii=False)
        self.append_log(f"[*] JSON complet : {len(full_json_str)} caractères")

        # VDB
        self.update_agent_status("VDB", "WORKING", "#38BDF8")
        self.append_log("[*] Recherche hybride BM25+FAISS (top_k=30)...")
        vdb_context, raw_refs = query_faiss_vector_db(full_json_str, top_k=30)
        ref_text = raw_refs[0] if raw_refs else ""
        self.update_agent_status("VDB", "DONE ✓", "#22C55E")

        # Agent 1 — génération rapport 5 sections (JSON complet)
        self.update_agent_status("A1", "WORKING", "#38BDF8")
        self.append_log("[*] Agent 1 — Génération rapport 5 sections (why/how)...")
        prompt_a1 = ANALYST_PROMPT_5SEC.format(json_payload=full_json_str)
        t1 = Task(
            description=prompt_a1,
            expected_output="5-section plain-text forensic report.",
            agent=agent_1_reporter,
        )
        crew1 = Crew(agents=[agent_1_reporter], tasks=[t1])
        report0 = safe_kickoff(crew1, min_length=500)
        self.update_agent_status("A1", "DONE ✓", "#22C55E")

        # Agent 2 — validation (JSON complet)
        self.update_agent_status("A2", "WORKING", "#38BDF8")
        verified, val_logs, total_h, total_o, coverage, loops, is_valid = \
            self.execute_validation_loops(report0, full_json_str, self.extracted_sha256)
        self.update_agent_status("A2", "DONE ✓", "#22C55E")

        # Agent 3 — Triple classification (avec full_json_str)
        self.update_agent_status("A3", "WORKING", "#38BDF8")
        self.append_log("[*] Agent 3 — Classification triple avec Llama-3-70B...")
        self.class_text.delete("1.0", tk.END)
        self.append_class_log("=== TRIPLE CLASSIFICATION LOG ===\n")
        predicted_family, class_log = triple_classification(
            verified, vdb_context, agent_3_classifier,
            log_fn=self.append_log,
            full_json_str=full_json_str   # <-- NOUVEAU
        )
        self.append_class_log(class_log)
        self.update_agent_status("A3", "DONE ✓", "#22C55E")

        # Métriques
        semantic_sim = calculate_semantic_similarity(verified, ref_text)
        is_correct = predicted_family.strip().lower() == self.ground_truth_family.strip().lower()
        self.lbl_pred.config(text=f"Predicted: {predicted_family}", fg="#38BDF8")
        self.lbl_match.config(text="Match: ✅ TRUE" if is_correct else "Match: ❌ FALSE", fg="#22C55E" if is_correct else "#EF4444")

        # Agent 4
        self.update_agent_status("A4", "WORKING", "#38BDF8")
        t4 = Task(
            description=(
                "Generate a structured performance evaluation card (no markdown).\n"
                f"Predicted: {predicted_family}\nGround Truth: {self.ground_truth_family}\n"
                f"Alignment Score: {coverage:.4f}\nValidation Loops: {loops}\n"
                f"Total Hallucinations: {total_h}\nTotal Omissions: {total_o}\n"
                f"Report Valid: {'YES' if is_valid else 'NO'}\n"
                f"Similarity Score (ROUGE-L/cos): {semantic_sim:.4f}\n"
                f"Classification Log:\n{class_log}"
            ),
            expected_output="Quality validation card.",
            agent=agent_4_evaluator,
        )
        crew4 = Crew(agents=[agent_4_evaluator], tasks=[t4])
        eval_res = safe_kickoff(crew4, min_length=100)
        self.update_agent_status("A4", "DONE ✓", "#22C55E")

        # Sauvegardes
        self._save_agent_stats_row(os.path.basename(self.selected_file_path), self.extracted_sha256, self.ground_truth_family, predicted_family, is_correct, loops, total_h, total_o, coverage, semantic_sim, is_valid, eval_res + "\n\n" + class_log)
        report_path = os.path.join(OUTPUT_DIR, f"forensic_report_{self.extracted_sha256}.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(verified)
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END, f"🔬 Similarité (ROUGE-L/cos) : {semantic_sim:.2%}\n📋 Validation A2 : {'✅ VALIDE' if is_valid else '❌ NON-VALIDE'} ({loops} boucles, {total_h} hallucinations)\n🎯 Classification A3 (triple) : {predicted_family}\n\n" + verified)
        self.eval_text.delete("1.0", tk.END)
        self.eval_text.insert(tk.END, f"📊 EVALUATION\n{'='*60}\n{val_logs}\n\nAlignment: {coverage:.2%}\n\n{eval_res}")
        self.append_log(f"\n✅ Pipeline terminé — Prédit: {predicted_family} | GT: {self.ground_truth_family} | Match: {is_correct}")

    # ── Bulk test – tous les fichiers JSON du dossier test-cleaning ───────────
    def start_bulk_test_thread(self):
        self.bulk_button.config(state=tk.DISABLED)
        threading.Thread(target=self.run_bulk_evaluation, daemon=True).start()

    def run_bulk_evaluation(self):
        self.append_log("\n🚀 DÉMARRAGE DU BULK TEST HYBRIDE BM25+FAISS (top_k=30) – TOUS les fichiers test-cleaning...")
        gt_table = {}
        if os.path.exists(LABELS_FILE):
            with open(LABELS_FILE, encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if row and len(row) >= 2:
                        gt_table[row[0].strip().lower()] = row[1].strip()
        if not os.path.exists(TEST_DIR):
            self.append_log("[-] Dossier de test introuvable.")
            self.bulk_button.config(state=tk.NORMAL)
            return

        # Liste TOUS les fichiers JSON (sans limitation)
        all_json = [f for f in os.listdir(TEST_DIR) if f.endswith(".json")]
        if not all_json:
            self.append_log("[-] Aucun fichier JSON trouvé dans test-cleaning.")
            self.bulk_button.config(state=tk.NORMAL)
            return

        selected = all_json   # on prend tout
        self.append_log(f"[*] {len(selected)} fichiers JSON trouvés.")

        start_idx = max(0, load_checkpoint() + 1)
        if start_idx > 0:
            self.append_log(f"[*] Reprise depuis checkpoint idx={start_idx}")

        y_true, y_pred, results_log = [], [], []

        for idx, fname in enumerate(selected):
            if idx < start_idx:
                self.append_log(f"   [SKIP] {fname}")
                continue

            fpath = os.path.join(TEST_DIR, fname)
            self.append_log(f"\n→ [{idx+1}/{len(selected)}] {fname}")
            self.lbl_bulk.config(text=f"[{idx+1}/{len(selected)}] ...", fg="#94A3B8")

            predicted_family = "Unknown"
            total_loops_run = total_h = total_o = 0
            coverage = semantic_sim = 0.0
            is_valid = False
            eval_summary = ""

            try:
                with open(fpath, encoding="utf-8") as f:
                    data = json.load(f)
                sha = self._extract_hash_from_json(data)
                if not sha:
                    sha = os.path.splitext(fname)[0].lower()
                gt = gt_table.get(sha, "Unknown")
                # JSON complet
                full_json_str = json.dumps(data, indent=2, ensure_ascii=False)
                self.append_log(f"   JSON size: {len(full_json_str)} chars  |  hash={sha}  GT={gt}")
                # VDB
                vdb_context, raw_refs = query_faiss_vector_db(full_json_str, top_k=30)
                ref_text = raw_refs[0] if raw_refs else ""
                # Agent 1
                prompt_a1 = ANALYST_PROMPT_5SEC.format(json_payload=full_json_str)
                t1 = Task(description=prompt_a1, expected_output="5-section forensic report.", agent=agent_1_reporter)
                crew1 = Crew(agents=[agent_1_reporter], tasks=[t1])
                report0 = safe_kickoff(crew1, min_length=500)
                # Agent 2
                verified, _, total_h, total_o, coverage, total_loops_run, is_valid = \
                    self.execute_validation_loops(report0, full_json_str, sample_id=sha)
                self._save_bulk_forensic_report(sha, verified)
                # Agent 3 (avec full_json_str)
                self.append_log(f"   [A3] Triple classification...")
                predicted_family, class_log = triple_classification(
                    verified, vdb_context, agent_3_classifier,
                    log_fn=self.append_log,
                    full_json_str=full_json_str   # <-- NOUVEAU
                )
                self.append_class_log(f"\n[{fname}]\n{class_log}")
                semantic_sim = calculate_semantic_similarity(verified, ref_text)
                # Agent 4
                t4 = Task(description=f"Generate quality validation card (no markdown).\nPredicted={predicted_family} GT={gt} Coverage={coverage:.4f} Loops={total_loops_run} H={total_h} O={total_o} Valid={'YES' if is_valid else 'NO'} Sim={semantic_sim:.4f}\nClassification log:\n{class_log}", expected_output="Quality card.", agent=agent_4_evaluator)
                crew4 = Crew(agents=[agent_4_evaluator], tasks=[t4])
                eval_summary = safe_kickoff(crew4, min_length=100)
                is_correct = predicted_family.lower() == gt.lower()
                y_true.append(gt.lower())
                y_pred.append(predicted_family.lower())
                results_log.append([fname, sha, gt, predicted_family, "TRUE" if is_correct else "FALSE", total_h, total_o, f"{coverage:.4f}", total_loops_run, f"{semantic_sim:.4f}", "VALID" if is_valid else "NON-VALID"])
                self._save_agent_stats_row(fname, sha, gt, predicted_family, is_correct, total_loops_run, total_h, total_o, coverage, semantic_sim, is_valid, eval_summary + "\n\n" + class_log)
                self._save_predictions_row(sha, predicted_family, gt, is_correct)
                save_checkpoint(idx, fname, predicted_family, gt, is_correct)
                color = "#22C55E" if is_correct else "#EF4444"
                mark = "✅" if is_correct else "❌"
                self.lbl_bulk.config(text=f"[{idx+1}/{len(selected)}] {fname[:30]} → {predicted_family} {mark}", fg=color)
                self.append_log(f"   → Verdict={predicted_family} GT={gt} Match={'✅' if is_correct else '❌'} H={total_h} Loops={total_loops_run} Valid={'✅' if is_valid else '❌'}")
            except Exception as exc:
                self.append_log(f"   [-] ERREUR {fname}: {exc}")
                results_log.append([fname, "ERROR", "Unknown", "Unknown", "FALSE", 0, 0, "0.0000", 0, "0.0000", "ERROR"])
                self.lbl_bulk.config(text=f"[{idx+1}] {fname[:30]} → ERROR", fg="#F59E0B")
            delay = random.uniform(15, 25)
            self.append_log(f"   [*] Pause {delay:.1f}s...")
            time.sleep(delay)

        # Rapport final
        try:
            valid_true = [y for y in y_true if y != "unknown"]
            valid_pred = [y_pred[i] for i, y in enumerate(y_true) if y != "unknown"]
            acc = accuracy_score(valid_true, valid_pred) if valid_true else 0.0
            rep = classification_report(valid_true, valid_pred, labels=[f.lower() for f in FAMILIES], output_dict=True, zero_division=0) if valid_true else {}
            with open(GLOBAL_CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["=== DETAILS PAR ECHANTILLON ==="])
                w.writerow(["Filename", "Hash", "GT", "Predicted", "IsCorrect", "H", "O", "Alignment", "Loops", "Sim", "Validity"])
                w.writerows(results_log)
                w.writerow([])
                w.writerow(["=== MÉTRIQUES FINALES ==="])
                w.writerow(["Family", "Precision", "Recall", "F1", "Support"])
                for fam in FAMILIES:
                    k = fam.lower()
                    if k in rep:
                        w.writerow([fam, f"{rep[k]['precision']:.4f}", f"{rep[k]['recall']:.4f}", f"{rep[k]['f1-score']:.4f}", int(rep[k]['support'])])
                if rep:
                    w.writerow([])
                    w.writerow(["Macro Avg", f"{rep['macro avg']['precision']:.4f}", f"{rep['macro avg']['recall']:.4f}", f"{rep['macro avg']['f1-score']:.4f}"])
                    w.writerow(["Accuracy", "", "", f"{acc:.4f}"])
            clear_checkpoint()
            self.append_log(f"\n✅ Bulk terminé — Accuracy={acc:.2%} sur {len(valid_true)} fichiers")
            self.lbl_bulk.config(text=f"✅ DONE — Accuracy={acc:.2%}", fg="#22C55E")
        except Exception as e:
            self.append_log(f"[-] Erreur CSV final : {e}")
        self.bulk_button.config(state=tk.NORMAL)

    # ── CSV helpers ───────────────────────────────────────────────────────────
    def _save_agent_stats_row(self, fname, sha, gt, pred, is_correct, loops, h, o, alignment, sim, valid, summary):
        exists = os.path.exists(AGENT5_STATS_CSV)
        with open(AGENT5_STATS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(["Timestamp", "File", "Hash", "GT", "Predicted", "IsCorrect", "Loops", "H", "O", "Alignment", "Sim", "Valid", "Summary"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), fname, sha, gt, pred, "TRUE" if is_correct else "FALSE", loops, h, o, f"{alignment:.4f}", f"{sim:.4f}", "VALID" if valid else "NON-VALID", summary.replace("\n", " | ")[:600]])
    def _save_predictions_row(self, sha, pred, gt, is_correct):
        exists = os.path.exists(PREDICTIONS_CSV)
        with open(PREDICTIONS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(["SHA256", "Predicted", "GroundTruth", "IsCorrect"])
            w.writerow([sha, pred, gt, "TRUE" if is_correct else "FALSE"])
    def _save_bulk_forensic_report(self, sha, report_text):
        path = os.path.join(REPORTS_DIR, f"forensic_{sha}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report_text)

# ════════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    root = tk.Tk()
    app = MalwareLabApp(root)
    root.mainloop()