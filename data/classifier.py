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

# Importations pour le RAG et FAISS
import faiss
from langchain_huggingface import HuggingFaceEndpointEmbeddings

# Importations pour l'orchestration d'agents (CrewAI / LangChain)
from crewai import Agent, Task, Crew, Process, LLM

# BM25
from rank_bm25 import BM25Okapi

# ============================================================
OPENROUTER_API_KEY = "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"
HF_TOKEN = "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"

if not OPENROUTER_API_KEY:
    raise EnvironmentError("[FATAL] OPENROUTER_API_KEY non définie.")
if not HF_TOKEN:
    raise EnvironmentError("[FATAL] HF_TOKEN non définie.")

llm_oss_120b = LLM(
    model="openai/gpt-oss-120b:free",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    extra_headers={"HTTP-Referer": "http://localhost:3000", "X-Title": "AgenticRAG Malware Lab"}
)

llm_owl_alpha = LLM(
    model="openrouter/owl-alpha",
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    extra_headers={"HTTP-Referer": "http://localhost:3000", "X-Title": "AgenticRAG Malware Lab"}
)

FAMILIES    = ["Emotet", "njRAT", "Lokibot", "Trickbot"]
LABELS_FILE = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\public_labels.csv"
TEST_DIR    = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\test-cleaning"
OUTPUT_DIR  = "resultat"

_RUN_TIMESTAMP    = time.strftime("%Y%m%d_%H%M%S")
GLOBAL_CSV_OUTPUT = os.path.join(OUTPUT_DIR, f"evaluation_globale_200_{_RUN_TIMESTAMP}.csv")

HALLUCINATION_LOG_FILE = os.path.join(OUTPUT_DIR, "hallucinations.txt")
AGENT5_STATS_CSV       = os.path.join(OUTPUT_DIR, "agent5_statistics.csv")
PREDICTIONS_CSV        = os.path.join(OUTPUT_DIR, "predictions_details.csv")
REPORTS_DIR            = os.path.join(OUTPUT_DIR, "forensic_reports_bulk")
CHECKPOINT_FILE        = os.path.join(OUTPUT_DIR, "checkpoint.json")

FAISS_INDEX_PATH = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\base_faiss_BM25\faiss_index.bin"
FAISS_PKL_PATH   = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\base_faiss_BM25\metadata.pkl"
BM25_PKL_PATH    = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\base_faiss_BM25\bm25_index.pkl"
BM25_TOK_PATH    = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\base_faiss_BM25\bm25_tokenized.pkl"

for _d in [OUTPUT_DIR, REPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ============================================================
# CHARGEMENT UNIQUE : FAISS + BM25 + METADATA
# ============================================================
print("[*] Chargement FAISS + BM25 + metadata...")
_FAISS_INDEX       = None
_FAISS_STORED_DATA = None
_BM25_INDEX        = None

if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_PKL_PATH):
    try:
        _FAISS_INDEX = faiss.read_index(FAISS_INDEX_PATH)
        with open(FAISS_PKL_PATH, "rb") as _f:
            _FAISS_STORED_DATA = pickle.load(_f)
        print(f"[+] FAISS : {_FAISS_INDEX.ntotal} vecteurs, dim={_FAISS_INDEX.d}")
    except Exception as _e:
        print(f"[-] Erreur FAISS : {_e}")
else:
    print("[-] Fichiers FAISS introuvables.")

if os.path.exists(BM25_PKL_PATH):
    try:
        with open(BM25_PKL_PATH, "rb") as _f:
            _BM25_INDEX = pickle.load(_f)
        print(f"[+] BM25 : corpus_size={_BM25_INDEX.corpus_size}")
    except Exception as _e:
        print(f"[-] Erreur BM25 : {_e}")
else:
    print("[-] Fichier BM25 introuvable.")

# ============================================================
print("[*] Connexion BGE-LARGE...")
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN
hf_embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="BAAI/bge-large-en-v1.5",
    huggingfacehub_api_token=HF_TOKEN
)


# ============================================================
# COMPRESSION INTELLIGENTE DU JSON
# ============================================================
# POURQUOI cette fonction est indispensable :
# ─────────────────────────────────────────────────────────────
# Le JSON brut fait ~54 000 tokens à cause du champ "keys"
# (1380 clés de registre dont 431 entrées Fusion répétitives
# et 389 miroirs Wow6432Node inutiles).
#
# Stratégie : on garde 100% des données critiques pour l'analyse
# (sha256, pe_anomalies, api_calls, commands, files, mutexes,
# network, services) et on compresse uniquement "keys" en
# groupant les préfixes répétitifs → de ~46 000 tokens à ~2 000.
# Le LLM reçoit ainsi TOUTES les informations utiles sans
# troncature silencieuse.
# ─────────────────────────────────────────────────────────────
def compress_json_for_llm(data: dict) -> str:
    """
    Retourne une représentation JSON compressée qui préserve
    100% des champs analytiquement importants et compresse
    uniquement le champ 'keys' (registre) par groupement.
    """
    keys_raw = data.get("keys", [])

    # Grouper les clés de registre par préfixe (4 niveaux)
    prefix_groups = Counter()
    security_keys = []   # clés liées à Defender / sécurité → toujours gardées intégralement
    service_keys  = []   # clés liées aux services → toujours gardées
    other_sample  = []   # échantillon des autres clés importantes

    SECURITY_PATTERNS = [
        "defender", "windefend", "bfe", "firewall", "security center",
        "antispyware", "antivirus", "disablenotifications", "wdboot",
        "wdfilter", "wdnisdrv", "mpssvc"
    ]
    SERVICE_PATTERNS = [
        "\\services\\", "\\currentcontrolset\\", "\\controlset001\\"
    ]

    for k in keys_raw:
        k_lower = k.lower()
        # Clés sécurité : toujours gardées
        if any(p in k_lower for p in SECURITY_PATTERNS):
            security_keys.append(k)
            continue
        # Clés services : toujours gardées
        if any(p in k_lower for p in SERVICE_PATTERNS):
            service_keys.append(k)
            continue
        # Fusion / Wow6432Node / NativeImages : juste compter
        if any(noise in k for noise in ["\\Fusion\\", "Wow6432Node", "NativeImages_v2"]):
            parts = k.split("\\")
            prefix = "\\".join(parts[:5]) if len(parts) >= 5 else k
            prefix_groups[prefix] += 1
            continue
        # Autres : garder les 150 premières pour représentativité
        if len(other_sample) < 150:
            other_sample.append(k)

    # Reconstruction du champ keys compressé
    keys_compressed = {
        "security_relevant_keys":   security_keys,
        "service_related_keys":     list(dict.fromkeys(service_keys)),   # dédoublonnés
        "other_keys_sample":        other_sample,
        "noise_groups_summary": [
            f"{prefix}\\... ({count} entries)"
            for prefix, count in prefix_groups.most_common(20)
        ],
        "total_keys_in_json":       len(keys_raw),
        "NOTE": (
            "keys field compressed: security/service keys kept in full, "
            "repetitive Fusion/Wow6432Node/NativeImages groups summarized. "
            "All api_calls, commands, files, mutexes, network fields are COMPLETE."
        )
    }

    # Reconstruire le dict complet avec keys compressé
    compressed = {k: v for k, v in data.items() if k != "keys"}
    compressed["keys"] = keys_compressed

    result = json.dumps(compressed, ensure_ascii=False, indent=2)

    # Log de compression
    original_tokens   = len(json.dumps(data)) // 4
    compressed_tokens = len(result) // 4
    print(f"   [JSON] {original_tokens:,} tokens → {compressed_tokens:,} tokens "
          f"(réduction {100*(1-compressed_tokens/original_tokens):.0f}%) "
          f"— api_calls/files/commands/mutexes/network: COMPLETS")
    return result


# ============================================================
# PROMPT ANALYST — 5 SECTIONS
# ============================================================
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


# ============================================================
# EMBED HELPERS
# ============================================================
def embed_full_json(json_text, max_chars_per_chunk=1500):
    text = str(json_text)
    query_instruction = "Represent this sentence for searching relevant passages: "
    chunks, start = [], 0
    while start < len(text):
        end = start + max_chars_per_chunk
        if end < len(text):
            cut = text.rfind(' ', start, end)
            cut = cut if cut != -1 else end
            chunks.append(text[start:cut])
            start = cut + 1
        else:
            chunks.append(text[start:])
            break
    if not chunks:
        return None
    vectors = []
    for chunk in chunks:
        try:
            vec = hf_embeddings.embed_query(query_instruction + chunk)
            if vec:
                arr = np.array(vec, dtype=np.float32)
                if arr.ndim == 2: arr = arr[0]
                vectors.append(arr)
        except Exception:
            continue
    if not vectors:
        return None
    mean_vec = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm > 0:
        mean_vec = mean_vec / norm
    return mean_vec


def embed_full_text(text, max_chars_per_chunk=1500):
    if not text.strip():
        return None
    chunks, start = [], 0
    while start < len(text):
        end = start + max_chars_per_chunk
        if end < len(text):
            cut = text.rfind(' ', start, end)
            cut = cut if cut != -1 else end
            chunks.append(text[start:cut])
            start = cut + 1
        else:
            chunks.append(text[start:])
            break
    vectors = []
    for chunk in chunks:
        try:
            vec = hf_embeddings.embed_query(chunk)
            if vec:
                arr = np.array(vec, dtype=np.float32)
                if arr.ndim == 2: arr = arr[0]
                vectors.append(arr)
        except Exception:
            continue
    if not vectors:
        return None
    mean_vec = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm > 0:
        mean_vec = mean_vec / norm
    return mean_vec


# ============================================================
def safe_kickoff(crew, min_length=200, max_retries=3, retry_delay=15):
    last_result = ""
    for attempt in range(max_retries):
        try:
            res  = crew.kickoff()
            text = res.raw if hasattr(res, 'raw') else str(res)
            if len(text.strip()) >= min_length:
                return text
            print(f"   [⚠] Réponse trop courte ({len(text.strip())} < {min_length}), "
                  f"tentative {attempt+1}/{max_retries}...")
            last_result = text
            time.sleep(retry_delay * (attempt + 1))
        except Exception as e:
            print(f"   [⚠] Erreur kickoff {attempt+1}/{max_retries} : {e}")
            time.sleep(retry_delay * (attempt + 1))
    print("   [-] safe_kickoff : toutes les tentatives échouées.")
    return last_result


# ============================================================
# RECHERCHE HYBRIDE FAISS + BM25 (RRF)
# ============================================================
def query_faiss_vector_db(json_text, top_k=15, rrf_k=60):
    """
    Recherche hybride : FAISS (dense) + BM25 (sparse) → fusion RRF.
    score(i) = 1/(rrf_k + rank_faiss) + 1/(rrf_k + rank_bm25)
    Lecture metadata : dict Python avec clés id/sha256/family/text.
    """
    for attempt in range(3):
        try:
            if _FAISS_INDEX is None or _FAISS_STORED_DATA is None:
                return "[-] Index FAISS non chargé.", []

            n_candidates = min(top_k * 3, len(_FAISS_STORED_DATA))

            # ── Dense (FAISS) ───────────────────────────────────
            mean_vec = embed_full_json(json_text)
            if mean_vec is None:
                return "[-] Embedding vide.", []

            query_np = mean_vec.reshape(1, -1).astype('float32')
            if query_np.shape[1] != _FAISS_INDEX.d:
                return f"[-] Dimension mismatch: {_FAISS_INDEX.d} vs {query_np.shape[1]}.", []

            _, faiss_ids = _FAISS_INDEX.search(query_np, n_candidates)

            # ── Sparse (BM25) ───────────────────────────────────
            bm25_ids = []
            if _BM25_INDEX is not None:
                bm25_scores = _BM25_INDEX.get_scores(json_text.lower().split())
                bm25_ids    = np.argsort(bm25_scores)[::-1][:n_candidates].tolist()

            # ── RRF Fusion ──────────────────────────────────────
            rrf = {}
            for rank, idx in enumerate(faiss_ids[0]):
                if idx >= 0:
                    rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
            for rank, idx in enumerate(bm25_ids):
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

            top_ids = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]

            # ── Récupération textes ─────────────────────────────
            family_chunks, reconstructed_texts = {}, []
            for idx, _ in top_ids:
                if idx >= len(_FAISS_STORED_DATA):
                    continue
                doc = _FAISS_STORED_DATA[idx]
                if isinstance(doc, dict):
                    text         = doc.get("text", "")
                    family_label = doc.get("family", "Unknown")
                elif hasattr(doc, 'page_content'):
                    text         = doc.page_content
                    family_label = getattr(doc, 'metadata', {}).get("family", "Unknown")
                else:
                    text         = str(doc)
                    family_label = "Unknown"

                if not text:
                    continue
                family_chunks.setdefault(family_label, []).append(text)
                reconstructed_texts.append(text)

            if not family_chunks:
                return "Aucune correspondance.", []

            primary_family        = max(family_chunks, key=lambda k: len(family_chunks[k]))
            reconstructed_report  = "\n\n[CHUNK CONTINUATION]\n\n".join(family_chunks[primary_family])
            fusion_method         = "FAISS+BM25 RRF" if bm25_ids else "FAISS only"
            family_dist           = ", ".join(
                f"{k}={len(v)}"
                for k, v in sorted(family_chunks.items(), key=lambda x: -len(x[1]))
            )

            context_block = (
                f"=== VDB RECONSTRUCTED FULL REPORT FOR DETECTION ===\n"
                f"FUSION METHOD: {fusion_method}\n"
                f"ASSOCIATED MALWARE FAMILY LABEL: {primary_family}\n"
                f"FAMILY DISTRIBUTION IN TOP-{top_k}: {family_dist}\n"
                f"RECONSTRUCTED BEHAVIORAL PROFILE:\n{reconstructed_report}\n"
                f"==================================================\n"
            )
            return context_block, [reconstructed_report]

        except Exception as e:
            if "10054" in str(e) or "connection" in str(e).lower():
                print(f"[-] Connexion fermée (tentative {attempt+1}/3)...")
                time.sleep(3 * (attempt + 1))
                continue
            return f"[-] Échec FAISS+BM25 : {str(e)}", []

    return "[-] Échec après 3 tentatives.", []


# ============================================================
def calculate_cosine_similarity(text1, text2):
    try:
        if not text1.strip() or not text2.strip():
            return 0.0
        emb1 = embed_full_text(text1)
        emb2 = embed_full_text(text2)
        if emb1 is None or emb2 is None:
            return 0.0
        if emb1.shape != emb2.shape or emb1.size == 0:
            return 0.0
        norm_a, norm_b = np.linalg.norm(emb1), np.linalg.norm(emb2)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(-1.0, min(1.0, float(np.dot(emb1, emb2) / (norm_a * norm_b))))
    except Exception:
        return 0.0


# ============================================================
def extract_predicted_family(res_text):
    verdict_match = re.search(
        r'FINAL\s+VERDICT\s*[:\-]\s*\[?([a-zA-Z0-9_-]+)\]?',
        res_text, re.IGNORECASE
    )
    if verdict_match:
        val = verdict_match.group(1).strip()
        for fam in FAMILIES:
            if val.lower() == fam.lower():
                return fam
    for fam in FAMILIES:
        if fam.lower() in res_text[-400:].lower():
            return fam
    for fam in FAMILIES:
        if fam.lower() in res_text.lower():
            return fam
    return "Unknown"


# ============================================================
def save_checkpoint(idx, filename, predicted, ground_truth, is_correct):
    try:
        with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "last_idx": idx, "last_file": filename,
                "predicted": predicted, "ground_truth": ground_truth,
                "is_correct": is_correct,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }, f, indent=2)
    except Exception as e:
        print(f"   [-] Checkpoint error : {e}")


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return -1
    try:
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("last_idx", -1)
    except Exception:
        return -1


def clear_checkpoint():
    try:
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
    except Exception:
        pass


# ============================================================
# AGENTS
# ============================================================
agent_1_reporter = Agent(
    role="Forensic Technical Writer",
    goal="Generate a strict 5-section plain text forensic report from sandbox JSON data, "
         "without any markdown, without mentioning the malware family, "
         "and without using forbidden terminology such as process hollowing, C2, shellcode.",
    backstory="You are an expert malware analyst who writes precise behavioral reports "
              "based exclusively on observed telemetry data. You never invent facts.",
    llm=llm_owl_alpha,
    temperature=0.1,
    verbose=True
)

agent_2_validator = Agent(
    role="Forensic Report Cross-Validation Auditor",
    goal="Strictly cross-examine the generated forensic report against the source JSON "
         "to detect hallucinations, missing behaviors, and rule violations "
         "(forbidden terms, markdown, family name mentions).",
    backstory="You are a meticulous forensic auditor. Every statement must be 100% "
              "supported by the JSON. No critical indicator from the JSON may be omitted.",
    llm=llm_oss_120b,
    verbose=True
)

agent_3_classifier = Agent(
    role="Advanced Behavioral Attribution Expert",
    goal=f"Correlate the verified forensic report with VDB behavioral signatures "
         f"to assign the correct malware family strictly from: {FAMILIES}.",
    backstory="You are a senior threat intelligence expert specialized in malware family "
              "attribution. You use only the report and VDB context, never external knowledge.",
    llm=llm_oss_120b,
    verbose=True
)

agent_4_evaluator = Agent(
    role="Classification Evaluator & Quality Assessor",
    goal="Evaluate pipeline results and interpret performance metrics "
         "(similarity scores, validation loops, hallucination counts).",
    backstory="A strict quality assurance agent generating structured performance cards.",
    llm=llm_oss_120b,
    verbose=True
)


# ============================================================
# INTERFACE TKINTER
# ============================================================
class MalwareLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AgenticRAG Malware Lab - Dashboard v3.7")
        self.root.geometry("1400x850")
        self.root.configure(bg="#0F172A")

        self.selected_json_data  = None
        self.selected_file_path  = ""
        self.extracted_sha256    = ""
        self.ground_truth_family = "Unknown"

        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background="#0F172A", foreground="#E2E8F0", font=("Segoe UI", 10))
        style.configure("TFrame", background="#0F172A")
        style.configure("TLabel", background="#0F172A", foreground="#E2E8F0")
        style.configure("Notebook", background="#1E293B", borderwidth=0)
        style.configure("Notebook.Tab", background="#1E293B", foreground="#94A3B8",
                         padding=[15, 5], font=("Segoe UI", 10, "bold"))
        style.map("Notebook.Tab",
                  background=[("selected", "#334155")],
                  foreground=[("selected", "#38BDF8")])

        header = tk.Frame(self.root, bg="#1E293B", height=70)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(header, text="⚡ AgenticRAG Malware Lab v3.7",
                 bg="#1E293B", fg="#38BDF8",
                 font=("Segoe UI", 16, "bold")).pack(side=tk.LEFT, padx=20, pady=15)

        self.file_label = tk.Label(header, text="📂 No JSON file loaded",
                                   bg="#1E293B", fg="#64748B", font=("Consolas", 10))
        self.file_label.pack(side=tk.LEFT, padx=20)

        btn_frame = tk.Frame(header, bg="#1E293B")
        btn_frame.pack(side=tk.RIGHT, padx=20)

        tk.Button(btn_frame, text="Load Sandbox JSON", bg="#0284C7", fg="white",
                  font=("Segoe UI", 10, "bold"), bd=0, padx=12, pady=6,
                  cursor="hand2", command=self.load_json_file).pack(side=tk.LEFT, padx=5)

        self.run_button = tk.Button(btn_frame, text="▶ Run Pipeline", bg="#16A34A", fg="white",
                                    font=("Segoe UI", 10, "bold"), bd=0, padx=12, pady=6,
                                    cursor="hand2", state=tk.DISABLED,
                                    command=self.start_analysis_thread)
        self.run_button.pack(side=tk.LEFT, padx=5)

        self.bulk_button = tk.Button(btn_frame, text="▶ Run Balanced Bulk Test", bg="#7C3AED",
                                     fg="white", font=("Segoe UI", 10, "bold"), bd=0,
                                     padx=12, pady=6, cursor="hand2",
                                     command=self.start_bulk_test_thread)
        self.bulk_button.pack(side=tk.LEFT, padx=5)

        status_frame = ttk.Frame(self.root, padding=10)
        status_frame.pack(fill=tk.X, padx=15, pady=5)
        self.agent_boxes = {}
        for code, name in [("VDB", "FAISS+BM25 Search"), ("A1", "Report Generator (5 sec)"),
                           ("A2", "Forensic Validator"), ("A3", "Family Classifier"),
                           ("A4", "Metrics Evaluator")]:
            box = tk.Frame(status_frame, bg="#1E293B",
                           highlightbackground="#334155", highlightthickness=1)
            box.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5, pady=5)
            tk.Label(box, text=f"{code} • {name}", bg="#1E293B", fg="#94A3B8",
                     font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, padx=10, pady=5)
            lbl = tk.Label(box, text="IDLE", bg="#1E293B", fg="#64748B",
                           font=("Segoe UI", 11, "bold"))
            lbl.pack(anchor=tk.W, padx=10, pady=2)
            self.agent_boxes[code] = lbl

        verdict_frame = tk.Frame(self.root, bg="#0F172A")
        verdict_frame.pack(fill=tk.X, padx=20, pady=5)

        self.lbl_gt   = tk.Label(verdict_frame, text="Ground Truth: --",
                                  font=("Segoe UI", 11, "bold"), fg="#E2E8F0", bg="#0F172A")
        self.lbl_gt.pack(side=tk.LEFT, padx=10)
        self.lbl_pred = tk.Label(verdict_frame, text="Predicted: --",
                                  font=("Segoe UI", 11, "bold"), fg="#38BDF8", bg="#0F172A")
        self.lbl_pred.pack(side=tk.LEFT, padx=30)
        self.lbl_match = tk.Label(verdict_frame, text="Match Status: --",
                                   font=("Segoe UI", 11, "bold"), fg="#E2E8F0", bg="#0F172A")
        self.lbl_match.pack(side=tk.LEFT, padx=10)
        self.lbl_bulk = tk.Label(verdict_frame, text="", font=("Segoe UI", 11, "bold"),
                                  fg="#E2E8F0", bg="#0F172A")
        self.lbl_bulk.pack(side=tk.LEFT, padx=30)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        for tab_name, attr in [(" 🖥️ System Terminal ", "log_text"),
                                 (" 📄 Verified Forensic Report ", "report_text"),
                                 (" 📊 Evaluation & Validation Loops ", "evaluation_text")]:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=tab_name)
            txt = tk.Text(frame, bg="#020617" if "Terminal" in tab_name else
                          ("#1E293B" if "Report" in tab_name else "#0F172A"),
                          fg="#38BDF8" if "Terminal" in tab_name else "#F8FAFC",
                          font=("Consolas" if "Terminal" in tab_name else "Segoe UI Text", 10),
                          bd=0, padx=10, pady=10,
                          wrap=tk.WORD if "Report" in tab_name else tk.NONE)
            txt.pack(fill=tk.BOTH, expand=True)
            setattr(self, attr, txt)

    def update_agent_status(self, code, status, color):
        self.agent_boxes[code].config(text=status, fg=color)

    def append_log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def lookup_ground_truth(self, file_hash):
        if not os.path.exists(LABELS_FILE):
            return "Unknown"
        target = file_hash.strip().lower()
        try:
            with open(LABELS_FILE, mode='r', encoding='utf-8', errors='ignore') as f:
                for row in csv.reader(f):
                    if row and len(row) >= 2 and target == row[0].strip().lower():
                        return row[1].strip()
        except Exception:
            pass
        return "Unknown"

    def _extract_hash_from_json(self, data):
        for path in [["target", "file", "sha256"], ["meta", "sha256"], ["info", "sha256"]]:
            cur = data
            for key in path:
                cur = cur.get(key) if isinstance(cur, dict) else None
            if isinstance(cur, str) and len(cur) in [64, 40, 32]:
                return cur.strip().lower()
        return ""

    def load_json_file(self):
        fp = filedialog.askopenfilename(filetypes=[("JSON Files", "*.json")])
        if fp:
            try:
                with open(fp, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.selected_json_data  = data
                self.selected_file_path  = fp
                filename = os.path.basename(fp)
                self.extracted_sha256 = (self._extract_hash_from_json(data)
                                         or os.path.splitext(filename)[0])
                self.ground_truth_family = self.lookup_ground_truth(self.extracted_sha256)
                self.file_label.config(text=f"📂 Loaded: {filename}", fg="#38BDF8")
                self.lbl_gt.config(text=f"Ground Truth: {self.ground_truth_family}", fg="#FB923C")
                self.run_button.config(state=tk.NORMAL)
                self.append_log(f"[+] Hash : {self.extracted_sha256}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def start_analysis_thread(self):
        threading.Thread(target=self.run_analysis_pipeline, daemon=True).start()

    # ============================================================
    # AGENT 2 — VALIDATION LOOPS
    # ============================================================
    def execute_validation_loops(self, initial_report, compressed_json, sample_id="unknown"):
        """
        Reçoit le JSON déjà compressé par compress_json_for_llm()
        pour que Agent 2 puisse vérifier TOUS les champs critiques
        sans troncature.
        """
        current_report = initial_report
        loop_logs      = ""
        total_h = total_o = loop_number = 0
        MAX_EXTRA_LOOPS = 10

        while True:
            loop_number += 1
            self.append_log(f"   [→] Agent 2 — Loop {loop_number}...")

            prompt_validation = f"""
You are the Forensic Report Cross-Validation Auditor.
You have the compressed JSON data (all critical fields are COMPLETE:
api_calls, commands, files, mutexes, network, pe_anomalies, services)
and the generated report to audit.

COMPRESSED JSON DATA:
{compressed_json}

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
            crew_val   = Crew(agents=[agent_2_validator], tasks=[t_val],
                              process=Process.sequential)
            val_result = safe_kickoff(crew_val, min_length=100)

            h_match = re.search(r'HALLUCINATIONS:\s*(\d+)', val_result, re.IGNORECASE)
            o_match = re.search(r'OMISSIONS:\s*(\d+)',      val_result, re.IGNORECASE)
            v_match = re.search(r'RULE_VIOLATIONS:\s*(\d+)',val_result, re.IGNORECASE)
            h_count = int(h_match.group(1)) if h_match else 0
            o_count = int(o_match.group(1)) if o_match else 0
            v_count = int(v_match.group(1)) if v_match else 0

            total_h += h_count
            total_o += o_count
            loop_logs += (f"--- LOOP {loop_number} ---\n"
                          f"Hallucinations: {h_count} | Omissions: {o_count} | "
                          f"Rule violations: {v_count}\n\n")

            hall_match = re.search(
                r'\[HALLUCINATION DETAILS\](.*?)\[END HALLUCINATION DETAILS\]',
                val_result, re.DOTALL | re.IGNORECASE
            )
            hall_details = hall_match.group(1).strip() if hall_match else ""

            if h_count > 0 or v_count > 0:
                self._save_hallucination_log(sample_id, loop_number, h_count, o_count,
                                             hall_details, total_h, total_o)
                self.append_log(f"   [⚠] Loop {loop_number}: {h_count} hall, "
                                f"{o_count} omit, {v_count} rule violations → corrigés.")

            report_split = re.split(r'\[REVISED VERIFIED REPORT\]', val_result,
                                    flags=re.IGNORECASE)
            if len(report_split) > 1:
                current_report = report_split[1].strip()

            if loop_number >= 3:
                if h_count == 0 and v_count == 0:
                    self.append_log(f"   [✅] Rapport VALIDE après {loop_number} boucle(s).")
                    break
                elif loop_number >= (3 + MAX_EXTRA_LOOPS):
                    self.append_log(f"   [⚠] Limite {3+MAX_EXTRA_LOOPS} boucles atteinte.")
                    break

        is_valid       = (h_count == 0 and v_count == 0)
        validity_label = "VALIDE ✅" if is_valid else f"NON-VALIDE ❌ ({h_count} hall, {v_count} violations)"

        loop_logs += (f"\n{'='*60}\n"
                      f"TOTAL HALLUCINATIONS : {total_h}\n"
                      f"TOTAL OMISSIONS      : {total_o}\n"
                      f"BOUCLES EFFECTUÉES   : {loop_number}\n"
                      f"TAUX HALL/BOUCLE     : {total_h/loop_number:.2f}\n"
                      f"STATUT FINAL         : {validity_label}\n"
                      f"{'='*60}\n")

        self._save_hallucination_summary(sample_id, loop_number, total_h, total_o, is_valid)

        clean_loops    = loop_number - min(loop_number, total_h)
        coverage_score = max(0.0, min(1.0, clean_loops / loop_number if loop_number > 0 else 0.0))
        return current_report, loop_logs, total_h, total_o, coverage_score, loop_number, is_valid

    # ============================================================
    def _save_hallucination_log(self, sample_id, loop_number, h_count, o_count,
                                hall_details, total_h, total_o):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(HALLUCINATION_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*70}\n[{ts}] Hash: {sample_id}\n"
                        f"Loop: {loop_number} | Hall: {h_count} | Omit: {o_count}\n"
                        f"Cumul Hall: {total_h} | Cumul Omit: {total_o}\n"
                        f"--- DETAILS ---\n{hall_details or '(aucun)'}\n{'='*70}\n")
        except Exception as e:
            self.append_log(f"   [-] Erreur hallucinations.txt : {e}")

    def _save_hallucination_summary(self, sample_id, total_loops, total_h, total_o, is_valid):
        ts  = time.strftime("%Y-%m-%d %H:%M:%S")
        avg = total_h / total_loops if total_loops > 0 else 0.0
        try:
            with open(HALLUCINATION_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"\n{'#'*70}\n[RÉSUMÉ] [{ts}] Hash: {sample_id}\n"
                        f"Boucles: {total_loops} | Hall: {total_h} | Omit: {total_o} | "
                        f"Avg: {avg:.2f} | {'VALIDE' if is_valid else 'NON-VALIDE'}\n"
                        f"{'#'*70}\n\n")
        except Exception as e:
            self.append_log(f"   [-] Erreur résumé hallucinations.txt : {e}")

    # ============================================================
    # PIPELINE SINGLE FILE
    # ============================================================
    def run_analysis_pipeline(self):
        self.append_log("\n[*] Pipeline AgenticRAG v3.7 — démarrage...")

        # Compression intelligente du JSON
        self.append_log("[*] Compression JSON (clés registre)...")
        compressed_json = compress_json_for_llm(self.selected_json_data)

        # VDB
        self.update_agent_status("VDB", "WORKING", "#38BDF8")
        self.append_log("[*] VDB : recherche hybride FAISS + BM25 (RRF)...")
        vector_db_context, raw_refs = query_faiss_vector_db(compressed_json)
        target_ref = raw_refs[0] if raw_refs else ""
        self.update_agent_status("VDB", "COMPLETED", "#22C55E")

        # Agent 1 — rapport 5 sections
        self.update_agent_status("A1", "WORKING", "#38BDF8")
        self.append_log("[*] Agent 1 : génération rapport 5 sections...")
        prompt_a1 = ANALYST_PROMPT_5SEC.format(json_payload=compressed_json)
        t1 = Task(description=prompt_a1,
                  expected_output="A strict 5-section plain text forensic report.",
                  agent=agent_1_reporter)
        res_a1 = safe_kickoff(Crew(agents=[agent_1_reporter], tasks=[t1]), min_length=300)
        self.update_agent_status("A1", "COMPLETED", "#22C55E")

        # Agent 2 — validation
        self.update_agent_status("A2", "WORKING", "#38BDF8")
        verified_report, val_logs, final_h, final_o, alignment, loops, is_valid = \
            self.execute_validation_loops(res_a1, compressed_json,
                                          sample_id=self.extracted_sha256)
        self.update_agent_status("A2", "COMPLETED", "#22C55E")

        # Agent 3 — classification
        self.update_agent_status("A3", "WORKING", "#38BDF8")
        prompt_a3 = f"""
You are a senior threat intelligence expert.
Using only the verified report and VDB context below, identify the malware family.
Do NOT use external knowledge.
At the very last line write exactly: FINAL VERDICT: [Family Name]
Family must be one of: {FAMILIES}

VERIFIED REPORT:
{verified_report}

VDB CONTEXT:
{vector_db_context}
"""
        t3 = Task(description=prompt_a3, expected_output="Analysis + FINAL VERDICT.",
                  agent=agent_3_classifier)
        res_a3 = safe_kickoff(Crew(agents=[agent_3_classifier], tasks=[t3]), min_length=50)
        self.update_agent_status("A3", "COMPLETED", "#22C55E")

        predicted        = extract_predicted_family(res_a3)
        semantic_sim     = calculate_cosine_similarity(verified_report, target_ref)
        is_correct       = predicted.strip().lower() == self.ground_truth_family.strip().lower()

        self.lbl_pred.config(text=f"Predicted: {predicted}", fg="#38BDF8")
        self.lbl_match.config(text=f"Match: {'TRUE ✅' if is_correct else 'FALSE ❌'}",
                              fg="#22C55E" if is_correct else "#EF4444")

        # Agent 4 — évaluation
        self.update_agent_status("A4", "WORKING", "#38BDF8")
        prompt_a4 = f"""
Generate a performance validation card (no markdown).
Predicted: {predicted} | Ground Truth: {self.ground_truth_family}
Alignment Score: {alignment:.4f} | Loops: {loops}
Hallucinations: {final_h} | Omissions: {final_o}
Semantic Similarity BGE: {semantic_sim:.4f}
Report Valid: {"YES" if is_valid else "NO"}
"""
        t4 = Task(description=prompt_a4, expected_output="Quality validation card.",
                  agent=agent_4_evaluator)
        eval_result = safe_kickoff(Crew(agents=[agent_4_evaluator], tasks=[t4]), min_length=100)
        self.update_agent_status("A4", "COMPLETED", "#22C55E")

        self._save_agent5_stats_row(
            filename=os.path.basename(self.selected_file_path),
            sample_hash=self.extracted_sha256, ground_truth=self.ground_truth_family,
            predicted=predicted, is_correct=is_correct, total_loops=loops,
            total_h=final_h, total_o=final_o, alignment_score=alignment,
            semantic_similarity=semantic_sim, report_valid=is_valid,
            evaluator_summary=eval_result
        )

        with open(os.path.join(OUTPUT_DIR, f"forensic_report_{self.extracted_sha256}.txt"),
                  "w", encoding="utf-8") as f:
            f.write(verified_report)

        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END,
            f"🔬 Semantic Similarity BGE : {semantic_sim:.2%}\n"
            f"📋 Validation Agent 2 : {'✅ VALIDE' if is_valid else '❌ NON-VALIDE'} "
            f"({loops} boucles, {final_h} hallucinations)\n\n")
        self.report_text.insert(tk.END, verified_report)

        self.evaluation_text.delete("1.0", tk.END)
        self.evaluation_text.insert(tk.END,
            f"📊 VALIDATION LOGS\n{'='*60}\n{val_logs}\n{eval_result}")

    # ============================================================
    def _save_agent5_stats_row(self, filename, sample_hash, ground_truth, predicted,
                                is_correct, total_loops, total_h, total_o,
                                alignment_score, semantic_similarity,
                                report_valid, evaluator_summary):
        exists = os.path.exists(AGENT5_STATS_CSV)
        try:
            with open(AGENT5_STATS_CSV, mode="a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not exists:
                    w.writerow(["Timestamp","Filename","Hash","Ground_Truth","Predicted",
                                "Is_Correct","Total_Loops_Agent2","Total_Hallucinations",
                                "Total_Omissions","Alignment_Score","Semantic_Similarity_BGE",
                                "Report_Valid","Evaluator_Summary"])
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), filename, sample_hash,
                            ground_truth, predicted, "TRUE" if is_correct else "FALSE",
                            total_loops, total_h, total_o,
                            f"{alignment_score:.4f}", f"{semantic_similarity:.4f}",
                            "VALID" if report_valid else "NON-VALID",
                            evaluator_summary.replace("\n", " | ")[:500]])
        except Exception as e:
            self.append_log(f"   [-] Erreur agent5_statistics.csv : {e}")

    def _save_predictions_details_row(self, sample_hash, predicted, ground_truth, is_correct):
        exists = os.path.exists(PREDICTIONS_CSV)
        try:
            with open(PREDICTIONS_CSV, mode="a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not exists:
                    w.writerow(["SHA256","Famille_Predite","Famille_Correcte","IsCorrect"])
                w.writerow([sample_hash, predicted, ground_truth,
                            "TRUE" if is_correct else "FALSE"])
        except Exception as e:
            self.append_log(f"   [-] Erreur predictions_details.csv : {e}")

    def _save_bulk_forensic_report(self, sample_hash, report):
        try:
            with open(os.path.join(REPORTS_DIR, f"forensic_report_{sample_hash}.txt"),
                      "w", encoding="utf-8") as f:
                f.write(report)
        except Exception as e:
            self.append_log(f"   [-] Erreur sauvegarde rapport bulk : {e}")

    def start_bulk_test_thread(self):
        self.bulk_button.config(state=tk.DISABLED)
        threading.Thread(target=self.run_bulk_evaluation, daemon=True).start()

    # ============================================================
    # BULK EVALUATION
    # ============================================================
    def run_bulk_evaluation(self):
        self.append_log("\n🚀 BULK TEST — démarrage...")

        gt_table = {}
        if os.path.exists(LABELS_FILE):
            with open(LABELS_FILE, mode='r', encoding='utf-8', errors='ignore') as f:
                for row in csv.reader(f):
                    if row and len(row) >= 2:
                        gt_table[row[0].strip().lower()] = row[1].strip()

        if not os.path.exists(TEST_DIR):
            self.append_log("[-] TEST_DIR introuvable.")
            self.bulk_button.config(state=tk.NORMAL)
            return

        all_files      = [f for f in os.listdir(TEST_DIR) if f.endswith('.json')]
        family_buckets = {fam: [] for fam in FAMILIES}

        for fname in all_files:
            try:
                with open(os.path.join(TEST_DIR, fname), 'r', encoding='utf-8') as f:
                    data = json.load(f)
                h   = self._extract_hash_from_json(data) or os.path.splitext(fname)[0].lower()
                fam = gt_table.get(h, "Unknown")
                if fam in family_buckets:
                    family_buckets[fam].append(fname)
            except Exception:
                pass

        selected = []
        for fam in FAMILIES:
            selected.extend(family_buckets[fam][:15])

        start_idx = load_checkpoint()
        if start_idx >= 0:
            start_idx += 1
            self.append_log(f"[*] Checkpoint → reprise à {start_idx+1}/{len(selected)}")

        y_true, y_pred, results_log = [], [], []

        for idx, fname in enumerate(selected):
            if idx < start_idx:
                self.append_log(f"   [SKIP] {fname}")
                continue

            self.append_log(f"\n -> [{idx+1}/{len(selected)}] {fname}")
            self.lbl_bulk.config(text=f"[{idx+1}/{len(selected)}] ...", fg="#94A3B8")

            predicted = "Unknown"
            loops_h = loops_o = total_loops = 0
            alignment = semantic_sim = 0.0
            is_valid   = False
            eval_sum   = ""

            try:
                with open(os.path.join(TEST_DIR, fname), 'r', encoding='utf-8') as f:
                    data = json.load(f)
                sha       = self._extract_hash_from_json(data) or os.path.splitext(fname)[0].lower()
                gt        = gt_table.get(sha, "Unknown")

                # Compression JSON
                compressed_json = compress_json_for_llm(data)

                # VDB
                vdb_ctx, raw_refs = query_faiss_vector_db(compressed_json, top_k=15)
                ref_text          = raw_refs[0] if raw_refs else ""

                # Agent 1
                prompt_a1 = ANALYST_PROMPT_5SEC.format(json_payload=compressed_json)
                t1 = Task(description=prompt_a1,
                          expected_output="5-section report.", agent=agent_1_reporter)
                res_a1 = safe_kickoff(Crew(agents=[agent_1_reporter], tasks=[t1]),
                                      min_length=300)

                # Agent 2
                verified, _, loops_h, loops_o, alignment, total_loops, is_valid = \
                    self.execute_validation_loops(res_a1, compressed_json, sample_id=sha)

                self._save_bulk_forensic_report(sha, verified)

                # Agent 3
                prompt_a3 = f"""
Identify the malware family from: {FAMILIES}.
Last line must be: FINAL VERDICT: [Family Name]
REPORT: {verified}
VDB CONTEXT: {vdb_ctx}
"""
                t3 = Task(description=prompt_a3, expected_output="FINAL VERDICT.",
                          agent=agent_3_classifier)
                res_a3    = safe_kickoff(Crew(agents=[agent_3_classifier], tasks=[t3]),
                                         min_length=50)
                predicted = extract_predicted_family(res_a3)
                semantic_sim = calculate_cosine_similarity(verified, ref_text)

                # Agent 4
                prompt_a4 = f"""
Performance card (no markdown).
Predicted: {predicted} | GT: {gt}
Alignment: {alignment:.4f} | Loops: {total_loops}
Hall: {loops_h} | Omit: {loops_o} | Valid: {"YES" if is_valid else "NO"}
"""
                t4 = Task(description=prompt_a4, expected_output="Quality card.",
                          agent=agent_4_evaluator)
                eval_sum = safe_kickoff(Crew(agents=[agent_4_evaluator], tasks=[t4]),
                                        min_length=100)

                y_true.append(gt.lower())
                y_pred.append(predicted.lower())
                correct_flag = "TRUE" if predicted.lower() == gt.lower() else "FALSE"
                valid_flag   = "VALID" if is_valid else "NON-VALID"

                results_log.append([fname, sha, gt, predicted, correct_flag,
                                    loops_h, loops_o, f"{alignment:.4f}",
                                    total_loops, f"{semantic_sim:.4f}", valid_flag])

                self._save_agent5_stats_row(
                    filename=fname, sample_hash=sha, ground_truth=gt,
                    predicted=predicted, is_correct=(predicted.lower() == gt.lower()),
                    total_loops=total_loops, total_h=loops_h, total_o=loops_o,
                    alignment_score=alignment, semantic_similarity=semantic_sim,
                    report_valid=is_valid, evaluator_summary=eval_sum
                )
                self._save_predictions_details_row(sha, predicted, gt,
                                                   predicted.lower() == gt.lower())
                save_checkpoint(idx, fname, predicted, gt,
                                predicted.lower() == gt.lower())

                color = "#22C55E" if predicted.lower() == gt.lower() else "#EF4444"
                self.lbl_bulk.config(
                    text=f"[{idx+1}/{len(selected)}] {fname[:25]} → {predicted} | "
                         f"{'✅' if predicted.lower()==gt.lower() else '❌'}",
                    fg=color
                )
                self.append_log(f"   [+] {predicted} | Hall:{loops_h} | "
                                f"Loops:{total_loops} | {valid_flag} | {correct_flag}")

                time.sleep(random.uniform(15, 25))

            except Exception as e:
                self.append_log(f"   [-] Erreur {fname}: {e}")
                results_log.append([fname,"ERROR","Unknown","Unknown","FALSE",
                                    0,0,"0.0000",0,"0.0000","ERROR"])
                self.lbl_bulk.config(text=f"[{idx+1}] {fname[:25]} → ERROR", fg="#F59E0B")

        # CSV final
        try:
            valid_yt = [y for y in y_true if y != "unknown"]
            valid_yp = [y_pred[i] for i, y in enumerate(y_true) if y != "unknown"]
            acc      = accuracy_score(valid_yt, valid_yp) if valid_yt else 0.0
            rep_dict = classification_report(valid_yt, valid_yp,
                                             labels=[f.lower() for f in FAMILIES],
                                             output_dict=True, zero_division=0) if valid_yt else {}

            with open(GLOBAL_CSV_OUTPUT, mode="w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["=== DETAILS PAR ECHANTILLON ==="])
                w.writerow(["Filename","Hash","Ground_Truth","Predicted","Is_Correct",
                            "Hall","Omit","Alignment","Loops","SemanticSim","Valid"])
                w.writerows(results_log)
                w.writerow([])
                w.writerow(["=== PERFORMANCE MATRIX ==="])
                w.writerow(["Family","Precision","Recall","F1","Support"])
                for fam in FAMILIES:
                    fk = fam.lower()
                    if fk in rep_dict:
                        w.writerow([fam,
                                    f"{rep_dict[fk]['precision']:.4f}",
                                    f"{rep_dict[fk]['recall']:.4f}",
                                    f"{rep_dict[fk]['f1-score']:.4f}",
                                    int(rep_dict[fk]['support'])])
                if rep_dict:
                    w.writerow([])
                    w.writerow(["Macro Avg",
                                f"{rep_dict['macro avg']['precision']:.4f}",
                                f"{rep_dict['macro avg']['recall']:.4f}",
                                f"{rep_dict['macro avg']['f1-score']:.4f}"])
                    w.writerow(["Global Accuracy","","",f"{acc:.4f}"])

            clear_checkpoint()
            self.append_log(f"\n[+] BULK TERMINÉ — Accuracy: {acc:.2%} | {len(valid_yt)} fichiers")
            self.append_log(f"[+] CSV → {GLOBAL_CSV_OUTPUT}")
            self.lbl_bulk.config(
                text=f"✅ DONE — Accuracy: {acc:.2%} | {len(valid_yt)} fichiers",
                fg="#22C55E"
            )

        except Exception as e:
            self.append_log(f"[-] Erreur CSV final : {e}")

        self.bulk_button.config(state=tk.NORMAL)


# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app  = MalwareLabApp(root)
    root.mainloop()