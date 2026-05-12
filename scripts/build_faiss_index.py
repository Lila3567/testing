import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from collections import Counter

# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════

BASE_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv"

FAMILIES = {
    "njRAT":    ("njRAT/analysis_results_njRAT",          "njRAT"),
    "Lokibot":   ("Lokibot/analysis_results_Lokibot",      "Lokibot"),
    "Emotet":   ("Emotet/analysis_results_Emotet",        "Emotet"),
    "Trickbot": ("Trickbot/analysis_results_Trickbot",    "Trickbot"),
}

OUTPUT_DIR      = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\base_faiss_BM25"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"


# ═══════════════════════════════════════════════
# STEP 1 — Charger tous les rapports
# 1 fichier _final_report.txt  → 1 chunk
# Fallback sur _analysis.txt si absent
# ═══════════════════════════════════════════════

def load_all_reports():
    """
    Règle : 1 chunk = 1 rapport complet.
    On utilise _final_report.txt en priorité (version validée
    par le checker). Si absent, fallback sur _analysis.txt.
    """
    all_chunks = []
    base = Path(BASE_DIR)

    for family_name, (analysis_subdir, json_subdir) in FAMILIES.items():
        analysis_path = base / analysis_subdir
        json_path     = base / json_subdir

        if not analysis_path.exists():
            print(f"   ⚠️  Absent : {analysis_path}")
            continue

        # Cherche les rapports corrigés d'abord, puis les analyses brutes
        corrected_files = list(analysis_path.glob("*_final_report.txt"))
        analysis_files  = list(analysis_path.glob("*_analysis.txt"))

        # Index des analyses par sha256 (pour fallback rapide)
        analysis_by_sha = {
            f.name.replace("_analysis.txt", ""): f
            for f in analysis_files
        }

        # Index des corrigés par sha256
        corrected_by_sha = {
            f.name.replace("_final_report.txt", ""): f
            for f in corrected_files
        }

        # Union des sha256 connus
        all_sha = set(analysis_by_sha) | set(corrected_by_sha)
        print(f"[+] {family_name:12s}: {len(all_sha)} rapports "
              f"({len(corrected_by_sha)} final, "
              f"{len(analysis_by_sha) - len(corrected_by_sha & analysis_by_sha.keys())} analysis-only)")

        for sha_stem in all_sha:
            # Priorité : final_report > analysis
            if sha_stem in corrected_by_sha:
                txt_file   = corrected_by_sha[sha_stem]
                source_type = "final"
            else:
                txt_file   = analysis_by_sha[sha_stem]
                source_type = "analysis"

            try:
                text = txt_file.read_text(encoding="utf-8").strip()
            except Exception as e:
                print(f"   ❌ {txt_file.name}: {e}")
                continue

            if not text:
                continue

            # Récupère le sha256 réel depuis le JSON si dispo
            json_file = json_path / f"{sha_stem}.json"
            sha256    = sha_stem
            if json_file.exists():
                try:
                    data   = json.load(open(json_file, "r", encoding="utf-8"))
                    sha256 = data.get("sha256", sha_stem)
                except Exception:
                    pass

            all_chunks.append({
                "text":        text,
                "sha256":      sha256,
                "family":      family_name,
                "filename":    txt_file.name,
                "source_type": source_type,   # "final" ou "analysis"
                "chunk_id":    sha256[:32],
            })

    fam_counts = Counter(c["family"] for c in all_chunks)
    print(f"\n[✓] Total rapports (= chunks) : {len(all_chunks)}")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"    {fam:12s}: {cnt:4d} rapports")

    return all_chunks


# ═══════════════════════════════════════════════
# STEP 2 — Embeddings BGE-Large
# ═══════════════════════════════════════════════

def embed_chunks(chunks, model_name):
    """
    BGE-Large-en-v1.5 (1024 dimensions).
    Préfixe recommandé pour les PASSAGES à indexer :
    "Represent this malware analysis passage: ..."
    normalize_embeddings=True → cosine via IndexFlatIP
    """
    print(f"\n[*] Modèle : {model_name}")
    model = SentenceTransformer(model_name)

    texts = [
        f"Represent this malware analysis passage: {c['text']}"
        for c in chunks
    ]

    print(f"[*] Encodage de {len(texts)} rapports...")
    embeddings = model.encode(
        texts,
        batch_size=8,           # BGE-Large est lourd, batch petit
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print(f"[✓] Shape embeddings : {embeddings.shape}")
    return embeddings, model


# ═══════════════════════════════════════════════
# STEP 3 — Index FAISS (dense)
# ═══════════════════════════════════════════════

def build_faiss_index(embeddings, chunks, output_path):
    dim = embeddings.shape[1]
    print(f"\n[*] FAISS IndexFlatIP : dim={dim}, n={len(chunks)}")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    print(f"[✓] {index.ntotal} vecteurs indexés")

    faiss.write_index(index, str(output_path / "faiss_index.bin"))
    print(f"[✓] faiss_index.bin sauvegardé")
    return index


# ═══════════════════════════════════════════════
# STEP 4 — Index BM25 (sparse)
# ═══════════════════════════════════════════════

def build_bm25_index(chunks, output_path):
    """
    BM25Okapi sur les tokens du texte brut (lowercase, split).
    Complémentaire à FAISS : capte les termes exacts
    (sha256, noms de DLL, noms de mutex, chemins de fichiers).
    """
    print(f"\n[*] BM25 : tokenisation de {len(chunks)} rapports...")

    tokenized = [c["text"].lower().split() for c in chunks]
    bm25      = BM25Okapi(tokenized)

    with open(output_path / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # Sauvegarde aussi les tokens pour debug
    with open(output_path / "bm25_tokenized.pkl", "wb") as f:
        pickle.dump(tokenized, f)

    print(f"[✓] bm25_index.pkl sauvegardé")
    return bm25


# ═══════════════════════════════════════════════
# STEP 5 — Métadonnées
# ═══════════════════════════════════════════════

def save_metadata(chunks, output_path):
    """
    metadata.pkl  → liste complète avec texte (pour RAG)
    metadata.json → version allégée sans texte (pour debug)
    """
    metadata = [
        {
            "id":          i,
            "sha256":      c["sha256"],
            "family":      c["family"],
            "filename":    c["filename"],
            "source_type": c["source_type"],
            "chunk_id":    c["chunk_id"],
            "text":        c["text"],        # texte complet conservé pour RAG
        }
        for i, c in enumerate(chunks)
    ]

    with open(output_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    meta_light = [{k: v for k, v in m.items() if k != "text"} for m in metadata]
    with open(output_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_light, f, indent=2, ensure_ascii=False)

    print(f"[✓] metadata.pkl + metadata.json sauvegardés ({len(metadata)} entrées)")
    return metadata


# ═══════════════════════════════════════════════
# RECHERCHE HYBRIDE (FAISS + BM25 via RRF)
# Inclus ici pour tester l'index après construction
# ═══════════════════════════════════════════════

def hybrid_search(query, faiss_index, bm25_index, metadata, k=10, rrf_k=60):
    """
    Reciprocal Rank Fusion (RRF) entre FAISS et BM25.

    Pourquoi RRF ?
    - FAISS capte la similarité sémantique (comportement global)
    - BM25 capte les termes exacts (sha256, mutex, DLL, chemins)
    - RRF normalise les deux rankings sans hyperparamètre fragile
    - score_rrf(i) = Σ 1/(rrf_k + rank_i)

    Préfixe query pour BGE : "Represent this sentence: ..."
    (différent du préfixe passages utilisé à l'indexation)
    """
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Dense search
    q_vec = model.encode(
        f"Represent this sentence: {query}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).reshape(1, -1).astype(np.float32)

    n_candidates = min(k * 3, len(metadata))
    scores_faiss, ids_faiss = faiss_index.search(q_vec, n_candidates)

    # Sparse search
    bm25_scores = bm25_index.get_scores(query.lower().split())
    bm25_ranked = np.argsort(bm25_scores)[::-1][:n_candidates]

    # RRF fusion
    rrf = {}
    for rank, idx in enumerate(ids_faiss[0]):
        if idx >= 0:
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ranked):
        rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)

    top_k = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]

    results = []
    for idx, rrf_score in top_k:
        m = metadata[idx]
        results.append({
            "rank":      len(results) + 1,
            "rrf_score": round(rrf_score, 4),
            "sha256":    m["sha256"],
            "family":    m["family"],
            "chunk_id":  m["chunk_id"],
            "snippet":   m["text"][:300] + "...",
        })
    return results


# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════

def run():
    print("=" * 70)
    print("VECTOR DB BUILDER — FAISS + BM25 — 1 CHUNK = 1 RAPPORT")
    print("=" * 70)

    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Charger les rapports
    chunks = load_all_reports()
    if not chunks:
        print("❌ Aucun rapport trouvé. Vérifie BASE_DIR et FAMILIES.")
        return

    # 2. Embeddings FAISS
    embeddings, _ = embed_chunks(chunks, EMBEDDING_MODEL)

    # 3. Index FAISS
    faiss_index = build_faiss_index(embeddings, chunks, output_path)

    # 4. Index BM25
    bm25_index = build_bm25_index(chunks, output_path)

    # 5. Métadonnées
    metadata = save_metadata(chunks, output_path)

    # 6. Test rapide de recherche hybride
    print("\n[*] Test recherche hybride...")
    test_results = hybrid_search(
        query        = "sample disabling Windows Defender with PowerShell",
        faiss_index  = faiss_index,
        bm25_index   = bm25_index,
        metadata     = metadata,
        k            = 3,
    )
    print(f"[✓] Top-3 résultats :")
    for r in test_results:
        print(f"    #{r['rank']} [{r['family']:8s}] {r['sha256'][:20]}... "
              f"(RRF={r['rrf_score']}) — {r['snippet'][:80]}...")

    print(f"\n✅ DONE")
    print(f"   📁 faiss_index.bin  → {output_path / 'faiss_index.bin'}")
    print(f"   📁 bm25_index.pkl   → {output_path / 'bm25_index.pkl'}")
    print(f"   📁 metadata.pkl     → {output_path / 'metadata.pkl'}")
    print(f"   📁 metadata.json    → {output_path / 'metadata.json'}")
    print(f"\n   Prochaine étape : streamlit run rag_app.py")


if __name__ == "__main__":
    run()