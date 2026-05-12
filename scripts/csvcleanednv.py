import os
import json
import pandas as pd
import tiktoken

# ═══════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════

CLEANED_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\balanced_dataset_final200"

META_CSV = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\public_labels.csv"

OUTPUT_CSV = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\balanced_dataset_final200\dataset_metadata.csv"

# ═══════════════════════════════════════════════
# LOAD METADATA (type)
# ═══════════════════════════════════════════════

print("[+] Loading metadata CSV...")

meta = pd.read_csv(META_CSV)

# sha256 -> type
type_map = dict(zip(meta["sha256"], meta["classification_type"]))

print("[✓] Metadata loaded:", len(meta))

# ═══════════════════════════════════════════════
# TOKENIZER
# ═══════════════════════════════════════════════

encoding = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    return len(encoding.encode(text))

# ═══════════════════════════════════════════════
# PROCESS
# ═══════════════════════════════════════════════

rows = []

total_files = 0

for family in os.listdir(CLEANED_DIR):

    fam_path = os.path.join(CLEANED_DIR, family)

    if not os.path.isdir(fam_path):
        continue

    print(f"\n[*] Processing family: {family}")

    files = [f for f in os.listdir(fam_path) if f.endswith(".json")]

    print(f"[+] Files: {len(files)}")

    for f in files:

        file_path = os.path.join(fam_path, f)

        sha256 = f.replace(".json", "")

        try:
            size_bytes = os.path.getsize(file_path)

            with open(file_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)

            text = json.dumps(data, ensure_ascii=False)

            tokens = count_tokens(text)

            file_type = type_map.get(sha256, "Unknown")

            rows.append({
                "sha256": sha256,
                "family": family,
                "type": file_type,
                "size_kb": round(size_bytes / 1024, 2),
                "tokens": tokens
            })

            total_files += 1

        except Exception as e:
            print(f"❌ Error {f}: {e}")

# ═══════════════════════════════════════════════
# SAVE CSV
# ═══════════════════════════════════════════════

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print("\n===================================")
print("[✔] DONE")
print("Total files:", total_files)
print("CSV:", OUTPUT_CSV)
print("===================================")