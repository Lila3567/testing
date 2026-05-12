import os
import json
import pandas as pd
import tiktoken
import shutil

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

CLEANED_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv"

OUTPUT_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\selected_dataset_finalnv"

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "selected_tokens_report.csv")

FAMILIES = ["emotet"]

TARGET_PER_FAMILY = 150

TARGET_TOKENS = 80000

MAX_TOKENS = 80000
MIN_TOKENS = 40000   

os.makedirs(OUTPUT_DIR, exist_ok=True)

encoding = tiktoken.get_encoding("cl100k_base")

# ═══════════════════════════════════════════════════════════════
# TOKEN COUNT
# ═══════════════════════════════════════════════════════════════

def count_tokens(text):
    return len(encoding.encode(text))

# ═══════════════════════════════════════════════════════════════
# PROCESS
# ═══════════════════════════════════════════════════════════════

final_rows = []

for family in FAMILIES:

    print("\n" + "="*70)
    print(f"FAMILY: {family}")
    print("="*70)

    fam_dir = os.path.join(CLEANED_DIR, family)

    files = [f for f in os.listdir(fam_dir) if f.endswith(".json")]

    candidates = []

    # ════════════════════════════════════════
    # COUNT TOKENS
    # ════════════════════════════════════════

    for f in files:

        path = os.path.join(fam_dir, f)

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            text = json.dumps(data, ensure_ascii=False)

            tokens = count_tokens(text)

            # filter (avoid small junk files)
            if MIN_TOKENS <= tokens <= MAX_TOKENS:

                candidates.append({
                    "file": f,
                    "path": path,
                    "tokens": tokens
                })

        except Exception as e:
            print(f"❌ Error {f}: {e}")

    print(f"[+] Valid candidates (filtered): {len(candidates)}")

    # ════════════════════════════════════════
    # SORT BY CLOSE TO 80K (IMPORTANT PART)
    # ════════════════════════════════════════

    candidates = sorted(
        candidates,
        key=lambda x: abs(x["tokens"] - TARGET_TOKENS)
    )

    # take best 100 closest to 80K
    selected = candidates[:TARGET_PER_FAMILY]

    print(f"[+] Selected files: {len(selected)}")

    # output folder per family
    out_family_dir = os.path.join(OUTPUT_DIR, family)
    os.makedirs(out_family_dir, exist_ok=True)

    total_tokens = 0

    for item in selected:

        src = item["path"]
        dst = os.path.join(out_family_dir, item["file"])

        shutil.copy2(src, dst)

        total_tokens += item["tokens"]

        final_rows.append({
            "family": family,
            "file": item["file"],
            "tokens": item["tokens"]
        })

    print(f"[+] Total tokens (family): {total_tokens}")

# ═══════════════════════════════════════════════════════════════
# SAVE CSV
# ═══════════════════════════════════════════════════════════════

df = pd.DataFrame(final_rows)
df.to_csv(OUTPUT_CSV, index=False)

print("\n====================================")
print("DONE ✔")
print("CSV:", OUTPUT_CSV)
print("====================================")