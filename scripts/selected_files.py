import os
import json

# =========================================================
# CONFIG
# =========================================================

DATASET_PATH = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv"

OUTPUT_FILE = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\selected_files.json"

# =========================================================
# TOKEN ESTIMATION
# =========================================================

def estimate_tokens(text):
    # estimation simple
    return int(len(text.split()) * 1.3)

# =========================================================
# MAIN
# =========================================================

selected_files = {}

# parcourir les familles
for family in os.listdir(DATASET_PATH):

    family_path = os.path.join(DATASET_PATH, family)

    if not os.path.isdir(family_path):
        continue

    selected_files[family] = []

    # parcourir les JSON
    for filename in os.listdir(family_path):

        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(family_path, filename)

        try:
            # lire contenu JSON
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # calcul tokens
            tokens = estimate_tokens(content)

            # ajouter infos
            selected_files[family].append({
                "file": filename,
                "path": filepath,
                "tokens": tokens
            })

        except Exception as e:
            print(f"[ERREUR] {filename}: {e}")

# =========================================================
# SAVE
# =========================================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(selected_files, f, indent=4, ensure_ascii=False)

print("\n========================================")
print("[✓] selected_files.json créé")
print("Path:", OUTPUT_FILE)
print("========================================")