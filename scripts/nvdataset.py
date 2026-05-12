import os
import shutil
import pandas as pd

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════

LABELS_CSV = r"C:\Users\WINDOWS\Downloads\Public_Avast_CTU_CAPEv2_Dataset_Small\public_labels.csv"

JSON_DIR = r"C:\Users\WINDOWS\Downloads\Public_Avast_CTU_CAPEv2_Dataset_Small\public_small_reports\public_small_reports"

OUTPUT_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\balanced_dataset_final"

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "dataset_metadata.csv")

# ═══════════════════════════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════════════════════════

FAMILIES = [
    "Emotet",
    "Trickbot",
    "Lokibot",
    "njRAT"
]


TARGET_PER_FAMILY = 200


SIZE_MIN = 500 * 1024     # 500 KB
SIZE_MAX = 900 * 1024     # 900 KB

# ═══════════════════════════════════════════════════════════════
# CREATE OUTPUT
# ═══════════════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# LOAD CSV
# ═══════════════════════════════════════════════════════════════

print("[+] Loading labels CSV...")

labels = pd.read_csv(LABELS_CSV)


label_map = labels.set_index("sha256").to_dict(orient="index")

print("[✓] Labels loaded:", len(labels))

# ═══════════════════════════════════════════════════════════════
# INDEX JSON FILES
# ═══════════════════════════════════════════════════════════════

print("\n[+] Indexing JSON files...")

file_map = {}

for root, _, files in os.walk(JSON_DIR):

    for file in files:

        if file.endswith(".json"):

            sha = os.path.splitext(file)[0]

            full_path = os.path.join(root, file)

            file_map[sha] = full_path

print("[✓] Total JSON indexed:", len(file_map))

# ═══════════════════════════════════════════════════════════════
# BUILD DATASET
# ═══════════════════════════════════════════════════════════════

final_rows = []

global_total_size = 0

for family in FAMILIES:

    print("\n" + "=" * 70)
    print(f"FAMILY: {family}")
    print("=" * 70)

   
    fam_labels = labels[
        labels["classification_family"] == family
    ]

    candidates = []

    # ═══════════════════════════════════════════════════════════
    # SEARCH FILES
    # ═══════════════════════════════════════════════════════════

    for _, row in fam_labels.iterrows():

        sha = str(row["sha256"])

        if sha in file_map:

            path = file_map[sha]

            try:
                size = os.path.getsize(path)

                # filter by size
                if SIZE_MIN <= size <= SIZE_MAX:

                    candidates.append({
                        "sha256": sha,
                        "path": path,
                        "size": size
                    })

            except Exception as e:
                print(f"❌ Error reading {sha}: {e}")

    # ═══════════════════════════════════════════════════════════
    # SORT BIGGEST FIRST
    # ═══════════════════════════════════════════════════════════

    candidates = sorted(
        candidates,
        key=lambda x: x["size"],
        reverse=True
    )

    print(f"[+] Available between 500KB and 900KB : {len(candidates)}")

    # ═══════════════════════════════════════════════════════════
    # TAKE TOP FILES
    # ═══════════════════════════════════════════════════════════

    selected = candidates[:TARGET_PER_FAMILY]

    print(f"[+] Selected files                    : {len(selected)}")

    # ═══════════════════════════════════════════════════════════
    # CREATE FAMILY FOLDER
    # ═══════════════════════════════════════════════════════════

    family_dir = os.path.join(OUTPUT_DIR, family)

    os.makedirs(family_dir, exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # COPY FILES
    # ═══════════════════════════════════════════════════════════

    family_total_size = 0

    for item in selected:

        sha = item["sha256"]

        src = item["path"]

        dst = os.path.join(
            family_dir,
            os.path.basename(src)
        )

        shutil.copy2(src, dst)

        family_total_size += item["size"]

        info = label_map.get(sha, {})

        final_rows.append({
            "sha256": sha,
            "family": family,
            "type": info.get("classification_type", "Unknown"),
            "size_kb": round(item["size"] / 1024, 2),
            "date": info.get("date", "Unknown")
        })

    # ═══════════════════════════════════════════════════════════
    # FAMILY SIZE
    # ═══════════════════════════════════════════════════════════

    global_total_size += family_total_size

    print(
        f"[+] Total family size                 : "
        f"{family_total_size / (1024*1024):.2f} MB"
    )

# ═══════════════════════════════════════════════════════════════
# SAVE CSV
# ═══════════════════════════════════════════════════════════════

df = pd.DataFrame(final_rows)

df.to_csv(OUTPUT_CSV, index=False)

# ═══════════════════════════════════════════════════════════════
# FINAL STATS
# ═══════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("FINAL DATASET STATISTICS")
print("=" * 70)

print(f"[+] Total selected files : {len(df)}")

print(
    f"[+] Global dataset size  : "
    f"{global_total_size / (1024*1024):.2f} MB"
)

print(f"[+] Dataset folder       : {OUTPUT_DIR}")

print(f"[+] Metadata CSV         : {OUTPUT_CSV}")

print("\n✅ DONE")