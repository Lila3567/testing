import os
import shutil

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════

SOURCE_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv\lokibot\analysis_results_lokibot"

FINAL_DIR = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv\lokibot\analysis_results2_lokibot"

os.makedirs(FINAL_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════

def read_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except:
        return ""

def is_complete_report(text):
    return all(f"{i}." in text for i in range(1, 6))

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

all_files = os.listdir(SOURCE_DIR)

corrected_reports = [
    f for f in all_files
    if f.endswith("_corrected_report.txt")
]

copied = 0
skipped = 0

for corrected_file in corrected_reports:

    sha = corrected_file.replace("_corrected_report.txt", "")

    corrected_path = os.path.join(SOURCE_DIR, corrected_file)

    corrected_content = read_file(corrected_path)

    # vérifier rapport complet
    if not corrected_content.strip():
        print(f"[SKIP EMPTY] {sha}")
        skipped += 1
        continue

    if not is_complete_report(corrected_content):
        print(f"[SKIP INCOMPLETE] {sha}")
        skipped += 1
        continue

    # nom final
    final_name = f"{sha}_final_report.txt"

    dst = os.path.join(FINAL_DIR, final_name)

    shutil.copy2(corrected_path, dst)

    copied += 1

    print(f"[OK] {sha}")

# ═══════════════════════════════════════════════════════════════
# FINAL STATS
# ═══════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("FINAL REPORT EXPORT")
print("="*60)
print(f"[+] Reports copied : {copied}")
print(f"[+] Reports skipped: {skipped}")
print(f"[+] Output folder  : {FINAL_DIR}")
print("="*60)