import json
import os
import requests
import time
import csv
import tiktoken
import re
from collections import Counter

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
PATH_CLEANED_FILE = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv\lokibot"
OUTPUT_DIR        = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv\lokibot\analysis_results_lokibot"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

ANALYST_MODEL = "openrouter/owl-alpha"
CHECKER_MODEL = "openai/gpt-oss-120b:free"

ENCODER = tiktoken.get_encoding("cl100k_base")
results = []
INCOMPLETE_LOG = "incomplete2.txt"

# ═══════════════════════════════════════════════════════════════════════════════
# TOKEN HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))

# ═══════════════════════════════════════════════════════════════════════════════
# PRE-COMPUTE EXACT STATS  (injected into both prompts)
# ═══════════════════════════════════════════════════════════════════════════════
def compute_stats(data: dict) -> dict:
    apis = data.get("api_calls", [])
    dll_counter = Counter()
    tag_counter  = Counter()
    for entry in apis:
        parts = entry.split(" ", 1)
        if len(parts) == 2:
            tag_counter[parts[0].strip("[]")] += 1
            dll_counter[parts[1].split(".")[0].lower()] += 1
    return {
        "total_api_calls":  len(apis),
        "dll_exact_counts": dict(dll_counter.most_common()),
        "tag_counts":       dict(tag_counter.most_common()),
        "sha256":           data.get("sha256", ""),
        "family":           data.get("family", ""),  
        "pe_anomalies":     data.get("pe_anomalies", {}),
        "mutexes":          data.get("mutexes", []),
        "network":          data.get("network", []),
        "network_dlls":     data.get("network_dlls", []),
        "commands":         data.get("commands", []),
        "files":            data.get("files", []),
        "started_services": data.get("started_services", []),
        "created_services": data.get("created_services", []),
    }

def stats_block_str(s: dict) -> str:
    dll_str = ", ".join(f"{k}={v}" for k, v in s["dll_exact_counts"].items())
    tag_str = ", ".join(f"{k}={v}" for k, v in s["tag_counts"].items())
    return (
        f"  sha256            : {s['sha256']}\n"
        f"  total_api_calls   : {s['total_api_calls']}\n"
        f"  dll_exact_counts  : {dll_str}\n"
        f"  tag_counts        : {tag_str}\n"
        f"  pe_anomalies      : {json.dumps(s['pe_anomalies'])}\n"
        f"  mutexes           : {s['mutexes']}\n"
        f"  commands          : {s['commands']}\n"
        f"  files             : {s['files']}\n"
        f"  network           : {s['network']}\n"
        f"  network_dlls      : {s['network_dlls']}\n"
        f"  started_services  : {s['started_services']}\n"
        f"  created_services  : {s['created_services']}"
    )

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYST PROMPT
# ═══════════════════════════════════════════════════════════════════════════════
ANALYST_PROMPT ="""
You are a senior malware analyst. Given this sandbox JSON report,
write an 5-section report in plain text, no markdown.

ABSOLUTE RULES:
- NEVER mention the malware family name anywhere in the report.
  Do not reference the "family" field from the JSON at all.
  The family label is stored separately and must not appear
  in any section of the analytical report.
- NEVER use your external knowledge to infer, describe, or
  explain any behavior — every claim must come from the JSON
  data alone
- NEVER write sentences like "[family] is known to..." or
  "[family] typically..." or "[family] has historically..." —
  these draw on external knowledge, not the JSON
- NEVER mention MITRE ATT&CK
- NEVER attribute intent to any API, ordinal call, mutex name,
  or registry key unless the JSON explicitly states it
- NEVER describe file operations (read/write/create) unless
  the JSON specifies them
- NEVER name DLLs as absent/present unless in the JSON
- NEVER invent registry categories with fewer than 2 supporting
  keys in the JSON
- NEVER use technical malware terminology such as "process
  hollowing", "reflective loading", "DGA", "sandbox evasion",
  "C2", "shellcode", "beacon", "dropper", "stager", or any
  similar term unless that exact term appears literally in the
  JSON data. Describe only what the JSON records: API names,
  call sequences, and field values.
- Frame all inferences explicitly as hypothesis:
  "One hypothesis is..." never as established fact
- For anything not in the JSON: write "not observed in this
  telemetry"
- For winspool.drv API calls, do NOT list every function
  individually. Group them by category, give 3-5 representative
  examples per group, then state the total count:
  "...and X additional functions not listed here for brevity."
- For any API group exceeding 10 functions, apply the same rule:
  summarize the group, cite examples, state total count.
- An incomplete report is worse than a summarized one.
- When grouping registry keys into categories, only group keys
  that share a genuine functional relationship. If a key cannot
  be grouped with another key of the same functional category,
  describe it individually without forcing it into a category.
  A single key described alone is better than a false grouping.
- NEVER describe a DLL or API as "printer-adjacent" or similar
  approximations — use only the exact functional description
  derivable from the function name itself.
- NEVER infer what an API "commonly" or "typically" does in a
  malware context — describe only the mechanical action the
  function name implies, then frame any broader interpretation
  as an explicit hypothesis.

FORMAT:

- Plain text only — no ##, no **, no #, no bullets
- Titles as: "1. Executive Overview"
- Full prose paragraphs only.
- The COMPLETE report must remain under 450 words total.
- Keep each section concise but informative.
- Every section must be complete, never truncate
- All 5 sections must always appear.

SECTIONS:

1. Executive Overview
   Summarize the observable behavior using only the JSON data.
   Include SHA256, PE anomalies, checksum values, signed status,
   suspicious sections, and general execution observations.

2. Behavioral Analysis
   Describe commands, API activity, registry interactions,
   mutexes, services, and notable file paths exactly as observed
   in the telemetry.

3. System and Network Interaction
   Describe network-related APIs, domains, URIs, DLLs,
   and host interaction artifacts strictly from the JSON.
   If network activity is absent, explicitly state that it
   was not observed in this telemetry.

4. Persistence and Execution Assessment
   Analyze observable persistence-related artifacts using only
   services, registry keys, commands, or files explicitly present
   in the JSON. If persistence is absent, provide cautious
   hypotheses explaining the absence.

5. Uncertainty and Observational Limits
   Describe important missing telemetry, unresolved ambiguities,
   and limitations of the observed execution. Explain what remains
   unknown and which additional analysis techniques could clarify
   those gaps.

JSON DATA:
{json_data}
"""

# ═══════════════════════════════════════════════════════════════════════════════
# CHECKER PROMPT
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# CHECKER PROMPT — CORRIGÉ (accolades doublées)
# ═══════════════════════════════════════════════════════════════════════════════
CHECKER_PROMPT = """
You are a strict hallucination auditor for malware analysis reports.
Your job: find errors, fix them, output a corrected report.

═══════════ PRE-COMPUTED GROUND TRUTH (authoritative) ═══════════
{stats_block}

═══════════ VERIFICATION RULES ═══════════

STEP 0 — SHA256 CHECK:
  Compare report SHA256 character by character against stats sha256.
  Flag [ERROR] if any character differs, even one.

STEP 1 — FAMILY NAME CHECK:
  Flag [RULE VIOLATION] if the report mentions the family name anywhere.
  The family name is: {family_name}
  This name must NEVER appear in the report under any form.

STEP 2 — FORMAT CHECK:
  Flag [RULE VIOLATION] for any markdown: **, *, ##, #, bullet points.
  Plain text ONLY is allowed.

STEP 3 — DLL COUNT CHECK:
  For each DLL count mentioned in the report:
    - Look up the exact count in dll_exact_counts above.
    - Flag [ERROR] if the stated number differs from the exact count.
    - Flag [ERROR] if the report uses "over X", "exceeding X",
      "approximately X", "more than X" instead of the exact integer.
    - Flag [ERROR] if a DLL name spelling differs from dll_exact_counts keys.

STEP 4 — HALLUCINATION CHECK:
  For each DLL or function name in the report:
    - If DLL not in dll_exact_counts -> flag [HALLUCINATION].
    - If DLL in dll_exact_counts but function absent from api_calls
      AND api_calls is NOT truncated -> flag [HALLUCINATION].
  For each file path: check files[] field. Present = NOT hallucination.
  For each command/argument: check commands[] field.
  For each mutex: check mutexes[] field.
  For each PE value: check pe_anomalies field.
  Be conservative: when in doubt, do NOT flag.

STEP 5 — JARGON CHECK:
  Flag [RULE VIOLATION] for: "process hollowing", "reflective loading",
  "DGA", "C2", "shellcode", "beacon", "dropper", "stager",
  "sandbox evasion" — unless that exact term is in the JSON.

STEP 6 — APPROXIMATION CHECK:
  Flag [RULE VIOLATION] for: "over X", "exceeding X", "approximately X",
  "more than X" when used for numeric counts. Exact integers only.

═══════════ DO NOT FLAG ═══════════
  - File paths present in files[] array
  - Arguments present in commands[] array
  - Any DLL present in dll_exact_counts
  - "One hypothesis is..." inferences
  - Correct exact counts verified against dll_exact_counts

═══════════ OUTPUT FORMAT (plain text only, no markdown) ═══════════

AUDIT FINDINGS:
[For each confirmed issue only]
  [TYPE] "exact quote from report" — field checked — reason

If none: "No issues detected."

CORRECTIONS APPLIED:
[What changed and why. If nothing: "No corrections required."]

CORRECTED REPORT:
[Full corrected 5-section report. Plain text. Under 600 words.
 All 5 sections complete. Fix ONLY confirmed issues — keep everything else.]

═══════════ JSON DATA (for function verification) ═══════════
{json_data}

═══════════ ANALYST REPORT TO AUDIT ═══════════
{analyst_report}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def already_processed(basename: str, output_dir: str):
    p = os.path.join(output_dir, basename.replace(".json", "_analysis.txt"))
    return os.path.exists(p), p

def already_checked(basename: str, output_dir: str):
    p = os.path.join(output_dir, basename.replace(".json", "_checked.txt"))
    return os.path.exists(p), p

def read_json(filepath: str):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data, json.dumps(data, ensure_ascii=False), True
    except Exception as e:
        print(f"   JSON error: {e}")
        return None, None, False

def call_llm(prompt: str, model: str, label: str = "LLM", max_tokens: int = 2500):
    for attempt in range(3):
        try:
            resp = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model":       model,
                    "messages":    [{"role": "user", "content": prompt}],
                    "max_tokens":  max_tokens,
                    "temperature": 0,
                },
                timeout=180,
            )
            if resp.status_code == 200:
                return True, resp.json()["choices"][0]["message"]["content"]
            print(f"   [{label}] HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"   [{label}] Retry {attempt+1}/3: {e}")
            time.sleep(2 ** attempt)
    return False, ""

def is_complete_report(report: str) -> bool:
    """Check all 5 sections are present."""
    return all(f"{i}." in report for i in range(1, 6))

def extract_corrected_report(checker_output: str) -> str:
    """Extract the CORRECTED REPORT section from checker output."""
    marker = "CORRECTED REPORT:"
    idx = checker_output.upper().find(marker.upper())
    if idx != -1:
        return checker_output[idx + len(marker):].strip()
    return checker_output.strip()

def compress_json_for_checker(data: dict, json_data: str, max_tokens: int) -> str:
    """
    Compress JSON for checker: keep all important fields,
    truncate api_calls and keys if needed.
    """
    apis = data.get("api_calls", [])
    keys = data.get("keys", [])

    # Always keep these fields complete
    keep = {
        "sha256":           data.get("sha256", ""),
        "family":           data.get("family", ""),
        "pe_anomalies":     data.get("pe_anomalies", {}),
        "mutexes":          data.get("mutexes", []),
        "network":          data.get("network", []),
        "network_dlls":     data.get("network_dlls", []),
        "commands":         data.get("commands", []),
        "files":            data.get("files", []),
        "started_services": data.get("started_services", []),
        "created_services": data.get("created_services", []),
    }
    base_tok = count_tokens(json.dumps(keep))
    remaining = max_tokens - base_tok - 500

    # api_calls: 70% of remaining budget
    api_budget = int(remaining * 0.70)
    api_kept = []
    for entry in apis:
        t = count_tokens(json.dumps(entry))
        if api_budget - t < 0:
            break
        api_kept.append(entry)
        api_budget -= t

    keep["api_calls"] = api_kept
    if len(api_kept) < len(apis):
        keep["api_calls_NOTE"] = (
            f"TRUNCATED: {len(api_kept)}/{len(apis)} entries shown. "
            "Use dll_exact_counts in stats_block to verify DLL counts."
        )

    # keys: remaining budget
    remaining -= count_tokens(json.dumps(api_kept))
    keys_kept = []
    for k in keys:
        t = count_tokens(json.dumps(k))
        if remaining - t < 0:
            break
        keys_kept.append(k)
        remaining -= t
    keep["keys"] = keys_kept
    if len(keys_kept) < len(keys):
        keep["keys_NOTE"] = f"TRUNCATED: {len(keys_kept)}/{len(keys)} entries shown."

    return json.dumps(keep, ensure_ascii=False)

def save_hallucination_log(sha256: str, findings: str, corrections: str, output_dir: str):
    log_path = os.path.join(output_dir, "hallucinations.txt")
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"[{timestamp}] SHA256: {sha256}\n")
        f.write(f"FINDINGS:\n{findings}\n")
        f.write(f"CORRECTIONS:\n{corrections}\n")
        f.write(f"{'='*70}\n")


def log_incomplete(file_name, reason=""):
    with open(INCOMPLETE_LOG, "a", encoding="utf-8") as f:
        f.write(f"{file_name} | {reason}\n")
    with open(INCOMPLETE_LOG, "a", encoding="utf-8") as f:
        f.write(file_name + "\n")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
def run():
    print("=" * 70)
    print("MALWARE ANALYSIS + HALLUCINATION CHECKER PIPELINE — FINAL v4")
    print("=" * 70)

    if not os.path.exists(PATH_CLEANED_FILE):
        print("ERROR: PATH_CLEANED_FILE not found.")
        return

    # Collect JSON files
    all_json = []
    for root, _, files in os.walk(PATH_CLEANED_FILE):
        for f in files:
            if f.endswith(".json"):
                all_json.append(os.path.join(root, f))

    all_json = all_json[:100]
    print(f"[+] Total JSON files : {len(all_json)}")

    already_done_count = sum(
        1 for p in all_json
        if already_checked(os.path.basename(p), OUTPUT_DIR)[0]
    )
    print(f"[+] Already done     : {already_done_count}")
    print(f"[+] To process       : {len(all_json) - already_done_count}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i, file in enumerate(all_json, 1):
        basename = os.path.basename(file)
        print(f"\n[{i}/{len(all_json)}] {basename}")
        print("─" * 70)

        # Load JSON
        data_obj, json_data, ok = read_json(file)
        if not ok:
            print("   ❌ JSON read error — skipping")
            continue

        # Pre-compute stats 
        stats = compute_stats(data_obj)
        sb = stats_block_str(stats)
        family_name = stats["family"]

        # ════════════════════════════════════════════════════════════════════
        # STEP 1 — ANALYST LLM
        # ════════════════════════════════════════════════════════════════════
        done, analyst_path = already_processed(basename, OUTPUT_DIR)

        if done:
            print("   ⏭  Analyst report exists — loading")
            with open(analyst_path, encoding="utf-8") as f:
                analyst_report = f.read()
        else:
            full_prompt = ANALYST_PROMPT.format(
                stats_block=sb,
                json_data=json_data,
            )
            input_tok = count_tokens(full_prompt)
            print(f"   📥 Analyst input tokens : {input_tok}")

            # Retry up to 2 times if report is incomplete
            analyst_report = ""
            for attempt in range(2):
                ok2, analyst_report = call_llm(
                    full_prompt, ANALYST_MODEL, "ANALYST", max_tokens=2500
                )
                if ok2 and analyst_report.strip() and is_complete_report(analyst_report):
                    break
                print(f"   ⚠  Attempt {attempt+1}: incomplete report — retrying")
                time.sleep(2)

            if not analyst_report.strip() or not is_complete_report(analyst_report):
                print("   ❌ Analyst failed or incomplete after 2 attempts — skipping")
                results.append({
                    "file": basename, "sha256": stats["sha256"],
                    "analyst_status": "failed", "checker_status": "skipped",
                    "issues_found": 0, "report_valid": "NO",
                })
                continue

            with open(analyst_path, "w", encoding="utf-8") as f:
                f.write(analyst_report)
            print(f"   ✅ Analyst saved ({count_tokens(analyst_report)} tokens)")

        # ════════════════════════════════════════════════════════════════════
        # STEP 2 — CHECKER LLM
        # ════════════════════════════════════════════════════════════════════
        checked_done, checked_path = already_checked(basename, OUTPUT_DIR)

        if checked_done:
            print("   ⏭  Checker already done — skipping")
            results.append({
                "file": basename, "sha256": stats["sha256"],
                "analyst_status": "already_done", "checker_status": "already_done",
                "issues_found": 0, "report_valid": "ALREADY_DONE",
            })
            continue

        # Compress JSON for checker (fits within 80k token budget)
        checker_report_tok = count_tokens(analyst_report)
        checker_prompt_base = count_tokens(
            CHECKER_PROMPT.format(
                stats_block="", family_name="", json_data="", analyst_report=""
            )
        )
        json_budget = 50_000 - checker_prompt_base - checker_report_tok - count_tokens(sb) - 500
        compressed_json = compress_json_for_checker(data_obj, json_data, max(1000, json_budget))

        checker_full_prompt = CHECKER_PROMPT.format(
            stats_block=sb,
            family_name=family_name,
            json_data=compressed_json,
            analyst_report=analyst_report,
        )
        checker_input_tok = count_tokens(checker_full_prompt)
        print(f"   🔍 Checker input tokens : {checker_input_tok}")

        ok3, checker_output = call_llm(
            checker_full_prompt, CHECKER_MODEL, "CHECKER", max_tokens=3000
        )

        if not ok3 or not checker_output.strip():
            print("   ❌ Checker failed")
            results.append({
                "file": basename, "sha256": stats["sha256"],
                "analyst_status": "success", "checker_status": "failed",
                "issues_found": 0, "report_valid": "UNKNOWN",
            })
            continue

        # Extract sections from checker output
        corrected_report = extract_corrected_report(checker_output)

        # Verify corrected report is complete
        if not is_complete_report(corrected_report):
          print("⚠ Corrected report incomplete — skipping save + logging")

          log_incomplete(basename ,"checker incomplete")  

          continue
        # Extract findings and corrections for the log
        findings_match = re.search(
            r'AUDIT FINDINGS:(.*?)(?:CORRECTIONS APPLIED:|CORRECTED REPORT:)',
            checker_output, re.DOTALL | re.IGNORECASE
        )
        corrections_match = re.search(
            r'CORRECTIONS APPLIED:(.*?)(?:CORRECTED REPORT:)',
            checker_output, re.DOTALL | re.IGNORECASE
        )
        findings_text   = findings_match.group(1).strip()   if findings_match   else ""
        corrections_text= corrections_match.group(1).strip() if corrections_match else ""

        # Count issues found
        issues_found = len(re.findall(r'\[(ERROR|HALLUCINATION|RULE VIOLATION|EXTERNAL KNOWLEDGE)\]',
                                      findings_text, re.IGNORECASE))
        no_issues = "no issues" in findings_text.lower() or findings_text.strip() == ""

        # Save hallucination log only if issues were found
        if issues_found > 0:
            save_hallucination_log(stats["sha256"], findings_text, corrections_text, OUTPUT_DIR)

        # Save _checked.txt (full audit output)
        with open(checked_path, "w", encoding="utf-8") as f:
            f.write(checker_output)

        # Save _corrected_report.txt (clean report only)
        corrected_path = checked_path.replace("_checked.txt", "_corrected_report.txt")
        with open(corrected_path, "w", encoding="utf-8") as f:
            f.write(corrected_report)

        report_valid = "VALID" if (no_issues or issues_found == 0) else f"FIXED ({issues_found} issues)"
        print(f"   ✅ Checker saved — Status: {report_valid}")
        print(f"   ✅ Corrected report → {os.path.basename(corrected_path)}")

        results.append({
            "file":            basename,
            "sha256":          stats["sha256"],
            "analyst_status":  "success",
            "checker_status":  "success",
            "issues_found":    issues_found,
            "report_valid":    report_valid,
        })

        time.sleep(1.5)

    # ═══════════════════════════════════════════════════════════════════════
    # CSV EXPORT
    # ═══════════════════════════════════════════════════════════════════════
    if results:
        csv_path = os.path.join(OUTPUT_DIR, "pipeline_result_v5.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

        valid_count  = sum(1 for r in results if "VALID" in r["report_valid"])
        total_issues = sum(r["issues_found"] for r in results)
        print("\n" + "=" * 55)
        print("FINAL STATISTICS")
        print("=" * 55)
        print(f"  Files processed    : {len(results)}")
        print(f"  Valid reports      : {valid_count}/{len(results)}")
        print(f"  Total issues fixed : {total_issues}")
        print(f"  Avg issues/file    : {total_issues/max(len(results),1):.1f}")
        print(f"\n  📁 CSV      : {csv_path}")
        print(f"  📁 Hall.log : {os.path.join(OUTPUT_DIR, 'hallucinations.txt')}")

    print("\n✅ DONE")

# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    run()