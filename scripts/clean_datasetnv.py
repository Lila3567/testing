import json
import re
import os
import pandas as pd
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ═══════════════════════════════════════════════
#  CONFIG PATHS
# ═══════════════════════════════════════════════
PATH_RAW_JSON = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\balanced_dataset_final"
PATH_LABELS_CSV = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\balanced_dataset_final\dataset_metadata.csv"
PATH_OUTPUT_BASE = r"C:\Users\WINDOWS\Downloads\Telegram Desktop\base vectorielle\base vectorielle\data\cleaned_datasetnv"

# ═══════════════════════════════════════════════
#  ENSEMBLES D'APIs INTÉRESSANTES
# ═══════════════════════════════════════════════

NETWORK_APIS = {
    "HttpSendRequestW", "HttpSendRequest", "HttpSendRequestA",
    "InternetOpenUrlW", "InternetOpenUrlA",
    "InternetOpenW",    "InternetOpenA",
    "InternetConnectW", "InternetConnectA",
    "URLDownloadToFileW", "URLDownloadToFileA",
    "InternetReadFile", "InternetReadFileEx",
    "InternetQueryOptionW", "InternetSetOptionW",
    "HttpOpenRequestW",  "HttpOpenRequestA",
    "HttpQueryInfoW",    "HttpAddRequestHeadersW",
    "WSAStartup", "WSASocketW", "connect", "send", "recv",
    "WSASend",    "WSARecv",    "bind",    "listen", "accept",
    "DnsQuery_W", "DnsQuery_A", "getaddrinfo", "gethostbyname",
}

INJECTION_APIS = {
    "VirtualAlloc", "VirtualAllocEx", "VirtualProtect", "VirtualProtectEx",
    "WriteProcessMemory", "NtWriteVirtualMemory",
    "CreateThread", "CreateRemoteThread", "CreateRemoteThreadEx",
    "NtCreateThreadEx", "RtlCreateUserThread",
    "QueueUserAPC", "NtQueueApcThread",
    "SetThreadContext", "NtSetContextThread",
    "MapViewOfFile", "MapViewOfFileEx", "NtMapViewOfSection",
}

EVASION_APIS = {
    "IsDebuggerPresent", "CheckRemoteDebuggerPresent",
    "NtQueryInformationProcess", "NtSetInformationThread",
    "SleepEx", "Sleep", "GetTickCount", "GetTickCount64",
    "QueryPerformanceCounter", "timeGetTime",
    "GetSystemTime", "NtDelayExecution",
    "FindWindowW", "FindWindowA",
    "GetForegroundWindow",
}

PERSISTENCE_APIS = {
    "RegSetValueExW", "RegSetValueExA", "RegSetValueEx",
    "RegCreateKeyExW", "RegCreateKeyExA", "RegCreateKeyEx",
    "NtSetValueKey",
    "CreateServiceW", "CreateServiceA",
    "StartServiceW",  "StartServiceA",
    "OpenSCManagerW",
    "SHSetValueW",    "SHSetValueA",
}

DISCOVERY_APIS = {
    "GetComputerNameW",  "GetComputerNameA",
    "GetComputerNameExW",
    "GetSystemInfo",     "GetNativeSystemInfo",
    "IsWow64Process",    "IsWow64Process2",
    "GetVersionExW",     "GetVersionExA",    "RtlGetVersion",
    "GetUserNameW",      "GetUserNameA",
    "LookupAccountNameLocalW", "LookupAccountSidW",
    "SCardEstablishContext",
    "NetShareEnum",      "NetUserEnum",
}

EXECUTION_APIS = {
    "ShellExecuteW", "ShellExecuteA", "ShellExecuteExW",
    "WinExec", "CreateProcessW", "CreateProcessA",
    "CreateProcessInternalW",
    "NtCreateProcess", "NtCreateProcessEx",
    "ZwCreateProcess",
    "LoadLibraryW", "LoadLibraryA", "LoadLibraryExW",
    "GetProcAddress",
    "CoCreateInstance",
}

ALL_INTERESTING_APIS = (
    NETWORK_APIS | INJECTION_APIS | EVASION_APIS | PERSISTENCE_APIS |
    DISCOVERY_APIS | EXECUTION_APIS
)

STANDARD_SECTIONS = {
    ".text", ".data", ".rdata", ".rsrc", ".reloc",
    ".idata", ".xdata", ".pdata", ".edata",
}


# ═══════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════

def normalize_api(api: str | None) -> str | None:
    return api.strip() if api else None


def dedup_list(lst: list) -> list:
    return list(dict.fromkeys([x for x in lst if x]))


def categorize_api(api_name: str) -> str:
    base = api_name.split(".")[-1] if "." in api_name else api_name
    if base in NETWORK_APIS:     return "NETWORK"
    if base in INJECTION_APIS:   return "INJECTION"
    if base in EVASION_APIS:     return "EVASION"
    if base in PERSISTENCE_APIS: return "PERSISTENCE"
    if base in DISCOVERY_APIS:   return "DISCOVERY"
    if base in EXECUTION_APIS:   return "EXECUTION"
    return "OTHER"


def is_ip(address: str) -> bool:
    return isinstance(address, str) and bool(
        re.match(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?$", address)
    )


def is_suspicious_file(f: str) -> bool:
    if not f:
        return False
    fl = f.lower()
    suspicious_exts  = (".exe", ".dll", ".bat", ".ps1", ".vbs", ".scr", ".dat", ".config", ".tmp", ".pif")
    suspicious_paths = ("\\appdata\\local\\temp\\", "\\appdata\\roaming\\", "\\appdata\\local\\", "downloader", "\\temp\\", "\\tmp\\")
    suspicious_names = ("regsvcs", "schtasks", "netsh", "cmd.exe", "windefend", "mschedexe")
    if any(fl.endswith(ext) for ext in suspicious_exts):   return True
    if any(p in fl for p in suspicious_paths):              return True
    if any(n in fl for n in suspicious_names):              return True
    return False


# ═══════════════════════════════════════════════
#  NETTOYAGE DU JSON SANDBOX
# ═══════════════════════════════════════════════

def clean_sandbox_json(raw_report) -> str:
    try:
        if isinstance(raw_report, str):
            data = json.loads(raw_report)
        else:
            data = raw_report

        if isinstance(data, list):
            if not data:
                return json.dumps({"error": "JSON vide"})
            data = data[0]

        behavior     = data.get("behavior") or {}
        summary      = behavior.get("summary") or {}
        network_data = data.get("network") or {}
        processes    = behavior.get("processes") or []
        static_pe    = (data.get("static") or {}).get("pe") or {}
        info         = data.get("info") or {}

        # ─── 1. Extraction des APIs ───────────────────────────────────
        apis: dict[str, str] = {}   # api_name → catégorie
        imported_network: list[str] = []

        # 1a. Imports statiques PE
        for dll in static_pe.get("imports", []) or []:
            if not isinstance(dll, dict):
                continue
            dll_name = dll.get("dll", "")
            for imp in dll.get("imports", []) or []:
                if not isinstance(imp, dict):
                    continue
                fn = normalize_api(imp.get("name"))
                if not fn:
                    continue
                full_api = f"{dll_name}.{fn}"
                apis[full_api] = categorize_api(fn)
                if fn in NETWORK_APIS:
                    imported_network.append(full_api)

        # 1b. Resolved APIs (summary)
        for r_api in summary.get("resolved_apis") or []:
            if r_api:
                apis[r_api] = categorize_api(r_api)

        # 1c. APIs depuis les appels de processus
        commands_from_procs: list[str] = []
        for p in processes or []:
            if not isinstance(p, dict):
                continue
            for call in p.get("calls", []) or []:
                if not isinstance(call, dict):
                    continue
                api = call.get("api")
                if api:
                    apis[api] = categorize_api(api)
            cmd = p.get("command_line")
            if cmd and cmd not in commands_from_procs:
                commands_from_procs.append(cmd)

        # Construire la liste finale avec préfixe catégorie
        categorized_apis = [f"[{cat}] {name}" for name, cat in sorted(apis.items())]

        # ─── 2. Commandes ─────────────────────────────────────────────
        all_commands = dedup_list(
            (summary.get("executed_commands") or []) + commands_from_procs
        )

        # ─── 3. Réseau ────────────────────────────────────────────────
        domains = [
            d.get("domain")
            for d in network_data.get("domains", []) or []
            if isinstance(d, dict) and d.get("domain") and not is_ip(d.get("domain"))
        ]
        http_uris = [
            r.get("uri")
            for r in network_data.get("http", []) or []
            if isinstance(r, dict) and r.get("uri")
        ]
        tcp_hosts = [
            h.get("dst")
            for h in network_data.get("tcp", []) or []
            if isinstance(h, dict) and h.get("dst") and not is_ip(h.get("dst"))
        ]
        network     = dedup_list(domains + http_uris + tcp_hosts)
        network_dlls = dedup_list(imported_network)

        # ─── 4. Fichiers suspects ─────────────────────────────────────
        suspicious_files = [f for f in (summary.get("files") or []) if is_suspicious_file(f)]

        # ─── 5. Registre ──────────────────────────────────────────────
        all_keys = dedup_list(
            (summary.get("keys") or []) + (summary.get("write_keys") or [])
        )

        # ─── 6. Services ──────────────────────────────────────────────
        created_services = dedup_list(summary.get("created_services") or [])
        started_services = dedup_list(summary.get("started_services") or [])

        # ─── 7. Mutex ─────────────────────────────────────────────────
        mutexes = dedup_list(summary.get("mutexes") or [])

        # ─── 8. Anomalies PE ──────────────────────────────────────────
        sections_suspicious = [
            s.get("name")
            for s in static_pe.get("sections", []) or []
            if isinstance(s, dict) and s.get("name") not in STANDARD_SECTIONS
        ]
        reported = static_pe.get("reported_checksum")
        actual   = static_pe.get("actual_checksum")

        pe_anomalies = {
            "signed":              len(static_pe.get("digital_signers", []) or []) > 0,
            "checksum_mismatch":   (reported is not None and actual is not None and reported != actual),
            "overlay_size":        (static_pe.get("overlay", {}) or {}).get("size"),
            "suspicious_sections": [s for s in sections_suspicious if s],
            "reported_checksum":   reported,
            "actual_checksum":     actual,
            "num_imports":         len(apis),
        }

        # ─── 9. Informations générales ────────────────────────────────
        file_type    = info.get("category") or ""
        machine_type = static_pe.get("machine_type") or ""

        cleaned = {
            "file_type":         file_type,
            "machine_type":      machine_type,
            "api_calls":         categorized_apis,
            "commands":          all_commands,
            "files":             suspicious_files,
            "keys":              all_keys,
            "network":           network,
            "network_dlls":      network_dlls,
            "mutexes":           mutexes,
            "started_services":  started_services,
            "created_services":  created_services,
            "pe_anomalies":      pe_anomalies,
        }

        return json.dumps(cleaned, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Erreur nettoyage : {str(e)}"})

# ═══════════════════════════════════════════════
#  LOGIQUE D'ORGANISATION PAR FAMILLE
# ═══════════════════════════════════════════════

def run_pipeline():
    print("[*] Reading CSV labels...")
    # Charger le CSV
    df_labels = pd.read_csv(PATH_LABELS_CSV)
    
    # Créer le dictionnaire de mapping (sha256 -> classification_family)
    label_map = dict(zip(df_labels['sha256'], df_labels['family']))

    # Créer le dossier de sortie principal s'il n'existe pas
    os.makedirs(PATH_OUTPUT_BASE, exist_ok=True)

    # Lister les fichiers JSON dans le dossier source
    # Recherche récursive des JSON
    # Recherche récursive des JSON
    # Lister les fichiers JSON dans le dossier source
    json_files = []

    for root, _, files in os.walk(PATH_RAW_JSON):
     for f in files:
        if f.endswith(".json"):
            json_files.append(os.path.join(root, f))

    print(f"[*] Trouvé {len(json_files)} fichiers. Début du traitement...")

    for filepath in json_files:

        filename = os.path.basename(filepath)
        sha256 = filename.replace(".json", "")

        # récupérer la famille
        family = label_map.get(sha256, "Unknown")

        try:
           # 1. Lire le JSON brut
           with open(filepath, 'r', encoding='utf-8') as f:
                raw_content = json.load(f)

           # 2. Nettoyage
           cleaned_str = clean_sandbox_json(raw_content)
           cleaned_obj = json.loads(cleaned_str)

            # 3. Ajouter SHA + famille
           final_output = {
              "sha256": sha256,
              "family": family,
              **cleaned_obj
            }

            # 4. Créer dossier famille
           family_path = os.path.join(PATH_OUTPUT_BASE, str(family))
           os.makedirs(family_path, exist_ok=True)

            # 5. Sauvegarder JSON nettoyé
           output_file_path = os.path.join(family_path, filename)

           with open(output_file_path, 'w', encoding='utf-8') as f_out:
             json.dump(final_output, f_out, indent=2)

           print(f"[OK] {sha256[:10]}... -> Dossier: {family}")

        except Exception as e:
           print(f"[ERREUR] Impossible de traiter {filename}: {e}")

if __name__ == "__main__":
    run_pipeline()
    print("\n[Terminé] Tous les fichiers ont été nettoyés et classés.")