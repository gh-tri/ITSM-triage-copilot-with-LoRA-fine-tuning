import json
import re
import argparse
from pathlib import Path
import pandas as pd

CATEGORIES = [
    "Fileservice",
    "Support general",
    "Software",
    "O365",
    "Active Directory",
    "Computer-Services",
    "EOL",
]

ROUTING = {
    "Fileservice": "File Services",
    "Support general": "Service Desk",
    "Software": "Software Support",
    "O365": "O365 Support",
    "Active Directory": "AD Support",
    "Computer-Services": "Workstation Support",
    "EOL": "Endpoint Lifecycle",
}

TEXT_COL_CANDIDATES = ["text", "ticket", "ticket_text", "description", "body", "request", "content"]

INSTRUCTION = (
    "You are an ITSM triage copilot. Classify and route the ticket.\n"
    "Return STRICT JSON only (no markdown, no extra keys).\n"
    f"Allowed category values: {CATEGORIES}\n"
    "Allowed priority values: [P1, P2, P3, P4]\n"
    "JSON schema (exact keys):\n"
    "{"
    "\"category\": string, "
    "\"priority\": \"P1\"|\"P2\"|\"P3\"|\"P4\", "
    "\"routing_group\": string, "
    "\"first_response_steps\": [string, ...], "
    "\"pii_redaction_applied\": boolean, "
    "\"confidence\": number"
    "}"
)

def pick_text_column(df: pd.DataFrame) -> pd.Series:
    cols = [str(c).lower() for c in df.columns]
    for cand in TEXT_COL_CANDIDATES:
        if cand in cols:
            return df[df.columns[cols.index(cand)]].astype(str)
    return df.iloc[:, -1].astype(str)

def pick_label_column(df: pd.DataFrame) -> pd.Series:
    cols = [str(c).lower() for c in df.columns]
    if "category_truth" in cols:
        return df[df.columns[cols.index("category_truth")]].astype(str)
    return df.iloc[:, -1].astype(str)

def norm_label(x: str) -> str:
    s = str(x).strip()
    s = s.strip('"').strip("'").strip()
    s = s.replace("\ufeff", "")
    s = re.sub(r"\s+", " ", s)
    return s

def pii_redact(text: str):
    orig = text
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL]", text)
    text = re.sub(r"\b(\+?\d[\d\s().-]{7,}\d)\b", "[PHONE]", text)
    text = re.sub(r"\b([A-Z]{2,6}-\d{3,10})\b", "[TICKET_ID]", text)
    return text, (text != orig)

def priority_heuristic(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["urgent", "asap", "immediately", "production down", "outage", "cannot login", "can't login"]):
        return "P1"
    if any(k in t for k in ["blocked", "down", "failure", "error", "crash", "not working"]):
        return "P2"
    if any(k in t for k in ["request", "install", "setup", "how do i", "please add", "please enable"]):
        return "P3"
    return "P4"

def steps_for(cat: str):
    base = [
        "Acknowledge the ticket and confirm impact + scope.",
        "Ask for any missing repro details and timestamps.",
        "Check relevant monitoring or service health dashboards.",
    ]
    cat_steps = {
        "Active Directory": [
            "Verify account status and recent AD changes.",
            "Check SSO/auth logs and group memberships.",
        ],
        "O365": [
            "Check Microsoft 365 service health.",
            "Verify license status and account sign-in logs.",
        ],
        "Fileservice": [
            "Check share or permission path and recent ACL changes.",
            "Verify storage availability and connectivity.",
        ],
        "Software": [
            "Confirm software name and version plus OS details.",
            "Check install logs and dependency requirements.",
        ],
        "Computer-Services": [
            "Collect device model, OS, and error codes.",
            "Check device management and endpoint policies.",
        ],
        "EOL": [
            "Confirm device lifecycle status.",
            "Propose replacement or upgrade path and timeline.",
        ],
        "Support general": [
            "Clarify request type and route if specialized.",
        ],
    }
    return base + cat_steps.get(cat, [])[:3]

def build_split(x_path: Path, y_path: Path):
    X = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    texts = pick_text_column(X).tolist()
    labels = [norm_label(v) for v in pick_label_column(y).tolist()]

    if len(texts) != len(labels):
        raise ValueError(f"Mismatch: X={len(texts)} labels={len(labels)}")

    unknown = sorted(set(lab for lab in labels if lab not in CATEGORIES))
    if unknown:
        raise ValueError(f"Unknown labels found: {unknown[:20]}")

    out = []
    for text, cat in zip(texts, labels):
        redacted, redacted_flag = pii_redact(text.strip())
        payload = {
            "category": cat,
            "priority": priority_heuristic(redacted),
            "routing_group": ROUTING.get(cat, "Service Desk"),
            "first_response_steps": steps_for(cat)[:6],
            "pii_redaction_applied": bool(redacted_flag),
            "confidence": 0.85,
        }
        out.append({
            "instruction": INSTRUCTION,
            "input": f"Ticket:\n{redacted}",
            "output": json.dumps(payload, ensure_ascii=False),
            "system": "You are a helpful IT service desk assistant.",
        })
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = build_split(args.raw_dir / "X_train.csv", args.raw_dir / "y_train.csv")
    test = build_split(args.raw_dir / "X_test.csv", args.raw_dir / "y_test.csv")

    if not train:
        raise ValueError("Built 0 train examples")
    if not test:
        raise ValueError("Built 0 test examples")

    (args.out_dir / "itsm_triage_train.json").write_text(json.dumps(train, indent=2, ensure_ascii=False))
    (args.out_dir / "itsm_triage_test.json").write_text(json.dumps(test, indent=2, ensure_ascii=False))

    dataset_info = {
        "itsm_triage_train": {
            "file_name": "itsm_triage_train.json",
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
        },
        "itsm_triage_test": {
            "file_name": "itsm_triage_test.json",
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
        },
    }
    (args.out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2, ensure_ascii=False))

    print(f"Wrote {len(train)} train and {len(test)} test examples to {args.out_dir}")
    print(f"Wrote dataset_info.json to {args.out_dir}")

if __name__ == "__main__":
    main()