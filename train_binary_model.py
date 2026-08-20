# app/backend/ml_pipeline/train_binary_model.py
from __future__ import annotations
import json
import random
import time
import joblib
import pandas as pd
from .evaluation_plots import generate_evaluation_plots
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional, Iterable, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from .config import PROCESSED_ROOT, DATASETS_ROOT
from .dataset_manager import (
    DatasetInfo,
    all_datasets,
    dataset_infos_for_filenames,
    _read_dataset,
)

from ml_pipeline.model_registry import register_model

TEXT_COL = "text"  # we normalize everything into this
LABEL_COL = "label"  # 0 = secure, 1 = vulnerable

# Default label mapping sets
POSITIVE_VALUES = {"vulnerable", "vuln", "1", "malicious", "true", "yes"}
NEGATIVE_VALUES = {"secure", "0", "benign", "safe", "false", "no"}

TRAINING_CONFIG_PATH = DATASETS_ROOT / "training_datasets.json"


@dataclass
class ColumnMapping:
    text_column: str
    label_column: str
    positive_values: Tuple[str, ...]
    negative_values: Tuple[str, ...]


# config helpers
def _load_training_config() -> Dict[str, Dict[str, Any]]:
    """
    Load training_datasets.json if present.

    Shape:
    {
      "datasets": [
        {
          "filename": "code_vulnerabilities.csv",
          "enabled": true,
          "text_column": "code",
          "label_column": "vuln_label",
          "positive_values": ["1", "vulnerable", "vuln"],
          "negative_values": ["0", "secure", "benign", "safe"],
          "description": "..."
        },
        ...
      ]
    }
    """
    if not TRAINING_CONFIG_PATH.exists():
        return {}

    try:
        data = json.loads(TRAINING_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] Failed to read {TRAINING_CONFIG_PATH}: {e}")
        return {}

    cfg_map: Dict[str, Dict[str, Any]] = {}
    for entry in data.get("datasets", []):
        fn = entry.get("filename")
        if not fn:
            continue
        # default enabled = true if missing
        if entry.get("enabled", True):
            cfg_map[str(fn)] = entry
    return cfg_map


def _mapping_from_config(
    df: pd.DataFrame, cfg: Dict[str, Any]
) -> Optional[ColumnMapping]:
    text_col = cfg.get("text_column")
    label_col = cfg.get("label_column")
    if not text_col or not label_col:
        return None

    if text_col not in df.columns or label_col not in df.columns:
        print(
            f"[WARN] Config for {cfg.get('filename')} refers to "
            f"text_column='{text_col}', label_column='{label_col}' "
            "but those columns are not in the file. Falling back."
        )
        return None

    pos_vals = cfg.get("positive_values") or list(POSITIVE_VALUES)
    neg_vals = cfg.get("negative_values") or list(NEGATIVE_VALUES)

    return ColumnMapping(
        text_column=text_col,
        label_column=label_col,
        positive_values=tuple(v.lower().strip() for v in pos_vals),
        negative_values=tuple(v.lower().strip() for v in neg_vals),
    )


# auto-detect mapping
def _infer_columns(df: pd.DataFrame) -> Optional[ColumnMapping]:
    cols_lower = {c.lower(): c for c in df.columns}

    label_candidates = [
        "label",
        "target",
        "vuln_label",
        "is_vuln",
        "is_malicious",
        "type",
    ]
    label_col: Optional[str] = None
    for lc in label_candidates:
        if lc in cols_lower:
            label_col = cols_lower[lc]
            break
    if not label_col:
        return None

    text_candidates = [
        "text",
        "code",
        "payload",
        "query",
        "snippet",
        "content",
        "pattern",
    ]
    text_col: Optional[str] = None
    for tc in text_candidates:
        if tc in cols_lower:
            text_col = cols_lower[tc]
            break
    if not text_col:
        return None

    return ColumnMapping(
        text_column=text_col,
        label_column=label_col,
        positive_values=tuple(POSITIVE_VALUES),
        negative_values=tuple(NEGATIVE_VALUES),
    )


SAFE_SNIPPETS_GENERIC = [
    "function validateInput(input) { return input.trim().length > 0; }",
    "const userId = req.params.id; logger.info('Loading profile', userId);",
    "try { db.connect(); } catch (err) { console.error(err); }",
    "if (isAuthenticated) { showDashboard(); } else { redirectToLogin(); }",
]

SAFE_SNIPPETS_WEB = [
    "<form method='POST' action='/login'><input name='email'/><input name='password' type='password'/></form>",
    "<input type='text' name='search' placeholder='Search...' />",
    "<a href='/profile?id=42'>View profile</a>",
    "POST /api/users HTTP/1.1",
    "GET /healthz HTTP/1.1",
]

SAFE_SNIPPETS_SQL = [
    "SELECT id, username FROM users WHERE id = ?",
    "SELECT * FROM orders WHERE user_id = $1",
    "INSERT INTO audit_log(event_type, created_at) VALUES($1, NOW())",
    "UPDATE users SET last_login = NOW() WHERE id = ?",
]

SAFE_SNIPPETS_MISC = [
    '{"event":"user_login","success":true,"ip":"10.0.0.1"}',
    "INFO  [AuthService] user logged in successfully",
    "DEBUG [DB] connection pool size = 10",
    "MAX_RETRIES=3\nLOG_LEVEL=info\nTIMEOUT_SECONDS=30",
]

ALL_SAFE_SNIPPETS = (
    SAFE_SNIPPETS_GENERIC + SAFE_SNIPPETS_WEB + SAFE_SNIPPETS_SQL + SAFE_SNIPPETS_MISC
)


# Generate n synthetic safe examples with mixed content.
def _generate_safe_samples(n: int) -> pd.DataFrame:
    if n <= 0:
        return pd.DataFrame(columns=[TEXT_COL, LABEL_COL])

    texts: List[str] = []
    for _ in range(n):
        texts.append(random.choice(ALL_SAFE_SNIPPETS))

    return pd.DataFrame(
        {
            TEXT_COL: texts,
            LABEL_COL: [0] * len(texts),
        }
    )


# core loading & normalization
def _load_and_normalize(
    datasets: Iterable[DatasetInfo],
    cfg_map: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []

    for info in datasets:
        if not info.exists:
            print(f"[WARN] Dataset missing on disk: {info.path}")
            continue

        fmt = info.format
        if not fmt:
            print(f"[WARN] Unknown format for dataset {info.filename}, skipping.")
            continue

        try:
            df = _read_dataset(info.path, fmt)
        except Exception as e:
            print(f"[WARN] Failed to read {info.path}: {e}")
            continue

        cfg = cfg_map.get(info.filename)
        mapping = _mapping_from_config(df, cfg) if cfg else None
        if not mapping:
            mapping = _infer_columns(df)

        if not mapping:
            print(
                f"[WARN] Could not infer text/label columns for {info.filename}; "
                f"columns={list(df.columns)}. Skipping."
            )
            continue

        tmp = pd.DataFrame()
        tmp[TEXT_COL] = df[mapping.text_column].astype(str)
        raw_labels = df[mapping.label_column].astype(str).str.lower().str.strip()
        pos_values = set(mapping.positive_values)
        neg_values = set(mapping.negative_values)

        def map_label(v: str) -> int:
            if v in pos_values:
                return 1
            if v in neg_values:
                return 0
            return 1

        tmp[LABEL_COL] = raw_labels.map(map_label)
        rows.append(tmp)

        print(
            f"[INFO] Using dataset {info.filename} with columns "
            f"text='{mapping.text_column}', label='{mapping.label_column}' "
            f"({len(tmp)} rows)"
        )

    if not rows:
        raise RuntimeError(
            "No datasets could be loaded/normalized. "
            "Check column names, formats, and training_datasets.json."
        )

    merged = pd.concat(rows, ignore_index=True)
    merged = merged.dropna(subset=[TEXT_COL, LABEL_COL])
    merged = merged[merged[TEXT_COL].str.strip().astype(bool)]

    print(f"[INFO] Total merged dataset size BEFORE synthetic safe: {len(merged)} rows")
    return merged


def _build_model(algorithm: str) -> Pipeline:
    algo = algorithm.lower().strip()

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=100_000,
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"\b\w+\b",
    )

    if algo in {"logreg", "logistic", "logistic_regression"}:
        clf = LogisticRegression(
            max_iter=200,
            n_jobs=-1,
        )
    elif algo in {"linear_svm", "svm"}:
        clf = LinearSVC()
    else:
        raise ValueError(
            f"Unsupported algorithm '{algorithm}'. Use 'logreg' or 'linear_svm'."
        )

    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", clf),
        ]
    )


# entrypoint
def train_and_save(
    algorithm: str = "logreg",
    selected_filenames: Optional[List[str]] = None,
) -> None:
    # Decide which datasets to use
    if selected_filenames:
        ds_infos = dataset_infos_for_filenames(selected_filenames)
        if not ds_infos:
            raise ValueError(
                f"No datasets match the selected filenames: {selected_filenames}"
            )
    else:
        ds_infos = [d for d in all_datasets() if d.exists]

    print("[INFO] Training using datasets:")
    for d in ds_infos:
        print(f"  - {d.source or 'unknown'} :: {d.name} -> {d.filename}")

    cfg_map = _load_training_config()
    if cfg_map:
        print(f"[INFO] Loaded training config from {TRAINING_CONFIG_PATH}")

    df = _load_and_normalize(ds_infos, cfg_map)
    num_vuln = int((df[LABEL_COL] == 1).sum())
    num_safe = int((df[LABEL_COL] == 0).sum())
    print(f"[INFO] Label counts BEFORE synthetic: safe={num_safe}, vuln={num_vuln}")

    if num_safe == 0 or num_safe < int(0.3 * num_vuln):
        target_safe = max(num_vuln, 500)
        to_add = target_safe - num_safe
        if to_add > 0:
            print(f"[INFO] Generating {to_add} synthetic SAFE examples (Option C).")
            safe_df = _generate_safe_samples(to_add)
            df = pd.concat([df, safe_df], ignore_index=True)

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    num_vuln = int((df[LABEL_COL] == 1).sum())
    num_safe = int((df[LABEL_COL] == 0).sum())
    print(f"[INFO] Label counts AFTER synthetic: safe={num_safe}, vuln={num_vuln}")
    print(f"[INFO] Training on {len(df)} total examples")

    X_train, X_test, y_train, y_test = train_test_split(
        df[TEXT_COL],
        df[LABEL_COL],
        test_size=0.2,
        random_state=42,
        stratify=df[LABEL_COL],
    )

    model = _build_model(algorithm)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    print("[INFO] Evaluation on holdout set:")
    print(classification_report(y_test, y_pred, digits=4))

    # Persist model
    models_dir = PROCESSED_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "binary_vuln_model.joblib"
    joblib.dump(model, out_path)
    print(f"[OK] Saved model to {out_path}")

    # Persist metadata used by /admin/pipeline/datasets
    meta = {
        "algorithm": algorithm,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            {
                "name": d.name,
                "filename": d.filename,
                "path": str(d.path),
                "exists": d.exists,
                "rows": d.rows,
                "cols": d.cols,
                "format": d.format,
                "notes": d.notes,
                "source": d.source,
            }
            for d in ds_infos
        ],
    }

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    meta_path = PROCESSED_ROOT / "training_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Wrote training metadata to {meta_path}")


if __name__ == "__main__":
    train_and_save()
