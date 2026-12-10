import json
import sys
from pathlib import Path
import os, sqlite3
import pandas as pd
import joblib
import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent        # c:\deep_learning\file_data
PROJECT_DIR = BASE_DIR.parent                     # c:\deep_learning
MODELS_DIR = BASE_DIR / "models"                  # c:\deep_learning\file_data\models
FINAL_DATA_DIR = BASE_DIR / "final_data"          # c:\deep_learning\file_data\final_data

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import app_dash
from app_dash import (
    AdvancedResidualMLP,
    assign_risk_tier,
    calculate_credit_score,
    ensure_schema_and_indexes,
    save_or_update_customer_in_db,
)

FINAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
TARGET_DB_FILE = BASE_DIR / "credit_risk.db"
app_dash.DB_FILE = TARGET_DB_FILE


def _emp_num_to_label(val):
    try:
        v = float(val)
    except Exception:
        return "5 years"
    if np.isnan(v) or v <= 0:
        return "NI"
    if v < 1:
        return "< 1 year"
    if v >= 10:
        return "10+ years"
    n = int(round(v))
    return "1 year" if n == 1 else f"{n} years"


def _extract_onehot(row, prefix, default_val):
    for col in row.index:
        if str(col).startswith(prefix):
            val = row[col]
            if pd.notna(val) and float(val) > 0:
                return str(col)[len(prefix) :]
    return default_val


def _clean_id(val, fallback):
    if pd.isna(val) or str(val).strip() == "":
        return fallback
    s = str(val).strip()
    try:
        f = float(s)
        if np.isfinite(f):
            return str(int(f)) if f.is_integer() else s
    except Exception:
        pass
    return s

def _resolve_csv_paths(csv_paths):
    if isinstance(csv_paths, (str, Path)):
        raw_paths = [csv_paths]
    else:
        raw_paths = list(csv_paths)

    resolved = []
    for p in raw_paths:
        fp = Path(p)
        if not fp.is_absolute():
            fp = BASE_DIR / fp
        if not fp.exists():
            raise FileNotFoundError(f"Không tìm thấy file CSV: {fp}")
        resolved.append(fp)
    return resolved

def import_scoring_csv_to_db(csv_path, limit=None):
    ensure_schema_and_indexes()

    csv_file = Path(csv_path)
    if not csv_file.is_absolute():
        csv_file = BASE_DIR / csv_file

    df = pd.read_csv(csv_file, nrows=limit, low_memory=False)
    total_rows = len(df)
    print(f"Đọc được {total_rows} dòng từ '{csv_file}'. Bắt đầu nạp vào '{TARGET_DB_FILE}'...")

    if "PD" not in df.columns:
        raise ValueError(f"Không tìm thấy cột 'PD' trong file '{csv_file}'. Các cột hiện có: {list(df.columns)}")

    pd_raw = pd.to_numeric(df["PD"], errors="coerce").to_numpy(dtype=np.float64)
    pd_probs = np.clip(np.nan_to_num(pd_raw, nan=0.20), 0.001, 0.999)

    saved_count = 0
    error_count = 0

    has_id = "id" in df.columns
    has_dataset = "Dataset" in df.columns
    has_rev = "revenue" in df.columns
    has_rev_log = "revenue_log" in df.columns
    has_loan = "loan_amnt" in df.columns
    has_dti = "dti_n" in df.columns
    has_fico = "fico_n" in df.columns
    has_emp = "emp_length_num" in df.columns

    for idx, r in enumerate(df.itertuples(index=False)):
        try:
            row_series = pd.Series(r, index=df.columns)
            base_id = _clean_id(getattr(r, "id", None) if has_id else None, f"CUST_{idx + 1:06d}")

            if has_dataset and pd.notna(getattr(r, "Dataset", None)):
                split_tag = str(getattr(r, "Dataset")).strip()[:3].upper()
                cust_id = base_id if base_id.startswith(f"{split_tag}_") else f"{split_tag}_{base_id}"
            else:
                cust_id = base_id

            loan_val = float(pd.to_numeric(getattr(r, "loan_amnt", 15000), errors="coerce")) if has_loan else 15000.0
            if not np.isfinite(loan_val):
                loan_val = 15000.0

            dti_val = float(pd.to_numeric(getattr(r, "dti_n", 15.5), errors="coerce")) if has_dti else 15.5
            if not np.isfinite(dti_val):
                dti_val = 15.5

            fico_val = float(pd.to_numeric(getattr(r, "fico_n", 680), errors="coerce")) if has_fico else 680.0
            if not np.isfinite(fico_val):
                fico_val = 680.0

            if has_rev and pd.notna(getattr(r, "revenue", np.nan)):
                rev_val = float(pd.to_numeric(getattr(r, "revenue"), errors="coerce"))
            elif has_rev_log and pd.notna(getattr(r, "revenue_log", np.nan)):
                rev_log_num = float(pd.to_numeric(getattr(r, "revenue_log"), errors="coerce"))
                rev_val = float(np.expm1(rev_log_num)) if np.isfinite(rev_log_num) else 65000.0
            else:
                rev_val = 65000.0
            if not np.isfinite(rev_val):
                rev_val = 65000.0

            emp_label = _emp_num_to_label(getattr(r, "emp_length_num", 5) if has_emp else 5)
            home_val = _extract_onehot(row_series, "home_ownership_n_", "MORTGAGE")
            purpose_val = _extract_onehot(row_series, "purpose_", "debt_consolidation")

            pd_prob = float(pd_probs[idx])
            score = calculate_credit_score(pd_prob)
            tier_name, recommendation, policy = assign_risk_tier(score)

            save_or_update_customer_in_db(
                cust_id=cust_id,
                loan_amnt=loan_val,
                revenue=round(rev_val, 2),
                dti=dti_val,
                fico=fico_val,
                emp_length=emp_label,
                purpose=purpose_val,
                home=home_val,
                pd_prob=pd_prob,
                score=score,
                tier_name=tier_name,
                recommendation=recommendation,
                policy=policy,
            )
            saved_count += 1

            if (idx + 1) % 5000 == 0 or (idx + 1) == total_rows:
                print(f"Tiến độ: {idx + 1}/{total_rows} dòng (đã lưu {saved_count}, lỗi {error_count})")

        except Exception as e:
            error_count += 1
            if error_count <= 10:
                print(f"Lỗi tại dòng {idx + 1}: {e}")

    print(f"Hoàn tất: đã lưu {saved_count}/{total_rows} dòng (lỗi {error_count}) vào '{TARGET_DB_FILE}'.")

if __name__ == "__main__":
    # 1. Chạy thử bản mẫu 60.000 dòng (đều cả Train / Validation / Test) để kiểm tra nhanh trên dashboard
    import_scoring_csv_to_db(MODELS_DIR / "all_splits_sample_scored.csv", limit=None)

    # 2. Nạp full 1.347.681 dòng:
    #import_scoring_csv_to_db(MODELS_DIR / "all_splits_scored.csv", limit=None)