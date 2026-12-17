import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

# =========================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN (NỀN TỐI CỨNG CÁP, LAYOUT ADMINPRO)
# =========================================================================
st.set_page_config(
    page_title="Credit Risk DSS",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_FILE = BASE_DIR / "credit_risk.db"

st.markdown(
    """
    <style>
        .main, .stApp {
            background: linear-gradient(180deg, #060a12 0%, #0b1220 55%, #070b14 100%);
            color: #f1f5f9;
        }

        /* Mục lục Sidebar */
        /* Thu gọn khoảng cách dọc mặc định trong sidebar */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.45rem !important;
        }

        /* 3 nút mục lục: to hơn, căn lề trái, đổi màu + viền khi đang chọn */
        [data-testid="stSidebar"] .page-btn-active button,
        [data-testid="stSidebar"] .page-btn-idle button,
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            padding: 12px 16px !important;
            border-radius: 10px !important;
            min-height: 46px !important;
        }
        [data-testid="stSidebar"] .page-btn-active button,
        [data-testid="stSidebar"] .page-btn-active [data-testid="stBaseButton-secondary"] {
            background: linear-gradient(135deg, #be185d 0%, #9d174d 100%) !important;
            border: 2px solid #f472b6 !important;
            color: #ffffff !important;
            box-shadow: 0 6px 16px rgba(190, 24, 93, 0.35) !important;
        }
        [data-testid="stSidebar"] .page-btn-idle button,
        [data-testid="stSidebar"] .page-btn-idle [data-testid="stBaseButton-secondary"] {
            background: #111b2e !important;
            border: 1.5px solid #283b59 !important;
            color: #cbd5e1 !important;
            transition: all 0.15s ease !important;
        }
        [data-testid="stSidebar"] .page-btn-idle button:hover,
        [data-testid="stSidebar"] .page-btn-idle [data-testid="stBaseButton-secondary"]:hover {
            background: #182640 !important;
            border-color: #f472b6 !important;
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] div[class*="page-btn-"] button > div,
        [data-testid="stSidebar"] div[class*="page-btn-"] button p {
            width: 100% !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-size: 1rem !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] .page-btn-active button p {
            font-weight: 800 !important;
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] .page-btn-idle button p {
            font-weight: 600 !important;
        }

        /* Khung xanh trạng thái model: 1 dòng, chữ to vừa khung và căn giữa */
        .model-status-box {
            background: rgba(22, 101, 52, 0.38);
            border: 1.5px solid #22c55e;
            border-radius: 10px;
            padding: 11px 12px;
            margin: 6px 0 8px 0;
            text-align: center;
            color: #dcfce7;
            font-size: 0.9rem;
            font-weight: 700;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* 5 ô Tier: to ra và dàn đều vừa chiều ngang sidebar */
        .tier-strip {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 6px;
            margin-top: 8px;
            width: 100%;
        }
        .tier-pill {
            padding: 9px 4px;
            border-radius: 8px;
            font-size: 0.9rem;
            font-weight: 800;
            text-align: center;
            border: 1.5px solid;
            white-space: nowrap;
        }

        .hero-box {
            background: linear-gradient(135deg, #0e182c 0%, #14243d 65%, #0c1f30 100%);
            border: 1px solid #254166;
            border-left: 7px solid #0ea5e9;
            border-radius: 10px;
            padding: 18px 24px;
            margin-bottom: 12px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 1.95rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 0 0 4px 0;
            line-height: 1.2;
        }
        .hero-sub {
            font-size: 0.98rem;
            color: #cbd5e1;
            margin: 0;
            font-weight: 500;
        }
        .user-story-box {
            background: #101b30;
            border: 1px solid #263b59;
            border-left: 5px solid #f59e0b;
            border-radius: 8px;
            padding: 11px 16px;
            margin-bottom: 18px;
        }
        .user-story-label {
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #fbbf24;
            margin-bottom: 3px;
        }
        .user-story-text {
            font-size: 0.95rem;
            color: #f1f5f9;
            margin: 0;
            line-height: 1.45;
        }
        .section-heading {
            font-size: 1.28rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 12px 0 10px 0;
            padding-left: 10px;
            border-left: 4px solid #0ea5e9;
        }
        .ap-kpi-card {
            background: #0f172a;
            border: 1px solid #22344e;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .ap-kpi-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .ap-kpi-val {
            font-size: 1.65rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.15;
        }
        .ap-kpi-badge {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            font-weight: 700;
        }
        .b-blue { background: rgba(14, 165, 233, 0.18); color: #38bdf8; border: 1px solid #0284c7; }
        .b-green { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid #059669; }
        .b-amber { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid #d97706; }
        .b-rose { background: rgba(225, 29, 72, 0.2); color: #fb7185; border: 1px solid #be123c; }
        .ap-panel {
            background: #0f172a;
            border: 1px solid #22344e;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35);
            margin-bottom: 14px;
        }
        .tier-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 6px;
        }
        .tier-pill {
            padding: 4px 9px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 700;
            border: 1px solid;
        }
        .t1 { background: rgba(16, 185, 129, 0.2); color: #34d399; border-color: #059669; }
        .t2 { background: rgba(14, 165, 233, 0.2); color: #38bdf8; border-color: #0284c7; }
        .t3 { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border-color: #d97706; }
        .t4 { background: rgba(234, 88, 12, 0.22); color: #fb923c; border-color: #c2410c; }
        .t5 { background: rgba(225, 29, 72, 0.22); color: #fb7185; border-color: #be123c; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_hero(title: str, subtitle: str, story_role: str, story_goal: str, story_value: str):
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
        </div>
        <div class="user-story-box">
            <div class="user-story-label">User Story</div>
            <p class="user-story-text">
                Là <strong>{story_role}</strong>, tôi muốn <strong>{story_goal}</strong>,
                để <strong>{story_value}</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(text: str, accent_color: str = "#0ea5e9"):
    st.markdown(
        f'<div class="section-heading" style="border-left-color: {accent_color};">{text}</div>',
        unsafe_allow_html=True,
    )


# =========================================================================
# 2. CƠ SỞ DỮ LIỆU SQLITE
# =========================================================================
def get_db_connection():
    conn = sqlite3.connect(str(DB_FILE), timeout=10)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS customers (
            id TEXT PRIMARY KEY,
            loan_amnt REAL,
            revenue REAL,
            dti_n REAL,
            fico_n REAL,
            emp_length TEXT,
            purpose TEXT,
            home_ownership_n TEXT,
            PD_Probability REAL,
            Credit_Score INTEGER,
            Risk_Tier TEXT,
            Action_Recommendation TEXT,
            Policy_Detail TEXT
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_customer_id ON customers(id);")
    conn.commit()
    conn.close()


init_db()


def save_customer_record(
    cust_id, loan_amnt, revenue, dti, fico, emp_length, purpose, home,
    pd_prob, score, tier_name, recommendation, policy
):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR REPLACE INTO customers
        (id, loan_amnt, revenue, dti_n, fico_n, emp_length, purpose, home_ownership_n,
         PD_Probability, Credit_Score, Risk_Tier, Action_Recommendation, Policy_Detail)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(cust_id).strip(),
            float(loan_amnt),
            float(revenue),
            float(dti),
            float(fico),
            str(emp_length),
            str(purpose),
            str(home),
            float(pd_prob),
            int(score),
            str(tier_name),
            str(recommendation),
            str(policy),
        ),
    )
    conn.commit()
    conn.close()


def load_customers_df():
    conn = get_db_connection()
    df = pd.read_sql_query("SELECT * FROM customers ORDER BY rowid DESC", conn)
    conn.close()
    return df


# =========================================================================
# 3. MÔ HÌNH RESIDUAL MLP & QUY ĐỔI ĐIỂM TÍN DỤNG (PDO)
# =========================================================================
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim=128, dropout_rate=0.2, use_residual=True, use_bn=True, use_dropout=True):
        super().__init__()
        self.use_residual = use_residual
        layers = [nn.Linear(hidden_dim, hidden_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.SiLU())
        if use_dropout:
            layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        self.block = nn.Sequential(*layers)
        self.act = nn.SiLU()

    def forward(self, x):
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return self.act(out)


class AdvancedResidualMLP(nn.Module):
    def __init__(
        self, input_dim, hidden_dim=128, num_blocks=2, dropout_rate=0.2,
        use_residual=True, use_bn=True, use_dropout=True
    ):
        super().__init__()
        in_layers = [nn.Linear(input_dim, hidden_dim)]
        if use_bn:
            in_layers.append(nn.BatchNorm1d(hidden_dim))
        in_layers.append(nn.SiLU())
        self.input_layer = nn.Sequential(*in_layers)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout_rate, use_residual, use_bn, use_dropout) for _ in range(num_blocks)]
        )
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.input_layer(x)
        for blk in self.blocks:
            x = blk(x)
        return self.output_layer(x).squeeze(-1)


@st.cache_resource
def load_model_artifacts():
    ckpt_candidates = [
        ("ablation_no_skip", False, True, True),
        ("residual_full", True, True, True),
        ("ablation_no_bn_dropout", True, False, False),
    ]
    feature_cols_path = MODELS_DIR / "feature_columns.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    cfg_path = MODELS_DIR / "dl_training_results.json"

    if not feature_cols_path.exists():
        return None, None, None, "Chưa tìm thấy models/feature_columns.pkl"

    feature_columns = joblib.load(feature_cols_path)
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    cfg = {"hidden_dim": 128, "num_blocks": 2, "dropout_rate": 0.2}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
            cfg.update(raw_cfg.get("config", {}))

    chosen_ckpt = None
    chosen_flags = (True, True, True)
    for name, u_res, u_bn, u_do in ckpt_candidates:
        p = MODELS_DIR / f"best_model_{name}.pth"
        if p.exists():
            chosen_ckpt = p
            chosen_flags = (u_res, u_bn, u_do)
            break
    if chosen_ckpt is None and (MODELS_DIR / "best_model.pth").exists():
        chosen_ckpt = MODELS_DIR / "best_model.pth"

    if chosen_ckpt is None:
        return None, None, feature_columns, "Chưa tìm thấy file trọng số .pth trong thư mục models/"

    model = AdvancedResidualMLP(
        input_dim=len(feature_columns),
        hidden_dim=cfg.get("hidden_dim", 128),
        num_blocks=cfg.get("num_blocks", 2),
        dropout_rate=cfg.get("dropout_rate", 0.2),
        use_residual=chosen_flags[0],
        use_bn=chosen_flags[1],
        use_dropout=chosen_flags[2],
    )
    model.load_state_dict(torch.load(chosen_ckpt, map_location="cpu"))
    model.eval()
    return model, scaler, feature_columns, f"Đã tải {chosen_ckpt.name}"


@st.cache_data
def load_rq4_artifacts():
    cfg_file = MODELS_DIR / "rq4_dashboard_config.json"
    scoring_file = MODELS_DIR / "rq4_dashboard_scoring.csv"
    rq4_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else None
    rq4_df = pd.read_csv(scoring_file) if scoring_file.exists() else None
    return rq4_cfg, rq4_df


def pd_to_credit_score(pd_prob, base_score=600.0, base_odds=50.0, pdo=25.0):
    p = float(np.clip(pd_prob, 1e-4, 1.0 - 1e-4))
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    odds = (1.0 - p) / p
    score = offset + factor * np.log(odds)
    return int(np.clip(round(score), 300, 850))


def classify_by_cuts(pd_prob, cuts=None):
    if cuts is None or len(cuts) != 4:
        cuts = [0.333258, 0.434618, 0.518399, 0.606979]
    idx = int(np.digitize(pd_prob, cuts, right=True))
    tiers = [
        ("Tier 1 - Rất thấp", "Phê duyệt luồng tiêu chuẩn", "Hồ sơ an toàn, áp dụng chính sách chuẩn."),
        ("Tier 2 - Thấp", "Phê duyệt / kiểm tra tự động", "Rủi ro thấp, kiểm tra đối soát cơ bản."),
        ("Tier 3 - Trung bình", "Chuyển thẩm định viên rà soát", "Đối chiếu thêm DTI, thu nhập và lịch sử tín dụng."),
        ("Tier 4 - Cao", "Thẩm định chặt / siết điều kiện", "Cân nhắc giảm hạn mức hoặc bổ sung điều kiện."),
        ("Tier 5 - Rất cao", "Cảnh báo cao / cân nhắc từ chối", "Nguy cơ vỡ nợ cao, cần rà soát kỹ trước khi cấp tín dụng."),
    ]
    return tiers[idx]


PURPOSE_MAP = {
    "Hợp nhất nợ (Debt Consolidation)": "debt_consolidation",
    "Thanh toán thẻ tín dụng (Credit Card)": "credit_card",
    "Sửa chữa / Cải tạo nhà (Home Improvement)": "home_improvement",
    "Mua nhà (House)": "house",
    "Mua sắm lớn (Major Purchase)": "major_purchase",
    "Kinh doanh nhỏ (Small Business)": "small_business",
    "Y tế / Khám chữa bệnh (Medical)": "medical",
    "Giáo dục / Học tập (Educational)": "educational",
    "Chuyển nhà (Moving)": "moving",
    "Đám cưới (Wedding)": "wedding",
    "Du lịch / Nghỉ dưỡng (Vacation)": "vacation",
    "Năng lượng tái tạo (Renewable Energy)": "renewable_energy",
    "Mục đích khác (Other)": "other",
}
PURPOSE_REVERSE_MAP = {v: k for k, v in PURPOSE_MAP.items()}

HOME_MAP = {
    "Thuê nhà (RENT)": "RENT",
    "Đang trả góp nhà (MORTGAGE)": "MORTGAGE",
    "Sở hữu riêng (OWN)": "OWN",
    "Khác (OTHER)": "OTHER",
}
HOME_REVERSE_MAP = {v: k for k, v in HOME_MAP.items()}


def build_feature_matrix(loan_val, rev_val, dti_val, fico_val, emp_length, purpose, home, feature_columns, scaler):
    emp_map = {
        "NI": 0.0, "< 1 year": 0.5, "1 year": 1.0, "2 years": 2.0, "3 years": 3.0,
        "4 years": 4.0, "5 years": 5.0, "6 years": 6.0, "7 years": 7.0,
        "8 years": 8.0, "9 years": 9.0, "10+ years": 10.0,
    }
    emp_num = emp_map.get(str(emp_length).strip(), 5.0)
    dti_capped = min(max(float(dti_val), 0.0), 38.48)
    rev_log = float(np.log1p(max(float(rev_val), 0.0)))

    cols = list(feature_columns) if feature_columns is not None else []
    if not cols:
        return np.zeros((1, 24), dtype=np.float32)

    df_row = pd.DataFrame(np.zeros((1, len(cols)), dtype=np.float32), columns=cols)

    if scaler is not None and hasattr(scaler, "feature_names_in_") and hasattr(scaler, "mean_"):
        for idx_s, col_s in enumerate(scaler.feature_names_in_):
            if col_s in df_row.columns:
                df_row.loc[0, col_s] = float(scaler.mean_[idx_s])

    direct_vals = {
        "loan_amnt": float(loan_val),
        "fico_n": float(fico_val),
        "dti_n": dti_capped,
        "emp_length_num": emp_num,
        "revenue_log": rev_log,
    }
    for col, val in direct_vals.items():
        if col in df_row.columns:
            df_row.loc[0, col] = val

    home_clean = str(home).strip()
    purpose_clean = str(purpose).strip().lower().replace(" ", "_")

    for col_name in [f"home_ownership_n_{home_clean}", f"home_ownership_{home_clean}"]:
        if col_name in df_row.columns:
            df_row.loc[0, col_name] = 1.0

    for col_name in [f"purpose_{purpose_clean}", f"purpose_{purpose.strip()}"]:
        if col_name in df_row.columns:
            df_row.loc[0, col_name] = 1.0

    if scaler is not None:
        if hasattr(scaler, "feature_names_in_"):
            num_cols = [c for c in scaler.feature_names_in_ if c in df_row.columns]
            if num_cols:
                df_row[num_cols] = scaler.transform(df_row[num_cols])
        elif getattr(scaler, "n_features_in_", None) == len(cols):
            df_row[cols] = scaler.transform(df_row[cols])

    return np.ascontiguousarray(df_row.values, dtype=np.float32)


model, scaler, feature_columns, model_status = load_model_artifacts()
rq4_cfg, rq4_df = load_rq4_artifacts()
pdo_cfg = (rq4_cfg or {}).get("pdo_config", {"base_score": 600.0, "base_odds": 50.0, "pdo": 25.0})
val_cuts = (rq4_cfg or {}).get("val_pd_quintile_cuts", [0.333258, 0.434618, 0.518399, 0.606979])


# =========================================================================
# 4. THANH ĐIỀU HƯỚNG BÊN TRÁI (SIDEBAR)
# =========================================================================
PAGE_OVERVIEW = "overview"
PAGE_SCORING = "scoring"
PAGE_EXPERIMENTS = "experiments"

if "active_page" not in st.session_state:
    st.session_state["active_page"] = PAGE_OVERVIEW

PAGES_META = [
    (PAGE_OVERVIEW, "01 · Tổng quan"),
    (PAGE_SCORING, "02 · Thẩm định Hồ sơ"),
    (PAGE_EXPERIMENTS, "03 · Kết quả Thực nghiệm"),
]

with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom: 14px;">
            <div style="font-size: 1.35rem; font-weight: 800; color: #f8fafc; line-height: 1.25;">
                Credit Risk DSS
            </div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #94a3b8; margin-top: 2px;">
                Decision Support System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for idx_p, (page_key, page_label) in enumerate(PAGES_META):
        is_active = st.session_state["active_page"] == page_key
        wrapper_cls = "page-btn-active" if is_active else "page-btn-idle"
        st.markdown(f'<div class="{wrapper_cls}">', unsafe_allow_html=True)
        if st.button(page_label, key=f"nav_{page_key}", use_container_width=True):
            st.session_state["active_page"] = page_key
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        if idx_p < len(PAGES_META) - 1:
            st.markdown('<div class="nav-gap"></div>', unsafe_allow_html=True)

    page = st.session_state["active_page"]

    st.markdown("---")
    st.markdown("#### Trạng thái mô hình & Cấu hình")
    st.success(model_status)
    st.caption(f"PDO: Base={pdo_cfg['base_score']} | Odds={pdo_cfg['base_odds']}:1 | PDO={pdo_cfg['pdo']}")
    st.markdown(
        """
        <div class="tier-strip">
            <span class="tier-pill t1">Tier 1</span>
            <span class="tier-pill t2">Tier 2</span>
            <span class="tier-pill t3">Tier 3</span>
            <span class="tier-pill t4">Tier 4</span>
            <span class="tier-pill t5">Tier 5</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================================
# 5. CÁC TRANG CHỨC NĂNG
# =========================================================================
if page == PAGE_OVERVIEW:
    render_hero(
        title="Tổng quan Danh mục & Phân tầng Rủi ro Tín dụng",
        subtitle="Quy đổi xác suất vỡ nợ (PD) sang thang điểm PDO và chia 5 tầng rủi ro hỗ trợ ra quyết định (DSS)",
        story_role="quản lý danh mục tín dụng",
        story_goal="xem nhanh 4 chỉ số cốt lõi, biểu đồ phân tầng rủi ro và bảng dữ liệu hồ sơ lưu trong SQLite",
        story_value="đánh giá chất lượng danh mục và kiểm soát rủi ro vỡ nợ trực quan trên một màn hình",
    )

    df_db = load_customers_df()

    if rq4_df is not None and not rq4_df.empty:
        total_test = len(rq4_df)
        avg_pd_test = rq4_df["pd_prob"].mean() * 100
        avg_score_test = rq4_df["credit_score"].mean()
        def_rate_test = rq4_df["actual_default"].mean() * 100 if "actual_default" in rq4_df.columns else None

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            f'<div class="ap-kpi-card"><div><div class="ap-kpi-title">Hồ sơ tập Test</div><div class="ap-kpi-val">{total_test:,}</div></div><div class="ap-kpi-badge b-blue">📄</div></div>',
            unsafe_allow_html=True,
        )
        c2.markdown(
            f'<div class="ap-kpi-card"><div><div class="ap-kpi-title">Điểm tín dụng TB</div><div class="ap-kpi-val">{avg_score_test:.1f}</div></div><div class="ap-kpi-badge b-green">⭐</div></div>',
            unsafe_allow_html=True,
        )
        c3.markdown(
            f'<div class="ap-kpi-card"><div><div class="ap-kpi-title">PD dự đoán TB</div><div class="ap-kpi-val">{avg_pd_test:.2f}%</div></div><div class="ap-kpi-badge b-amber">📉</div></div>',
            unsafe_allow_html=True,
        )
        c4.markdown(
            f'<div class="ap-kpi-card"><div><div class="ap-kpi-title">Vỡ nợ thực tế</div><div class="ap-kpi-val">{f"{def_rate_test:.2f}%" if def_rate_test is not None else "N/A"}</div></div><div class="ap-kpi-badge b-rose">⚠️</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="ap-panel">', unsafe_allow_html=True)
            tier_dist = rq4_df["risk_label"].value_counts().reset_index()
            tier_dist.columns = ["Risk_Tier", "Count"]
            fig1 = px.bar(
                tier_dist.sort_values("Risk_Tier"),
                x="Risk_Tier",
                y="Count",
                color="Risk_Tier",
                color_discrete_sequence=["#10b981", "#0ea5e9", "#f59e0b", "#f97316", "#e11d48"],
                title="Phân bố số lượng hồ sơ theo 5 tầng rủi ro",
                template="plotly_dark",
            )
            fig1.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                margin=dict(t=42, b=10, l=10, r=10),
                height=320,
            )
            st.plotly_chart(fig1, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_r:
            st.markdown('<div class="ap-panel">', unsafe_allow_html=True)
            if "actual_default" in rq4_df.columns:
                rate_df = rq4_df.groupby("risk_label", as_index=False)["actual_default"].mean()
                rate_df["Default_Rate_Pct"] = rate_df["actual_default"] * 100
                fig2 = px.line(
                    rate_df.sort_values("risk_label"),
                    x="risk_label",
                    y="Default_Rate_Pct",
                    markers=True,
                    color_discrete_sequence=["#38bdf8"],
                    title="Tỷ lệ vỡ nợ thực tế (%) qua từng tầng rủi ro",
                    template="plotly_dark",
                )
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=42, b=10, l=10, r=10),
                    height=320,
                )
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Không có cột `actual_default` trong dữ liệu tổng quan.")
            st.markdown("</div>", unsafe_allow_html=True)

        if "tiers" in (rq4_cfg or {}):
            render_section_title("Bảng phân tách 5 Tầng Rủi ro trên tập Test", "#10b981")
            st.dataframe(pd.DataFrame(rq4_cfg["tiers"]), use_container_width=True, hide_index=True)
    else:
        st.info("Chưa tìm thấy models/rq4_dashboard_scoring.csv — hiển thị dữ liệu hồ sơ lưu trong SQLite.")

    render_section_title("Hồ sơ đã lưu trong SQLite (credit_risk.db)", "#0ea5e9")
    if df_db.empty:
        st.warning("Chưa có hồ sơ nào trong bảng `customers`. Sang tab **2. Thẩm định Hồ sơ** để thêm mới.")
    else:
        st.dataframe(df_db.head(20), use_container_width=True, hide_index=True)


elif page == PAGE_SCORING:
    render_hero(
        title="Thẩm định Hồ sơ Tín dụng",
        subtitle="Tính xác suất PD, quy đổi Credit Score theo chuẩn PDO và xếp tầng rủi ro",
        story_role="chuyên viên thẩm định tín dụng",
        story_goal="chọn hồ sơ khách hàng hoặc nhập thông số khoản vay, bấm thẩm định và xem kết quả ngay bên dưới nút bấm",
        story_value="thao tác liền mạch, dễ theo dõi và lưu kết quả cập nhật trực tiếp vào SQLite",
    )

    df_existing = load_customers_df()
    existing_ids = df_existing["id"].astype(str).tolist() if not df_existing.empty else []

    left_col, right_col = st.columns([1.08, 0.92], gap="large")

    with left_col:
        st.markdown('<div class="ap-panel">', unsafe_allow_html=True)
        render_section_title("Chọn loại hồ sơ & thông số vay", "#0ea5e9")

        mode = st.radio("Loại hồ sơ", ["Khách hàng cũ", "Khách hàng mới"], horizontal=True, key="mode_radio")

        defaults = {
            "id": "CUST_NEW_001",
            "loan_amnt": 15000.0,
            "revenue": 65000.0,
            "dti_n": 15.5,
            "fico_n": 680.0,
            "emp_length": "5 years",
            "purpose": "debt_consolidation",
            "home_ownership_n": "RENT",
        }

        form_key_suffix = "new"
        selected_id = None
        if mode == "Khách hàng cũ":
            if existing_ids:
                selected_id = st.selectbox("Chọn Mã ID khách hàng", existing_ids, key="select_existing_id")
                form_key_suffix = f"existing_{selected_id}"
                rec = df_existing[df_existing["id"].astype(str) == str(selected_id)].iloc[0].to_dict()
                defaults.update({
                    "id": str(selected_id),
                    "loan_amnt": float(rec.get("loan_amnt") or 15000.0),
                    "revenue": float(rec.get("revenue") or 65000.0),
                    "dti_n": float(rec.get("dti_n") or 15.5),
                    "fico_n": float(rec.get("fico_n") or 680.0),
                    "emp_length": str(rec.get("emp_length") or "5 years"),
                    "purpose": str(rec.get("purpose") or "debt_consolidation"),
                    "home_ownership_n": str(rec.get("home_ownership_n") or "RENT"),
                })
            else:
                st.info("Chưa có khách hàng cũ trong DB — chuyển sang hồ sơ mới.")
                mode = "Khách hàng mới"

        emp_options = [
            "< 1 year", "1 year", "2 years", "3 years", "4 years",
            "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years",
        ]
        emp_idx = emp_options.index(defaults["emp_length"]) if defaults["emp_length"] in emp_options else 5

        with st.form(f"scoring_form_{form_key_suffix}"):
            f1, f2 = st.columns(2)
            with f1:
                cust_id = st.text_input(
                    "Mã ID khách hàng",
                    value=defaults["id"],
                    disabled=(mode == "Khách hàng cũ"),
                    key=f"inp_id_{form_key_suffix}",
                )
                loan_amnt = st.number_input(
                    "Số tiền vay ($)",
                    min_value=500.0,
                    value=float(np.clip(defaults["loan_amnt"], 500.0, 1e7)),
                    step=500.0,
                    key=f"inp_loan_{form_key_suffix}",
                )
                dti_val = st.number_input(
                    "Tỷ lệ DTI (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(np.clip(defaults["dti_n"], 0.0, 100.0)),
                    step=0.5,
                    key=f"inp_dti_{form_key_suffix}",
                )
                emp_length = st.selectbox(
                    "Thâm niên làm việc",
                    emp_options,
                    index=emp_idx,
                    key=f"inp_emp_{form_key_suffix}",
                )
            with f2:
                revenue = st.number_input(
                    "Thu nhập hàng năm ($)",
                    min_value=1000.0,
                    value=float(np.clip(defaults["revenue"], 1000.0, 1e8)),
                    step=1000.0,
                    key=f"inp_rev_{form_key_suffix}",
                )
                fico_val = st.number_input(
                    "Điểm FICO gốc",
                    min_value=300.0,
                    max_value=850.0,
                    value=float(np.clip(defaults["fico_n"], 300.0, 850.0)),
                    step=5.0,
                    key=f"inp_fico_{form_key_suffix}",
                )

                purpose_options = list(PURPOSE_MAP.keys())
                raw_purpose = str(defaults["purpose"]).strip().lower().replace(" ", "_")
                default_purpose_label = PURPOSE_REVERSE_MAP.get(
                    raw_purpose,
                    defaults["purpose"] if defaults["purpose"] in purpose_options else "Hợp nhất nợ (Debt Consolidation)",
                )
                purpose_idx = purpose_options.index(default_purpose_label) if default_purpose_label in purpose_options else 0
                purpose_label = st.selectbox(
                    "Mục đích vay",
                    purpose_options,
                    index=purpose_idx,
                    key=f"inp_purpose_{form_key_suffix}",
                )
                purpose = PURPOSE_MAP[purpose_label]

                home_options = list(HOME_MAP.keys())
                raw_home = str(defaults.get("home_ownership_n", "RENT")).strip().upper()
                default_home_label = HOME_REVERSE_MAP.get(raw_home, "Thuê nhà (RENT)")
                home_idx = home_options.index(default_home_label) if default_home_label in home_options else 0
                home_label = st.selectbox(
                    "Tình trạng nhà ở",
                    home_options,
                    index=home_idx,
                    key=f"inp_home_{form_key_suffix}",
                )
                home_own = HOME_MAP[home_label]

            submitted = st.form_submit_button("Thẩm định", type="primary", use_container_width=True)

        # Phần kết quả thẩm định & khuyến nghị đặt ngay dưới nút bấm
        render_section_title("Kết quả thẩm định & Khuyến nghị", "#10b981")

        if submitted:
            final_id = str(selected_id) if mode == "Khách hàng cũ" else cust_id.strip()
            if not final_id:
                st.error("Vui lòng nhập Mã ID khách hàng.")
            elif model is None:
                st.error("Mô hình PyTorch chưa được nạp — hãy kiểm tra lại thư mục `models/`.")
            else:
                X_vec = build_feature_matrix(
                    loan_amnt, revenue, dti_val, fico_val, emp_length, purpose, home_own, feature_columns, scaler
                )
                model.eval()
                with torch.no_grad():
                    logit_val = model(torch.tensor(X_vec, dtype=torch.float32))
                    pd_pred = float(torch.sigmoid(logit_val).item())

                score_val = pd_to_credit_score(
                    pd_pred,
                    base_score=pdo_cfg.get("base_score", 600.0),
                    base_odds=pdo_cfg.get("base_odds", 50.0),
                    pdo=pdo_cfg.get("pdo", 25.0),
                )
                tier_name, action_rec, policy_txt = classify_by_cuts(pd_pred, val_cuts)

                save_customer_record(
                    final_id, loan_amnt, revenue, dti_val, fico_val, emp_length, purpose, home_own,
                    pd_pred, score_val, tier_name, action_rec, policy_txt
                )
                st.cache_data.clear()

                st.success(f"Đã lưu hồ sơ **{final_id}** vào `credit_risk.db`.")
                r1, r2, r3 = st.columns(3)
                r1.metric("PD dự đoán", f"{pd_pred * 100:.2f}%")
                r2.metric("Điểm PDO", f"{score_val}")
                r3.metric("Tầng rủi ro", tier_name)
                st.info(f"**Khuyến nghị:** {action_rec} — *{policy_txt}*")
                st.caption(
                    f"Thông số: vay=${loan_amnt:,.0f} | thu nhập=${revenue:,.0f} | "
                    f"DTI={dti_val:.2f}% | FICO={fico_val:.0f} | {emp_length} | {purpose} | {home_own}"
                )
        elif mode == "Khách hàng cũ" and existing_ids:
            cur_rec = df_existing[df_existing["id"].astype(str) == str(selected_id)].iloc[0]
            r1, r2, r3 = st.columns(3)
            r1.metric("PD hiện tại", f"{float(cur_rec.get('PD_Probability') or 0) * 100:.2f}%")
            r2.metric("Điểm PDO", f"{cur_rec.get('Credit_Score') or 'N/A'}")
            r3.metric("Tầng rủi ro", str(cur_rec.get("Risk_Tier") or "N/A"))
            st.info(
                f"**Khuyến nghị:** {cur_rec.get('Action_Recommendation') or 'N/A'} — "
                f"*{cur_rec.get('Policy_Detail') or ''}*"
            )
            st.caption("Bấm **Thẩm định** ở trên để tính lại theo thông số bạn vừa chỉnh.")
        else:
            st.info("Nhập thông số ở form phía trên và bấm **Thẩm định** để xem kết quả ngay tại đây.")

        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="ap-panel">', unsafe_allow_html=True)
        render_section_title("Hồ sơ gần đây trong SQLite", "#f59e0b")
        df_latest = load_customers_df()
        if not df_latest.empty:
            show_cols = [c for c in ["id", "loan_amnt", "revenue", "dti_n", "fico_n", "Credit_Score", "Risk_Tier"] if c in df_latest.columns]
            st.dataframe(df_latest[show_cols].head(12), use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có dữ liệu trong bảng `customers`.")
        st.markdown("</div>", unsafe_allow_html=True)


else:
    render_hero(
        title="Tổng hợp Kết quả Thực nghiệm",
        subtitle="So sánh mô hình, mức độ đóng góp đặc trưng và nghiên cứu bóc tách kiến trúc (Ablation Study)",
        story_role="nhà nghiên cứu hoặc người đánh giá mô hình",
        story_goal="đối chiếu hiệu năng mô hình (RQ1), yếu tố tác động mạnh nhất đến rủi ro (RQ2) và hiệu quả từng thành phần kiến trúc (RQ3)",
        story_value="chứng minh tính hợp lý khoa học của mô hình Deep Learning trước khi đưa vào vận hành",
    )

    tab_rq1, tab_rq2, tab_rq3 = st.tabs(["RQ1 — So sánh mô hình", "RQ2 — Giải thích đặc trưng", "RQ3 — Ablation Study"])

    with tab_rq1:
        img1 = MODELS_DIR / "rq1_comparison_chart.png"
        if img1.exists():
            st.image(str(img1), caption="So sánh ROC-AUC, PR-AUC, Precision, Recall và Macro-F1 (RQ1)", use_container_width=True)
        for csv_name in ["baseline_test_metrics.csv", "dl_test_tuned_metrics.csv"]:
            p = MODELS_DIR / csv_name
            if p.exists():
                st.markdown(f"**{csv_name}**")
                st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)

        st.markdown(
            """
            <div class="ap-panel" style="margin-top:12px;">
                <div class="section-heading" style="border-left-color:#0ea5e9; margin-top:0;">Giải thích &amp; Nhận định — RQ1</div>
                <p style="margin:0; color:#cbd5e1; line-height:1.6;">
                    Mục <strong>RQ1</strong> đối chiếu hiệu năng dự báo vỡ nợ trên tập kiểm thử giữa các mô hình nền tảng (baseline)
                    và mô hình <strong>Advanced Residual MLP</strong>. <strong>ROC-AUC</strong> và <strong>PR-AUC</strong> phản ánh khả năng
                    phân tách nhóm rủi ro cao/thấp trên dữ liệu mất cân bằng nhãn, trong khi <strong>Precision</strong>,
                    <strong>Recall</strong> và <strong>Macro-F1</strong> cho thấy mức cân bằng giữa việc bắt trúng hồ sơ vỡ nợ
                    và hạn chế cảnh báo nhầm hồ sơ an toàn khi vận hành thực tế.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_rq2:
        img2 = MODELS_DIR / "rq2_feature_importance_chart.png"
        if img2.exists():
            st.image(str(img2), caption="Top đặc trưng quan trọng đối chiếu giữa các mô hình (RQ2)", use_container_width=True)
        p2 = MODELS_DIR / "rq2_feature_importance.csv"
        if p2.exists():
            st.dataframe(pd.read_csv(p2).head(15), use_container_width=True, hide_index=True)

        st.markdown(
            """
            <div class="ap-panel" style="margin-top:12px;">
                <div class="section-heading" style="border-left-color:#10b981; margin-top:0;">Giải thích &amp; Nhận định — RQ2</div>
                <p style="margin:0; color:#cbd5e1; line-height:1.6;">
                    Mục <strong>RQ2</strong> làm rõ mức độ đóng góp của từng biến đầu vào đến dự báo xác suất vỡ nợ (<strong>PD</strong>).
                    Việc xếp hạng các đặc trưng nổi bật (như điểm tín dụng, tỷ lệ nợ trên thu nhập, quy mô khoản vay,
                    thu nhập và đặc điểm hồ sơ) giúp bộ phận thẩm định hiểu mô hình đang dựa vào tín hiệu tài chính nào,
                    từ đó tăng tính minh bạch và hỗ trợ giải trình khi phân loại hồ sơ vào các tầng rủi ro.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_rq3:
        img3 = MODELS_DIR / "rq3_ablation_chart.png"
        if img3.exists():
            st.image(str(img3), caption="So sánh ROC-AUC và Validation Loss giữa các biến thể Ablation (RQ3)", use_container_width=True)
        p3 = MODELS_DIR / "rq3_ablation_summary.csv"
        if p3.exists():
            st.dataframe(pd.read_csv(p3), use_container_width=True, hide_index=True)

        st.markdown(
            """
            <div class="ap-panel" style="margin-top:12px;">
                <div class="section-heading" style="border-left-color:#f59e0b; margin-top:0;">Giải thích &amp; Nhận định — RQ3</div>
                <p style="margin:0; color:#cbd5e1; line-height:1.6;">
                    Mục <strong>RQ3 (Ablation Study)</strong> kiểm chứng tác động của từng thành phần kiến trúc mạng nơ-ron
                    bằng cách bật/tắt từng khối (như kết nối phần dư <em>Residual Skip</em>, <em>BatchNorm</em> và <em>Dropout</em>).
                    So sánh <strong>Validation Loss</strong> và <strong>ROC-AUC</strong> giữa các biến thể giúp xác nhận cấu hình
                    giúp mô hình hội tụ ổn định, giảm overfitting và giữ hiệu năng phân lớp tốt nhất cho hệ thống DSS.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
