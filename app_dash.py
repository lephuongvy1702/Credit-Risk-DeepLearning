import json
import random
import sqlite3
from datetime import datetime

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import torch
import torch.nn as nn
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_FILE = BASE_DIR / "credit_risk.db"

# =========================================================================
# 1. KẾT NỐI VÀ TỰ ĐỘNG CẬP NHẬT CẤU TRÚC SQLITE
# =========================================================================
DB_FILE = "credit_risk.db"


def get_db_connection():
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA cache_size = -64000;")
    return conn


def ensure_schema_and_indexes():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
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

        cursor.execute("PRAGMA table_info(customers);")
        existing_columns = [col[1] for col in cursor.fetchall()]

        required_columns = {
            "revenue": "REAL",
            "loan_amnt": "REAL",
            "dti_n": "REAL",
            "fico_n": "REAL",
            "emp_length": "TEXT",
            "purpose": "TEXT",
            "home_ownership_n": "TEXT",
            "PD_Probability": "REAL",
            "Credit_Score": "INTEGER",
            "Risk_Tier": "TEXT",
            "Action_Recommendation": "TEXT",
            "Policy_Detail": "TEXT",
        }

        for col_name, col_type in required_columns.items():
            if col_name not in existing_columns:
                cursor.execute(f"ALTER TABLE customers ADD COLUMN {col_name} {col_type};")

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_customer_id ON customers(id);")
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Lỗi khởi tạo cơ sở dữ liệu: {e}")


ensure_schema_and_indexes()


def get_all_customer_ids():
    try:
        conn = get_db_connection()
        df_ids = pd.read_sql_query("SELECT DISTINCT id FROM customers ORDER BY rowid DESC", conn)
        conn.close()
        return [str(cid) for cid in df_ids["id"].tolist()]
    except Exception as e:
        print(f"Lỗi đọc ID từ SQLite: {e}")
        return []


def get_customer_details_by_id(cust_id):
    try:
        conn = get_db_connection()
        query = "SELECT * FROM customers WHERE id = ? LIMIT 1"
        df_cust = pd.read_sql_query(query, conn, params=(str(cust_id),))
        conn.close()
        if not df_cust.empty:
            return df_cust.iloc[0].to_dict()
    except Exception as e:
        print(f"Lỗi truy vấn khách hàng {cust_id}: {e}")
    return None


def save_or_update_customer_in_db(
    cust_id, loan_amnt, revenue, dti, fico, emp_length, purpose, home,
    pd_prob, score, tier_name, recommendation, policy
):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        query = """
            INSERT OR REPLACE INTO customers
            (id, loan_amnt, revenue, dti_n, fico_n, emp_length, purpose, home_ownership_n,
             PD_Probability, Credit_Score, Risk_Tier, Action_Recommendation, Policy_Detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor.execute(
            query,
            (
                str(cust_id),
                float(loan_amnt or 0),
                float(revenue or 0),
                float(dti or 0),
                float(fico or 0),
                str(emp_length or ""),
                str(purpose or ""),
                str(home or ""),
                float(pd_prob),
                int(score),
                str(tier_name),
                str(recommendation),
                str(policy),
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Lỗi khi lưu vào SQLite: {e}")


# =========================================================================
# 2. KIẾN TRÚC RESIDUAL MLP & LOAD ARTIFACTS TỪ THƯ MỤC models/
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

        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout_rate, use_residual, use_bn, use_dropout)
            for _ in range(num_blocks)
        ])
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.input_layer(x)
        for blk in self.blocks:
            x = blk(x)
        return self.output_layer(x).squeeze(-1)


try:
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    with open(MODELS_DIR / "dl_training_results.json", "r", encoding="utf-8") as f:
        dl_cfg = json.load(f)["config"]

    model = AdvancedResidualMLP(
        input_dim=len(feature_columns),
        hidden_dim=dl_cfg.get("hidden_dim", 128),
        num_blocks=dl_cfg.get("num_blocks", 2),
        dropout_rate=dl_cfg.get("dropout_rate", 0.2),
        use_residual=True,
        use_bn=True,
        use_dropout=True,
    )
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pth", map_location=torch.device("cpu")))
    model.eval()
    print(f"Đã nạp thành công artifacts từ {MODELS_DIR}")
except Exception as e:
    model, scaler, feature_columns = None, None, None
    print(f"Chưa nạp được artifacts từ {MODELS_DIR}: {e}")


def calculate_credit_score(prob_default, pdo=50, base_score=700, base_odds=49):
    p = np.clip(prob_default, 1e-6, 1 - 1e-6)
    odds = (1 - p) / p
    factor = pdo / np.log(2)
    offset = base_score - (factor * np.log(base_odds))
    score = offset + factor * np.log(odds)
    return int(np.round(np.clip(score, 300, 850)))


def assign_risk_tier(score):
    if score >= 800:
        return "Tier 1 - Rất thấp (800-850)", "Phê duyệt tự động (Auto-Approve)", "Lãi suất ưu đãi"
    elif score >= 740:
        return "Tier 2 - Thấp (740-799)", "Phê duyệt nhanh (Fast Approve)", "Lãi suất tiêu chuẩn"
    elif score >= 670:
        return "Tier 3 - Trung bình (670-739)", "Cần thẩm định bổ sung", "Yêu cầu chứng minh thu nhập"
    elif score >= 580:
        return "Tier 4 - Cao (580-669)", "Hạn chế phê duyệt / Giảm hạn mức", "Yêu cầu tài sản đảm bảo"
    else:
        return "Tier 5 - Rất cao (<580)", "Từ chối cấp tín dụng (Reject)", "Rủi ro vỡ nợ cao"


def get_alert_color(recommendation):
    if "Phê duyệt" in recommendation:
        return "success"
    elif "Thẩm định" in recommendation:
        return "warning"
    return "danger"


def build_feature_vector(loan_val, rev_val, dti_val, fico_val, emp_length, purpose, home):
    emp_map = {
        "NI": 0, "< 1 year": 0.5, "1 year": 1, "2 years": 2, "3 years": 3,
        "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8,
        "9 years": 9, "10+ years": 10,
    }
    emp_num = emp_map.get(str(emp_length), 5.0)
    dti_capped = min(float(dti_val), 38.48)
    revenue_log = np.log1p(max(float(rev_val), 0.0))

    if not feature_columns:
        return np.zeros((1, 24), dtype=np.float32)

    row = pd.DataFrame(np.zeros((1, len(feature_columns)), dtype=np.float32), columns=feature_columns)

    direct_vals = {
        "dti_n": dti_capped,
        "loan_amnt": float(loan_val),
        "fico_n": float(fico_val),
        "emp_length_num": emp_num,
        "revenue_log": revenue_log,
    }
    for col, val in direct_vals.items():
        if col in row.columns:
            row.loc[0, col] = val

    # Khớp cột one-hot nếu có trong feature_columns
    for prefix, val in [("home_ownership_n_", home), ("purpose_", purpose)]:
        col_match = f"{prefix}{val}"
        if col_match in row.columns:
            row.loc[0, col_match] = 1.0

    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        num_cols = [c for c in scaler.feature_names_in_ if c in row.columns]
        if num_cols:
            row[num_cols] = scaler.transform(row[num_cols])
    elif scaler is not None and getattr(scaler, "n_features_in_", None) == row.shape[1]:
        row[feature_columns] = scaler.transform(row[feature_columns])

    return row.values.astype(np.float32)


# =========================================================================
# 3. KHỞI TẠO APP DASHBOARD
# =========================================================================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY], suppress_callback_exceptions=True)
app.title = "Hệ thống Thẩm định Rủi ro Tín dụng (Credit Risk DSS)"

app.layout = dbc.Container(
    [
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H3(
                            "HỆ THỐNG THẨM ĐỊNH & HỖ TRỢ QUYẾT ĐỊNH RỦI RO TÍN DỤNG",
                            className="text-info fw-bold mb-1",
                        ),
                        html.P(
                            "Mô hình Học sâu PyTorch ResidualMLP & Quy đổi FICO (PDO)",
                            className="text-muted mb-0",
                        ),
                    ],
                    width=12,
                )
            ],
            className="bg-dark p-3 mb-4 rounded border border-secondary shadow",
        ),
        dbc.Row(
            [
                dbc.Col(
                    [
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    html.H5(
                                        "MENU ĐIỀU HÀNH",
                                        className="mb-0 text-white bg-secondary p-2 rounded-top text-center fw-bold",
                                    )
                                ),
                                dbc.CardBody(
                                    [
                                        dbc.Nav(
                                            [
                                                dbc.NavLink(
                                                    "Tổng quan Danh mục",
                                                    id="link-tab-1",
                                                    active=True,
                                                    href="#",
                                                    className="fw-bold mb-2 p-2 border border-secondary rounded text-light",
                                                ),
                                                dbc.NavLink(
                                                    "Thẩm định Hồ sơ",
                                                    id="link-tab-2",
                                                    active=False,
                                                    href="#",
                                                    className="fw-bold p-2 border border-secondary rounded text-light",
                                                ),
                                            ],
                                            vertical=True,
                                            pills=True,
                                        )
                                    ]
                                ),
                            ],
                            className="bg-dark border border-secondary shadow-sm mb-4",
                        )
                    ],
                    width=3,
                ),
                dbc.Col([html.Div(id="main-page-content")], width=9),
            ]
        ),
        dcc.Store(id="active-tab-store", data="tab-1"),
    ],
    fluid=True,
    className="p-4 bg-black min-vh-100 text-light",
)


# =========================================================================
# 4. CALLBACKS ĐIỀU HƯỚNG TAB & RENDER NỘI DUNG
# =========================================================================
@app.callback(
    [
        Output("active-tab-store", "data"),
        Output("link-tab-1", "active"),
        Output("link-tab-2", "active"),
    ],
    [Input("link-tab-1", "n_clicks"), Input("link-tab-2", "n_clicks")],
    prevent_initial_call=True,
)
def switch_active_tab(btn1, btn2):
    ctx = callback_context
    if not ctx.triggered:
        return "tab-1", True, False
    button_id = ctx.triggered[0]["prop_id"].split(".")[0]
    if button_id == "link-tab-2":
        return "tab-2", False, True
    return "tab-1", True, False


@app.callback(Output("main-page-content", "children"), Input("active-tab-store", "data"))
def render_main_content(active_tab):
    if active_tab == "tab-1":
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*), AVG(Credit_Score), AVG(PD_Probability) FROM customers")
            row = cursor.fetchone()
            total_cust = row[0] if row and row[0] is not None else 0
            avg_score = row[1] if row else None
            avg_pd = row[2] if row else None

            df_recent = pd.read_sql_query(
                "SELECT id, loan_amnt, fico_n, Credit_Score, Risk_Tier, Action_Recommendation FROM customers ORDER BY rowid DESC LIMIT 15",
                conn,
            )
            df_chart = pd.read_sql_query(
                "SELECT Risk_Tier, fico_n, Credit_Score FROM customers ORDER BY rowid DESC LIMIT 500",
                conn,
            )
            conn.close()

            avg_score_str = f"{int(avg_score)}" if avg_score is not None else "N/A"
            avg_pd_str = f"{avg_pd * 100:.2f}%" if avg_pd is not None else "N/A"

            fig_pie, fig_scatter = {}, {}
            if not df_chart.empty and "Risk_Tier" in df_chart.columns:
                tier_counts = df_chart["Risk_Tier"].value_counts().reset_index()
                tier_counts.columns = ["Risk_Tier", "Count"]

                fig_pie = px.pie(
                    tier_counts,
                    names="Risk_Tier",
                    values="Count",
                    title="<b>Tỷ trọng Nhóm Rủi ro</b>",
                    template="plotly_dark",
                    hole=0.4,
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=50, b=30, l=20, r=20),
                    title_font_size=14,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
                )

                fig_scatter = px.scatter(
                    df_chart,
                    x="fico_n",
                    y="Credit_Score",
                    color="Risk_Tier",
                    title="<b>Tương quan FICO & Điểm Tín dụng</b>",
                    labels={"fico_n": "Điểm FICO Gốc", "Credit_Score": "Điểm Tín dụng"},
                    template="plotly_dark",
                )
                fig_scatter.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=50, b=30, l=20, r=20),
                    title_font_size=14,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5, title=None),
                )

            return html.Div(
                [
                    dbc.Card(
                        [
                            dbc.CardHeader(
                                html.H5("Tổng quan Danh mục Tín dụng", className="mb-0 text-white bg-secondary p-2 rounded-top")
                            ),
                            dbc.CardBody(
                                [
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Card(
                                                    [
                                                        dbc.CardBody(
                                                            [
                                                                html.H6("Tổng số Hồ sơ", className="text-muted"),
                                                                html.H3(f"{total_cust:,}", className="fw-bold text-info"),
                                                            ]
                                                        )
                                                    ],
                                                    className="bg-dark border border-secondary shadow-sm text-center",
                                                )
                                            ),
                                            dbc.Col(
                                                dbc.Card(
                                                    [
                                                        dbc.CardBody(
                                                            [
                                                                html.H6("Điểm Tín dụng TB", className="text-muted"),
                                                                html.H3(f"{avg_score_str}", className="fw-bold text-success"),
                                                            ]
                                                        )
                                                    ],
                                                    className="bg-dark border border-secondary shadow-sm text-center",
                                                )
                                            ),
                                            dbc.Col(
                                                dbc.Card(
                                                    [
                                                        dbc.CardBody(
                                                            [
                                                                html.H6("Tỷ lệ Vỡ nợ (PD) TB", className="text-muted"),
                                                                html.H3(f"{avg_pd_str}", className="fw-bold text-warning"),
                                                            ]
                                                        )
                                                    ],
                                                    className="bg-dark border border-secondary shadow-sm text-center",
                                                )
                                            ),
                                        ],
                                        className="mb-4",
                                    ),
                                    dbc.Row(
                                        [
                                            dbc.Col(dcc.Graph(figure=fig_pie, config={"displayModeBar": False}), width=6),
                                            dbc.Col(dcc.Graph(figure=fig_scatter, config={"displayModeBar": False}), width=6),
                                        ],
                                        className="mb-4",
                                    ),
                                    html.H5("📋 15 Hồ sơ Giao dịch / Thẩm định Gần nhất", className="fw-bold text-light mb-3"),
                                    dbc.Table.from_dataframe(
                                        df_recent, striped=True, bordered=True, hover=True, responsive=True, color="dark"
                                    ),
                                ]
                            ),
                        ],
                        className="bg-dark border border-secondary shadow-sm",
                    )
                ]
            )
        except Exception as e:
            return dbc.Alert(f"Chưa thể tải dữ liệu từ SQLite: {e}", color="danger")

    else:
        current_ids = get_all_customer_ids()
        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                dbc.Card(
                                    [
                                        dbc.CardHeader(
                                            html.H5("Thẩm định Hồ sơ Vay", className="mb-0 text-white bg-secondary p-2 rounded-top")
                                        ),
                                        dbc.CardBody(
                                            [
                                                html.Label("Loại Khách hàng:", className="fw-bold mb-1 text-light"),
                                                dbc.RadioItems(
                                                    id="customer-type-radio",
                                                    options=[
                                                        {"label": " Khách hàng cũ", "value": "existing"},
                                                        {"label": " Khách hàng mới", "value": "new"},
                                                    ],
                                                    value="existing",
                                                    inline=True,
                                                    className="mb-3 text-light",
                                                ),
                                                html.Div(
                                                    id="existing-id-container",
                                                    children=[
                                                        html.Label("Chọn Mã ID Khách hàng:", className="fw-bold text-light"),
                                                        dcc.Dropdown(
                                                            id="dropdown-existing-id",
                                                            options=[{"label": cid, "value": cid} for cid in current_ids],
                                                            value=current_ids[0] if current_ids else None,
                                                            placeholder="Tìm kiếm/Chọn Mã ID...",
                                                            className="mb-3",
                                                            style={"color": "#000"},
                                                        ),
                                                    ],
                                                ),
                                                html.Div(
                                                    id="new-id-container",
                                                    children=[
                                                        html.Label("Mã ID Khách hàng Mới:", className="fw-bold text-light"),
                                                        dbc.Input(
                                                            id="inp-new-id",
                                                            placeholder="Ví dụ: NEW_CUST_9999",
                                                            type="text",
                                                            className="mb-3 bg-dark text-light border-secondary",
                                                        ),
                                                    ],
                                                    style={"display": "none"},
                                                ),
                                                html.Hr(className="border-secondary"),
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                html.Label("Số tiền muốn vay ($):", className="text-light"),
                                                                dbc.Input(
                                                                    id="inp-loan-amnt",
                                                                    type="number",
                                                                    value=15000,
                                                                    className="mb-2 bg-dark text-light border-secondary",
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                html.Label("Thu nhập hàng năm ($):", className="text-light"),
                                                                dbc.Input(
                                                                    id="inp-revenue",
                                                                    type="number",
                                                                    value=65000,
                                                                    className="mb-2 bg-dark text-light border-secondary",
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                    ]
                                                ),
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                html.Label("Tỷ lệ Nợ/Thu nhập DTI hiện tại (%):", className="text-light"),
                                                                dbc.Input(
                                                                    id="inp-dti",
                                                                    type="number",
                                                                    value=15.5,
                                                                    disabled=True,
                                                                    className="mb-2 bg-dark text-light border-secondary",
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                html.Label("Điểm FICO gốc (CIC):", className="text-light"),
                                                                dbc.Input(
                                                                    id="inp-fico",
                                                                    type="number",
                                                                    value=680,
                                                                    disabled=True,
                                                                    className="mb-2 bg-dark text-light border-secondary",
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                    ]
                                                ),
                                                dbc.Row(
                                                    [
                                                        dbc.Col(
                                                            [
                                                                html.Label("Thâm niên làm việc:", className="text-light"),
                                                                dcc.Dropdown(
                                                                    id="drop-emp-length",
                                                                    options=[
                                                                        {"label": y, "value": y}
                                                                        for y in [
                                                                            "< 1 year", "1 year", "2 years", "3 years",
                                                                            "4 years", "5 years", "6 years", "7 years",
                                                                            "8 years", "9 years", "10+ years",
                                                                        ]
                                                                    ],
                                                                    value="5 years",
                                                                    className="mb-2",
                                                                    style={"color": "#000"},
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                        dbc.Col(
                                                            [
                                                                html.Label("Tình trạng sở hữu nhà:", className="text-light"),
                                                                dcc.Dropdown(
                                                                    id="drop-home",
                                                                    options=[
                                                                        {"label": k, "value": v}
                                                                        for k, v in [
                                                                            ("MORTGAGE (Thế chấp)", "MORTGAGE"),
                                                                            ("RENT (Đi thuê)", "RENT"),
                                                                            ("OWN (Sở hữu)", "OWN"),
                                                                            ("OTHER (Khác)", "OTHER"),
                                                                        ]
                                                                    ],
                                                                    value="MORTGAGE",
                                                                    className="mb-2",
                                                                    style={"color": "#000"},
                                                                ),
                                                            ],
                                                            width=6,
                                                        ),
                                                    ]
                                                ),
                                                html.Label("Mục đích vay vốn:", className="mt-2 text-light"),
                                                dcc.Dropdown(
                                                    id="drop-purpose",
                                                    options=[
                                                        {"label": l, "value": v}
                                                        for l, v in [
                                                            ("Gộp nợ (Debt Consolidation)", "debt_consolidation"),
                                                            ("Thẻ tín dụng (Credit Card)", "credit_card"),
                                                            ("Sửa nhà (Home Improvement)", "home_improvement"),
                                                            ("Khác (Other)", "other"),
                                                            ("Mua sắm lớn (Major Purchase)", "major_purchase"),
                                                            ("Y tế / Chữa bệnh (Medical)", "medical"),
                                                            ("Kinh doanh nhỏ (Small Business)", "small_business"),
                                                            ("Mua xe (Car)", "car"),
                                                            ("Chuyển nhà (Moving)", "moving"),
                                                            ("Du lịch (Vacation)", "vacation"),
                                                            ("Mua nhà (House)", "house"),
                                                            ("Đám cưới (Wedding)", "wedding"),
                                                            ("Năng lượng tái tạo (Renewable Energy)", "renewable_energy"),
                                                            ("Giáo dục (Educational)", "educational"),
                                                        ]
                                                    ],
                                                    value="debt_consolidation",
                                                    className="mb-3",
                                                    style={"color": "#000"},
                                                ),
                                                dbc.Button(
                                                    "THẨM ĐỊNH",
                                                    id="btn-predict",
                                                    color="info",
                                                    size="lg",
                                                    className="w-100 fw-bold mt-2 text-dark",
                                                ),
                                            ]
                                        ),
                                    ],
                                    className="bg-dark border border-secondary shadow-sm",
                                )
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                dbc.Card(
                                    [
                                        dbc.CardHeader(
                                            html.H5(
                                                "Kết quả Thẩm định & Quyết định",
                                                className="mb-0 text-white bg-secondary p-2 rounded-top",
                                            )
                                        ),
                                        dbc.CardBody(
                                            id="predict-output-result",
                                            children=[
                                                dbc.Alert(
                                                    "Vui lòng nhập/chọn thông số ở cột bên trái và bấm 'THẨM ĐỊNH'.",
                                                    color="secondary",
                                                )
                                            ],
                                        ),
                                    ],
                                    className="bg-dark border border-secondary shadow-sm",
                                )
                            ],
                            width=6,
                        ),
                    ]
                )
            ]
        )


# =========================================================================
# 5. CALLBACKS XỬ LÝ FORM & DỰ ĐOÁN
# =========================================================================
@app.callback(
    [Output("existing-id-container", "style"), Output("new-id-container", "style")],
    Input("customer-type-radio", "value"),
    prevent_initial_call=True,
)
def toggle_customer_id_type(cust_type):
    if cust_type == "existing":
        return {"display": "block"}, {"display": "none"}
    return {"display": "none"}, {"display": "block"}


@app.callback(
    [
        Output("inp-loan-amnt", "value"),
        Output("inp-revenue", "value"),
        Output("inp-dti", "value"),
        Output("inp-dti", "disabled"),
        Output("inp-fico", "value"),
        Output("inp-fico", "disabled"),
        Output("drop-emp-length", "value"),
        Output("drop-home", "value"),
        Output("drop-purpose", "value"),
    ],
    [Input("dropdown-existing-id", "value"), Input("customer-type-radio", "value")],
    prevent_initial_call=True,
)
def autofill_and_lock_fields(cust_id, cust_type):
    if cust_type == "existing" and cust_id:
        details = get_customer_details_by_id(cust_id)
        if details:
            return (
                details.get("loan_amnt", 15000),
                details.get("revenue", 65000),
                details.get("dti_n", 15.5),
                True,
                details.get("fico_n", 680),
                True,
                details.get("emp_length", "5 years"),
                details.get("home_ownership_n", "MORTGAGE"),
                details.get("purpose", "debt_consolidation"),
            )
    return 15000, 65000, 15.5, False, 680, False, "5 years", "MORTGAGE", "debt_consolidation"


@app.callback(
    [Output("predict-output-result", "children"), Output("dropdown-existing-id", "options")],
    Input("btn-predict", "n_clicks"),
    [
        State("customer-type-radio", "value"),
        State("inp-new-id", "value"),
        State("dropdown-existing-id", "value"),
        State("inp-loan-amnt", "value"),
        State("inp-revenue", "value"),
        State("inp-dti", "value"),
        State("inp-fico", "value"),
        State("drop-emp-length", "value"),
        State("drop-purpose", "value"),
        State("drop-home", "value"),
    ],
    prevent_initial_call=True,
)
def run_model_and_save(
    n_clicks, cust_type, new_id, existing_id, loan_amnt, revenue, dti, fico, emp_length, purpose, home
):
    if not n_clicks:
        return (
            dbc.Alert("Vui lòng nhập/chọn thông số và nhấn nút 'THẨM ĐỊNH'.", color="secondary"),
            [{"label": cid, "value": cid} for cid in get_all_customer_ids()],
        )

    target_id = existing_id if cust_type == "existing" else (new_id if new_id else f"NEW_{random.randint(100000, 999999)}")

    try:
        loan_val = float(loan_amnt or 15000)
        rev_val = float(revenue or 65000)
        dti_val = float(dti if dti is not None else 15.5)
        fico_val = float(fico if fico is not None else 680)

        X_vec = build_feature_vector(loan_val, rev_val, dti_val, fico_val, emp_length, purpose, home)

        if model is not None:
            model.eval()
            with torch.no_grad():
                logit = model(torch.tensor(X_vec, dtype=torch.float32))
                pd_prob = float(torch.sigmoid(logit).squeeze().item())
            pd_prob = float(np.clip(pd_prob, 0.001, 0.999))
        else:
            pd_prob = float(np.clip(dti_val / 100.0, 0.01, 0.99))

        score = calculate_credit_score(pd_prob)
        tier_name, recommendation, policy = assign_risk_tier(score)

        save_or_update_customer_in_db(
            target_id, loan_val, rev_val, dti_val, fico_val, emp_length, purpose, home,
            pd_prob, score, tier_name, recommendation, policy
        )

        updated_options = [{"label": cid, "value": cid} for cid in get_all_customer_ids()]

        result_card = html.Div(
            [
                html.H5(f"Kết quả Thẩm định cho Mã ID: {target_id}", className="text-center fw-bold mb-3 text-info"),
                dbc.Row(
                    [
                        dbc.Col(
                            html.Div(
                                [
                                    html.H6("Xác suất Vỡ nợ (PD)", className="text-muted mb-1"),
                                    html.H3(
                                        f"{pd_prob * 100:.2f}%",
                                        className="text-danger fw-bold" if pd_prob > 0.2 else "text-success fw-bold",
                                    ),
                                ],
                                className="text-center p-3 border border-secondary rounded bg-black shadow-sm",
                            )
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.H6("Điểm Tín dụng", className="text-muted mb-1"),
                                    html.H3(f"{score} / 850", className="text-info fw-bold"),
                                ],
                                className="text-center p-3 border border-secondary rounded bg-black shadow-sm",
                            )
                        ),
                    ],
                    className="mb-3",
                ),
                dbc.ListGroup(
                    [
                        dbc.ListGroupItem(
                            [html.Strong("Nhóm Rủi ro: "), html.Span(tier_name, className="float-end fw-bold text-light")],
                            className="bg-dark border-secondary text-light",
                        ),
                        dbc.ListGroupItem(
                            [html.Strong("Chính sách Áp dụng: "), html.Span(policy, className="float-end text-muted")],
                            className="bg-dark border-secondary text-light",
                        ),
                    ],
                    className="mb-3 shadow-sm",
                ),
                dbc.Alert(
                    [
                        html.H6("Quyết định Đề xuất từ Hệ thống:", className="fw-bold mb-1"),
                        html.H5(recommendation, className="fw-bold mb-0"),
                    ],
                    color=get_alert_color(recommendation),
                    className="shadow-sm",
                ),
                html.P(
                    f"Đã lưu bản ghi vào Hệ thống ({datetime.now().strftime('%H:%M:%S %d/%m/%Y')}).",
                    className="text-success text-center small mt-2",
                ),
            ]
        )
        return result_card, updated_options

    except Exception as e:
        print(f"❌ Lỗi Callback: {e}")
        return (
            dbc.Alert(f"⚠️ Đã xảy ra lỗi: {e}", color="danger"),
            [{"label": cid, "value": cid} for cid in get_all_customer_ids()],
        )


if __name__ == "__main__":
    app.run(debug=True, port=8050)