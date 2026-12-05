"""Credora Finance Streamlit decision-support dashboard."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Streamlit may execute this entrypoint with only the dashboard directory on
# sys.path. Keep `src` as the single project package and resolve it from this
# file's location so the launch cwd does not matter.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_utils import prepare_temporal_validation

ROOT = PROJECT_ROOT
NAVY, BLUE, TEAL, MUTED = "#0B1220", "#4EA1FF", "#2DD4BF", "#94A3B8"
st.set_page_config(page_title="Credora Finance | Risk Analytics", page_icon="◆", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
html, body, [data-testid="stAppViewContainer"] {{ background: {NAVY}; color: #E8EEF7; }}
[data-testid="stSidebar"] {{ background: #111B2E; border-right: 1px solid #243450; }}
[data-testid="stMetric"] {{ background: #121E32; border: 1px solid #263957; border-radius: 12px; padding: 16px; }}
[data-testid="stMetricValue"] {{ color: #F8FAFC; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}
.hero {{ background: linear-gradient(135deg,#142846 0%,#0E182A 70%); border: 1px solid #2A4163; border-radius: 16px; padding: 26px 30px; margin-bottom: 18px; }}
.eyebrow {{ color: {TEAL}; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }}
.hero h1 {{ margin: 6px 0; color: white; }}
.hero p {{ color: #B8C7DA; margin: 0; }}
.note {{ border-left: 3px solid {TEAL}; background: #122238; padding: 12px 16px; border-radius: 4px; color: #CBD5E1; }}
</style>
""", unsafe_allow_html=True)

def load_csv(relative, **kwargs):
    return pd.read_csv(ROOT / relative, **kwargs)

@st.cache_data
def load_data():
    loans = load_csv("datasets/loan_applications.csv", parse_dates=["application_date"])
    customers = load_csv("datasets/customers.csv")
    credit = load_csv("datasets/credit_history.csv", parse_dates=["as_of_date"])
    tx = load_csv("datasets/transactions.csv", parse_dates=["transaction_date"])
    scored_apps = load_csv("models/scored_applications.csv", parse_dates=["application_date"])
    scored_customers = load_csv("models/scored_customers.csv")
    return loans, customers, credit, tx, scored_apps, scored_customers

try:
    loans, customers, credit, transactions, scored_apps, scored_customers = load_data()
except FileNotFoundError as exc:
    st.error(f"Required generated artifact is missing: {exc}. Run `python -m src.train` first.")
    st.stop()

metrics_path = ROOT / "reports/model_metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
merged = loans.merge(customers[["customer_id", "state", "annual_income", "employment_type", "age"]], on="customer_id", how="left").merge(scored_apps[["application_id", "default_probability", "risk_score", "risk_category"]], on="application_id", how="left")
merged["month"] = merged.application_date.dt.to_period("M").astype(str)
merged["income_band"] = pd.cut(merged.annual_income, [-np.inf, 600000, 1500000, np.inf], labels=["Entry (<6L)", "Mid (6–15L)", "High (15L+)"])

st.sidebar.markdown("### CREDORA FINANCE")
st.sidebar.caption("Credit Risk & Loan Approval Analytics")
if st.sidebar.button("↺ Reset filters", use_container_width=True):
    for key in ["filter_loan", "filter_state", "filter_risk", "filter_month"]: st.session_state[key] = "All"
loan_options = ["All"] + sorted(merged.loan_type.dropna().unique().tolist())
state_options = ["All"] + sorted(merged.state.dropna().unique().tolist())
risk_options = ["All"] + sorted(scored_apps.risk_category.dropna().unique().tolist())
month_options = ["All"] + sorted(merged.month.dropna().unique().tolist())
loan_filter = st.sidebar.selectbox("Loan type", loan_options, key="filter_loan")
state_filter = st.sidebar.selectbox("Region / state", state_options, key="filter_state")
risk_filter = st.sidebar.selectbox("Risk category", risk_options, key="filter_risk")
month_filter = st.sidebar.selectbox("Application month", month_options, key="filter_month")
filtered = merged.copy()
for col, value in [("loan_type", loan_filter), ("state", state_filter), ("risk_category", risk_filter), ("month", month_filter)]:
    if value != "All": filtered = filtered[filtered[col].eq(value)]

st.markdown('<div class="hero"><div class="eyebrow">Portfolio intelligence · decision support</div><h1>Credit Risk Command Center</h1><p>Unified visibility across applications, approvals, observed defaults and model-derived risk signals.</p></div>', unsafe_allow_html=True)
st.caption(f"Data coverage: applications {loans.application_date.min():%d %b %Y}–{loans.application_date.max():%d %b %Y} · transactions {transactions.transaction_date.min():%d %b %Y}–{transactions.transaction_date.max():%d %b %Y} · model: {metrics.get('champion', 'not generated')}")

decided = filtered[filtered.approval_status.isin(["Approved", "Rejected"])]
observed = filtered[filtered.loan_default.notna()]
high_risk = filtered[filtered.risk_category.eq("High Risk")]
approval_rate = decided.approval_status.eq("Approved").mean() if len(decided) else np.nan
default_rate = observed.loan_default.mean() if len(observed) else np.nan
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total applications", f"{len(filtered):,}")
k2.metric("Approval rate", "—" if pd.isna(approval_rate) else f"{approval_rate:.1%}")
k3.metric("Observed default rate", "—" if pd.isna(default_rate) else f"{default_rate:.1%}")
k4.metric("High-risk applications", f"{len(high_risk):,}")

def chart(fig, height=330):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#101B2C", font_color="#D9E4F2", margin=dict(l=10,r=10,t=45,b=10), height=height, legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

tabs = st.tabs(["Executive Overview", "Portfolio Analytics", "Credit Risk Intelligence", "Customer Intelligence", "Model Performance", "Explainable AI", "Individual Assessment"])
with tabs[0]:
    st.subheader("Executive overview")
    a, b = st.columns(2)
    with a:
        status = filtered[filtered.approval_status.isin(["Approved", "Rejected"])].groupby(["month", "approval_status"], as_index=False).size()
        chart(px.bar(status, x="month", y="size", color="approval_status", barmode="stack", title="Approval versus rejection trend", labels={"size":"Applications","month":"Month"}))
    with b:
        monthly = filtered.groupby("month", as_index=False).size()
        chart(px.area(monthly, x="month", y="size", title="Monthly application volume", labels={"size":"Applications","month":"Month"}), 330)
    r1, r2 = st.columns(2)
    with r1: chart(px.pie(filtered, names="risk_category", title="Risk distribution", hole=.55, color_discrete_sequence=[TEAL, BLUE, "#F97316"]))
    with r2:
        st.markdown('<div class="note"><b>Business signals</b><br>Use the filters to compare approval policy, portfolio risk mix and geography. Default outcomes are observed only for disbursed applications; model outputs are decision support, not automatic lending decisions.</div>', unsafe_allow_html=True)
        st.write("")
        st.write(f"• {len(filtered):,} applications in scope")
        st.write(f"• {filtered.customer_id.nunique():,} customers represented")
        st.write(f"• {filtered.requested_amount.sum()/1e7:,.1f} crore requested amount")

with tabs[1]:
    st.subheader("Portfolio analytics")
    c1, c2 = st.columns(2)
    with c1:
        by_type = filtered.groupby("loan_type", as_index=False).agg(applications=("application_id","count"), default_rate=("loan_default","mean"), avg_amount=("requested_amount","mean"))
        chart(px.bar(by_type, x="loan_type", y="applications", color="default_rate", title="Loan type volume and observed default rate", color_continuous_scale="Tealgrn", labels={"applications":"Applications","default_rate":"Default rate"}))
    with c2:
        geo = filtered.groupby("state", as_index=False).size().sort_values("size", ascending=False)
        chart(px.bar(geo, x="size", y="state", orientation="h", title="Geographic distribution", labels={"size":"Applications","state":"State"}))
    c1, c2, c3 = st.columns(3)
    with c1: chart(px.histogram(filtered, x="annual_income", nbins=25, title="Annual income distribution", labels={"annual_income":"Annual income (INR)"}), 300)
    with c2: chart(px.histogram(filtered, x="requested_amount", nbins=25, title="Requested amount distribution", labels={"requested_amount":"Requested amount (INR)"}), 300)
    with c3: chart(px.histogram(filtered, x="interest_rate", nbins=20, title="Interest-rate distribution", labels={"interest_rate":"Interest rate (%)"}), 300)
    segment = filtered.groupby(["employment_type", "income_band"], as_index=False).agg(applications=("application_id","count"), default_rate=("loan_default","mean"))
    chart(px.bar(segment, x="employment_type", y="applications", color="income_band", barmode="group", title="Customer segmentation by employment and income"))

with tabs[2]:
    st.subheader("Credit risk intelligence")
    c1, c2 = st.columns(2)
    with c1: chart(px.histogram(filtered, x="risk_score", color="risk_category", nbins=20, title="Risk-score distribution", labels={"risk_score":"Risk score (0–100)"}))
    with c2: chart(px.histogram(filtered, x="default_probability", color="risk_category", nbins=20, title="Default-probability distribution", labels={"default_probability":"P(default)"}))
    c1, c2 = st.columns(2)
    with c1:
        concentration = filtered.groupby(["state", "risk_category"], as_index=False).size()
        chart(px.bar(concentration, x="state", y="size", color="risk_category", title="Risk concentration by region", barmode="stack"))
    with c2:
        by_loan_risk = filtered.groupby(["loan_type", "risk_category"], as_index=False).size()
        chart(px.bar(by_loan_risk, x="loan_type", y="size", color="risk_category", title="Risk mix by loan type", barmode="stack"))
    st.markdown("#### High-risk application watchlist")
    watch = filtered[filtered.risk_category.eq("High Risk")][["application_id","customer_id","state","loan_type","default_probability","risk_score","risk_category"]].sort_values("risk_score", ascending=False)
    st.dataframe(watch, use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Customer intelligence")
    tx_customers = transactions.customer_id.nunique()
    safe_bureau = int(pd.to_datetime(credit.as_of_date).max() <= pd.to_datetime(loans.application_date).min())
    coverage = pd.DataFrame({"source": ["Bureau safe at application date", "Transaction history present"], "customers": [safe_bureau * customers.customer_id.nunique(), tx_customers]})
    st.info(f"Credit-score trend is intentionally omitted: the only bureau snapshot is dated {credit.as_of_date.max():%d %b %Y}, after the latest application period. No future bureau values are used. Transaction history is available for {tx_customers:,} customers.")
    chart(px.bar(coverage, x="source", y="customers", title="Decision-time data coverage", labels={"customers":"Customers","source":"Source"}), 280)
    c1, c2 = st.columns(2)
    with c1: chart(px.box(filtered, x="employment_type", y="annual_income", title="Income by employment type", labels={"annual_income":"Annual income (INR)"}))
    with c2: chart(px.scatter(filtered, x="applicant_monthly_income", y="debt_to_income_ratio", color="risk_category", size="requested_amount", hover_data=["application_id"], title="Income versus debt-to-income", labels={"applicant_monthly_income":"Monthly income (INR)","debt_to_income_ratio":"Debt-to-income ratio"}))
    tx = transactions.merge(customers[["customer_id","state"]], on="customer_id", how="left")
    txg = tx.groupby("transaction_type", as_index=False).agg(amount=("amount","sum"), transactions=("transaction_id","count"))
    c1, c2 = st.columns(2)
    with c1: chart(px.bar(txg, x="transaction_type", y="amount", color="transaction_type", title="Transaction cash-flow profile", labels={"amount":"Amount (INR)"}), 300)
    with c2:
        emi = tx[tx.category.eq("EMI")].groupby("state", as_index=False).amount.sum().sort_values("amount", ascending=False)
        chart(px.bar(emi, x="state", y="amount", title="EMI outflow by state", labels={"amount":"EMI outflow (INR)"}), 300)

with tabs[4]:
    st.subheader("Model performance")
    if not metrics:
        st.warning("Model metrics are not available. Run the training pipeline.")
    else:
        comparison = pd.DataFrame(metrics["metrics"]).T.reset_index(names="model")
        st.dataframe(comparison[["model","accuracy","precision","recall","f1","roc_auc","cv_roc_auc_mean"]].style.format({c:"{:.3f}" for c in ["accuracy","precision","recall","f1","roc_auc","cv_roc_auc_mean"]}), use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            roc_path = ROOT / "reports/roc_curves.png"
            if roc_path.exists(): st.image(str(roc_path), caption="Held-out ROC curves")
        with c2:
            pr_path = ROOT / "reports/precision_recall_curves.png"
            if pr_path.exists(): st.image(str(pr_path), caption="Held-out precision-recall curves")
        temporal = prepare_temporal_validation(metrics)
        if temporal.empty:
            st.info("Temporal validation results are unavailable or contain no valid ROC-AUC values.")
        else:
            # Format only the numeric ROC-AUC column; model remains ordinary text.
            st.dataframe(temporal.style.format({"roc_auc": "{:.3f}"}), use_container_width=True, hide_index=True)
        st.markdown('<div class="note">The supplied bureau snapshot is after every application date, so it is excluded from the predictive feature set. Metrics should not be interpreted as production performance.</div>', unsafe_allow_html=True)

with tabs[5]:
    st.subheader("Explainable AI")
    st.caption("Feature contributions describe model association with estimated risk; they do not establish causation.")
    shap_path = ROOT / "models/shap_summary.csv"
    if shap_path.exists():
        shap_df = pd.read_csv(shap_path).head(20).sort_values("mean_abs_shap")
        chart(px.bar(shap_df, x="mean_abs_shap", y="feature", orientation="h", title="Global SHAP importance (mean absolute contribution)", labels={"mean_abs_shap":"Mean |SHAP|","feature":"Feature"}), 560)
    else: st.info("SHAP output is unavailable. Run `python -m src.explain`.")

with tabs[6]:
    st.subheader("Individual risk assessment")
    st.caption("This is decision support for an underwriter, not an automatic lending decision.")
    app_id = st.text_input("Application ID", value=str(scored_apps.application_id.iloc[0]))
    selected = scored_apps[scored_apps.application_id.astype(str).eq(app_id.strip())]
    if selected.empty:
        st.warning("Enter a valid application ID from the supplied application data.")
    else:
        row = selected.iloc[0]
        a, b, c = st.columns(3)
        a.metric("Default probability", f"{row.default_probability:.1%}")
        b.metric("Risk score", f"{int(row.risk_score)}/100")
        c.metric("Risk category", row.risk_category)
        try:
            from src.explain import local_explanation
            local = local_explanation(app_id)
            st.dataframe(local.style.format({"contribution":"{:.4f}"}), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.info(f"Individual explanation unavailable: {exc}")

with st.sidebar.expander("Model and data status", expanded=True):
    st.write(f"Champion: {metrics.get('champion', 'missing')}")
    st.write(f"Trained rows: {metrics.get('observed_rows', 'missing'):,}" if metrics.get("observed_rows") else "Trained rows: missing")
    st.write("Data freshness: static supplied snapshot")
    st.write("Dashboard status: local Streamlit application")
