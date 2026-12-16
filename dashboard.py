\
"""Professional analytics dashboard for Premiere-League-Predictor."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "data" / "predictions" / "predictions_log.csv"
OUTCOME_LABELS = {"H": "Home win", "D": "Draw", "A": "Away win"}
OUTCOME_COLORS = {"H": "#2563eb", "D": "#f59e0b", "A": "#10b981"}
MODEL_COLUMNS = {
    "XGBoost — Unweighted": "predicted_unweighted",
    "XGBoost — Balanced": "predicted_balanced",
    "Dixon–Coles": "predicted_dixon_coles",
}
PROBABILITY_COLUMNS = {
    "XGBoost": ["prob_home_win", "prob_draw", "prob_away_win"],
    "Dixon–Coles": ["dc_prob_home_win", "dc_prob_draw", "dc_prob_away_win"],
}

st.set_page_config(page_title="Premier League Predictor | Analytics", page_icon="⚽", layout="wide")
st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px;}
    [data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 14px 16px; border-radius: 12px; border: 1px solid rgba(120,120,120,.15);}
    .hero {padding: 22px 24px; border-radius: 16px; background: linear-gradient(115deg,#101d35,#193c5a); color: white; margin-bottom: 18px;}
    .hero h1 {font-size: 2rem; margin: 0 0 6px 0;}
    .hero p {color:#d5e4f3; margin:0;}
    .muted {color: #8b95a5; font-size: .88rem;}
</style>
<div class="hero">
  <h1>⚽ Premier League Predictor</h1>
  <p>Football intelligence • Match forecasting • Model performance • Probability analysis</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(path: str, modified: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"match_date", "home_team", "away_team", "actual_result"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction log is missing required columns: {', '.join(sorted(missing))}")
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    if "prediction_made_on" in df:
        df["prediction_made_on"] = pd.to_datetime(df["prediction_made_on"], errors="coerce")
    df["actual_result"] = df["actual_result"].fillna("").astype(str).str.strip().str.upper()
    for col in [*MODEL_COLUMNS.values(), *sum(PROBABILITY_COLUMNS.values(), [])]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce") if col.startswith(("prob_", "dc_prob_")) else df[col]
    df = df.dropna(subset=["match_date"]).copy()
    return df.sort_values("match_date").reset_index(drop=True)

def safe_accuracy(frame: pd.DataFrame, prediction_col: str):
    valid = frame[frame["actual_result"].isin(["H", "D", "A"]) & frame[prediction_col].isin(["H", "D", "A"])]
    if valid.empty:
        return np.nan, 0
    return float((valid[prediction_col] == valid["actual_result"]).mean()), len(valid)

def probability_metrics(frame: pd.DataFrame, cols: list[str]):
    valid = frame[frame["actual_result"].isin(["H", "D", "A"])].dropna(subset=cols)
    if valid.empty:
        return np.nan, np.nan, 0
    p = valid[cols].to_numpy(dtype=float)
    p = np.clip(p, 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y = np.zeros_like(p)
    class_order = ["H", "D", "A"]
    for i, label in enumerate(valid["actual_result"]):
        y[i, class_order.index(label)] = 1.0
    brier = float(np.mean(np.sum((p-y)**2, axis=1)))
    logloss = float(-np.mean(np.sum(y*np.log(p), axis=1)))
    return brier, logloss, len(valid)

if not LOG_PATH.exists():
    st.error(f"Prediction log not found: `{LOG_PATH.relative_to(ROOT)}`")
    st.info("Run the prediction pipeline first, or add `data/predictions/predictions_log.csv`.")
    st.stop()
try:
    df_all = load_data(str(LOG_PATH), LOG_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load prediction data: {exc}")
    st.stop()

if df_all.empty:
    st.warning("The prediction log is empty.")
    st.stop()

# Sidebar filters
st.sidebar.header("Dashboard filters")
teams = sorted(set(df_all["home_team"].dropna()) | set(df_all["away_team"].dropna()))
selected_teams = st.sidebar.multiselect("Teams", teams, default=[])
status = st.sidebar.radio("Match status", ["All matches", "Completed", "Upcoming"], horizontal=False)
date_min, date_max = df_all["match_date"].min().date(), df_all["match_date"].max().date()
date_range = st.sidebar.date_input("Match date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

filtered = df_all.copy()
if selected_teams:
    filtered = filtered[filtered["home_team"].isin(selected_teams) | filtered["away_team"].isin(selected_teams)]
if status == "Completed":
    filtered = filtered[filtered["actual_result"].isin(["H", "D", "A"])]
elif status == "Upcoming":
    filtered = filtered[~filtered["actual_result"].isin(["H", "D", "A"])]
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    filtered = filtered[filtered["match_date"].dt.date.between(date_range[0], date_range[1])]

completed = filtered[filtered["actual_result"].isin(["H", "D", "A"])].copy()
upcoming = filtered[~filtered["actual_result"].isin(["H", "D", "A"])].copy()

# Overview
st.subheader("League & prediction overview")
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("Matches in view", f"{len(filtered):,}")
c2.metric("Completed", f"{len(completed):,}")
c3.metric("Upcoming", f"{len(upcoming):,}")
if len(completed):
    actual_draw_rate = (completed["actual_result"] == "D").mean()
    c4.metric("Observed draw rate", f"{actual_draw_rate:.1%}")
else:
    c4.metric("Observed draw rate", "—")
acc, n_acc = safe_accuracy(completed, "predicted_unweighted") if "predicted_unweighted" in completed else (np.nan,0)
c5.metric("XGBoost accuracy", f"{acc:.1%}" if pd.notna(acc) else "—", help=f"Based on {n_acc} completed matches with a valid prediction")

left,right = st.columns([1,1])
with left:
    st.markdown("**Actual result distribution**")
    if completed.empty:
        st.info("No completed matches in the current filter.")
    else:
        counts = completed["actual_result"].value_counts().reindex(["H","D","A"], fill_value=0).rename_axis("result").reset_index(name="matches")
        counts["outcome"] = counts["result"].map(OUTCOME_LABELS)
        fig = px.pie(counts, names="outcome", values="matches", hole=.58,
                     color="result", color_discrete_map=OUTCOME_COLORS)
        fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), legend_title="", height=320)
        st.plotly_chart(fig, use_container_width=True)
with right:
    st.markdown("**Prediction activity over time**")
    if filtered.empty:
        st.info("No matches for the selected filters.")
    else:
        activity = filtered.assign(month=filtered["match_date"].dt.to_period("M").astype(str)).groupby("month").size().reset_index(name="predictions")
        fig = px.bar(activity, x="month", y="predictions", labels={"month":"Match month","predictions":"Matches"})
        fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)

st.divider()
# Model performance
st.subheader("Model performance")
model_rows=[]
for label,col in MODEL_COLUMNS.items():
    if col in completed:
        value,n=safe_accuracy(completed,col)
        model_rows.append({"Model":label,"Accuracy":value,"Matches evaluated":n})
perf=pd.DataFrame(model_rows)
left,right=st.columns([1.05,1])
with left:
    st.markdown("**Accuracy comparison**")
    if perf.empty or perf["Accuracy"].isna().all():
        st.info("No model predictions available for this selection.")
    else:
        chart=px.bar(perf, x="Model", y="Accuracy", text=perf["Accuracy"].map(lambda x:f"{x:.1%}"),
                     range_y=[0,1], labels={"Accuracy":"Accuracy"})
        chart.update_traces(textposition="outside")
        chart.update_layout(height=340, margin=dict(t=25,b=10,l=10,r=10), yaxis_tickformat=".0%")
        st.plotly_chart(chart,use_container_width=True)
with right:
    st.markdown("**Evaluation coverage**")
    if not perf.empty:
        st.dataframe(perf.assign(Accuracy=perf["Accuracy"].map(lambda x:f"{x:.1%}" if pd.notna(x) else "—")), hide_index=True, use_container_width=True)
    st.caption("Accuracy is calculated only on completed matches with a valid prediction. Different model coverage may produce non-comparable samples.")

# Class-level diagnosis
st.markdown("**Draw detection and class-level recall**")
class_rows=[]
for label,col in MODEL_COLUMNS.items():
    if col not in completed: continue
    valid=completed[completed["actual_result"].isin(["H","D","A"]) & completed[col].isin(["H","D","A"])]
    for cls in ["H","D","A"]:
        actual_n=int((valid["actual_result"]==cls).sum())
        correct=int(((valid["actual_result"]==cls)&(valid[col]==cls)).sum())
        class_rows.append({"Model":label,"Outcome":OUTCOME_LABELS[cls],"Recall":correct/actual_n if actual_n else np.nan,"Actual matches":actual_n})
class_df=pd.DataFrame(class_rows)
if not class_df.empty:
    fig=px.bar(class_df,x="Outcome",y="Recall",color="Model",barmode="group",range_y=[0,1],text=class_df["Recall"].map(lambda x:f"{x:.0%}" if pd.notna(x) else "—"))
    fig.update_layout(height=350,margin=dict(t=15,b=10,l=10,r=10),yaxis_tickformat=".0%")
    st.plotly_chart(fig,use_container_width=True)

# Probability quality
st.divider()
st.subheader("Probability quality")
prob_rows=[]
for label,cols in PROBABILITY_COLUMNS.items():
    if all(c in completed for c in cols):
        brier,ll,n=probability_metrics(completed,cols)
        if n: prob_rows.append({"Model":label,"Multiclass Brier score":brier,"Log loss":ll,"Matches":n})
if prob_rows:
    p_df=pd.DataFrame(prob_rows)
    a,b,c=st.columns(3)
    for col,metric in zip([a,b,c],["Multiclass Brier score","Log loss","Matches"]):
        if metric=="Matches": col.metric(metric, int(p_df[metric].min()))
        else: col.metric(metric, f"{p_df[metric].iloc[0]:.4f}" if len(p_df)==1 else f"{p_df[metric].min():.4f} – {p_df[metric].max():.4f}", help="Lower is better. Scores are computed from rounded probabilities in the prediction log.")
    st.dataframe(p_df.round(4),hide_index=True,use_container_width=True)
    st.caption("Brier score and log loss evaluate probability quality, not just the most likely outcome. Lower values are better. Compare models on the same match sample whenever possible.")
else:
    st.info("Probability columns are unavailable or no completed probability records match the current filters.")

# Fixtures
st.divider()
st.subheader("Fixture centre")
if upcoming.empty:
    st.info("No upcoming fixtures in the current selection.")
else:
    display_cols=[c for c in ["match_date","home_team","away_team","predicted_unweighted","prob_home_win","prob_draw","prob_away_win","predicted_dixon_coles","dc_prob_home_win","dc_prob_draw","dc_prob_away_win"] if c in upcoming]
    view=upcoming[display_cols].copy().sort_values("match_date")
    view["match_date"]=view["match_date"].dt.strftime("%d %b %Y")
    for c in [c for c in view if c.startswith("prob_") or c.startswith("dc_prob_")]:
        view[c]=view[c].map(lambda x:f"{x:.1%}" if pd.notna(x) else "—")
    st.dataframe(view,hide_index=True,use_container_width=True)

# Raw data
with st.expander("Explore prediction log"):
    st.caption("Filtered source records from `data/predictions/predictions_log.csv`.")
    st.dataframe(filtered,hide_index=True,use_container_width=True)
    csv=filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data (CSV)",data=csv,file_name="premier_league_predictions_filtered.csv",mime="text/csv")

st.caption("Premier League Predictor • Portfolio analytics build • Data source: project prediction log")
