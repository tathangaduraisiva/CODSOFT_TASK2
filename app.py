import datetime as dt
import pandas as pd
import plotly.express as px
import streamlit as st
from src.preprocessing import ROOT, load
from src.prediction import load_model, predict

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")
st.markdown("<style>[data-testid=stMetric]{background:#17233b;border-left:3px solid #4cc9f0;padding:14px;border-radius:6px}</style>", unsafe_allow_html=True)
COLORS = ["#4cc9f0", "#ffb703"]

@st.cache_data(show_spinner="Loading transactions (first run takes a while)")
def data():
    d = load("fraudTrain.csv")[0]
    d["label"] = d.is_fraud.map({0: "Legitimate", 1: "Fraudulent"})
    return d

@st.cache_resource
def model():
    return load_model()

def results():
    return pd.read_csv(ROOT / "reports/model_comparison.csv")

def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig)

def rate(d, col, title):
    g = d.groupby(col, as_index=False).is_fraud.mean()
    g["fraud %"] = g.is_fraud * 100
    chart(px.bar(g, x=col, y="fraud %", title=title, color_discrete_sequence=COLORS))

def overview():
    st.title("🛡️ FraudGuard AI")
    st.write("Intelligent credit card fraud detection: three models learn from past card transactions and flag suspicious ones. Figures below are from the usable training records.")
    d, r = data(), results()
    best = model()["name"]
    n, f = len(d), int(d.is_fraud.sum())
    for c, (k, v) in zip(st.columns(5), [("Transactions", f"{n:,}"), ("Legitimate", f"{n-f:,}"), ("Fraudulent", f"{f:,}"),
                                        ("Fraud rate", f"{f/n:.2%}"), ("Best model", best.replace("_", " ").title())]):
        c.metric(k, v)
    st.subheader("Best model on the independent test set")
    st.dataframe(r[(r.split == "test") & (r.model == best)][["precision", "recall", "f1", "roc_auc", "pr_auc"]], hide_index=True)
    a, b = st.columns(2)
    with a:
        chart(px.pie(d.label.value_counts().reset_index(), names="label", values="count", hole=.65, title="Fraud versus legitimate", color_discrete_sequence=COLORS))
        chart(px.bar(d.category.value_counts().reset_index(), x="count", y="category", title="Transactions by category", color_discrete_sequence=COLORS))
    with b:
        h = d.sample(min(50000, n), random_state=42)
        chart(px.histogram(h[h.amt < 1500], x="amt", color="label", log_y=True, nbins=60, title="Amounts under 1,500 (50k sample)", color_discrete_sequence=COLORS))
    st.subheader("Most recent transactions")
    st.dataframe(d.nlargest(10, "trans_date_trans_time")[["trans_date_trans_time", "merchant", "category", "amt", "state", "label"]], hide_index=True)

def detection():
    st.title("Fraud detection")
    m = model()
    cats = list(m["pipeline"].named_steps["prep"].named_transformers_["cat"].categories_[0])
    a, b = st.columns(2)
    amt = a.number_input("Amount", value=50.0)
    cat = b.selectbox("Category", cats)
    day = a.date_input("Transaction date", dt.date(2020, 6, 21))
    time = b.time_input("Transaction time", dt.time(14, 0))
    dob = a.date_input("Cardholder date of birth", dt.date(1980, 1, 1), min_value=dt.date(1900, 1, 1))
    pop = b.number_input("City population", value=50000, step=1000)
    lat = a.number_input("Customer latitude", value=40.0, format="%.4f")
    lon = b.number_input("Customer longitude", value=-90.0, format="%.4f")
    mlat = a.number_input("Merchant latitude", value=40.3, format="%.4f")
    mlon = b.number_input("Merchant longitude", value=-90.3, format="%.4f")
    if st.button("Predict", type="primary"):
        try:
            flag, score = predict(m, dict(amt=amt, category=cat, trans_date_trans_time=dt.datetime.combine(day, time), dob=dob,
                                          city_pop=pop, lat=lat, long=lon, merch_lat=mlat, merch_long=mlon))
        except ValueError as e:
            st.error(str(e)); return
        (st.error if flag else st.success)("Potentially fraudulent transaction" if flag else "Legitimate transaction")
        st.write(f"Model risk score {score:.3f}; flagged at {m['threshold']:.3f} or above. The score ranks risk and is not a calibrated probability.")
    st.caption("This is a model estimate and does not by itself establish whether a transaction is fraudulent.")

def comparison():
    st.title("Model comparison")
    r = results()
    split = st.radio("Data", ["validation", "test"], horizontal=True)
    s = r[r.split == split]
    st.dataframe(s[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fp", "fn"]], hide_index=True)
    chart(px.bar(s.melt("model", ["precision", "recall", "f1", "pr_auc"]), x="variable", y="value", color="model", barmode="group"))
    st.info(f"{model()['name'].replace('_', ' ').title()} was chosen for the highest validation PR-AUC. Accuracy is high for every model because fraud is rare, so it cannot separate them.")
    st.subheader("Test set curves and confusion matrices")
    for c, k in zip(st.columns(2), ("roc", "pr")):
        c.image(str(ROOT / f"visualizations/roc_curves/{k}.png"))
    for c, name in zip(st.columns(3), r.model.unique()):
        c.image(str(ROOT / f"visualizations/confusion_matrices/{name}.png"))

def analytics():
    st.title("Transaction analytics")
    d = data()
    cats = st.sidebar.multiselect("Categories", sorted(d.category.unique()))
    states = st.sidebar.multiselect("States", sorted(d.state.unique()))
    if cats: d = d[d.category.isin(cats)]
    if states: d = d[d.state.isin(states)]
    if d.empty:
        st.warning("No transactions match. Remove a filter."); return
    st.metric("Matching transactions", f"{len(d):,}", f"{int(d.is_fraud.sum()):,} fraudulent", delta_color="off")
    for col, title in [("category", "Fraud rate by category"), ("hour", "By hour"), ("weekday", "By weekday (0 = Monday)"), ("month", "By month"), ("state", "By customer state")]:
        rate(d, col, title)
    amt = d.groupby("label").amt.describe().reset_index()
    st.subheader("Amounts"); st.dataframe(amt, hide_index=True)
    q = st.text_input("Search merchant")
    if q: d = d[d.merchant.str.contains(q, case=False, regex=False)]
    st.caption("First 500 matches. Select a column header to sort.")
    st.dataframe(d[["trans_date_trans_time", "merchant", "category", "amt", "state", "label"]].head(500), hide_index=True)

def about():
    st.title("About the project")
    st.markdown((ROOT / "README.md").read_text(encoding="utf-8"))

pages = {"Overview": overview, "Fraud detection": detection, "Model comparison": comparison, "Analytics": analytics, "About": about}
page = st.sidebar.radio("FraudGuard AI", list(pages))
try:
    pages[page]()
except (FileNotFoundError, pd.errors.ParserError) as e:
    st.error(str(e))
