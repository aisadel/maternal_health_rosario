"""Proposal 1 - Maternal Health Risk Prioritization Decision Support Dashboard (Rosario RHU).
Uses SYNTHETIC data (data/maternal_rosario.csv). Run: streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score, davies_bouldin_score)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from common import make_pdf, to_csv_bytes, suppress_small
from rules import (PRED_NUM, PRED_CAT, LEAK, TARGET, priority_score, assign_tiers, risk_markers, suggested_action)

st.set_page_config(page_title="Prenatal Risk Prioritization Dashboard - Rosario RHU", layout="wide")



@st.cache_data
def load():
    """Find the CSV wherever it was uploaded; if it is missing, rebuild the synthetic data."""
    name = "maternal_rosario.csv"
    here = Path(__file__).parent
    for p in [here / "data" / name, here / name, Path.cwd() / "data" / name, Path.cwd() / name]:
        if p.exists():
            return pd.read_csv(p)
    hits = [p for p in list(here.rglob("*.csv")) + list(Path.cwd().rglob("*.csv")) if "maternal" in p.name.lower()]
    if hits:
        return pd.read_csv(hits[0])
    try:                                              # last resort: regenerate (needs generate_data.py in the repo)
        from generate_data import maternal
        return maternal()
    except Exception:
        st.error("maternal_rosario.csv not found. Upload it to a folder named 'data' next to app.py.")
        st.stop()


@st.cache_data
def build_features(df):
    X = pd.get_dummies(df[PRED_NUM + PRED_CAT], columns=PRED_CAT, dtype=float)
    return X


@st.cache_data
def cluster_inputs(df):
    X = build_features(df)                       # first-visit variables only; barangay left out so profiles are clinical
    return X[[c for c in X.columns if not c.startswith("barangay_")]]


@st.cache_data
def run_models(df):
    X = build_features(df)
    train, test = (df.reg_year < 2025).values, (df.reg_year == 2025).values     # temporal hold-out
    y = df[TARGET].values
    models = {"Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=1),
              "Random Forest": RandomForestClassifier(300, class_weight="balanced", min_samples_leaf=5, random_state=1),
              "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced")}
    sc = StandardScaler().fit(X[train])
    out, probs = {}, {}
    for n, m in models.items():
        m.fit(sc.transform(X[train]), y[train])
        probs[n] = m.predict_proba(sc.transform(X))[:, 1]
    imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    return probs, test, train, imp


@st.cache_data
def cluster_validity(df):
    Z = StandardScaler().fit_transform(cluster_inputs(df))
    rows = []
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=1).fit(Z)
        rows.append((k, km.inertia_, silhouette_score(Z, km.labels_), davies_bouldin_score(Z, km.labels_)))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette", "davies_bouldin"])


@st.cache_data
def cluster_labels(df, k):
    Z = StandardScaler().fit_transform(cluster_inputs(df))
    return KMeans(k, n_init=10, random_state=1).fit_predict(Z)


df = load()
val = cluster_validity(df)

# ------------------------------------------------------------------ sidebar: FILTERS + FEATURES
st.sidebar.header("FILTERS")
years = st.sidebar.multiselect("Year", sorted(df.reg_year.unique()), default=sorted(df.reg_year.unique()))
brgy = st.sidebar.multiselect("Barangay / purok", sorted(df.barangay.unique()), default=sorted(df.barangay.unique()))
ages = st.sidebar.multiselect("Age group", sorted(df.age_group.unique()), default=sorted(df.age_group.unique()))
tiers = st.sidebar.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
st.sidebar.subheader("Mining controls")
model_name = st.sidebar.selectbox("Model", ["Random Forest", "Decision Tree", "Logistic Regression"])
best_k = int(val.loc[val.silhouette.idxmax(), "k"])
k = st.sidebar.slider("k (clusters)", 2, 8, best_k)
thr = st.sidebar.slider("Threshold", 0.05, 0.95, 0.40, 0.05)
st.sidebar.subheader("FEATURES")
visits_wk = st.sidebar.slider("Midwife visits / week", 5, 60, 25)
fit_cap = st.sidebar.checkbox("Fit High tier to capacity", value=True)

# ------------------------------------------------------------------ scoring
probs, test, train, imp = run_models(df)
df = df.assign(p_high=probs[model_name], cluster=cluster_labels(df, k))
cl_rate = df[train].groupby("cluster")[TARGET].mean()
df["cluster_risk"] = df.cluster.map(cl_rate).fillna(0)
df["priority"] = priority_score(df.p_high, df.cluster_risk, df.overdue_flag)
df["tier"] = assign_tiers(df.priority, fit_cap, visits_wk)
view = df[df.reg_year.isin(years) & df.barangay.isin(brgy) & df.age_group.isin(ages) & df.tier.isin(tiers)]

st.title("Prenatal Risk Prioritization Dashboard - Rosario RHU")
st.caption("SYNTHETIC demonstration data - not real RHU records. Output is a screening aid, not a diagnosis.  "
           "User: authorized staff")
t1, t2, t3, t4, t5, t6 = st.tabs(["1 Explore", "2 Mining", "3 Visuals", "4 Insights", "5 Decision", "6 Reports"])

# ------------------------------------------------------------------ 1 EXPLORE
with t1:
    st.subheader("Data Exploration")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(df, x="reg_year", color="barangay", title="Records by year and barangay"))
    miss = pd.DataFrame({"attribute": df.columns, "completeness_%": (100 * (1 - df.isna().mean())).round(1).values})
    c2.dataframe(miss, height=350)
    c3, c4, c5 = st.columns(3)
    c3.plotly_chart(px.histogram(df, x="age_group", title="Age group"))
    c4.plotly_chart(px.histogram(df, x="bmi_cat", title="BMI category"))
    c5.plotly_chart(px.histogram(df, x="bp_cat", title="BP category"))

# ------------------------------------------------------------------ 2 MINING  (Wireframe 2)
with t2:
    st.subheader("Data Mining Analysis")
    m = probs[model_name]
    y = df[TARGET].values
    pred = (m[test] >= thr).astype(int)
    rec = recall_score(y[test], pred, zero_division=0)
    pr_auc = average_precision_score(y[test], m[test])
    sil_k = float(val.loc[val.k == k, "silhouette"].iloc[0])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best k", best_k)
    k2.metric("Silhouette vs 0.25", f"{sil_k:.2f}")
    k3.metric("Recall vs 0.70", f"{rec:.2f}")
    k4.metric("PR-AUC", f"{pr_auc:.2f}")
    a, b = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=val.k, y=val.inertia, name="inertia", yaxis="y")
    fig.add_scatter(x=val.k, y=val.silhouette, name="silhouette", yaxis="y2")
    fig.add_hline(y=0.25, line_dash="dash", annotation_text="0.25 target", yref="y2")
    fig.update_layout(title="Elbow and silhouette by k (k = 2 ... 8)", yaxis2=dict(overlaying="y", side="right"))
    a.plotly_chart(fig)
    g = go.Figure(go.Indicator(mode="gauge+number", value=rec, title={"text": "Hold-out recall vs 0.70 target"},
                               gauge={"axis": {"range": [0, 1]}, "threshold": {"line": {"color": "red", "width": 4}, "value": 0.70}}))
    b.plotly_chart(g)
    if rec < 0.70:
        b.warning("Recall is below the 0.70 target - the high-risk class is being missed. Lower the threshold.")
    st.markdown("**Cluster profile table (midwife review)**")
    prof = df.groupby("cluster").agg(Size=("pseudo_id", "count"), Median_age=("age", "median"),
                                      Mean_BMI=("bmi", "mean"), Anemia_pct=("anemia_flag", "mean"),
                                      Far_pct=("travel_time_cat", lambda s: (s == "Far").mean()),
                                      High_risk_rate=(TARGET, "mean")).round(2).reset_index()
    prof["Typical features"] = prof.apply(lambda r: f"age~{r.Median_age:.0f}, BMI~{r.Mean_BMI:.1f}, anemia {r.Anemia_pct:.0%}, far {r.Far_pct:.0%}", axis=1)
    prof["Midwife label"] = ""
    prof["Status"] = "Pending"
    st.data_editor(prof[["cluster", "Size", "Typical features", "High_risk_rate", "Midwife label", "Status"]],
                   column_config={"Status": st.column_config.SelectboxColumn(options=["Pending", "Reviewed", "Revised"])},
                   disabled=["cluster", "Size", "Typical features", "High_risk_rate"])
    comp = pd.DataFrame({n: {"Recall": recall_score(y[test], (p[test] >= thr).astype(int), zero_division=0),
                             "Precision": precision_score(y[test], (p[test] >= thr).astype(int), zero_division=0),
                             "F1": f1_score(y[test], (p[test] >= thr).astype(int), zero_division=0),
                             "PR-AUC": average_precision_score(y[test], p[test]),
                             "ROC-AUC": roc_auc_score(y[test], p[test])} for n, p in probs.items()}).T.round(3)
    st.markdown("**Model comparison (temporal hold-out: 2025)**")
    st.dataframe(comp)
    cm = confusion_matrix(y[test], pred)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred low", "Pred high"], y=["Actual low", "Actual high"],
                              title=f"Confusion matrix - {model_name}"))
    c2.plotly_chart(px.bar(imp[::-1], orientation="h", title="Feature importance (Random Forest)"))
    st.markdown("**Leakage guard - fields excluded from the classifier**")
    st.code(", ".join(LEAK))
    st.checkbox("Midwife review: profiles recognizable")

# ------------------------------------------------------------------ 3 VISUALS
with t3:
    st.subheader("Interactive Visualization (cross-filtered by sidebar)")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(view, x="barangay", color="tier", barmode="group", title="Barangay comparison by tier"))
    c2.plotly_chart(px.scatter(view, x="age", y="bmi", color="tier", title="Age vs BMI by tier"))
    brg = st.selectbox("Drill-down: barangay", sorted(view.barangay.unique()) if len(view) else ["-"])
    pur = view[view.barangay == brg].groupby(["purok", "tier"]).size().reset_index(name="women")
    st.plotly_chart(px.bar(pur, x="purok", y="women", color="tier", title=f"Purok drill-down - {brg}"))

# ------------------------------------------------------------------ 4 INSIGHTS
with t4:
    st.subheader("Interpretation and Insights")
    st.info("This output is a screening aid, not a diagnosis. Clinical judgment stays with licensed health professionals.")
    for _, r in prof.iterrows():
        st.markdown(f"- **Profile {int(r.cluster)}** ({int(r.Size)} women): {r['Typical features']}; "
                    f"observed high-risk rate {r.High_risk_rate:.0%}.")
    st.caption("Model limits: synthetic data, small sample, associations only.")

# ------------------------------------------------------------------ 5 DECISION  (Wireframe 1)
with t5:
    st.subheader("Decision Support")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registered pregnancies", len(view))
    k2.metric("High-tier women", int((view.tier == "High").sum()))
    k3.metric("Overdue visits", int(view.overdue_flag.sum()))
    k4.metric("High tier vs capacity", f"{int((view.tier == 'High').sum())} / {visits_wk * 4}")
    a, b = st.columns(2)
    heat = view.assign(high=(view.tier == "High").astype(int)).pivot_table(index="purok", columns="barangay", values="high", aggfunc="mean")
    a.plotly_chart(px.imshow(heat, color_continuous_scale="Reds", title="Purok risk heat grid (share High tier)"))
    cal = view[view.tier != "Low"].copy()
    cal["day"] = cal.purok.str[-1].astype(int).map({1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri"})
    calc = cal.groupby(["day", "tier"]).size().reset_index(name="women")
    b.plotly_chart(px.bar(calc, x="day", y="women", color="tier", title="Suggested weekly visit calendar",
                          category_orders={"day": ["Mon", "Tue", "Wed", "Thu", "Fri"]}))
    act = view.sort_values("priority", ascending=False).head(25).copy()
    act["Risk markers"] = act.apply(risk_markers, axis=1)
    act["Suggested action"] = suggested_action(act.overdue_flag)
    st.markdown("**Prioritized action table (pseudonymous IDs)**")
    st.dataframe(act[["pseudo_id", "purok", "tier", "priority", "Risk markers", "next_contact_days", "Suggested action"]]
                 .rename(columns={"pseudo_id": "Pseudo-ID", "priority": "Score", "next_contact_days": "Next contact due (days)"}))
    st.caption("Negative days = overdue. Priority = 0.5 x P(high risk) + 0.3 x cluster risk + 0.2 x overdue flag.")

# ------------------------------------------------------------------ 6 REPORTS
with t6:
    st.subheader("Reporting")
    exp = view.sort_values("priority", ascending=False)[["pseudo_id", "barangay", "purok", "tier", "priority", "next_contact_days"]]
    st.download_button("Download CSV priority list", to_csv_bytes(exp), "priority_list.csv", "text/csv")
    area = suppress_small(view.groupby(["barangay", "tier"]).size().reset_index(name="women"), "women")
    st.dataframe(area)
    try:
        pdf = make_pdf("Prenatal Risk Prioritization - Summary for the Municipal Health Officer",
                       [f"Records in view: {len(view)}", f"High tier: {(view.tier == 'High').sum()}",
                        f"Model: {model_name}, threshold {thr}", "SYNTHETIC data - screening aid, not a diagnosis."])
        st.download_button("Download PDF summary", pdf, "summary.pdf", "application/pdf")
    except Exception as e:
        st.warning(f"PDF needs the fpdf2 package ({e})")
