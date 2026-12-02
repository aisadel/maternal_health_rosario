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
from rules import (PRED_NUM, PRED_CAT, LEAK, TARGET, priority_score, assign_tiers, risk_markers, suggested_action, recommended_interventions)

st.set_page_config(page_title="Maternal Health Risk Prioritization Decision Support Dashboard (Rosario RHU)", layout="wide")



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
metric = st.sidebar.selectbox("Metric", ["Recall", "Precision", "F1", "PR-AUC", "ROC-AUC"])
st.sidebar.subheader("FEATURES")
visits_wk = st.sidebar.slider("Midwife visits / week", 5, 60, 25)
fit_cap = st.sidebar.checkbox("Fit High tier to capacity", value=True)
st.sidebar.markdown("**Leakage guard: excluded**")
st.sidebar.markdown("<span style='background:#fff3c4;padding:2px 10px;border-radius:10px;font-size:12px'>visits</span> "
                    "<span style='background:#fff3c4;padding:2px 10px;border-radius:10px;font-size:12px'>referral</span>", unsafe_allow_html=True)
midwife_ok = st.sidebar.toggle("Midwife review: recognizable", value=False)

# ------------------------------------------------------------------ scoring
probs, test, train, imp = run_models(df)
df = df.assign(p_high=probs[model_name], cluster=cluster_labels(df, k))
cl_rate = df[train].groupby("cluster")[TARGET].mean()
df["cluster_risk"] = df.cluster.map(cl_rate).fillna(0)
df["priority"] = priority_score(df.p_high, df.cluster_risk, df.overdue_flag)
df["tier"] = assign_tiers(df.priority, fit_cap, visits_wk)
view = df[df.reg_year.isin(years) & df.barangay.isin(brgy) & df.age_group.isin(ages) & df.tier.isin(tiers)]

st.markdown("""
<style>
.block-container {padding-top: 0.5rem;}
.topbar {background:#0b0b3b;color:#fff;padding:14px 24px;border-radius:6px;display:flex;justify-content:space-between;
         font-size:12px;letter-spacing:1px;font-weight:700;margin-bottom:18px;}
.ttl {text-align:center;margin:6px 0 16px 0;}
.ttl small {color:#e87722;font-weight:700;letter-spacing:1px;}
.ttl h1 {margin:0;font-size:2rem;letter-spacing:1px;color:#0b0b3b;}
.card {background:#fff;border:1px solid #e6e6ee;border-radius:6px;padding:14px 16px;box-shadow:0 1px 4px rgba(0,0,0,.06);color:#222;}
.card .k {font-size:11px;font-weight:700;color:#555;letter-spacing:.5px;} .card .v {font-size:13px;margin-bottom:8px;}
.big {text-align:center;} .big .n {font-size:3rem;font-weight:700;color:#0b0b3b;line-height:1.1;}
table.risk {width:100%;border-collapse:collapse;text-align:center;background:#fff;color:#222;}
table.risk th {background:#0b0b3b;color:#fff;padding:12px;font-size:12px;letter-spacing:1px;}
table.risk td {padding:12px;font-size:1.4rem;border:1px solid #eee;}
.dot {display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;}
</style>
<div class="topbar"><span style="font-size:18px;letter-spacing:0">Prenatal Risk Prioritization Dashboard &ndash; Rosario RHU</span><span style="font-weight:400">[User: authorized staff] &nbsp; [Export report]</span></div>
""", unsafe_allow_html=True)
st.caption("Maternal Health Risk Prioritization Decision Support Dashboard Using Clustering and Classification in Rosario, Agusan del Sur")

bhw = view[view.tier == "High"].sort_values("priority", ascending=False)[["pseudo_id", "purok", "next_contact_days"]]
st.sidebar.download_button("Print BHW list", to_csv_bytes(bhw), "bhw_followup_list.csv", "text/csv")
n_hi, n_me, n_lo = (int((view.tier == t).sum()) for t in ["High", "Medium", "Low"])
n_all = max(len(view), 1)

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                                  "4 Interpretation and Insights", "5 Decision Support", "6 Reporting"])

# ------------------------------------------------------------------ 1 EXPLORE
with t1:
    st.subheader("Data Exploration")
    h1, h2, h3 = st.columns([1.2, 0.7, 2])
    h1.markdown(f"""<div class="card"><div class="k">FACILITY</div><div class="v">Rosario RHU, Agusan del Sur</div>
    <div class="k">YEARS</div><div class="v">{min(years) if years else '-'} - {max(years) if years else '-'}</div>
    <div class="k">BARANGAYS</div><div class="v">{len(brgy)} selected</div></div>""", unsafe_allow_html=True)
    h2.markdown(f"""<div class="card big"><div class="n">{len(view)}</div><div class="k">TOTAL PREGNANCIES</div></div>""", unsafe_allow_html=True)
    h3.markdown(f"""<table class="risk"><tr><th><span class="dot" style="background:#3cc8b4"></span>LOW RISK</th>
    <th><span class="dot" style="background:#ffb400"></span>MEDIUM RISK</th><th><span class="dot" style="background:#ff5a5f"></span>HIGH RISK</th></tr>
    <tr><td>{n_lo}</td><td>{n_me}</td><td>{n_hi}</td></tr>
    <tr><td>{n_lo / n_all:.0%}</td><td>{n_me / n_all:.0%}</td><td>{n_hi / n_all:.0%}</td></tr></table>""", unsafe_allow_html=True)
    RISK_COLORS = {"Low": "#3cc8b4", "Medium": "#ffb400", "High": "#ff5a5f"}
    hero_df = view.groupby(["tier", "barangay"]).size().reset_index(name="Women")
    hero_df["tier"] = pd.Categorical(hero_df.tier, ["Low", "Medium", "High"], ordered=True)
    hero_fig = px.bar(hero_df.sort_values(["tier", "barangay"]), x="barangay", y="Women", color="tier", barmode="group",
                      color_discrete_map=RISK_COLORS, title="Pregnant women by risk tier and barangay")
    st.plotly_chart(hero_fig)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(df, x="reg_year", color="barangay", title="Records by year and barangay"))
    miss = pd.DataFrame({"attribute": df.columns, "completeness_%": (100 * (1 - df.isna().mean())).round(1).values})
    c2.dataframe(miss, height=350)
    c3, c4, c5 = st.columns(3)
    c3.plotly_chart(px.histogram(df, x="age_group", title="Age group"))
    c4.plotly_chart(px.histogram(df, x="bmi_cat", title="BMI category"))
    c5.plotly_chart(px.histogram(df, x="bp_cat", title="BP category"))

    st.markdown("**Summary statistics (numeric attributes)**")
    st.dataframe(df[["age", "parity", "gravidity", "gest_wk_first_visit", "bmi", "visits_done"]].describe().T.round(2))
    st.markdown("**Trends by registration year**")
    yr = df.groupby("reg_year").agg(registrations=("pseudo_id", "count"), high_risk_rate=(TARGET, "mean"),
                                    mean_first_visit_wk=("gest_wk_first_visit", "mean")).reset_index()
    tc1, tc2 = st.columns(2)
    tc1.plotly_chart(px.line(yr, x="reg_year", y="registrations", markers=True, title="Registrations per year"))
    tc2.plotly_chart(px.line(yr, x="reg_year", y="high_risk_rate", markers=True, title="Observed high-risk rate per year"))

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
                               gauge={"axis": {"range": [0, 1]}, "bar": {"color": "#1f3a5f"}, "steps": [{"range": [0, 0.5], "color": "#fca5a5"}, {"range": [0.5, 0.7], "color": "#fcd34d"}, {"range": [0.7, 1], "color": "#86efac"}], "threshold": {"line": {"color": "red", "width": 4}, "value": 0.70}}))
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
    st.plotly_chart(px.bar(x=comp.index, y=comp[metric], labels={"x": "Model", "y": metric}, title=f"{metric} by model (hold-out)"))
    cm = confusion_matrix(y[test], pred)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred low", "Pred high"], y=["Actual low", "Actual high"],
                              title=f"Confusion matrix - {model_name}"))
    c2.plotly_chart(px.bar(imp[::-1], orientation="h", title="Feature importance (Random Forest)"))
    st.markdown("**Leakage guard - fields excluded from the classifier**")
    st.code(", ".join(LEAK))
    st.caption("Midwife review toggle is in the sidebar." + (" Profiles marked recognizable." if midwife_ok else ""))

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
    st.markdown(f"**Predictions:** {model_name} flags {int((df.p_high >= thr).sum())} of {len(df)} women as likely high-risk at threshold {thr:.2f}; "
                f"{n_hi} are High tier on the priority score.")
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
    cal["week"] = (cal.next_contact_days.clip(lower=0) // 7).clip(upper=3).astype(int)
    cal["dow"] = cal.pseudo_id.str[-4:].astype(int) % 6          # clinic / home-visit days Mon-Sat
    grid = np.zeros((4, 7), int)
    for w_, d_ in zip(cal.week, cal.dow):
        grid[w_, d_] += 1
    b.plotly_chart(px.imshow(grid, text_auto=True, x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                             y=["Week 1", "Week 2", "Week 3", "Week 4"], color_continuous_scale="YlOrBr",
                             title="Suggested weekly visit calendar (women per day)"))
    act = view.sort_values("priority", ascending=False).head(25).copy()
    act["Risk markers"] = act.apply(risk_markers, axis=1)
    act["Suggested action"] = suggested_action(act.overdue_flag)
    st.markdown("**Prioritized action table (pseudonymous IDs)**")
    st.dataframe(act[["pseudo_id", "purok", "tier", "priority", "Risk markers", "next_contact_days", "Suggested action"]]
                 .rename(columns={"pseudo_id": "Pseudo-ID", "priority": "Score", "next_contact_days": "Next contact due (days)"}))
    st.caption("Negative days = overdue. Priority = 0.5 x P(high risk) + 0.3 x cluster risk + 0.2 x overdue flag.")

    st.markdown("**Recommended interventions (High + Medium tier women in view)**")
    st.dataframe(recommended_interventions(view))
    st.caption("Options for the RHU to evaluate - decisions stay with the Municipal Health Officer and midwives.")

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
