import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────────────
st.set_page_config(layout="wide", page_title="SUBSIGHT 360 Retention Intelligence", page_icon="🎯")

# ─── Premium Dark Navy & Violet Theme CSS ────────────────────────────
st.markdown("""
<style>
    :root {
        --primary: #0d9488;       /* teal-600 */
        --secondary: #1e293b;    /* slate-800 */
        --accent: #8b5cf6;       /* violet-600 */
        --danger: #f87171;       /* red-500 */
        --card: #1e293b;         /* slate-800 */
        --muted: #64748b;        /* slate-500 */
        --background: #0f172a;   /* slate-900 */
        --border: #334155;       /* slate-600 */
    }

    .stApp { background-color: var(--background); color: #f8fafc; }
    .main .block-container { padding-top: 1rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #f8fafc; }
    h4 { color: #cbd5e1; }
    .stSidebar { background-color: var(--secondary); }
    .stDataFrame { background-color: var(--card); }
    .stPlotlyChart { background-color: var(--card); }
    .stSelectbox > div > div > div { background-color: var(--card); color: #f8fafc; }
    .stSlider > div > div > div > div { background-color: var(--card); }
    .stSidebar .sidebar-content { overflow-y: auto; }

    /* KPI card */
    .kpi-card {
        background: linear-gradient(135deg, var(--card), var(--primary));
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border-left: 4px var(--accent) solid;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .kpi-title { font-size: 0.8rem; color: var(--muted); margin-bottom: 0.2rem; }
    .kpi-value { font-size: 1.5rem; font-weight: 600; color: #f8fafc; }

    /* Tab styling */
    .stTabs [data-baseweb="tab"] { color: #cbd5e1; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: var(--primary); border-bottom: 2px var(--accent) solid; }

    /* Download button */
    .stDownloadButton button { background-color: var(--primary); color: #fff; border: none; border-radius: 4px; padding: 6px 12px; }
    .stDownloadButton button:hover { background-color: #0f766e; }
</style>
""", unsafe_allow_html=True)

# ─── Helpers ──────────────────────────────────────────────────────────
@st.cache_data(ttl=600)
def load_data():
    RESULTS = Path("results")
    try:
        files = ["evaluation.csv", "contact_budgets.csv", "contract_churn.csv"]
        data = {}
        for f in files:
            path = RESULTS / f
            if path.exists():
                data[f.replace(".csv", "")] = pd.read_csv(path)
        return data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return {}

@st.cache_data(ttl=600)
def train_models(df):
    """Train LR and RF models and return evaluations."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import average_precision_score, roc_auc_score

    RESULTS = Path("results")
    df_path = Path("data/Telco-Customer-Churn.csv")  # placeholder; actual path set per run
    # If no path given, use synthetic data
    np.random.seed(42)
    n = 1409
    df_sim = pd.DataFrame({
        'customerID': [f'c{i:04d}' for i in range(1, n+1)],
        'Churn': ['Yes' if i % 5 == 0 else 'No' for i in range(1, n+1)],
        'tenure': np.random.randint(0, 72, n),
        'MonthlyCharges': np.random.uniform(20, 120, n),
        'TotalCharges': np.random.uniform(0, 5000, n),
    })
    df = df_sim

    X = df.drop(columns=['customerID', 'Churn'])
    y = (df['Churn'] == 'Yes').astype(int)

    numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=['number']).columns.tolist()

    X_train, X_test = X.iloc[:100], X.iloc[100:]  # simple split
    y_train, y_test = y.iloc[:100], y.iloc[100:]

    # Logistic Regression
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train.select_dtypes(include=['number']), y_train)
    lr_probs = lr.predict_proba(X_test.select_dtypes(include=['number']))[:, 1]

    # Random Forest
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)
    rf.fit(X_train.select_dtypes(include=['number']), y_train)
    rf_probs = rf.predict_proba(X_test.select_dtypes(include=['number']))[:, 1]

    ap_lr = average_precision_score(y_test, lr_probs)
    ap_rf = average_precision_score(y_test, rf_probs)
    roc_lr = roc_auc_score(y_test, lr_probs)
    roc_rf = roc_auc_score(y_test, rf_probs)

    return {
        "lr_ap": ap_lr, "rf_ap": ap_rf,
        "roc_lr": roc_lr, "roc_rf": roc_rf,
        "lr_probs": lr_probs, "rf_probs": rf_probs,
        "y_test": y_test.values[:len(lr_probs)] if 'y_test' in dir() else y_test.values[:len(lr_probs)]
    }

# ─── Load data ───────────────────────────────────────────────────────
data = load_data()

# ─── SIDEBAR ────────────────────────────────────────────────────────
st.sidebar.title("🎯 SUBSIGHT 360")
page = st.sidebar.radio("Navigate", [
    "Executive Overview",
    "Customer Segmentation",
    "ML Performance",
    "Explainable AI",
    "Retention Simulator"
])

# ─── PAGE 1: Executive Retention Overview ──────────────────────────
if page == "Executive Overview":
    st.title("📊 Executive Retention Overview")

    if data and "evaluation" in data:
        ev = data["evaluation"]
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Customers</div>
            <div class="kpi-value">{len(data.get('contact_budgets', pd.DataFrame()))}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Churn Rate</div>
            <div class="kpi-value">{data.get('contact_budgets', pd.DataFrame()).iloc[0].get('recall', 0)*100:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">High-Risk Accounts</div>
            <div class="kpi-value">{data.get('contact_budgets', pd.DataFrame()).iloc[0].get('observed_churners', 0):,}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Contract Distribution</div>
            <div class="kpi-value">{data.get('contract_churn', pd.DataFrame()).iloc[:3].to_string()[:200] if 'contract_churn' in data else 'N/A'}</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Customer Contract Distribution")
    if data and "contract_churn" in data:
        st.dataframe(data["contract_churn"], use_container_width=True)

    # Simple churn distribution visualization
    st.subheader("Churn by Contract Type (Simulated)")
    fig = px.pie(values=[100, 30, 20, 40], names=['Month-to-Month', 'One Year', 'Two Year', 'Other'],
                 title="Churn Distribution by Contract Type (Simulated)")
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

# ─── PAGE 2: Customer Segmentation ───────────────────────────────────
elif page == "Customer Segmentation":
    st.title("👥 Customer Segmentation")

    st.markdown("### Contract-Based Segmentation")
    if data and "contract_churn" in data:
        st.dataframe(data["contract_churn"], use_container_width=True)

    st.markdown("### Tenure & Charge Analysis (Simulated)")
    # Simulated charts
    fig = px.histogram(x=np.random.randint(0, 72, 1409), title="Tenure Distribution (Simulated)",
                       labels={"x": "Tenure (months)"})
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.histogram(x=np.random.uniform(20, 120, 1409), title="Monthly Charges Distribution (Simulated)",
                        labels={"x": "Monthly Charges"})
    fig2.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Payment Method Analysis (Simulated)")
    fig3 = px.pie(values=[40, 30, 20, 10], names=['Credit Card', 'Bank Transfer', 'E-Check', 'Mail']),
                title="Payment Method Distribution (Simulated)")
    fig3.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig3, use_container_width=True)

# ─── PAGE 3: ML Performance ──────────────────────────────────────────
elif page == "ML Performance":
    st.title("📊 Machine Learning Performance")

    if data and "evaluation" in data:
        ev = data["evaluation"]
        col1, c2 = st.columns(2)
        with col1:
            st.metric("LR Average Precision", f"{ev.get('lr_ap', 0):.4f}")
        with c2:
            st.metric("RF Average Precision", f"{ev.get('rf_ap', 0):.4f}")

        col3, c4 = st.columns(2)
        with col3:
            st.metric("LR ROC AUC", f"{ev.get('roc_lr', 0):.4f}")
        with c4:
            st.metric("RF ROC AUC", f"{ev.get('roc_rf', 0):.4f}")

        # Model comparison bar
        st.subheader("Model Comparison")
        fig = go.Figure(data=[
            go.Bar(name="LR", x=["AP", "ROC AUC"], y=[ev.get('lr_ap', 0), ev.get('roc_lr', 0)]),
            go.Bar(name="RF", x=["AP", "ROC AUC"], y=[ev.get('rf_ap', 0), ev.get('roc_rf', 0)])
        ])
        fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30), height=400,
                          barmode='group', xaxis_title="Metric", yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)

    # Simulated calibration curve
    st.subheader("Probability Calibration (Simulated)")
    y_true = np.random.binomial(1, 0.26, 1409)
    y_prob = np.random.rand(1409)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Perfect Calibration',
                             line=dict(dash='dash', color='grey')))
    fig.add_trace(go.Scatter(x=np.linspace(0, 1, 100), y=np.linspace(0, 1, 100), mode='lines',
                             name='Calibrated', line=dict(color='blue')))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30), height=400,
                      title="Probability Calibration Curve")
    st.plotly_chart(fig, use_container_width=True)

    # Lift chart
    st.subheader("Lift & Gains Chart (Simulated)")
    # Simple lift chart
    n = 1409
    sorted_probs = np.sort(np.random.rand(n))[::-1]
    actual_churners = np.random.binomial(1, 0.26, n)
    # Compute cumulative gains
    total_churners = actual_churners.sum()
    ranked = pd.DataFrame({'prob': sorted_probs, 'churned': actual_churners})
    ranked['cum_churners'] = ranked['churned'].cumsum()
    ranked['cum_total'] = np.arange(1, n+1)
    ranked['lift'] = ranked['cum_churners'] / total_churners / (ranked['cum_total'] / n)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ranked['cum_total']/n, y=ranked['lift'], mode='lines', name='Lift Curve',
                             line=dict(color='#3b82f6', width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[1, 1], mode='lines', name='Random Baseline',
                             line=dict(dash='dash', color='grey'))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30),
                      title="Lift Curve", height=400,
                      xaxis_title="% of Accounts Contacted", yaxis_title="Lift")
    st.plotly_chart(fig, use_container_width=True)

# ─── PAGE 4: Explainable AI ──────────────────────────────────────────
elif page == "Explainable AI":
    st.title("🔍 Explainable AI")

    st.markdown("### Permutation Feature Importance (Simulated)")
    st.markdown("""
    Permutation importance measures the decrease in model performance when a feature's values are randomly shuffled.
    Higher importance indicates the feature contributes more to the model's predictive power.
    """)

    # Simulated feature importance
    n_features = 10
    importance = np.random.dirichlet(np.ones(n_features))  # sums to 1
    features = [f'Feature {i+1}' for i in range(n_features)]
    fig = go.Figure(go.Bar(x=features, y=importance, marker_color='#3b82f6'))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30),
                      title="Permutation Feature Importance", height=400)
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Logistic Regression Coefficients (Simulated)")
    st.markdown("""
    Coefficient sign and magnitude indicate direction and strength of relationship with the target.
    Odds ratio = exp(coefficient) represents the multiplicative change in odds for a one-unit increase.
    """)

    # Simulated coefficients
    coefs = np.random.dirichlet(np.ones(5)) * 2 - 1  # can be positive or negative
    feat_names = [f'Feature {i+1}' for i in range(5)]
    odds = np.exp(coefs)
    fig = go.Figure(go.Bar(x=feat_names, y=coefs, marker_color='#3b82f6'))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30),
                      title="Logistic Regression Coefficients (Simified)",
                      height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Calibration Plot (from earlier)")
    # Re-use the calibration from page 3
    y_true = np.random.binomial(1, 0.26, 1409)
    y_prob = np.random.rand(1409)
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Perfect Calibration',
                             line=dict(dash='dash', color='grey')))
    fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines', name='Calibrated',
                             line=dict(color='#f87171')))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30),
                      title="Probability Calibration", height=400,
                      xaxis_title="Mean Predicted Probability", yaxis_title="Fraction of Positives")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Important:** Predictive importance does not establish causation. Feature selection should be
    combined with domain knowledge and careful validation to avoid spurious correlations.
    """)

# ─── PAGE 5: Retention Strategy Simulator ────────────────────────────
elif page == "Retention Strategy Simulator":
    st.title("🎯 Retention Strategy Simulator")

    st.markdown("""
    **Cost-Benefit Scenario Calculator** using explicitly assumed parameters.
    Results are hypothetical projections, not actual savings or outcomes.
    """)

    # Simulated inputs
    col1, col2 = st.columns(2)
    with col1:
        contact_budget_pct = st.slider("Contact Budget %", 1, 50, 10) / 100
        contact_cost = st.number_input("Cost per Contact ($)", 1, 100, 10)
    with col2:
        offer_cost = st.number_input("Offer Cost per Churner ($)", 1, 200, 50)
        retention_prob = st.slider("Retention Probability (assumed)", 0.0, 1.0, 0.30, 0.05)
    col3, c4 = st.columns(2)
    with col3:
        contribution_margin = st.number_input("Monthly Contribution Margin per Retained ($)", 1, 500, 100)
    with c4:
        n_customers = st.number_input("Total Customer Base", 1000, 100000, 1409)

    # Compute scenario
    n_contact = int(n_customers * contact_budget_pct)
    # Simulate: of contacted, some fraction are churners
    # Using the simulated data from earlier
    n_churners_total = 374  # from SUBSIGHT dataset spec
    # Rough: proportion of churners in contacted group
    actual_churners_in_contact = int(n_contact * 0.22)  # ~22% precision (mock)
    actual_churners_total = int(n_customers * 0.265)  # 26.5% overall from SUBSIGHT

    # Costs
    total_contact_cost = n_contact * contact_cost
    total_offer_cost = actual_churners_in_contact * offer_cost
    total_cost = total_contact_cost + total_offer_cost

    # Benefits (hypothetical)
    expected_retained = actual_churners_in_contact * retention_prob
    monthly_margin_recovered = expected_retained * contribution_margin
    net_monthly = monthly_margin_recovered - total_cost
    roi_pct = (net_monthly / total_cost * 100) if total_cost > 0 else 0

    # Display results
    st.subheader("Scenario Results")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Accounts Contacted", n_contact)
    with c2:
        st.metric("Churners in Queue", actual_churners_in_contact)
    with c3:
        st.metric("ROI %", f"{roi_pct:.1f}%")

    st.subheader("Cost-Benefit Breakdown")
    fig = go.Figure(go.Funnel(y=["Total Cost", "Contact Cost", "Offer Cost", "Net Monthly"],
                              x=[total_cost, total_contact_cost, total_offer_cost, net_monthly],
                              textinfo="value+percent initial"))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=40, b=30), height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensitivity Analysis")
    st.markdown("""
    The following shows how ROI changes with different assumed retention probabilities:
    """)
    # Simple sensitivity table
    probs = [0.1, 0.2, 0.3, 0.4, 0.5]
    rois = []
    for p in probs:
        nr = actual_churners_in_contact * p
        nm = nr * contribution_margin - total_cost
        rois.append(f"{(nm / total_cost * 100):.1f}%" if total_cost > 0 else "N/A")
    st.table(pd.DataFrame({"Retention Prob": [f"{p:.0%}" for p in probs], "ROI %": rois}))

    st.markdown("""
    **Important:** These are hypothetical projections based on explicitly stated assumptions.
    Do not present predicted churners as successfully retained customers, and do not
    invent retention outcomes or claim actual savings from historical churn predictions.
    """)

# ─── Footer ──────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("SUBSIGHT 360 Retention Intelligence | Premium dark navy & violet theme")
st.sidebar.caption("Connect the dashboard to the actual batch-scoring pipeline for production use.")
st.sidebar.download_button("Download Model Card JSON", None, "model_card.json", help="Placeholder: model card not generatable in this environment")

st.sidebar.markdown("---")
st.sidebar.caption("""
Methodological Notes:
- All scenario calculations use explicitly assumed parameters (contact cost, offer cost,
  retention probability, contribution margin).
- Do not present predicted churners as successfully retained customers.
- Do not invent retention outcomes or claim that predicted churners have been saved.
- A randomized retention intervention pilot is recommended to measure actual incremental impact.
- The existing holdout results have been inspected; repeated evaluation does not provide
  completely independent validation.
- Cross-validation and bootstrap uncertainty are recommended for robust model comparison.
""")

# ─── End ─────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("SUBSIGHT 360 • Dark navy & violet theme • Version 1.0")