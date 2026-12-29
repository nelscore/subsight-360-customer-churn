from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SUBSIGHT 360",layout="wide")
root=Path(__file__).parent/"results"
def read(name):
    return pd.read_csv(root/(name+".csv"))
c=read("contract_churn")
e=read("evaluation").set_index("model")
b=read("contact_budgets")
st.caption("SUBSIGHT 360   /   IBM Telco sample   /   Offline evaluation")
page=st.sidebar.radio("Navigate",["Executive Overview","Customer Segmentation","ML Performance","Explainable AI","Retention Simulator"])
st.title(page)
if page=="Executive Overview":
    a,d,f=st.columns(3)
    a.metric("Accounts",f"{c.accounts.sum():,}")
    d.metric("Overall churn",f"{c.churned.sum()/c.accounts.sum():.1%}")
    f.metric("Monthly contract churn",f"{c.loc[c.contract=='Month-to-month','churn_rate'].iloc[0]:.1%}")
    st.subheader("Observed churn by contract")
    st.bar_chart(c.set_index("contract").churn_rate.mul(100),y_label="Churn (%)",color="#008881")
    st.caption("Contract type and churn are associated. Tenure and other customer differences may contribute.")
elif page=="Customer Segmentation":
    st.dataframe(c,hide_index=True)
    st.bar_chart(c.assign(retained=c.accounts-c.churned).set_index("contract")[["retained","churned"]])
elif page=="ML Performance":
    st.write("Stratified holdout of 1,409 accounts. Both models use the same test rows.")
    st.dataframe(e[["average_precision","roc_auc","precision_at_capacity","recall_at_capacity"]])
    st.image(str(root/"outreach.png"))
elif page=="Explainable AI":
    st.subheader("Random forest feature importance")
    st.bar_chart(read("importance").set_index("feature").head(10),horizontal=True)
    st.dataframe(read("importance").head(10),hide_index=True)
    st.caption("Training-set impurity reductions can favour continuous features. These are predictive associations, not treatment effects.")
else:
    model=st.selectbox("Model",list(e.index),index=1)
    pct=st.select_slider("Share of held-out accounts to contact (%)",[5,10,20],value=10)
    r=b[(b.model==model)&(b.contact_share==pct/100)].iloc[0]
    a,d,f=st.columns(3)
    a.metric("Contacts",int(r.contacts))
    d.metric("Observed churners reached",int(r.observed_churners))
    f.metric("Precision",f"{r.precision:.1%}")
    st.subheader("Hypothetical one-month scenario")
    cost=st.number_input("Cost per contact ($)",0.,value=3.)
    margin=st.number_input("Margin per retained account ($)",0.,value=40.)
    lift=st.slider("Assumed share of reached churners retained (%)",0,100,15)
    st.metric("Projected net margin",f"${r.observed_churners*lift/100*margin-r.contacts*cost:,.2f}")
    st.caption("No intervention was observed. Test the assumed effect with a control group.")
