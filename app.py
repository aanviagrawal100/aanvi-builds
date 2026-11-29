import numpy as np, pandas as pd, streamlit as st
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from ecommerce_consumer_behaviour_ml import (
    generate_price_history, generate_survey, preprocess, run_models)

st.set_page_config(page_title="E-commerce Consumer Behaviour ML", layout="wide")
st.title("Predicting E-commerce Consumer Behaviour using Machine Learning")
st.caption("Principles of Management and Economics | RV College of Engineering | "
           "Data shown is simulated - replace with real survey/price data.")

@st.cache_data
def load():
    return preprocess(generate_price_history(), generate_survey())

@st.cache_resource
def train(_survey):
    X, y = _survey.drop(columns="impulse_purchase"), _survey.impulse_purchase
    res, models, Xte, yte, _ = run_models(X, y, "Impulse model")
    rf = models["Random Forest"]
    imp = permutation_importance(rf, Xte, yte, n_repeats=5, random_state=42)
    imp = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    return res, rf, imp, X

prices, survey = load()
res, rf, imp, X = train(survey)

t1, t2, t3, t4 = st.tabs(["Overview", "Discount Insights", "Impulse Buying Model", "Try a Scenario"])

with t1:
    c = st.columns(4)
    c[0].metric("Products analysed", len(prices))
    c[1].metric("Survey respondents", len(survey))
    c[2].metric("Avg advertised discount", f"{prices.adv_discount.mean():.1f}%")
    c[3].metric("Avg real discount", f"{prices.obs_discount.mean():.1f}%")
    st.markdown("**Flow:** Data collection -> Preprocessing -> Economic/statistical analysis -> "
                "Model 1 (discount discrepancy) + Model 2 (impulse purchase) -> Evaluation -> "
                "Explainability -> Recommendations")

with t2:
    st.subheader("Advertised vs observed discount")
    cat = st.selectbox("Category", ["All"] + sorted(prices.category.unique()))
    p = prices if cat == "All" else prices[prices.category == cat]
    st.bar_chart(p.groupby("category")[["adv_discount", "obs_discount"]].mean())
    t, pv = stats.ttest_rel(p.adv_discount, p.obs_discount)
    st.write(f"Paired t-test: t = {t:.2f}, p = {pv:.2e} -> "
             + ("advertised discounts are significantly overstated." if pv < .05 else "no significant gap."))
    st.write(f"Products with suspicious discounts (gap > 10 pp): **{p.suspicious_discount.mean():.1%}**")
    st.dataframe(p.sort_values("discount_gap", ascending=False).head(15)
                 [["product_id", "category", "mrp", "sale_price", "adv_discount", "obs_discount", "discount_gap"]].round(1))

with t3:
    st.subheader("Model comparison")
    st.dataframe(res)
    st.subheader("Key drivers of impulse buying")
    st.bar_chart(imp)
    st.subheader("Impulse-buy rate vs discount shown")
    g = survey.groupby(pd.cut(survey.discount_shown_pct, 7), observed=True).impulse_purchase.mean()
    g.index = [f"{i.left:.0f}-{i.right:.0f}%" for i in g.index]
    st.line_chart(g)

with t4:
    st.subheader("Predict a shopper's impulse purchase")
    a, b = st.columns(2)
    row = {
        "age": a.slider("Age", 18, 55, 25),
        "monthly_income_k": a.slider("Monthly income (Rs. thousands)", 8, 150, 45),
        "shopping_freq_month": a.slider("Orders per month", 0, 20, 4),
        "discount_shown_pct": b.slider("Discount shown (%)", 0, 70, 30),
        "price_sensitivity": b.slider("Price sensitivity (1-5)", 1.0, 5.0, 3.0),
        "personalization_score": b.slider("Recommendation relevance (0-1)", 0.0, 1.0, 0.5),
        "review_rating": a.slider("Product rating", 2.5, 5.0, 4.0),
        "trust_in_discount": b.slider("Trust in discount (1-5)", 1.0, 5.0, 3.0),
        "time_pressure": int(a.checkbox("Flash-sale countdown timer shown")),
        "mobile_user": int(b.checkbox("Shopping on mobile", value=True)),
    }
    row["discount_x_pressure"] = row["discount_shown_pct"] * row["time_pressure"]
    prob = rf.predict_proba(pd.DataFrame([row])[X.columns])[0, 1]
    st.metric("Probability of impulse purchase", f"{prob:.0%}")
    st.progress(float(prob))
