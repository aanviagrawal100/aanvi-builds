"""
Predicting E-commerce Consumer Behaviour using Machine Learning
Principles of Management and Economics - EL Phase I

Pipeline (matches slide 8):
 1 Problem -> 2 Data -> 3 Preprocessing -> 4 Economic/Statistical analysis
 -> 5a Model 1: Discount discrepancy  5b Model 2: Impulse purchase prediction
 -> 6 Evaluation -> 7 Explainability (SHAP if installed, else permutation importance)
 -> 8 Charts for dashboard -> 9 Recommendations

NOTE: Data here is SYNTHETIC (simulated to follow economic theory). Replace the
two generate_* functions with your real survey CSV / scraped price history
(same column names) before reporting real findings.

Run:  python ecommerce_consumer_behaviour_ml.py
Needs: pandas numpy scikit-learn scipy matplotlib  (optional: xgboost, shap)
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
try:
    import shap
except ImportError:
    shap = None

rng = np.random.default_rng(42)

# ---------- 2. DATA COLLECTION (simulated) ----------
def generate_price_history(n_products=600, days=90):
    """Historical price observations: advertised MRP/discount vs. real past prices."""
    rows = []
    for pid in range(n_products):
        base = rng.uniform(300, 30000)
        hist = base * (1 + rng.normal(0, 0.04, days))          # normal price noise
        inflated = rng.random() < 0.35                          # seller inflates MRP
        mrp = base * (rng.uniform(1.3, 1.9) if inflated else rng.uniform(1.05, 1.35))
        sale = hist[-1] * rng.uniform(0.9, 1.0)
        adv_disc = (mrp - sale) / mrp * 100
        obs_disc = (np.median(hist[:-7]) - sale) / np.median(hist[:-7]) * 100
        rows.append(dict(product_id=pid, mrp=mrp, sale_price=sale,
                         avg_price_30d=hist[-30:].mean(), price_volatility=hist.std()/hist.mean(),
                         adv_discount=adv_disc, obs_discount=obs_disc,
                         category=rng.choice(["Electronics", "Fashion", "Home", "Beauty"]),
                         rating=rng.uniform(3, 5)))
    return pd.DataFrame(rows)

def generate_survey(n=1500):
    """Consumer survey + scenario experiment responses."""
    d = pd.DataFrame({
        "age": rng.integers(18, 55, n),
        "monthly_income_k": rng.normal(45, 20, n).clip(8, 150),
        "shopping_freq_month": rng.poisson(4, n).clip(0, 20),
        "discount_shown_pct": rng.uniform(0, 70, n),
        "price_sensitivity": rng.uniform(1, 5, n),              # Likert 1-5
        "personalization_score": rng.uniform(0, 1, n),          # relevance of recommendations
        "review_rating": rng.uniform(2.5, 5, n),
        "time_pressure": rng.integers(0, 2, n),                 # flash-sale timer shown
        "trust_in_discount": rng.uniform(1, 5, n),
        "mobile_user": rng.integers(0, 2, n),
    })
    z = (0.045*d.discount_shown_pct + 1.6*d.personalization_score + 0.9*d.time_pressure
         + 0.25*d.price_sensitivity + 0.12*d.shopping_freq_month + 0.3*d.trust_in_discount
         - 0.012*d.age - 0.006*d.monthly_income_k + 0.35*d.mobile_user - 4.2
         + rng.normal(0, 0.8, n))
    d["impulse_purchase"] = (1/(1+np.exp(-z)) > rng.random(n)).astype(int)
    return d

# ---------- 3. PREPROCESSING ----------
def preprocess(prices, survey):
    prices = prices.drop_duplicates("product_id").copy()
    survey = survey.dropna().copy()
    prices["discount_gap"] = prices.adv_discount - prices.obs_discount     # feature engineering
    prices["suspicious_discount"] = (prices.discount_gap > 10).astype(int)
    survey["discount_x_pressure"] = survey.discount_shown_pct * survey.time_pressure
    return prices, survey

# ---------- 4. ECONOMIC & STATISTICAL ANALYSIS ----------
def stat_analysis(prices, survey):
    print("\n== 4. Economic & statistical analysis ==")
    print(f"Avg advertised discount: {prices.adv_discount.mean():.1f}%  |  "
          f"avg real (observed) discount: {prices.obs_discount.mean():.1f}%")
    t, p = stats.ttest_rel(prices.adv_discount, prices.obs_discount)
    print(f"H1 paired t-test advertised vs observed discount: t={t:.2f}, p={p:.2e} "
          f"-> {'REJECT H0 (discounts overstated)' if p < .05 else 'fail to reject'}")
    hi = survey[survey.discount_shown_pct > 35].impulse_purchase
    lo = survey[survey.discount_shown_pct <= 35].impulse_purchase
    chi = stats.chi2_contingency(pd.crosstab(survey.discount_shown_pct > 35, survey.impulse_purchase))
    print(f"H2 impulse rate high-discount {hi.mean():.2%} vs low-discount {lo.mean():.2%}, chi2 p={chi[1]:.2e}")
    r, p = stats.pearsonr(survey.discount_shown_pct, survey.impulse_purchase)
    print(f"Price-response (discount vs impulse buy) correlation r={r:.2f} (p={p:.1e})")
    print(f"Share of products with suspicious discounts (gap>10pp): {prices.suspicious_discount.mean():.1%}")

# ---------- 5/6. MODELS + EVALUATION ----------
def evaluate(name, model, Xte, yte):
    pred = model.predict(Xte); prob = model.predict_proba(Xte)[:, 1]
    res = dict(Model=name, Accuracy=accuracy_score(yte, pred), Precision=precision_score(yte, pred),
               Recall=recall_score(yte, pred), F1=f1_score(yte, pred), ROC_AUC=roc_auc_score(yte, prob))
    return res, prob

def run_models(X, y, title):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    sc = StandardScaler().fit(Xtr)
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), True),
        "Random Forest": (RandomForestClassifier(300, random_state=42), False),
        "XGBoost/GradBoost": (XGBClassifier(random_state=42), False),
    }
    results, probs, fitted = [], {}, {}
    for n, (m, scaled) in models.items():
        m.fit(sc.transform(Xtr) if scaled else Xtr, ytr)
        r, pr = evaluate(n, m if not scaled else _Wrap(m, sc), Xte, yte)
        results.append(r); probs[n] = pr; fitted[n] = m
    df = pd.DataFrame(results).set_index("Model").round(3)
    print(f"\n== {title} ==\n{df}")
    return df, fitted, Xte, yte, probs

class _Wrap:
    def __init__(s, m, sc): s.m, s.sc = m, sc
    def predict(s, X): return s.m.predict(s.sc.transform(X))
    def predict_proba(s, X): return s.m.predict_proba(s.sc.transform(X))

# ---------- 7. EXPLAINABILITY ----------
def explain(model, Xte, yte, fname, title):
    if shap is not None:
        sv = shap.TreeExplainer(model).shap_values(Xte)
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.Series(np.abs(sv).mean(0), index=Xte.columns)
        label = "mean |SHAP value|"
    else:
        pi = permutation_importance(model, Xte, yte, n_repeats=10, random_state=42)
        imp = pd.Series(pi.importances_mean, index=Xte.columns)
        label = "permutation importance"
    imp = imp.sort_values()
    plt.figure(figsize=(7, 4.5)); imp.plot.barh(color="#1f4e9c")
    plt.title(title); plt.xlabel(label); plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()
    print(f"\nTop drivers ({label}):\n{imp.sort_values(ascending=False).head(5).round(3)}")
    return imp

# ---------- 8. CHARTS ----------
def charts(prices, survey, probs2, yte2):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist([prices.adv_discount, prices.obs_discount], bins=25, label=["Advertised", "Observed"])
    ax[0].set_title("Advertised vs observed discount (%)"); ax[0].legend()
    g = survey.groupby(pd.cut(survey.discount_shown_pct, 7)).impulse_purchase.mean()
    ax[1].plot(range(len(g)), g.values, marker="o", color="#c00000")
    ax[1].set_xticks(range(len(g))); ax[1].set_xticklabels([f"{i.left:.0f}-{i.right:.0f}" for i in g.index], rotation=45)
    ax[1].set_title("Impulse-buy rate vs discount shown (%)")
    for n, p in probs2.items():
        f, t, _ = roc_curve(yte2, p); ax[2].plot(f, t, label=n)
    ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_title("ROC curves - impulse purchase"); ax[2].legend()
    plt.tight_layout(); plt.savefig("dashboard_charts.png", dpi=150); plt.close()

def main():
    prices, survey = preprocess(generate_price_history(), generate_survey())
    prices.to_csv("price_history.csv", index=False); survey.to_csv("survey_data.csv", index=False)
    stat_analysis(prices, survey)

    # Model 1: Discount discrepancy (is the advertised discount genuine?)
    f1 = ["mrp", "sale_price", "avg_price_30d", "price_volatility", "adv_discount", "rating"]
    X1 = pd.get_dummies(prices[f1 + ["category"]], columns=["category"], dtype=int)
    r1, m1, X1te, y1te, _ = run_models(X1, prices.suspicious_discount, "5a. Model 1 - Discount discrepancy detection")
    explain(m1["Random Forest"], X1te, y1te, "model1_importance.png", "Model 1: what signals a fake discount")

    # Model 2: Impulse purchase prediction
    X2 = survey.drop(columns="impulse_purchase")
    r2, m2, X2te, y2te, p2 = run_models(X2, survey.impulse_purchase, "5b. Model 2 - Impulse purchase prediction")
    best = r2.ROC_AUC.idxmax(); print(f"\nBest Model 2: {best}")
    tree = m2["Random Forest"] if best == "Logistic Regression" else m2[best]
    explain(tree, X2te, y2te, "model2_importance.png", "Model 2: drivers of impulse buying")
    charts(prices, survey, p2, y2te)
    r1.to_csv("model1_results.csv"); r2.to_csv("model2_results.csv")

    print("\n== 9. Recommendations ==")
    print("* Platforms: regulate/flag inflated MRPs - discount gap erodes consumer trust.")
    print("* Retailers: personalisation + time-limited offers raise impulse conversion most.")
    print("* Consumers: compare against price history before trusting a headline discount.")

if __name__ == "__main__":
    main()
