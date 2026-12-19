import datetime as dt
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="App Rating Predictor", page_icon="⭐", layout="wide")
HERE = Path(__file__).parent


@st.cache_resource          # load the models once, not on every click
def load_bundle():
    return joblib.load(HERE / "playstore_app_bundle.joblib")


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model.named_steps["model"])


b = load_bundle()
st.title("⭐ Google Play App Rating Predictor")
st.caption(f"Model: {b['model_name']} · typical error ≈ ±{b['test_rmse']:.2f} stars · "
           "trained on 2021 Google Play data")

# ---------------- inputs ----------------
with st.form("app_details"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Basics")
        name = st.text_input("App name", "Budget Planner - Expense Tracker")
        category = st.selectbox("Category", b["categories"],
                                index=b["categories"].index("Finance") if "Finance" in b["categories"] else 0)
        content = st.selectbox("Content rating", b["content_ratings"],
                               index=b["content_ratings"].index("Everyone") if "Everyone" in b["content_ratings"] else 0)
        dev_apps = st.number_input("Apps published by this developer", 1, 5000, 3)
    with c2:
        st.subheader("Size & reach")
        installs = st.select_slider("Installs", [10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000],
                                    value=100_000, format_func=lambda v: f"{v:,}+")
        price = st.number_input("Price (USD, 0 = free)", 0.0, 400.0, 0.0, step=0.99)
        size = st.number_input("Size (MB)", 0.1, 1500.0, 25.0)
        android = st.select_slider("Minimum Android version", [4.0, 4.1, 4.4, 5.0, 6.0, 7.0, 8.0], value=5.0)
    with c3:
        st.subheader("History & monetisation")
        released = st.date_input("Release date", dt.date.today() - dt.timedelta(days=700))
        updated = st.date_input("Last updated", dt.date.today() - dt.timedelta(days=30))
        ads = st.checkbox("Contains ads", True)
        iap = st.checkbox("In-app purchases", False)
        editors = st.checkbox("Editor's Choice", False)
        website = st.checkbox("Has developer website", True)
        privacy = st.checkbox("Has privacy policy", True)
    submitted = st.form_submit_button("Predict rating", type="primary")

# ------------- same feature engineering as the notebook (section 5) -------------
today = dt.date.today()
row = {
    "log_installs": np.log10(installs + 1), "price": price, "size_mb": size, "min_android": android,
    "app_age_days": (today - released).days, "days_since_update": (today - updated).days,
    "name_length": len(name), "log_dev_app_count": np.log10(dev_apps),
    "is_paid": int(price > 0), "ad_supported": int(ads), "in_app_purchases": int(iap),
    "editors_choice": int(editors), "has_website": int(website), "has_privacy_policy": int(privacy),
    "category": category, "content_rating": content,
}
if b.get("text_model") is not None:   # what the name alone suggests (section 14)
    row["name_score"] = float(b["text_model"].predict([name])[0])

X = pd.DataFrame([row])[b["features"]]
X[b["numeric"]] = X[b["numeric"]].astype(float)
Xc = X[b["clf_features"]]

rating = float(np.clip(b["regressor"].predict(X)[0], 1, 5))
p_rated = float(b["classifier"].predict_proba(Xc)[0, 1])

# ---------------- outputs ----------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted rating", f"{rating:.2f} ★")
m2.metric(f"Chance of ≥ {b['min_ratings']} ratings", f"{p_rated:.0%}")
m3.metric("Stars", "★" * round(rating) + "☆" * (5 - round(rating)))
if "name_score" in row:
    m4.metric("Name alone suggests", f"{np.clip(row['name_score'], 1, 5):.2f} ★",
              help="What the TF-IDF text model predicts from the app name only")

st.subheader("Why this prediction? (SHAP)")
prep = b["regressor"].named_steps["prep"]
Xt = prep.transform(X)
sv = load_explainer(b["regressor"])(Xt)
names = [c.split("__", 1)[1] for c in prep.get_feature_names_out()]
shown = np.array(Xt[0], dtype=object)
for i, n in enumerate(names):          # show the real (unscaled) inputs
    if n in row and n in b["numeric"]:
        shown[i] = round(row[n], 2)
exp = shap.Explanation(values=sv.values[0], base_values=np.ravel(sv.base_values)[0],
                       data=shown, feature_names=names)
fig = plt.figure()
shap.plots.waterfall(exp, max_display=10, show=False)
st.pyplot(plt.gcf(), clear_figure=True)
st.caption("Red bars push the rating up, blue bars push it down, starting from the average app (E[f(x)]).")
