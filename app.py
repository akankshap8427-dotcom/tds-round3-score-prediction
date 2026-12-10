from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import sklearn

st.set_page_config(page_title="Round 3 Score Predictor", page_icon="📊", layout="wide")
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "round3_models.joblib"
if not MODEL_PATH.exists():
    # GitHub's browser uploader puts an individual selected file at repo root.
    MODEL_PATH = APP_DIR / "round3_models.joblib"
PROFILE_PATH = APP_DIR / "student_profile.json"

st.title("ML Score Prediction — Round 3")
st.caption("Personal score estimates • Build, predict, compare")

if not MODEL_PATH.exists():
    st.error("Model file not found. Add round3_models.joblib beside this app or in the models folder.")
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model bundle: {exc}")
    st.stop()

saved_sklearn = bundle.get("sklearn_version")
if saved_sklearn and saved_sklearn != sklearn.__version__:
    st.warning(f"Models were saved with scikit-learn {saved_sklearn}, while this app has {sklearn.__version__}. Use matching versions if model loading or results look inconsistent.")

def profile_from_secrets():
    try:
        keys = ("student_name", "round_1_score", "round_2_score")
        if all(key in st.secrets for key in keys):
            return {
                "name": str(st.secrets["student_name"]),
                "r1": float(st.secrets["round_1_score"]),
                "r2": float(st.secrets["round_2_score"]),
            }
    except Exception:
        pass
    return None

def read_local_profile():
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

profile = profile_from_secrets() or read_local_profile()
with st.sidebar:
    st.header("Student profile")
    if profile:
        name = st.text_input("Name", value=profile.get("name", "Student"))
        r1 = st.number_input("Round 1 score", min_value=-50.0, max_value=100.0, value=float(profile["r1"]), step=1.0)
        r2 = st.number_input("Round 2 score", min_value=-50.0, max_value=100.0, value=float(profile["r2"]), step=1.0)
    else:
        st.info("Enter your own results. No score sheet is needed by this app.")
        name = st.text_input("Name", value="Student")
        r1 = st.number_input("Round 1 score", min_value=-50.0, max_value=100.0, value=0.0, step=1.0)
        r2 = st.number_input("Round 2 score", min_value=-50.0, max_value=100.0, value=0.0, step=1.0)

current_average = (r1 + r2) / 2
x_mine = pd.DataFrame({
    "r1": [r1],
    "r2": [r2],
    "avg12": [current_average],
    "trend": [r2 - r1],
})[bundle["feature_order"]]

future = {}
for target in ("r3", "r4", "r5"):
    model = bundle["regressors"][target]
    raw = float(model.predict(x_mine)[0])
    future[target] = float(np.clip(raw, bundle["score_min"], bundle["score_max"]))
final_average = (r1 + r2 + future["r3"] + future["r4"] + future["r5"]) / 5
direct_average = float(bundle["regressors"]["final_avg"].predict(x_mine)[0])
category = bundle["classifier"].predict(x_mine)[0]
regression_category = "High" if final_average >= 80 else ("Average" if final_average >= 60 else "Low")

st.subheader(f"Results for {name}")
m1, m2, m3 = st.columns(3)
m1.metric("Round 1", f"{r1:g}")
m2.metric("Round 2", f"{r2:g}")
m3.metric("Current average", f"{current_average:.1f}")

st.markdown("### Your ML prediction")
p1, p2, p3, p4, p5 = st.columns(5)
p1.metric("Predicted Round 3", f"{future['r3']:.1f}")
p2.metric("Predicted Round 4", f"{future['r4']:.1f}")
p3.metric("Predicted Round 5", f"{future['r5']:.1f}")
p4.metric("Calculated final average", f"{final_average:.1f}")
p5.metric("Category from predicted average", regression_category)
st.caption(f"Independent classifier prediction: {category}. This model can disagree with the category calculated from the regression-based average.")
st.caption("Your Round 3 prediction is the model's estimate. It is not the society's AI-generated benchmark.")
st.caption(f"Direct final-average model estimate for comparison: {direct_average:.1f}")

with st.expander("Optional society AI benchmark comparison"):
    st.info("Enter the benchmark only if the society has given it to you. This value is displayed for comparison and is never fed into the ML model.")
    has_benchmark = st.checkbox("I have the society benchmark")
    if has_benchmark:
        ai_benchmark = st.number_input("AI benchmark for Round 3", min_value=-50.0, max_value=100.0, value=0.0, step=1.0)
        st.metric("Your model prediction minus benchmark", f"{future['r3'] - ai_benchmark:+.1f}")

st.markdown("### Score trend")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot([1, 2], [r1, r2], marker="o", linewidth=3, color="#2673b8", label="Actual R1/R2")
ax.plot([2, 3, 4, 5], [r2, future["r3"], future["r4"], future["r5"]],
        marker="o", linestyle="--", color="#ed8b24", label="Actual R2 + predicted R3-R5")
ax.axvline(2.5, color="gray", linestyle=":", label="Prediction starts")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("Round")
ax.set_ylabel("Score")
ax.grid(alpha=0.25)
ax.legend()
st.pyplot(fig, clear_figure=True)

st.markdown("### Model comparisons")
st.caption("Evaluation is on held-out synthetic profiles; it is not a guarantee of real-world accuracy.")
st.write("Regression — lower MAE/MSE/RMSE is better; higher R² is generally better.")
st.dataframe(bundle["regression_results"].round(3), width="stretch", hide_index=True)
st.write("Classification — macro precision, recall and F1 give equal weight to each category.")
st.dataframe(bundle["classification_results"].round(3), width="stretch", hide_index=True)
with st.expander("Classification confusion matrices"):
    for model_name, matrix in bundle["confusion_matrices"].items():
        st.write(f"{model_name}: rows are actual categories; columns are predicted categories.")
        st.dataframe(matrix, width="stretch")

st.markdown("### What-if simulator")
st.info("This section uses arithmetic only. It does not call the ML models and does not change the predictions above.")
w1, w2, w3 = st.columns(3)
with w1:
    sim_r3 = st.slider("Possible Round 3 score", -50, 100, 70, step=5)
with w2:
    sim_r4 = st.slider("Possible Round 4 score", -50, 100, 70, step=5)
with w3:
    sim_r5 = st.slider("Possible Round 5 score", -50, 100, 70, step=5)
sim_average = (r1 + r2 + sim_r3 + sim_r4 + sim_r5) / 5
sim_category = "High" if sim_average >= 80 else ("Average" if sim_average >= 60 else "Low")
wres1, wres2 = st.columns(2)
wres1.metric("What-if final average", f"{sim_average:.1f}")
wres2.metric("What-if category", sim_category)

with st.expander("Data, features and limitations"):
    st.write(
        "Training uses the supplied synthetic labelled dataset because only two real round scores are available. "
        "Inputs are R1, R2, their average, and the R2−R1 trend. Future rounds, name and profile ID are not model inputs. "
        "Evaluation holds out entire synthetic source profiles to reduce leakage."
    )
    st.write(
        "Synthetic evaluation does not guarantee real-world accuracy. Your predictions are estimates. "
        "The five-round average assumes equal weighting; confirm the society's formula."
    )
    st.write(
        f"Selected regression models: {bundle['selected_regressor_names']}. "
        f"Selected classifier: {bundle['selected_classifier_name']}."
    )


