import streamlit as st
import pandas as pd
import numpy as np
import cv2
import pickle
import tensorflow as tf
import altair as alt
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input


# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Thyroid Detection System",
    page_icon="🏥",
    layout="wide",
)


# =====================================================
# AUTHENTICATION CONFIGURATION
# =====================================================
ADMIN_USERNAME = "hospital_admin"
ADMIN_PASSWORD = "thyroid123"

SESSION_LOGGED_IN_KEY = "logged_in"
SESSION_USERNAME_KEY = "username"


# =====================================================
# THYROID MODELS CONFIGURATION (DL + ML)
# =====================================================
DL_MODEL_PATH = "new_thyroid_resnet50_best.h5"
ML_MODEL_PATH = "ml_model.pkl"
ML_SCALER_PATH = "ml_scaler.pkl"
IMG_SIZE = 224
DL_CLASS_NAMES = ["Benign", "Malignant"]
LAST_CONV = "conv5_block3_out"

# Global model variables (lazy-loaded after login)
dl_model = None
ml_model = None
ml_scaler = None


# =====================================================
# ANN CLASSIFIER (required for unpickling ml_model.pkl)
# =====================================================
class ANNClassifier:
    """
    Wrapper for the ANN model - must be defined here so pickle.load()
    can find it when loading ml_model.pkl (saved by generate_ml_model_ann.py).
    """

    def __init__(self, keras_model, label_encoder):
        self.keras_model = keras_model
        self.label_encoder = label_encoder
        self.classes_ = label_encoder.classes_

    def predict(self, X):
        proba = self.keras_model.predict(X, verbose=0)
        indices = np.argmax(proba, axis=1)
        return self.label_encoder.inverse_transform(indices)

    def predict_proba(self, X):
        return self.keras_model.predict(X, verbose=0)


# =====================================================
# SESSION STATE INITIALIZATION
# =====================================================
def init_session_state() -> None:
    """Ensure all required session_state keys exist."""
    if SESSION_LOGGED_IN_KEY not in st.session_state:
        st.session_state[SESSION_LOGGED_IN_KEY] = False
    if SESSION_USERNAME_KEY not in st.session_state:
        st.session_state[SESSION_USERNAME_KEY] = None


# =====================================================
# GLOBAL STYLING (LOGIN CARD)
# =====================================================
def inject_login_styles() -> None:
    """Inject CSS to center and style the login form as a card."""
    st.markdown(
        """
        <style>
        /* Full-page centering for the login view */
        .block-container {
            max-width: 900px;
            padding-top: 0;
            padding-bottom: 0;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        /* Soft gradient background to separate login from rest of app */
        body {
            background: radial-gradient(circle at top left, #1f2933 0, #020617 45%, #000000 100%);
        }

        /* Larger, spacious login card */
        div[data-testid="stForm"] {
            width: 420px;
            padding: 3rem 2.5rem 2.5rem 2.5rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.98);
            box-shadow: 0 24px 60px rgba(15, 23, 42, 0.35);
            border: 1px solid rgba(148, 163, 184, 0.4);
        }

        .login-title {
            text-align: center;
            margin-bottom: 0.5rem;
            font-weight: 700;
            font-size: 1.6rem;
            letter-spacing: 0.03em;
            color: #0f172a;
        }

        .login-subtitle {
            text-align: center;
            margin-bottom: 2rem;
            font-size: 0.95rem;
            color: #6b7280;
        }

        /* Make text/password inputs larger and easier to read */
        div[data-testid="stTextInput"] label {
            font-weight: 600;
            font-size: 0.9rem;
            color: #111827;
        }

        div[data-testid="stTextInput"] input {
            font-size: 1rem;
            padding: 0.85rem 0.9rem;
            border-radius: 0.75rem;
        }

        /* Primary button full-width and prominent */
        div[data-testid="stForm"] button[kind="primary"] {
            width: 100%;
            margin-top: 1rem;
            padding: 0.9rem 0;
            border-radius: 999px;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# MODEL LOADING HELPERS (CACHED)
# =====================================================
@st.cache_resource
def load_dl_model():
    """Load the deep learning model (cached)."""
    return tf.keras.models.load_model(DL_MODEL_PATH)


@st.cache_resource
def load_ml_model_and_scaler():
    """Load the machine learning model and scaler (cached)."""
    with open(ML_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ML_SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


# =====================================================
# DL / ML PREDICTION UTILITIES
# =====================================================
def gradcam(img_array, model):
    """Generate Grad-CAM heatmap for deep learning model."""
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(LAST_CONV).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)

        if isinstance(preds, (list, tuple)):
            preds = preds[0]

        cls = tf.argmax(preds[0])
        loss = preds[:, cls]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    confidence = float(tf.reduce_max(preds))
    return heatmap.numpy(), int(cls.numpy()), confidence


def predict_dl(image, model):
    """Run deep learning prediction and Grad-CAM visualization."""
    img_array = np.array(image)

    if len(img_array.shape) == 3:
        orig = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    else:
        orig = img_array

    img = cv2.resize(orig, (IMG_SIZE, IMG_SIZE))
    x = preprocess_input(np.expand_dims(img, 0))

    heatmap, cls, conf = gradcam(x, model)
    conf *= 100

    heatmap_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

    return {
        "prediction": DL_CLASS_NAMES[cls],
        "confidence": conf,
        "overlay_image": overlay,
        "original_image": orig,
        "heatmap": heatmap_resized,
    }


def predict_ml(age, sex, tsh, t3, t4, t4u, fti, model, scaler):
    """Run machine learning prediction for blood test parameters."""
    sex_encoded = 0 if sex == "M" else 1

    input_data = pd.DataFrame(
        [[age, sex_encoded, tsh, t3, t4, t4u, fti]],
        columns=["age", "sex", "TSH", "T3", "T4", "T4U", "FTI"],
    )

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]

    confidence = max(prediction_proba) * 100

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": dict(zip(model.classes_, prediction_proba)),
    }


def fuse_predictions(dl_result, ml_result):
    """Combine DL and ML predictions to get final 3-label output."""
    ml_pred = ml_result["prediction"]
    if ml_pred == "negative":
        ml_pred = "normal"

    dl_conf = dl_result["confidence"] / 100
    ml_conf = ml_result["confidence"] / 100

    dl_weight = 0.6
    ml_weight = 0.4

    fused_confidence = (dl_conf * dl_weight + ml_conf * ml_weight) * 100

    final_prediction = ml_pred

    ml_probs = ml_result["probabilities"].copy()
    if "negative" in ml_probs:
        ml_probs["normal"] = ml_probs.pop("negative")

    return {
        "final_prediction": final_prediction,
        "final_confidence": fused_confidence,
        "dl_prediction": dl_result["prediction"],
        "dl_confidence": dl_result["confidence"],
        "ml_prediction": ml_result["prediction"],
        "ml_confidence": ml_result["confidence"],
        "ml_probabilities": ml_probs,
    }


# =====================================================
# LOGIN PAGE
# =====================================================
def show_login_page() -> None:
    """Render the centered login card and handle authentication."""
    inject_login_styles()

    col_left, col_center, col_right = st.columns([1, 3, 1])
    with col_center:
        st.markdown('<div class="login-title">Admin Login</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="login-subtitle">Access to the Thyroid Detection System dashboard</div>',
            unsafe_allow_html=True,
        )

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Enter admin username")
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter admin password",
            )
            submitted = st.form_submit_button("Login")

        if submitted:
            if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
                st.session_state[SESSION_LOGGED_IN_KEY] = True
                st.session_state[SESSION_USERNAME_KEY] = username
                st.success("Login successful. Redirecting to dashboard...")
                st.rerun()
            else:
                st.error("Invalid username or password. Please try again.")


# =====================================================
# MAIN DASHBOARD (THYROID DETECTION SYSTEM)
# =====================================================
def show_dashboard() -> None:
    """Render the main Thyroid Detection System dashboard (DL + ML + fusion)."""
    global dl_model, ml_model, ml_scaler

    # Sidebar account section with Logout button
    with st.sidebar:
        st.header("Account")
        st.write(f"Logged in as: **{st.session_state.get(SESSION_USERNAME_KEY, 'Admin')}**")

        if st.button("Logout", type="primary"):
            st.session_state[SESSION_LOGGED_IN_KEY] = False
            st.session_state[SESSION_USERNAME_KEY] = None
            st.rerun()

        st.markdown("---")
        st.title("Navigation")
        page = st.radio(
            "Choose Analysis Type",
            ["Deep Learning (Image)", "Machine Learning (Blood Test)", "Combined Analysis"],
        )

    # Main dashboard title (as requested)
    st.title("Thyroid Detection System")
    st.markdown("### Combined Deep Learning & Machine Learning Analysis")

    # Load models lazily after login
    try:
        if dl_model is None or ml_model is None or ml_scaler is None:
            dl_model = load_dl_model()
            ml_model, ml_scaler = load_ml_model_and_scaler()
        models_loaded = True
    except Exception as e:
        st.error(f"Error loading models: {e}")
        models_loaded = False

    if not models_loaded:
        return

    # ---------------- DEEP LEARNING PAGE ----------------
    if page == "Deep Learning (Image)":
        st.header("🔬 Deep Learning Analysis (ResNet50 + Grad-CAM)")
        st.markdown("Upload a thyroid ultrasound image for analysis")

        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width=320)

            if st.button("Analyze Image"):
                with st.spinner("Processing image..."):
                    try:
                        dl_result = predict_dl(image, dl_model)

                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Original Image")
                            st.image(dl_result["original_image"], use_container_width=True)
                        with col2:
                            st.subheader("Grad-CAM Visualization")
                            st.image(dl_result["overlay_image"], use_container_width=True)

                        st.success(f"**Prediction:** {dl_result['prediction']}")
                        st.info(f"**Confidence:** {dl_result['confidence']:.2f}%")
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")

    # ---------------- MACHINE LEARNING PAGE ----------------
    elif page == "Machine Learning (Blood Test)":
        st.header("🧪 Machine Learning Analysis (ANN)")
        st.markdown("Enter blood test parameters for analysis")

        with st.expander("📋 Reference Ranges for Blood Test Parameters"):
            reference_data = {
                "Parameter": ["Age", "Sex", "TSH (µIU/mL)", "T3 (ng/dL)", "T4 (µg/dL)", "T4U", "FTI"],
                "Normal Range": ["1-80 years", "M/F", "0.4 - 4.0", "80 - 200", "4.5 - 12.0", "0.5 - 2.0", "4 - 12"],
            }
            ref_df = pd.DataFrame(reference_data)
            st.table(ref_df)

        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=80, value=30)
            sex = st.selectbox("Sex", options=["M", "F"])
            tsh = st.number_input("TSH (µIU/mL)", min_value=0.1, max_value=50.0, value=2.0, step=0.1)
            t3 = st.number_input("T3 (ng/dL)", min_value=50.0, max_value=400.0, value=100.0, step=0.1)
        with col2:
            t4 = st.number_input("T4 (µg/dL)", min_value=2.0, max_value=25.0, value=8.0, step=0.1)
            t4u = st.number_input("T4U", min_value=0.5, max_value=2.5, value=1.0, step=0.1)
            fti = st.number_input("FTI", min_value=2.0, max_value=300.0, value=8.0, step=0.1)

        if st.button("Predict"):
            with st.spinner("Analyzing blood test results..."):
                try:
                    ml_result = predict_ml(age, sex, tsh, t3, t4, t4u, fti, ml_model, ml_scaler)

                    final_pred = ml_result["prediction"]
                    if final_pred == "negative":
                        final_pred = "normal"

                    if final_pred == "hyperthyroid":
                        pred_emoji = "🔴"
                        pred_color = "#d32f2f"
                    elif final_pred == "hypothyroid":
                        pred_emoji = "🟡"
                        pred_color = "#f57c00"
                    else:
                        pred_emoji = "🟢"
                        pred_color = "#388e3c"

                    st.markdown(
                        f"""
                        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin: 20px 0;">
                            <h1 style="color: white; margin-bottom: 10px;">{pred_emoji} FINAL RESULT</h1>
                            <h2 style="color: {pred_color}; font-size: 2em; font-weight: bold; margin: 10px 0;">{final_pred.upper()}</h2>
                            <p style="color: white; font-size: 1.2em; margin-top: 10px;">Confidence: {ml_result['confidence']:.1f}%</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.expander("📊 View Detailed Probabilities", expanded=False):
                        prob_dict = ml_result["probabilities"].copy()
                        if "negative" in prob_dict:
                            prob_dict["normal"] = prob_dict.pop("negative")
                        prob_df = pd.DataFrame([prob_dict])
                        st.dataframe(prob_df, use_container_width=True)
                        st.bar_chart(prob_df.T)

                    # -------------------------------------------------
                    # Input vs normal range comparison chart
                    # -------------------------------------------------
                    st.subheader("📉 Input Values vs Normal Ranges")

                    comparison_df = pd.DataFrame(
                        [
                            {
                                "Parameter": "Age",
                                "Input Value": age,
                                "Normal Low": 1.0,
                                "Normal High": 80.0,
                            },
                            {
                                "Parameter": "TSH (µIU/mL)",
                                "Input Value": tsh,
                                "Normal Low": 0.4,
                                "Normal High": 4.0,
                            },
                            {
                                "Parameter": "T3 (ng/dL)",
                                "Input Value": t3,
                                "Normal Low": 80.0,
                                "Normal High": 200.0,
                            },
                            {
                                "Parameter": "T4 (µg/dL)",
                                "Input Value": t4,
                                "Normal Low": 4.5,
                                "Normal High": 12.0,
                            },
                            {
                                "Parameter": "T4U",
                                "Input Value": t4u,
                                "Normal Low": 0.5,
                                "Normal High": 2.0,
                            },
                            {
                                "Parameter": "FTI",
                                "Input Value": fti,
                                "Normal Low": 4.0,
                                "Normal High": 12.0,
                            },
                        ]
                    )

                    base = alt.Chart(comparison_df).encode(
                        x=alt.X("Parameter:N", sort=None, title="Parameter")
                    )

                    # Normal range as vertical band
                    normal_band = base.mark_bar(
                        size=30,
                        opacity=0.35,
                        color="#93c5fd",
                    ).encode(
                        y=alt.Y("Normal Low:Q", title="Value"),
                        y2="Normal High:Q",
                    )

                    # Patient input as point
                    input_points = base.mark_point(
                        size=120,
                        color="#1d4ed8",
                    ).encode(
                        y="Input Value:Q",
                        tooltip=["Parameter", "Input Value", "Normal Low", "Normal High"],
                    )

                    chart = (normal_band + input_points).properties(
                        height=320
                    )

                    st.altair_chart(chart, use_container_width=True)

                except Exception as e:
                    st.error(f"Error during prediction: {e}")

    # ---------------- COMBINED ANALYSIS PAGE ----------------
    elif page == "Combined Analysis":
        st.header("🔬🧪 Combined Deep Learning & Machine Learning Analysis")
        st.markdown("Get comprehensive analysis using both image and blood test data")

        # Initialize per-analysis session state
        if "dl_result" not in st.session_state:
            st.session_state.dl_result = None
        if "ml_result" not in st.session_state:
            st.session_state.ml_result = None
        if "dl_analyzed" not in st.session_state:
            st.session_state.dl_analyzed = False
        if "ml_analyzed" not in st.session_state:
            st.session_state.ml_analyzed = False
        if "last_uploaded_file" not in st.session_state:
            st.session_state.last_uploaded_file = None
        if "ml_inputs" not in st.session_state:
            st.session_state.ml_inputs = None

        col1, col2 = st.columns(2)

        # Deep learning side
        with col1:
            st.subheader("🔬 Image Analysis")
            uploaded_file = st.file_uploader(
                "Upload Thyroid Image", type=["jpg", "jpeg", "png"], key="dl_upload"
            )

            if uploaded_file is not None:
                if st.session_state.last_uploaded_file != uploaded_file.name:
                    st.session_state.dl_result = None
                    st.session_state.dl_analyzed = False
                    st.session_state.last_uploaded_file = uploaded_file.name

                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", width=320)

                if st.session_state.dl_analyzed and st.session_state.dl_result:
                    st.success(
                        f"✅ DL Prediction: {st.session_state.dl_result['prediction']} "
                        f"({st.session_state.dl_result['confidence']:.2f}%)"
                    )

                if st.button("Analyze Image", key="dl_btn"):
                    with st.spinner("Processing image..."):
                        try:
                            dl_result = predict_dl(image, dl_model)
                            st.session_state.dl_result = dl_result
                            st.session_state.dl_analyzed = True
                            st.success(
                                f"✅ DL Prediction: {dl_result['prediction']} ({dl_result['confidence']:.2f}%)"
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
            else:
                if st.session_state.dl_analyzed:
                    st.session_state.dl_result = None
                    st.session_state.dl_analyzed = False
                    st.session_state.last_uploaded_file = None

        # Machine learning side
        with col2:
            st.subheader("🧪 Blood Test Analysis")
            age = st.number_input(
                "Age (years)", min_value=1, max_value=80, value=30, key="ml_age"
            )
            sex = st.selectbox("Sex", options=["M", "F"], key="ml_sex")
            tsh = st.number_input(
                "TSH (µIU/mL)", min_value=0.1, max_value=50.0, value=2.0, step=0.1, key="ml_tsh"
            )
            t3 = st.number_input(
                "T3 (ng/dL)", min_value=50.0, max_value=400.0, value=100.0, step=0.1, key="ml_t3"
            )
            t4 = st.number_input(
                "T4 (µg/dL)", min_value=2.0, max_value=25.0, value=8.0, step=0.1, key="ml_t4"
            )
            t4u = st.number_input(
                "T4U", min_value=0.5, max_value=2.5, value=1.0, step=0.1, key="ml_t4u"
            )
            fti = st.number_input(
                "FTI", min_value=2.0, max_value=300.0, value=8.0, step=0.1, key="ml_fti"
            )

            if st.session_state.ml_analyzed and st.session_state.ml_result:
                ml_pred_display = st.session_state.ml_result["prediction"]
                if ml_pred_display == "negative":
                    ml_pred_display = "normal"
                st.success(
                    f"✅ ML Prediction: {ml_pred_display.upper()} "
                    f"({st.session_state.ml_result['confidence']:.2f}%)"
                )

            if st.button("Analyze Blood Test", key="ml_btn"):
                with st.spinner("Analyzing blood test..."):
                    try:
                        ml_result = predict_ml(
                            age,
                            sex,
                            tsh,
                            t3,
                            t4,
                            t4u,
                            fti,
                            ml_model,
                            ml_scaler,
                        )
                        st.session_state.ml_result = ml_result
                        st.session_state.ml_analyzed = True
                        st.session_state.ml_inputs = {
                            "age": age,
                            "tsh": tsh,
                            "t3": t3,
                            "t4": t4,
                            "t4u": t4u,
                            "fti": fti,
                        }
                        ml_pred_display = ml_result["prediction"]
                        if ml_pred_display == "negative":
                            ml_pred_display = "normal"
                        st.success(
                            f"✅ ML Prediction: {ml_pred_display.upper()} "
                            f"({ml_result['confidence']:.2f}%)"
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")

        # Combined results
        if st.session_state.dl_analyzed and st.session_state.ml_analyzed:
            st.markdown("---")
            st.header("📊 Final Diagnosis Result")

            fused_result = fuse_predictions(
                st.session_state.dl_result, st.session_state.ml_result
            )

            final_pred = fused_result["final_prediction"].upper()

            if final_pred == "HYPERTHYROID":
                pred_color = "🔴"
                pred_style = "color: #d32f2f; font-size: 2.5em; font-weight: bold;"
            elif final_pred == "HYPOTHYROID":
                pred_color = "🟡"
                pred_style = "color: #f57c00; font-size: 2.5em; font-weight: bold;"
            else:
                pred_color = "🟢"
                pred_style = "color: #388e3c; font-size: 2.5em; font-weight: bold;"

            st.markdown(
                f"""
                <div style="text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin: 20px 0;">
                    <h1 style="color: white; margin-bottom: 10px;">{pred_color} FINAL RESULT</h1>
                    <h2 style="{pred_style} margin: 20px 0;">{final_pred}</h2>
                    <p style="color: white; font-size: 1.2em; margin-top: 10px;">Confidence: {fused_result['final_confidence']:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("📋 Detailed Analysis Breakdown", expanded=False):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("DL Prediction", fused_result["dl_prediction"])
                    st.caption(f"Confidence: {fused_result['dl_confidence']:.2f}%")
                with col_b:
                    ml_pred_display = fused_result["ml_prediction"]
                    if ml_pred_display == "negative":
                        ml_pred_display = "normal"
                    st.metric("ML Prediction", ml_pred_display)
                    st.caption(f"Confidence: {fused_result['ml_confidence']:.2f}%")
                with col_c:
                    st.metric(
                        "Combined Confidence", f"{fused_result['final_confidence']:.2f}%"
                    )

            if st.session_state.dl_result:
                st.subheader("🔬 Image Analysis Visualization")
                col1_img, col2_img = st.columns(2)
                with col1_img:
                    st.image(
                        st.session_state.dl_result["original_image"],
                        caption="Original Image",
                        width=260,
                    )
                with col2_img:
                    st.image(
                        st.session_state.dl_result["overlay_image"],
                        caption="Grad-CAM Overlay",
                        width=260,
                    )

            with st.expander("📊 Probability Distribution", expanded=False):
                prob_df = pd.DataFrame([fused_result["ml_probabilities"]])
                st.dataframe(prob_df, use_container_width=True)
                st.bar_chart(prob_df.T, height=260)

            # Input vs normal range comparison chart (Combined Analysis)
            if st.session_state.ml_inputs is not None:
                st.subheader("📉 Input Values vs Normal Ranges")
                inputs = st.session_state.ml_inputs
                comparison_df = pd.DataFrame(
                    [
                        {
                            "Parameter": "Age",
                            "Input Value": inputs["age"],
                            "Normal Low": 1.0,
                            "Normal High": 80.0,
                        },
                        {
                            "Parameter": "TSH (µIU/mL)",
                            "Input Value": inputs["tsh"],
                            "Normal Low": 0.4,
                            "Normal High": 4.0,
                        },
                        {
                            "Parameter": "T3 (ng/dL)",
                            "Input Value": inputs["t3"],
                            "Normal Low": 80.0,
                            "Normal High": 200.0,
                        },
                        {
                            "Parameter": "T4 (µg/dL)",
                            "Input Value": inputs["t4"],
                            "Normal Low": 4.5,
                            "Normal High": 12.0,
                        },
                        {
                            "Parameter": "T4U",
                            "Input Value": inputs["t4u"],
                            "Normal Low": 0.5,
                            "Normal High": 2.0,
                        },
                        {
                            "Parameter": "FTI",
                            "Input Value": inputs["fti"],
                            "Normal Low": 4.0,
                            "Normal High": 12.0,
                        },
                    ]
                )

                base = alt.Chart(comparison_df).encode(
                    x=alt.X("Parameter:N", sort=None, title="Parameter")
                )

                normal_band = base.mark_bar(
                    size=30,
                    opacity=0.35,
                    color="#93c5fd",
                ).encode(
                    y=alt.Y("Normal Low:Q", title="Value"),
                    y2="Normal High:Q",
                )

                input_points = base.mark_point(
                    size=120,
                    color="#1d4ed8",
                ).encode(
                    y="Input Value:Q",
                    tooltip=["Parameter", "Input Value", "Normal Low", "Normal High"],
                )

                chart = (normal_band + input_points).properties(height=320)
                st.altair_chart(chart, use_container_width=True)

            st.markdown("---")
            st.info(
                "⚠️ **Important:** This result is for research purposes only. "
                "Please consult with a healthcare professional for a comprehensive medical diagnosis."
            )

        elif st.session_state.dl_analyzed or st.session_state.ml_analyzed:
            st.markdown("---")
            st.warning("⚠️ Please complete both analyses to see final diagnosis result.")

            if st.session_state.ml_analyzed and st.session_state.ml_result:
                st.subheader("🧪 Machine Learning Results")
                ml_pred_display = st.session_state.ml_result["prediction"]
                if ml_pred_display == "negative":
                    ml_pred_display = "normal"

                if ml_pred_display == "hyperthyroid":
                    pred_emoji = "🔴"
                elif ml_pred_display == "hypothyroid":
                    pred_emoji = "🟡"
                else:
                    pred_emoji = "🟢"

                st.markdown(f"### {pred_emoji} **Prediction: {ml_pred_display.upper()}**")
                st.info(
                    f"**Confidence:** {st.session_state.ml_result['confidence']:.2f}%"
                )

                with st.expander("📊 View Probabilities"):
                    prob_dict = st.session_state.ml_result["probabilities"].copy()
                    if "negative" in prob_dict:
                        prob_dict["normal"] = prob_dict.pop("negative")
                    prob_df = pd.DataFrame([prob_dict])
                    st.dataframe(prob_df, use_container_width=True)
                    st.bar_chart(prob_df.T, height=260)

                # Show input vs normal ranges even when only ML is done
                if st.session_state.ml_inputs is not None:
                    st.subheader("📉 Input Values vs Normal Ranges")
                    inputs = st.session_state.ml_inputs
                    comparison_df = pd.DataFrame(
                        [
                            {
                                "Parameter": "Age",
                                "Input Value": inputs["age"],
                                "Normal Low": 1.0,
                                "Normal High": 80.0,
                            },
                            {
                                "Parameter": "TSH (µIU/mL)",
                                "Input Value": inputs["tsh"],
                                "Normal Low": 0.4,
                                "Normal High": 4.0,
                            },
                            {
                                "Parameter": "T3 (ng/dL)",
                                "Input Value": inputs["t3"],
                                "Normal Low": 80.0,
                                "Normal High": 200.0,
                            },
                            {
                                "Parameter": "T4 (µg/dL)",
                                "Input Value": inputs["t4"],
                                "Normal Low": 4.5,
                                "Normal High": 12.0,
                            },
                            {
                                "Parameter": "T4U",
                                "Input Value": inputs["t4u"],
                                "Normal Low": 0.5,
                                "Normal High": 2.0,
                            },
                            {
                                "Parameter": "FTI",
                                "Input Value": inputs["fti"],
                                "Normal Low": 4.0,
                                "Normal High": 12.0,
                            },
                        ]
                    )

                    base = alt.Chart(comparison_df).encode(
                        x=alt.X("Parameter:N", sort=None, title="Parameter")
                    )

                    normal_band = base.mark_bar(
                        size=30,
                        opacity=0.35,
                        color="#93c5fd",
                    ).encode(
                        y=alt.Y("Normal Low:Q", title="Value"),
                        y2="Normal High:Q",
                    )

                    input_points = base.mark_point(
                        size=120,
                        color="#1d4ed8",
                    ).encode(
                        y="Input Value:Q",
                        tooltip=["Parameter", "Input Value", "Normal Low", "Normal High"],
                    )

                    chart = (normal_band + input_points).properties(height=320)
                    st.altair_chart(chart, use_container_width=True)

            if st.session_state.dl_analyzed and st.session_state.dl_result:
                st.subheader("🔬 Deep Learning Results")
                st.success(
                    f"**Image Analysis:** {st.session_state.dl_result['prediction']}"
                )
                st.info(
                    f"**Confidence:** {st.session_state.dl_result['confidence']:.2f}%"
                )
                st.caption(
                    "Note: Complete both analyses to get final diagnosis "
                    "(hyperthyroid/hypothyroid/normal)"
                )
        else:
            st.info(
                "👆 Please upload an image and enter blood test values, "
                "then click the analyze buttons to see combined results."
            )

        if st.session_state.dl_analyzed or st.session_state.ml_analyzed:
            st.markdown("---")
            if st.button("🔄 Clear All Results", key="clear_btn"):
                st.session_state.dl_result = None
                st.session_state.ml_result = None
                st.session_state.dl_analyzed = False
                st.session_state.ml_analyzed = False
                st.session_state.last_uploaded_file = None
                st.session_state.ml_inputs = None
                st.rerun()

    # Footer note
    st.markdown("---")
    st.markdown(
        "**Note:** This tool is for research purposes only. "
        "Always consult with healthcare professionals for medical diagnosis."
    )


# =====================================================
# MAIN ENTRY POINT
# =====================================================
def main() -> None:
    """Decide whether to show login or dashboard based on session state."""
    init_session_state()

    if st.session_state[SESSION_LOGGED_IN_KEY]:
        show_dashboard()
    else:
        show_login_page()


if __name__ == "__main__":
    main()
