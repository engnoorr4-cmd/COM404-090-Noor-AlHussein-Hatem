"""Diabetic Retinopathy Detection website - by Eng. Noor Al-Hussain Hatem."""
import tempfile
from pathlib import Path

import streamlit as st
import tensorflow as tf

from config import CLASS_NAMES, CLASS_NAMES_AR, DISCLAIMER, Config
from src.model import ResNetPreprocess  # noqa: F401  (registers the custom layer)
from src.utils import load_json
from predict import predict_image

OWNER_AR = "المهندس نور الحسين حاتم"
OWNER_EN = "Eng. Noor Al-Hussain Hatem"

# one colour per severity grade: green -> red
GRADE_COLORS = ["#22c55e", "#84cc16", "#f59e0b", "#f97316", "#ef4444"]

st.set_page_config(
    page_title="DR Vision | " + OWNER_EN,
    page_icon="👁️",
    layout="centered",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Cairo:wght@400;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', 'Cairo', sans-serif; }

.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #1e1b4b 0%, transparent 60%),
                radial-gradient(900px 500px at 100% 0%, #0c4a6e 0%, transparent 55%),
                #070b1a;
    color: #e5e7eb;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 820px; }

.hero {
    text-align: center;
    padding: 2.2rem 1.5rem 1.6rem 1.5rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(99,102,241,.25), rgba(14,165,233,.18));
    border: 1px solid rgba(255,255,255,.08);
    box-shadow: 0 20px 60px rgba(0,0,0,.45);
    margin-bottom: 1.4rem;
}
.hero .badge {
    display: inline-block; padding: .3rem .9rem; border-radius: 999px;
    background: rgba(99,102,241,.25); color: #c7d2fe;
    font-size: .78rem; font-weight: 600; letter-spacing: .08em;
    border: 1px solid rgba(165,180,252,.35);
}
.hero h1 {
    margin: .9rem 0 .3rem 0; font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(90deg, #a5b4fc, #38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #94a3b8; margin: 0; font-size: 1rem; }
.owner {
    margin-top: 1.1rem; padding-top: 1rem;
    border-top: 1px solid rgba(255,255,255,.08);
    color: #cbd5e1; font-size: .95rem;
}
.owner b { color: #fff; font-family: 'Cairo', sans-serif; font-size: 1.15rem; }

.card {
    background: rgba(15,23,42,.72);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 20px; padding: 1.4rem 1.5rem;
    box-shadow: 0 12px 40px rgba(0,0,0,.35);
    margin-bottom: 1.1rem;
}
.card h3 { margin: 0 0 .6rem 0; color: #e2e8f0; font-size: 1.05rem; }

.result-grade { font-size: 2rem; font-weight: 800; margin: .2rem 0; }
.result-ar { font-family: 'Cairo', sans-serif; font-size: 1.3rem; color: #cbd5e1; }

.bar-wrap { margin: .55rem 0; }
.bar-label { display: flex; justify-content: space-between;
             font-size: .88rem; color: #cbd5e1; margin-bottom: .2rem; }
.bar-bg { height: 10px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }

.disclaimer {
    background: rgba(245,158,11,.10); border: 1px solid rgba(245,158,11,.35);
    color: #fde68a; border-radius: 16px; padding: .9rem 1.1rem; font-size: .9rem;
}
.footer { text-align: center; color: #64748b; font-size: .82rem; margin: 2rem 0 .5rem 0; }

[data-testid="stFileUploader"] section {
    background: rgba(99,102,241,.08);
    border: 2px dashed rgba(129,140,248,.55);
    border-radius: 18px;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #6366f1, #0ea5e9); color: white; border: 0;
    border-radius: 12px; font-weight: 600;
}
[data-testid="stImage"] img { border-radius: 16px; border: 1px solid rgba(255,255,255,.1); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model_and_config():
    cfg = Config()
    model_path = Path(cfg.models_dir) / "best_model.keras"
    if not model_path.is_file():
        return None, None
    run = load_json(model_path.parent / "run_config.json")
    model = tf.keras.models.load_model(model_path)
    return model, run


st.markdown(
    f"""
    <div class="hero">
        <span class="badge">AI · RETINAL SCREENING</span>
        <h1>DR Vision</h1>
        <p>Diabetic Retinopathy grading from a retinal fundus image</p>
        <div class="owner">Developed by<br><b>{OWNER_AR}</b><br>{OWNER_EN}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

model, run = load_model_and_config()
if model is None:
    st.error("Model not found. Run train.py first.")
    st.stop()

st.markdown('<div class="card"><h3>1. Upload a fundus image</h3></div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Choose an image from your gallery", type=["png", "jpg", "jpeg"], label_visibility="collapsed"
)

if uploaded is not None:
    st.image(uploaded, caption="Uploaded image", use_container_width=True)

    suffix = Path(uploaded.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    with st.spinner("Analysing the image..."):
        result = predict_image(model, tmp_path, run["img_size"], run["ben_graham"])

    color = GRADE_COLORS[result["class_id"]]
    st.markdown(
        f"""
        <div class="card" style="border-left: 6px solid {color};">
            <h3>2. Result</h3>
            <div class="result-grade" style="color:{color};">{result['class_name']}</div>
            <div class="result-ar">{result['class_name_ar']}</div>
            <div style="margin-top:.8rem;color:#94a3b8;">Confidence</div>
            <div style="font-size:1.6rem;font-weight:700;color:#fff;">{result['confidence']:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bars = ""
    for i, (name, p) in enumerate(zip(CLASS_NAMES, result["probabilities"])):
        pct = float(p) * 100
        bars += f"""
        <div class="bar-wrap">
            <div class="bar-label"><span>{name}</span><span>{pct:.1f}%</span></div>
            <div class="bar-bg"><div class="bar-fill"
                 style="width:{pct:.1f}%;background:{GRADE_COLORS[i]};"></div></div>
        </div>"""
    st.markdown(
        f'<div class="card"><h3>3. Probability per grade</h3>{bars}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

st.markdown(
    f'<div class="footer">© {OWNER_EN} · Research / educational use only</div>',
    unsafe_allow_html=True,
)