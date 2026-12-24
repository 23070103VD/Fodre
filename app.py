"""
Fodre — AI Food Recognition & Culinary Assistant (Streamlit Application)
INS3155 Computer Vision Final Project | Dataset: Food-101 (ETH Zurich, ECCV 2014 — All 101 Classes)
Theme: Red (#D62828) · White (#FFFFFF / #FFFDF9) · Yellow (#F7B801)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.models import MODEL_SPECS
from src.predict import FodrePredictor, list_available_models, validate_uploaded_image
from src.storage import FodreStorage
from src.ui_theme import FODRE_CUSTOM_CSS, FODRE_LOGO_SVG, clean_html

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
SPLITS_DIR = DATA_DIR / "splits"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Fodre — AI Food Recognition & Culinary Assistant",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(html: str) -> None:
    st.markdown(clean_html(html), unsafe_allow_html=True)


render_html(FODRE_CUSTOM_CSS)


# ---------------------------------------------------------------------------
# Cached Loaders (keyed by file mtime + size so git pull auto-invalidates cache)
# ---------------------------------------------------------------------------
def _file_sig(path: Path) -> tuple[int, int]:
    if not path.exists():
        return (0, 0)
    st_res = path.stat()
    return (int(st_res.st_mtime_ns), int(st_res.st_size))


@st.cache_data
def _load_food_database_cached(sig: tuple[int, int]) -> Dict:
    _ = sig
    with (DATA_DIR / "food_database.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_food_database() -> Dict:
    return _load_food_database_cached(_file_sig(DATA_DIR / "food_database.json"))


@st.cache_data
def _load_benchmark_results_cached(sig: tuple[int, int]) -> Optional[Dict]:
    _ = sig
    p = OUTPUTS_DIR / "benchmark_results.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_benchmark_results() -> Optional[Dict]:
    return _load_benchmark_results_cached(_file_sig(OUTPUTS_DIR / "benchmark_results.json"))


@st.cache_data
def _load_split_report_cached(sig: tuple[int, int]) -> Optional[Dict]:
    _ = sig
    p = SPLITS_DIR / "split_report.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split_report() -> Optional[Dict]:
    return _load_split_report_cached(_file_sig(SPLITS_DIR / "split_report.json"))


@st.cache_resource
def _load_predictor_cached(model_name: str, sig: tuple[int, int]) -> FodrePredictor:
    _ = sig
    return FodrePredictor(model_name=model_name)


def load_predictor(model_name: str) -> FodrePredictor:
    return _load_predictor_cached(model_name, _file_sig(PROJECT_ROOT / "models" / f"{model_name}_best.pt"))


def get_storage() -> FodreStorage:
    if "fodre_storage" not in st.session_state:
        st.session_state["fodre_storage"] = FodreStorage()
    return st.session_state["fodre_storage"]


# ---------------------------------------------------------------------------
# Dietary Profile Evaluation Helper
# ---------------------------------------------------------------------------
DIETARY_FILTERS = [
    ("vegetarian", "Vegetarian"),
    ("vegan", "Vegan"),
    ("halal_friendly", "Halal-Friendly (Reference)"),
    ("gluten_free", "Gluten-Free"),
    ("dairy_free", "Dairy-Free"),
    ("low_carb", "Low-Carb"),
    ("low_sodium", "Low-Sodium"),
    ("avoid_peanuts", "Peanut-Free"),
    ("avoid_seafood", "Seafood / Fish-Free"),
]

GOAL_PRESETS = {
    "Maintain Weight (2,000 kcal)": {"kcal": 2000, "carb": 250, "protein": 100, "fat": 65, "sodium": 2300},
    "Weight Loss Deficit (1,600 kcal)": {"kcal": 1600, "carb": 160, "protein": 110, "fat": 50, "sodium": 2000},
    "Athletic / Muscle Gain (2,400 kcal)": {"kcal": 2400, "carb": 280, "protein": 160, "fat": 70, "sodium": 2300},
    "Low-Carb Plan (1,800 kcal)": {"kcal": 1800, "carb": 90, "protein": 140, "fat": 95, "sodium": 2100},
}


def check_dietary_conflicts(dish: Dict, active_filters: List[str]) -> List[str]:
    diet = dish["dietary"]
    allergens_joined = " ".join(diet.get("allergens", [])).lower()
    conflicts: List[str] = []

    if "vegetarian" in active_filters and not diet.get("vegetarian", False):
        conflicts.append("Not suitable for <strong>Vegetarian</strong> — standard recipes include meat or fish/seafood.")
    if "vegan" in active_filters and not diet.get("vegan", False):
        conflicts.append("Not suitable for <strong>Vegan</strong> — contains animal-derived ingredients.")
    if "halal_friendly" in active_filters and not diet.get("halal_friendly", False):
        conflicts.append("<strong>Halal Advisory</strong> — classic versions commonly include pork, pork broth, or non-Halal ingredients.")
    if "gluten_free" in active_filters and not diet.get("gluten_free", False):
        conflicts.append("May contain <strong>Gluten</strong> (wheat flour, noodles, bread, pastry, or soy sauce).")
    if "dairy_free" in active_filters and not diet.get("dairy_free", False):
        conflicts.append("May contain <strong>Dairy</strong> (milk, cheese, cream, yogurt, or butter).")
    if "low_carb" in active_filters and not diet.get("low_carb", False):
        conflicts.append(
            f"High carbohydrate content (~{dish['nutrition_per_serving']['carbs_g']} g/serving) — exceeds <strong>Low-Carb</strong> guideline."
        )
    if "low_sodium" in active_filters and not diet.get("low_sodium", False):
        conflicts.append(
            f"High sodium content (~{dish['nutrition_per_serving']['sodium_mg']} mg/serving) — not suitable for <strong>Low-Sodium</strong>."
        )
    if "avoid_peanuts" in active_filters and ("peanut" in allergens_joined or "tree nuts" in allergens_joined):
        conflicts.append("Allergen Warning: classic recipe may contain <strong>Peanuts or Tree Nuts</strong>!")
    if "avoid_seafood" in active_filters and (
        "fish" in allergens_joined
        or "shellfish" in allergens_joined
        or "shrimp" in allergens_joined
        or "anchovy" in allergens_joined
        or "mollusk" in allergens_joined
        or "crab" in allergens_joined
        or "lobster" in allergens_joined
    ):
        conflicts.append("Allergen Warning: classic recipe contains <strong>Fish / Shellfish / Seafood</strong>!")

    return conflicts


def fmt_amount(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
food_db = load_food_database()
dishes_map: Dict[str, Dict] = food_db["classes"]
num_classes = len(dishes_map)
available_models = list_available_models()
benchmark_data = load_benchmark_results()
split_report = load_split_report()
storage = get_storage()

with st.sidebar:
    render_html(
        f"""
        <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.5rem;">
          {FODRE_LOGO_SVG}
          <div>
            <div style="font-size:1.45rem;font-weight:800;color:#D62828;line-height:1.1;">Fodre</div>
            <div style="font-size:0.76rem;color:#6B5E53;font-weight:600;">ETH Zurich Food-101 · {num_classes} Dishes</div>
          </div>
        </div>
        """
    )
    st.divider()

    st.markdown("### AI Inference Settings")
    if available_models:
        default_idx = available_models.index("efficientnet_b0") if "efficientnet_b0" in available_models else 0
        selected_model = st.selectbox(
            "Primary inference model",
            options=available_models,
            index=default_idx,
            format_func=lambda m: MODEL_SPECS[m]["display_name"],
        )
        compare_all_models = st.toggle(
            "Compare all 3 models side-by-side",
            value=False,
            help="Run ResNet-18, EfficientNet-B0, and ResNet-18 + CBAM simultaneously on the same image.",
        )
        enable_gradcam = st.toggle(
            "Show Grad-CAM attention map",
            value=True,
            help="Visualize which regions of the dish drove the model's top prediction.",
        )
        default_conf_pct = 25 if num_classes > 25 else 55
        conf_threshold = st.slider(
            "Confidence warning threshold (%)",
            min_value=10,
            max_value=85,
            value=default_conf_pct,
            step=5,
            help=f"If top-1 confidence falls below this threshold, Fodre flags the image as uncertain / outside the {num_classes} supported classes.",
        ) / 100.0
    else:
        selected_model = None
        compare_all_models = False
        enable_gradcam = False
        conf_threshold = 0.35
        st.error("No trained model checkpoints found in `models/`. Run `python src/train.py` first.")

    st.divider()
    st.markdown("### Dietary & Allergen Profile")
    selected_diet_labels = st.multiselect(
        "Active dietary filters",
        options=[lbl for _, lbl in DIETARY_FILTERS],
        default=[],
        placeholder="e.g., Vegetarian, Gluten-Free, Peanut-Free...",
    )
    label_to_key = {lbl: key for key, lbl in DIETARY_FILTERS}
    active_diet_keys = [label_to_key[lbl] for lbl in selected_diet_labels]

    st.markdown("### Daily Nutrition Goal")
    goal_choice = st.selectbox("Target preset", options=list(GOAL_PRESETS.keys()), index=0)
    daily_goal = GOAL_PRESETS[goal_choice]

    today_totals = storage.get_daily_totals()
    kcal_pct = min(today_totals["calories"] / max(daily_goal["kcal"], 1), 1.0)
    render_html(
        f"""
        <div class="fodre-card-gold" style="padding:0.75rem 0.9rem;margin-top:0.5rem;">
          <div style="font-size:0.76rem;font-weight:700;color:#8A5A00;">TODAY ({date.today().strftime('%b %d, %Y')})</div>
          <div style="font-size:1.25rem;font-weight:800;color:#D62828;margin:0.15rem 0;">
            {today_totals['calories']:.0f} / {daily_goal['kcal']} kcal
          </div>
          <div style="font-size:0.76rem;color:#5E4E42;">
            {today_totals['meals_count']} meals logged · Protein {today_totals['protein_g']:.0f}g · Carbs {today_totals['carbs_g']:.0f}g
          </div>
        </div>
        """
    )
    st.progress(kcal_pct)


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
model_count_badge = f"{len(available_models)}/3 Models Ready"
best_acc_badge = "ETH Zurich Food-101"
if benchmark_data and benchmark_data.get("models"):
    top_m = max(benchmark_data["models"].values(), key=lambda x: x["test_acc"])
    best_acc_badge = f"Top-1: {top_m['test_acc']*100:.1f}% · Top-3: {top_m['top3_acc']*100:.1f}% ({top_m['short_name']})"

render_html(
    f"""
    <div class="fodre-hero">
      <div class="fodre-hero-left">
        {FODRE_LOGO_SVG}
        <div>
          <div class="fodre-brand-title">Fodre</div>
          <div class="fodre-brand-sub">
            AI Food Recognition · Smart Recipe Assistant, Nutrition Tracker &amp; Dietary Filter
          </div>
        </div>
      </div>
      <div class="fodre-hero-badges">
        <span class="fodre-pill-yellow">ETH Zurich Food-101 · All {num_classes} Classes</span>
        <span class="fodre-pill-white">{model_count_badge}</span>
        <span class="fodre-pill-white">{best_acc_badge}</span>
      </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_nutrition, tab_library, tab_benchmark, tab_history = st.tabs(
    [
        "AI Food Scanner",
        "Nutrition Log",
        f"Recipe Library ({num_classes})",
        "Model Benchmark",
        "History & About",
    ]
)


# ===========================================================================
# TAB 1: LIVE AI SCANNER + RECIPE + NUTRITION + DIETARY FILTER
# ===========================================================================
with tab_scan:
    render_html(
        f'<div class="fodre-mode-live">● LIVE INFERENCE — Real-time {num_classes}-class recognition from trained PyTorch checkpoints</div>'
    )

    if not available_models or selected_model is None:
        st.warning("No model checkpoints found in `models/`. Run `python src/train.py` to train the models.")
    else:
        col_input, col_result = st.columns([1.0, 1.25], gap="large")

        uploaded_pil: Optional[Image.Image] = None
        source_name = ""

        with col_input:
            with st.container(border=True):
                st.markdown("#### 1. Scan or Upload Food Image")
                input_mode = st.radio(
                    "Image source",
                    options=["Live Camera Scan", "Upload Image", f"ETH Zurich Test Samples ({num_classes})"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

                if input_mode == "Live Camera Scan":
                    st.caption(
                        "Works on both **Laptop Webcam** and **Smartphone Camera** (on mobile, tap the flip icon for the rear camera). "
                        "Hold a dish in front of the camera and tap **Take Photo** to instantly see its dish info, calories, allergens, and recipe."
                    )
                    cam_file = st.camera_input(
                        "Point camera at food and tap Take Photo",
                        key="fodre_live_camera",
                        help="Uses HTTPS browser camera access on desktop and mobile. Captured photos are processed in-memory only.",
                    )
                    if cam_file is not None:
                        cam_bytes = cam_file.getvalue()
                        cam_hash = hashlib.md5(cam_bytes).hexdigest()[:8]
                        img_ok, err_msg = validate_uploaded_image(io.BytesIO(cam_bytes))
                        if err_msg:
                            st.error(err_msg)
                        else:
                            uploaded_pil = img_ok
                            source_name = f"Live Camera ({cam_hash})"
                    else:
                        st.info(
                            "Allow camera access above, point at any dish (or food photo), and tap **Take Photo** — "
                            f"**Fodre** will instantly recognize it across all **{num_classes} Food-101 dishes**!"
                        )
                elif input_mode == "Upload Image":
                    up_file = st.file_uploader(
                        "Drag & drop or browse any food photo (JPG, PNG, WEBP)",
                        type=["jpg", "jpeg", "png", "webp"],
                        help=f"Supports all {num_classes} official ETH Zurich Food-101 dishes (e.g., pizza, pho, ramen, sushi, steak, bibimbap, dumplings, tiramisu, waffles, tacos...).",
                    )
                    if up_file is not None:
                        up_bytes = up_file.getvalue()
                        up_hash = hashlib.md5(up_bytes).hexdigest()[:8]
                        img_ok, err_msg = validate_uploaded_image(io.BytesIO(up_bytes))
                        if err_msg:
                            st.error(err_msg)
                        else:
                            uploaded_pil = img_ok
                            source_name = f"{up_file.name} ({up_hash})"
                    else:
                        st.info(
                            f"Upload a photo from your device to classify across all **{num_classes} ETH Zurich Food-101 dishes**, "
                            "or switch to **Live Camera Scan** / **ETH Zurich Test Samples** above."
                        )
                else:
                    sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))
                    if not sample_files:
                        st.info("No sample images found in `data/samples/`. Run `python src/dataset.py`.")
                    else:
                        sample_labels = [p.stem for p in sample_files]
                        chosen_sample = st.selectbox(
                            f"Search or pick from {len(sample_labels)} held-out ETH Zurich Food-101 samples",
                            options=sample_labels,
                            index=sample_labels.index("pho") if "pho" in sample_labels else 0,
                            format_func=lambda k: f"{dishes_map[k]['name']} — {dishes_map[k]['cuisine']}"
                            if k in dishes_map
                            else k,
                        )
                        sample_path = SAMPLES_DIR / f"{chosen_sample}.jpg"
                        img_ok, err_msg = validate_uploaded_image(sample_path)
                        if err_msg:
                            st.error(err_msg)
                        else:
                            uploaded_pil = img_ok
                            source_name = f"ETHZ Test Sample: {chosen_sample}"

                if uploaded_pil is not None:
                    if input_mode != "Live Camera Scan":
                        st.image(uploaded_pil, caption=f"Input Image · {source_name}", use_container_width=True)
                    run_btn = st.button("Re-Analyze Dish with AI", type="primary", use_container_width=True)
                else:
                    run_btn = False

        # Auto-run on sample switch or new upload
        auto_key = f"{source_name}|{selected_model}|{compare_all_models}|{enable_gradcam}|{conf_threshold}"
        should_infer = uploaded_pil is not None and (
            run_btn or st.session_state.get("last_infer_key") != auto_key
        )

        if should_infer and uploaded_pil is not None:
            with st.spinner("Fodre AI is analyzing visual features..."):
                primary_pred = load_predictor(selected_model).predict(
                    uploaded_pil,
                    top_k=5 if num_classes > 25 else 3,
                    confidence_threshold=conf_threshold,
                    with_gradcam=enable_gradcam,
                )
                comparison_preds = {}
                if compare_all_models:
                    for m_name in available_models:
                        if m_name == selected_model:
                            comparison_preds[m_name] = primary_pred
                        else:
                            comparison_preds[m_name] = load_predictor(m_name).predict(
                                uploaded_pil,
                                top_k=3,
                                confidence_threshold=conf_threshold,
                                with_gradcam=False,
                            )

                st.session_state["last_infer_key"] = auto_key
                st.session_state["last_primary_pred"] = primary_pred
                st.session_state["last_comparison_preds"] = comparison_preds
                st.session_state["confirmed_dish_label"] = primary_pred["top1_label"]

                storage.add_scan(
                    source_name=source_name,
                    model_name=selected_model,
                    predicted_label=primary_pred["top1_label"],
                    confidence=primary_pred["top1_confidence"],
                    latency_ms=primary_pred["latency_ms"],
                    is_uncertain=primary_pred["is_uncertain"],
                )

        pred = st.session_state.get("last_primary_pred")
        comp_preds = st.session_state.get("last_comparison_preds", {})

        with col_result:
            if pred is not None and uploaded_pil is not None:
                with st.container(border=True):
                    top_k_shown = len(pred["top_predictions"])
                    st.markdown(f"#### 2. Instant Scan Results — {pred['short_name']}")

                    # Instant Red-Gold Food Info HUD Card (immediately visible after camera snap on laptop & mobile)
                    top1_lbl = pred["top1_label"]
                    if top1_lbl in dishes_map:
                        hud_dish = dishes_map[top1_lbl]
                        hud_nut = hud_dish["nutrition_per_serving"]
                        hud_allergens = ", ".join(hud_dish["dietary"].get("allergens", [])) or "None listed"
                        hud_conflicts = check_dietary_conflicts(hud_dish, active_diet_keys)
                        diet_badge = (
                            f'<span class="fodre-pill-yellow">⚠ {len(hud_conflicts)} Dietary Alert(s)</span>'
                            if hud_conflicts
                            else '<span class="fodre-pill-yellow">★ Top-1 Match</span>'
                        )
                        render_html(
                            f"""
                            <div class="fodre-scan-hud">
                              <div class="fodre-scan-hud-top">
                                <div>
                                  <div class="fodre-scan-hud-title">{hud_dish['name']}</div>
                                  <div class="fodre-scan-hud-meta">{hud_dish['cuisine']} · {hud_dish['category']} · {hud_dish['default_serving_label']}</div>
                                </div>
                                {diet_badge}
                              </div>
                              <div class="fodre-scan-hud-macros">
                                <div class="fodre-hud-stat"><div class="fodre-hud-stat-val">{hud_nut['calories_kcal']}</div><div class="fodre-hud-stat-lbl">kcal</div></div>
                                <div class="fodre-hud-stat"><div class="fodre-hud-stat-val">{hud_nut['carbs_g']}g</div><div class="fodre-hud-stat-lbl">Carbs</div></div>
                                <div class="fodre-hud-stat"><div class="fodre-hud-stat-val">{hud_nut['protein_g']}g</div><div class="fodre-hud-stat-lbl">Protein</div></div>
                                <div class="fodre-hud-stat"><div class="fodre-hud-stat-val">{hud_nut['fat_g']}g</div><div class="fodre-hud-stat-lbl">Fat</div></div>
                              </div>
                              <div class="fodre-scan-hud-meta" style="margin-top:0.55rem;">
                                <strong>Allergens / Notes:</strong> {hud_allergens}
                              </div>
                            </div>
                            """
                        )

                    if pred["is_uncertain"]:
                        render_html(
                            f"""
                            <div class="fodre-alert-warn">
                              <strong>Low Confidence / Possible Out-of-Scope Image:</strong>
                              Top-1 confidence is <strong>{pred['top1_confidence']*100:.1f}%</strong>
                              (threshold {pred['confidence_threshold']*100:.0f}%, normalized entropy {pred['normalized_entropy']:.2f}).
                              This photo may be visually ambiguous or outside the {num_classes} trained Food-101 classes — please confirm the right dish below.
                            </div>
                            """
                        )

                    for item in pred["top_predictions"]:
                        lbl = item["label"]
                        conf = item["confidence"] * 100.0
                        d_info = dishes_map.get(lbl, {"name": lbl.replace("_", " ").title(), "cuisine": ""})
                        fill_cls = "fodre-bar-fill-top1" if item["rank"] == 1 else "fodre-bar-fill-other"
                        medal = "★ Top 1" if item["rank"] == 1 else f"#{item['rank']}"
                        cuisine_sub = (
                            f" <span style='color:#6B5E53;font-weight:500;'>({d_info['cuisine']})</span>"
                            if d_info.get("cuisine")
                            else ""
                        )
                        render_html(
                            f"""
                            <div class="fodre-pred-row">
                              <div class="fodre-pred-head">
                                <span class="fodre-pred-name">{medal} · {d_info['name']}{cuisine_sub}</span>
                                <span class="fodre-pred-score">{conf:.1f}%</span>
                              </div>
                              <div class="fodre-bar-track">
                                <div class="{fill_cls}" style="width:{min(max(conf, 2.0), 100.0):.1f}%;"></div>
                              </div>
                            </div>
                            """
                        )

                    render_html(
                        f"""
                        <div style="margin:0.5rem 0 0.75rem 0;">
                          <span class="fodre-tag fodre-tag-yellow">Latency: {pred['latency_ms']:.1f} ms</span>
                          <span class="fodre-tag fodre-tag-red">Device: {pred['device']}</span>
                          <span class="fodre-tag fodre-tag-green">Entropy: {pred['normalized_entropy']:.2f}</span>
                        </div>
                        """
                    )

                    top_labels = [p["label"] for p in pred["top_predictions"]]
                    current_confirmed = st.session_state.get("confirmed_dish_label", top_labels[0])
                    if current_confirmed not in top_labels:
                        current_confirmed = top_labels[0]

                    confirmed_label = st.radio(
                        "Confirm dish to unlock Recipe, Nutrition & Dietary Info:",
                        options=top_labels,
                        index=top_labels.index(current_confirmed),
                        horizontal=True,
                        format_func=lambda k: dishes_map[k]["name"] if k in dishes_map else k.replace("_", " ").title(),
                    )
                    st.session_state["confirmed_dish_label"] = confirmed_label

                    if enable_gradcam and pred.get("gradcam_image") is not None:
                        with st.expander("Grad-CAM Visual Explanation (Where is the AI looking?)", expanded=True):
                            g1, g2 = st.columns(2)
                            with g1:
                                st.image(uploaded_pil, caption="Original Image", use_container_width=True)
                            with g2:
                                st.image(
                                    pred["gradcam_image"],
                                    caption=f"Grad-CAM ({pred['short_name']}) — Red/Yellow = highest attention",
                                    use_container_width=True,
                                )
            elif uploaded_pil is None:
                with st.container(border=True):
                    st.markdown("#### 2. Ready to Scan 101 Global Dishes")
                    st.markdown(
                        """
                        Use **Live Camera Scan** (laptop webcam or smartphone camera) or **Upload Image** on the left, and **Fodre** will instantly show:
                        - **Instant Dish Info Card** (name, cuisine, calories, macros & allergen alerts)
                        - **Top-5 AI Recognition** with confidence bars & out-of-distribution alerts
                        - **Grad-CAM Attention Heatmap** explaining which visual regions drove the prediction
                        - **Scalable Step-by-Step Recipe** with ingredient quantities and chef tips
                        - **Reference Nutrition Breakdown** & one-click daily meal diary logging
                        """
                    )

        # Live Side-by-Side 3-Model Comparison Card
        if compare_all_models and len(comp_preds) > 1 and uploaded_pil is not None:
            with st.container(border=True):
                st.markdown("#### Live Side-by-Side Comparison Across All 3 Models")
                mc_cols = st.columns(len(comp_preds))
                for col, (m_name, m_res) in zip(mc_cols, comp_preds.items()):
                    top1 = m_res["top_predictions"][0]
                    d_name = dishes_map[top1["label"]]["name"] if top1["label"] in dishes_map else top1["label"]
                    with col:
                        render_html(
                            f"""
                            <div class="fodre-card-gold" style="margin-bottom:0;">
                              <div style="font-size:0.78rem;font-weight:700;color:#8A5A00;">{MODEL_SPECS[m_name]['role']}</div>
                              <div style="font-size:1.02rem;font-weight:800;color:#D62828;margin:0.15rem 0;">{MODEL_SPECS[m_name]['short_name']}</div>
                              <div style="font-size:0.95rem;font-weight:700;color:#1F1A17;">Prediction: {d_name}</div>
                              <div style="font-size:0.84rem;color:#5E4E42;margin-top:0.25rem;">
                                Confidence: <strong>{top1['confidence']*100:.1f}%</strong><br/>
                                Latency: <strong>{m_res['latency_ms']:.1f} ms</strong>
                              </div>
                            </div>
                            """
                        )

        # -------------------------------------------------------------------
        # POST-RECOGNITION ACTION HUB
        # -------------------------------------------------------------------
        active_label = st.session_state.get("confirmed_dish_label")
        if active_label and active_label in dishes_map and uploaded_pil is not None:
            dish = dishes_map[active_label]
            nut = dish["nutrition_per_serving"]
            diet = dish["dietary"]

            st.markdown("---")
            st.markdown(f"### Culinary Intelligence & Action Hub: **{dish['name']}**")

            conflicts = check_dietary_conflicts(dish, active_diet_keys)
            if active_diet_keys:
                if conflicts:
                    bullets = "".join(f"<li>{c}</li>" for c in conflicts)
                    render_html(
                        f"""
                        <div class="fodre-alert-warn">
                          <strong>Dietary &amp; Allergen Conflict Warning (Based on Your Profile):</strong>
                          <ul style="margin:0.35rem 0 0 1.2rem;">{bullets}</ul>
                        </div>
                        """
                    )
                else:
                    render_html(
                        """
                        <div class="fodre-alert-ok">
                          <strong>Reference Match:</strong> No obvious conflicts found against your selected dietary profile.
                          Please still verify exact ingredients and preparation with the kitchen or restaurant.
                        </div>
                        """
                    )

            allergen_html = "".join(
                f'<span class="fodre-tag fodre-tag-red">Allergen / Note: {a}</span>'
                for a in diet.get("allergens", [])
            )
            positive_tags = []
            if diet.get("vegan"):
                positive_tags.append("Vegan")
            elif diet.get("vegetarian"):
                positive_tags.append("Vegetarian")
            if diet.get("gluten_free"):
                positive_tags.append("Gluten-Free (Ref)")
            if diet.get("dairy_free"):
                positive_tags.append("Dairy-Free")
            if diet.get("low_carb"):
                positive_tags.append("Low-Carb")
            if diet.get("low_sodium"):
                positive_tags.append("Low-Sodium")
            pos_html = "".join(f'<span class="fodre-tag fodre-tag-green">{t}</span>' for t in positive_tags)

            render_html(
                f"""
                <div class="fodre-card" style="padding:0.9rem 1.15rem;">
                  <div style="font-size:0.94rem;color:#3E332B;margin-bottom:0.45rem;">
                    <strong>{dish['cuisine']}</strong> · {dish['category']} — {dish['short_desc']}
                  </div>
                  <div>{pos_html}{allergen_html}</div>
                </div>
                """
            )

            sub_recipe, sub_nut, sub_cafe = st.tabs(
                [
                    "Recipe & Step-by-Step Guide",
                    "Nutrition Estimate & Daily Log",
                    "Smart Cafeteria Checkout Demo",
                ]
            )

            with sub_recipe:
                r_left, r_right = st.columns([0.95, 1.35], gap="large")
                with r_left:
                    with st.container(border=True):
                        servings_recipe = st.slider(
                            "Scale servings (auto-adjusts ingredient quantities)",
                            min_value=1,
                            max_value=6,
                            value=2,
                            step=1,
                            key=f"recipe_serv_{active_label}",
                        )
                        render_html(
                            f"""
                            <div class="fodre-kpi-grid">
                              <div class="fodre-kpi-box">
                                <div class="fodre-kpi-val">{dish['prep_time_min']}m</div>
                                <div class="fodre-kpi-lbl">Prep Time</div>
                              </div>
                              <div class="fodre-kpi-box">
                                <div class="fodre-kpi-val">{dish['cook_time_min']}m</div>
                                <div class="fodre-kpi-lbl">Cook Time</div>
                              </div>
                              <div class="fodre-kpi-box">
                                <div class="fodre-kpi-val">{dish['difficulty']}</div>
                                <div class="fodre-kpi-lbl">Difficulty</div>
                              </div>
                            </div>
                            """
                        )
                        st.markdown(f"##### Ingredients for **{servings_recipe} servings**")
                        for ing in dish["ingredients"]:
                            scaled = fmt_amount(ing["amount"] * servings_recipe)
                            st.markdown(f"- **{ing['name']}**: `{scaled} {ing['unit']}`")

                with r_right:
                    with st.container(border=True):
                        st.markdown("##### Cooking Instructions")
                        for idx_step, step_text in enumerate(dish["steps"], start=1):
                            render_html(
                                f"""
                                <div class="fodre-step">
                                  <div class="fodre-step-num">{idx_step}</div>
                                  <div style="font-size:0.93rem;line-height:1.5;">{step_text}</div>
                                </div>
                                """
                            )
                        render_html(
                            f"""
                            <div class="fodre-card-gold" style="margin-top:0.75rem;margin-bottom:0;">
                              <strong>Fodre Chef Tip:</strong> {dish['tips']}
                            </div>
                            """
                        )

            with sub_nut:
                n_left, n_right = st.columns([1.2, 1.0], gap="large")
                with n_left:
                    with st.container(border=True):
                        portion_mult = st.slider(
                            f"Portion multiplier (1.0 = {dish['default_serving_label']})",
                            min_value=0.5,
                            max_value=2.5,
                            value=1.0,
                            step=0.25,
                            key=f"nut_mult_{active_label}",
                        )
                        est_kcal = nut["calories_kcal"] * portion_mult
                        est_carb = nut["carbs_g"] * portion_mult
                        est_pro = nut["protein_g"] * portion_mult
                        est_fat = nut["fat_g"] * portion_mult
                        est_sug = nut["sugar_g"] * portion_mult
                        est_sod = nut["sodium_mg"] * portion_mult
                        est_fib = nut["fiber_g"] * portion_mult

                        render_html(
                            f"""
                            <div class="fodre-kpi-grid">
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_kcal:.0f}</div><div class="fodre-kpi-lbl">Calories (kcal)</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_carb:.1f}g</div><div class="fodre-kpi-lbl">Carbs</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_pro:.1f}g</div><div class="fodre-kpi-lbl">Protein</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_fat:.1f}g</div><div class="fodre-kpi-lbl">Total Fat</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_sug:.1f}g</div><div class="fodre-kpi-lbl">Sugar</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_sod:.0f}mg</div><div class="fodre-kpi-lbl">Sodium</div></div>
                            </div>
                            """
                        )

                        m_col1, m_col2 = st.columns([1.0, 1.2])
                        with m_col1:
                            meal_slot = st.selectbox(
                                "Meal slot",
                                ["Breakfast", "Lunch", "Dinner", "Snack"],
                                key=f"meal_slot_{active_label}",
                            )
                        with m_col2:
                            render_html("<div style='height:1.75rem;'></div>")
                            if st.button(
                                "Log to Today's Nutrition Diary",
                                type="primary",
                                use_container_width=True,
                                key=f"log_meal_{active_label}",
                            ):
                                storage.add_meal_log(
                                    meal_type=meal_slot,
                                    food_label=active_label,
                                    food_name_vi=dish["name"],
                                    servings=portion_mult,
                                    nutrition_per_serving=nut,
                                )
                                st.success(
                                    f"Logged {portion_mult}x {dish['name']} (~{est_kcal:.0f} kcal) to {meal_slot}!"
                                )
                                st.rerun()

                        render_html(
                            f"""
                            <div class="fodre-disclaimer">
                              <strong>Safety &amp; Technical Disclaimer:</strong>
                              {food_db['metadata']['nutrition_disclaimer']} {food_db['metadata']['dietary_disclaimer']}
                            </div>
                            """
                        )

                with n_right:
                    with st.container(border=True):
                        st.markdown("##### Macronutrient Breakdown")
                        macro_df = pd.DataFrame(
                            {
                                "Macronutrient": ["Carbs", "Protein", "Fat", "Fiber"],
                                "Grams": [est_carb, est_pro, est_fat, est_fib],
                            }
                        )
                        fig_macro = px.pie(
                            macro_df,
                            names="Macronutrient",
                            values="Grams",
                            hole=0.52,
                            color_discrete_sequence=["#F7B801", "#D62828", "#8C2F1B", "#2E8540"],
                        )
                        fig_macro.update_layout(
                            margin=dict(t=15, b=45, l=10, r=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
                            height=290,
                        )
                        st.plotly_chart(fig_macro, use_container_width=True)
                        st.caption(f"Dietary note: {diet['diet_notes']}")

            with sub_cafe:
                with st.container(border=True):
                    st.markdown("##### Smart Cafeteria Automated Checkout (Single-Dish Demo)")
                    c1, c2 = st.columns([1.2, 1.0])
                    with c1:
                        qty = st.number_input("Portions on tray", min_value=1, max_value=10, value=1, step=1)
                        unit_price = dish["cafeteria_price_usd"]
                        total_usd = unit_price * qty
                        render_html(
                            f"""
                            <table style="width:100%;border-collapse:collapse;font-size:0.93rem;">
                              <tr style="border-bottom:1.5px solid #F1DFC4;">
                                <th style="text-align:left;padding:0.5rem 0;">Detected Item</th>
                                <th style="text-align:right;padding:0.5rem 0;">Unit Price</th>
                                <th style="text-align:right;padding:0.5rem 0;">Qty</th>
                                <th style="text-align:right;padding:0.5rem 0;">Subtotal</th>
                              </tr>
                              <tr>
                                <td style="padding:0.65rem 0;"><strong>{dish['name']}</strong></td>
                                <td style="text-align:right;">${unit_price:.2f}</td>
                                <td style="text-align:right;">{qty}</td>
                                <td style="text-align:right;color:#D62828;font-weight:800;">${total_usd:.2f}</td>
                              </tr>
                            </table>
                            """
                        )
                        st.caption(
                            "Scope note: This demo classifies one dish per photo based on Food-101; multi-item cafeteria trays require object detection or segmentation."
                        )
                    with c2:
                        render_html(
                            f"""
                            <div class="fodre-card-gold" style="text-align:center;">
                              <div style="font-size:0.8rem;font-weight:700;color:#8A5A00;">CAFETERIA CHECKOUT TOTAL</div>
                              <div style="font-size:1.85rem;font-weight:800;color:#D62828;margin:0.25rem 0;">${total_usd:.2f}</div>
                              <div style="font-size:0.8rem;color:#5E4E42;">
                                Order Ref: <code>FODRE-{active_label.upper()[:5]}-{qty:02d}</code><br/>
                                Inference Speed: <strong>{pred['latency_ms']:.1f} ms</strong>
                              </div>
                            </div>
                            """
                        )


# ===========================================================================
# TAB 2: DAILY NUTRITION & MEAL TRACKER
# ===========================================================================
with tab_nutrition:
    st.markdown("#### Daily Nutrition Diary & Portion Tracker")
    chosen_date = st.date_input("Select date", value=date.today())
    date_str = chosen_date.isoformat()
    logs = storage.get_meal_logs(date_str)
    totals = storage.get_daily_totals(date_str)

    render_html(
        f"""
        <div class="fodre-kpi-grid">
          <div class="fodre-kpi-box">
            <div class="fodre-kpi-val">{totals['calories']:.0f} / {daily_goal['kcal']}</div>
            <div class="fodre-kpi-lbl">Calories (kcal)</div>
          </div>
          <div class="fodre-kpi-box">
            <div class="fodre-kpi-val">{totals['carbs_g']:.1f} / {daily_goal['carb']}g</div>
            <div class="fodre-kpi-lbl">Carbs</div>
          </div>
          <div class="fodre-kpi-box">
            <div class="fodre-kpi-val">{totals['protein_g']:.1f} / {daily_goal['protein']}g</div>
            <div class="fodre-kpi-lbl">Protein</div>
          </div>
          <div class="fodre-kpi-box">
            <div class="fodre-kpi-val">{totals['fat_g']:.1f} / {daily_goal['fat']}g</div>
            <div class="fodre-kpi-lbl">Fat</div>
          </div>
          <div class="fodre-kpi-box">
            <div class="fodre-kpi-val">{totals['sodium_mg']:.0f} / {daily_goal['sodium']}mg</div>
            <div class="fodre-kpi-lbl">Sodium</div>
          </div>
        </div>
        """
    )

    if totals["calories"] > daily_goal["kcal"]:
        st.warning(
            f"Estimated total calories ({totals['calories']:.0f} kcal) exceeded your daily target ({daily_goal['kcal']} kcal)."
        )
    if totals["sodium_mg"] > daily_goal["sodium"]:
        st.warning(
            f"Estimated sodium intake ({totals['sodium_mg']:.0f} mg) exceeded the daily reference limit ({daily_goal['sodium']} mg)."
        )

    if not logs:
        st.info(
            "No meals logged for this date yet. Scan a dish in the **AI Food Scanner** tab and click **Log to Today's Nutrition Diary**."
        )
    else:
        n1, n2 = st.columns([1.3, 1.0], gap="large")
        with n1:
            with st.container(border=True):
                st.markdown("##### Logged Meals")
                for row in logs:
                    rc1, rc2 = st.columns([4.5, 1.0])
                    with rc1:
                        st.markdown(
                            f"**{row['logged_at']} · {row['meal_type']}** — {row['food_name_vi']} "
                            f"(`{row['servings']}x`) · **{row['calories']:.0f} kcal** "
                            f"(C: {row['carbs_g']}g | P: {row['protein_g']}g | F: {row['fat_g']}g)"
                        )
                    with rc2:
                        if st.button("Remove", key=f"del_meal_{row['id']}", use_container_width=True):
                            storage.delete_meal_log(row["id"])
                            st.rerun()

        with n2:
            with st.container(border=True):
                st.markdown("##### Progress vs. Daily Goal (%)")
                prog_df = pd.DataFrame(
                    {
                        "Metric": ["Calories", "Carbs", "Protein", "Fat", "Sodium"],
                        "Completion (%)": [
                            round(totals["calories"] / max(daily_goal["kcal"], 1) * 100, 1),
                            round(totals["carbs_g"] / max(daily_goal["carb"], 1) * 100, 1),
                            round(totals["protein_g"] / max(daily_goal["protein"], 1) * 100, 1),
                            round(totals["fat_g"] / max(daily_goal["fat"], 1) * 100, 1),
                            round(totals["sodium_mg"] / max(daily_goal["sodium"], 1) * 100, 1),
                        ],
                    }
                )
                fig_prog = px.bar(
                    prog_df,
                    x="Metric",
                    y="Completion (%)",
                    text="Completion (%)",
                    color="Completion (%)",
                    color_continuous_scale=["#F7B801", "#E67E22", "#D62828"],
                )
                fig_prog.add_hline(y=100, line_dash="dash", line_color="#9E1B1B")
                fig_prog.update_layout(
                    height=300,
                    margin=dict(t=25, b=25, l=15, r=15),
                    coloraxis_showscale=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_prog, use_container_width=True)


# ===========================================================================
# TAB 3: CULINARY & RECIPE LIBRARY (PAGINATED FOR ALL 101 DISHES)
# ===========================================================================
with tab_library:
    st.markdown(f"#### Complete {num_classes}-Dish ETH Zurich Food-101 Culinary Library")
    f_col1, f_col2, f_col3 = st.columns([1.2, 1.0, 1.3])
    with f_col1:
        search_q = st.text_input("Search dishes, cuisines, or ingredients", placeholder="e.g., dumplings, tiramisu, salmon, pho...")
    with f_col2:
        cat_groups = ["All Categories", "Main Course", "Dessert", "Appetizer", "Breakfast", "Salad", "Soup", "Seafood"]
        chosen_cat = st.selectbox("Category", options=cat_groups, index=0)
    with f_col3:
        lib_diet_filter = st.multiselect(
            "Quick dietary filter",
            options=["Vegetarian", "Vegan", "Gluten-Free", "Dairy-Free", "Low-Carb", "Halal-Friendly (Ref)"],
        )

    filtered_keys = []
    for k, d in dishes_map.items():
        hay = (
            d["name"]
            + " "
            + d["cuisine"]
            + " "
            + d["category"]
            + " "
            + d["short_desc"]
            + " "
            + " ".join(i["name"] for i in d["ingredients"])
        ).lower()
        if search_q.strip() and search_q.strip().lower() not in hay:
            continue
        if chosen_cat != "All Categories" and chosen_cat.lower() not in d["category"].lower():
            continue
        if "Vegetarian" in lib_diet_filter and not d["dietary"]["vegetarian"]:
            continue
        if "Vegan" in lib_diet_filter and not d["dietary"]["vegan"]:
            continue
        if "Gluten-Free" in lib_diet_filter and not d["dietary"]["gluten_free"]:
            continue
        if "Dairy-Free" in lib_diet_filter and not d["dietary"]["dairy_free"]:
            continue
        if "Low-Carb" in lib_diet_filter and not d["dietary"]["low_carb"]:
            continue
        if "Halal-Friendly (Ref)" in lib_diet_filter and not d["dietary"]["halal_friendly"]:
            continue
        filtered_keys.append(k)

    page_size = 12
    total_pages = max(1, math.ceil(len(filtered_keys) / page_size))
    p_col1, p_col2 = st.columns([3.0, 1.0])
    with p_col1:
        st.caption(f"Showing **{len(filtered_keys)} / {num_classes}** matching dishes (page size: {page_size}).")
    with p_col2:
        page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1

    start_i = (int(page_num) - 1) * page_size
    page_keys = filtered_keys[start_i : start_i + page_size]

    cols = st.columns(3, gap="medium")
    for idx, k in enumerate(page_keys):
        d = dishes_map[k]
        with cols[idx % 3]:
            with st.container(border=True):
                thumb = SAMPLES_DIR / f"{k}.jpg"
                if thumb.exists():
                    st.image(str(thumb), use_container_width=True)
                st.markdown(f"**{d['name']}** · *{d['cuisine']}*")
                st.caption(
                    f"{d['category']} · {d['nutrition_per_serving']['calories_kcal']} kcal · "
                    f"{d['prep_time_min'] + d['cook_time_min']} min total"
                )
                with st.expander("View recipe & nutrition"):
                    st.write(d["short_desc"])
                    st.markdown("**Key Ingredients (1 serving):**")
                    for ing in d["ingredients"]:
                        st.markdown(f"- {ing['name']}: `{ing['amount']} {ing['unit']}`")
                    st.markdown(f"**Allergens / Notes:** {', '.join(d['dietary']['allergens'])}")


# ===========================================================================
# TAB 4: SAVED HELD-OUT TEST-SET BENCHMARK & ERROR ANALYSIS
# ===========================================================================
with tab_benchmark:
    render_html(
        '<div class="fodre-mode-saved">★ SAVED BENCHMARK — Measured Results on the Held-Out Test Set (Distinct from Live Inference)</div>'
    )

    if not benchmark_data or not benchmark_data.get("models"):
        st.warning(
            "No saved benchmark found in `outputs/benchmark_results.json`. "
            "Run `python src/train.py` and `python src/evaluate.py` to generate experimental metrics."
        )
    else:
        models_res = benchmark_data["models"]
        st.caption(
            f"Dataset: **{benchmark_data['dataset']}** · Evaluated at: `{benchmark_data['evaluated_at']}`"
        )

        rows = []
        for m_name, r in models_res.items():
            row_item = {
                "Model": r["display_name"],
                "Short": r["short_name"],
                "Role": r["role"],
                "Top-1 Acc (%)": round(r["test_acc"] * 100, 2),
                "Macro-F1 (%)": round(r["macro_f1"] * 100, 2),
                "Top-3 Acc (%)": round(r["top3_acc"] * 100, 2),
            }
            if "top5_acc" in r:
                row_item["Top-5 Acc (%)"] = round(r["top5_acc"] * 100, 2)
            row_item.update(
                {
                    "Params (M)": r["params_m"],
                    "Size (MB)": r["checkpoint_mb"],
                    f"GPU Latency ({r['latency_device']}, ms)": r["latency_ms"],
                    "CPU Latency (ms)": r["latency_cpu_ms"],
                }
            )
            rows.append(row_item)
        comp_df = pd.DataFrame(rows)
        display_cols = [c for c in comp_df.columns if c != "Short"]

        with st.container(border=True):
            st.markdown("#### 1. Quantitative Comparison on the Held-Out Test Set")
            st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)

            if "resnet18" in models_res and "resnet18_cbam" in models_res:
                base = models_res["resnet18"]
                imp = models_res["resnet18_cbam"]
                d_acc = (imp["test_acc"] - base["test_acc"]) * 100
                d_f1 = (imp["macro_f1"] - base["macro_f1"]) * 100
                d_params = imp["params_m"] - base["params_m"]
                d_lat = imp["latency_ms"] - base["latency_ms"]
                ablation_note = (
                    f"Adding CBAM (Channel + Spatial Attention after Stage 3 & 4) with learnable GeM Pooling improved held-out {num_classes}-class test accuracy under identical controlled training conditions (seed=42, AdamW, 224×224)."
                    if d_acc > 0
                    else f"Under identical controlled fine-tuning across {num_classes} classes (seed=42, AdamW, 224×224), attaching randomly initialized CBAM + GeM modules adds only +{d_params:.2f}M params while reporting an honest accuracy/latency trade-off against the ResNet-18 baseline."
                )
                render_html(
                    f"""
                    <div class="fodre-card-gold" style="margin-top:0.65rem;margin-bottom:0;">
                      <strong>Controlled Architecture Ablation (Model C: ResNet-18 + CBAM + GeM vs. Model A: ResNet-18 Baseline):</strong><br/>
                      Test Accuracy Delta: <strong>{d_acc:+.2f}%</strong> ·
                      Macro-F1 Delta: <strong>{d_f1:+.2f}%</strong> ·
                      Parameter Overhead: <strong>+{d_params:.2f}M</strong> ·
                      GPU Latency Delta: <strong>{d_lat:+.2f} ms/image</strong>.
                      <br/><span style="font-size:0.84rem;color:#5E4E42;">{ablation_note}</span>
                    </div>
                    """
                )

        with st.container(border=True):
            st.markdown("##### Test Accuracy & Macro-F1 Comparison (%)")
            metric_cols = [c for c in ["Top-1 Acc (%)", "Macro-F1 (%)", "Top-3 Acc (%)", "Top-5 Acc (%)"] if c in comp_df.columns]
            melt_df = comp_df.melt(
                id_vars=["Short"],
                value_vars=metric_cols,
                var_name="Metric",
                value_name="Score (%)",
            )
            fig_bar = px.bar(
                melt_df,
                x="Short",
                y="Score (%)",
                color="Metric",
                barmode="group",
                text="Score (%)",
                color_discrete_sequence=["#D62828", "#F7B801", "#8C2F1B", "#3D312A"],
            )
            fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont_size=11)
            fig_bar.update_layout(
                xaxis_title="",
                yaxis_title="Score (%)",
                yaxis_range=[0, 114],
                height=350,
                bargap=0.28,
                bargroupgap=0.1,
                margin=dict(t=50, b=30, l=50, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(
                    orientation="h",
                    title="",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with st.container(border=True):
            st.markdown("##### Accuracy vs. Parameter Count & CPU Latency")
            fig_eff = go.Figure()
            palette = {"resnet18": "#495057", "efficientnet_b0": "#F7B801", "resnet18_cbam": "#D62828"}
            pos_map = {
                "efficientnet_b0": "top center",
                "resnet18": "top center",
                "resnet18_cbam": "bottom center",
            }
            cpu_lats = [r["latency_cpu_ms"] for r in models_res.values()]
            accs = [r["test_acc"] * 100 for r in models_res.values()]
            for m_name, r in models_res.items():
                fig_eff.add_trace(
                    go.Scatter(
                        x=[r["latency_cpu_ms"]],
                        y=[r["test_acc"] * 100],
                        mode="markers+text",
                        name=f"{r['short_name']} ({r['params_m']}M)",
                        text=[f"{r['short_name']} ({r['params_m']}M)"],
                        textposition=pos_map.get(m_name, "top center"),
                        textfont=dict(size=12, color="#1F1A17"),
                        cliponaxis=False,
                        marker=dict(
                            size=max(20, r["params_m"] * 2.6),
                            color=palette.get(m_name, "#D62828"),
                            line=dict(width=2, color="#FFFFFF"),
                        ),
                    )
                )
            x_pad = max((max(cpu_lats) - min(cpu_lats)) * 0.55, 0.8)
            y_pad = max((max(accs) - min(accs)) * 0.5, 1.5)
            fig_eff.update_layout(
                xaxis_title="CPU Latency (ms / image — lower is faster)",
                yaxis_title="Top-1 Test Accuracy (%)",
                xaxis_range=[min(cpu_lats) - x_pad, max(cpu_lats) + x_pad],
                yaxis_range=[min(accs) - y_pad, min(100.0, max(accs) + y_pad)],
                height=340,
                margin=dict(t=40, b=50, l=55, r=35),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_eff, use_container_width=True)

        tc_path = OUTPUTS_DIR / "training_curves.png"
        if tc_path.exists():
            with st.container(border=True):
                st.markdown("#### 2. Training Convergence Curves (Validation Accuracy & Loss)")
                st.image(str(tc_path), use_container_width=True)

        with st.container(border=True):
            st.markdown("#### 3. Confusion Matrix & Per-Class Error Analysis")
            inspect_m = st.selectbox(
                "Select model to inspect",
                options=list(models_res.keys()),
                index=list(models_res.keys()).index("efficientnet_b0") if "efficientnet_b0" in models_res else 0,
                format_func=lambda m: models_res[m]["display_name"],
            )
            sel_res = models_res[inspect_m]

            cm_img = PROJECT_ROOT / sel_res["confusion_matrix_png"]
            if cm_img.exists():
                st.image(str(cm_img), use_container_width=True)

            pc_col1, pc_col2 = st.columns([1.3, 1.0], gap="large")
            with pc_col1:
                st.markdown(f"##### Per-Class Precision, Recall & F1 (All {len(sel_res['per_class'])} Classes)")
                pc_rows = [
                    {
                        "Dish Class": dishes_map[c]["name"] if c in dishes_map else c,
                        "Precision (%)": round(m["precision"] * 100, 1),
                        "Recall (%)": round(m["recall"] * 100, 1),
                        "F1 (%)": round(m["f1"] * 100, 1),
                        "Support": m["support"],
                    }
                    for c, m in sel_res["per_class"].items()
                ]
                pc_df = pd.DataFrame(pc_rows).sort_values("F1 (%)", ascending=False)
                st.dataframe(pc_df, use_container_width=True, hide_index=True, height=340)
            with pc_col2:
                if sel_res.get("top_confused_pairs"):
                    st.markdown("##### Most Confused Class Pairs")
                    pair_rows = [
                        {
                            "True Label": dishes_map[p["true"]]["name"] if p["true"] in dishes_map else p["true"],
                            "Predicted As": dishes_map[p["predicted"]]["name"]
                            if p["predicted"] in dishes_map
                            else p["predicted"],
                            "Errors": p["count"],
                        }
                        for p in sel_res["top_confused_pairs"][:10]
                    ]
                    st.dataframe(pd.DataFrame(pair_rows), use_container_width=True, hide_index=True, height=340)

        hard_errs = sel_res.get("hardest_misclassified", [])
        if hard_errs:
            with st.container(border=True):
                st.markdown(f"#### 4. Qualitative Failure Analysis ({sel_res['short_name']})")
                st.caption("Held-out test images misclassified with the highest confidence:")
                err_cols = st.columns(4)
                for idx_e, err in enumerate(hard_errs[:8]):
                    e_path = PROJECT_ROOT / err["rel_path"]
                    with err_cols[idx_e % 4]:
                        if e_path.exists():
                            st.image(str(e_path), use_container_width=True)
                        t_name = dishes_map[err["true_label"]]["name"] if err["true_label"] in dishes_map else err["true_label"]
                        p_name = dishes_map[err["pred_label"]]["name"] if err["pred_label"] in dishes_map else err["pred_label"]
                        render_html(
                            f"""
                            <div style="font-size:0.8rem;margin-bottom:0.8rem;">
                              <strong>True:</strong> {t_name}<br/>
                              <span style="color:#D62828;"><strong>Pred:</strong> {p_name} ({err['pred_confidence']*100:.1f}%)</span>
                            </div>
                            """
                        )

        if split_report:
            with st.container(border=True):
                st.markdown("#### 5. Dataset Provenance & Data Leakage Audit")
                la = split_report["leakage_audit"]
                totals_sp = split_report["totals"]
                render_html(
                    f"""
                    <div class="fodre-kpi-grid">
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{split_report['num_classes']}</div><div class="fodre-kpi-lbl">Food-101 Classes</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['train']:,}</div><div class="fodre-kpi-lbl">Train Samples</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['val']:,}</div><div class="fodre-kpi-lbl">Validation Samples</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['test']:,}</div><div class="fodre-kpi-lbl">Held-Out Test</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{la['exact_cross_split_duplicates_removed']} / {la['near_cross_split_duplicates_removed']}</div><div class="fodre-kpi-lbl">Exact / dHash Filtered</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{la['cross_split_sha256_overlap_after_cleaning']}</div><div class="fodre-kpi-lbl">Cross-Split Overlap</div></div>
                    </div>
                    """
                )
                st.caption(
                    f"Source: {split_report['dataset']} ({split_report['citation']}) · "
                    f"Fixed random seed: `{split_report['seed']}` · Official test split strictly isolated before stratified Train/Val splitting; data augmentation applied to Train only."
                )


# ===========================================================================
# TAB 5: SCAN HISTORY & SYSTEM INFO
# ===========================================================================
with tab_history:
    h_col1, h_col2 = st.columns([1.45, 1.0], gap="large")
    with h_col1:
        with st.container(border=True):
            hh1, hh2 = st.columns([3, 1])
            with hh1:
                st.markdown("#### Recent Recognition History")
            with hh2:
                if st.button("Clear History", use_container_width=True):
                    storage.clear_scans()
                    st.rerun()

            scans = storage.get_scans(limit=40)
            if not scans:
                st.info("No scan records yet.")
            else:
                scan_df = pd.DataFrame(
                    [
                        {
                            "Timestamp": s["scanned_at"],
                            "Image Source": s["source_name"],
                            "Model": MODEL_SPECS.get(s["model_name"], {}).get("short_name", s["model_name"]),
                            "Predicted Dish": dishes_map.get(s["predicted_label"], {}).get("name", s["predicted_label"]),
                            "Confidence (%)": round(s["confidence"] * 100, 1),
                            "Latency (ms)": s["latency_ms"],
                            "Status": "OOD Warning" if s["is_uncertain"] else "Confident",
                        }
                        for s in scans
                    ]
                )
                st.dataframe(scan_df, use_container_width=True, hide_index=True)

    with h_col2:
        with st.container(border=True):
            st.markdown("#### About Fodre System")
            st.markdown(
                f"""
                - **Application:** **Fodre** — AI Food Recognition & Culinary Assistant
                - **Course:** INS3155 – Computer Vision (VNU Hanoi / International School)
                - **Official Dataset:** **Food-101 (All {num_classes} Classes)** — ETH Zurich Computer Vision Laboratory (*Bossard, Guillaumin, & Van Gool, ECCV 2014*)
                - **Dataset Links:** [ETH Zurich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) · [Hugging Face `ethz/food101`](https://huggingface.co/datasets/ethz/food101)
                - **Compared Models:**
                  1. `ResNet-18` (Baseline CNN, ImageNet-1K pretrained)
                  2. `EfficientNet-B0` (Lightweight Comparison)
                  3. `ResNet-18 + CBAM + GeM` (Architecture improvement with Channel/Spatial Attention & GeM Pooling)
                - **Brand Palette:** Red (`#D62828`) · White (`#FFFFFF`) · Yellow (`#F7B801`)
                """
            )
            render_html(
                """
                <div class="fodre-disclaimer">
                  <strong>Medical &amp; Dietary Responsibility Notice:</strong>
                  Fodre is an academic computer vision assistant for culinary reference only and does not replace professional medical advice or allergy testing.
                </div>
                """
            )
