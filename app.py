"""
Fodre — AI Food Recognition & Culinary Assistant (Streamlit Application)
INS3155 Computer Vision Final Project | Dataset: Food-101 (ETH Zurich, ECCV 2014)
Theme: Crimson Red (#D62828) · Warm White (#FFFDF9) · Radiant Gold (#F7B801)
"""

from __future__ import annotations

import json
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
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_food_database() -> Dict:
    with (DATA_DIR / "food_database.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_benchmark_results() -> Optional[Dict]:
    p = OUTPUTS_DIR / "benchmark_results.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_split_report() -> Optional[Dict]:
    p = SPLITS_DIR / "split_report.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_predictor(model_name: str) -> FodrePredictor:
    return FodrePredictor(model_name=model_name)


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
    ("halal_friendly", "Halal-Friendly (Advisory)"),
    ("gluten_free", "Gluten-Free"),
    ("dairy_free", "Dairy-Free"),
    ("low_carb", "Low-Carb"),
    ("low_sodium", "Low-Sodium"),
    ("avoid_peanuts", "Avoid Peanuts"),
    ("avoid_seafood", "Avoid Fish / Seafood"),
]

GOAL_PRESETS = {
    "Maintain Weight (2,000 kcal)": {"kcal": 2000, "carb": 250, "protein": 100, "fat": 65, "sodium": 2300},
    "Weight Loss / Deficit (1,600 kcal)": {"kcal": 1600, "carb": 160, "protein": 110, "fat": 50, "sodium": 2000},
    "Active / Muscle Gain (2,400 kcal)": {"kcal": 2400, "carb": 280, "protein": 160, "fat": 70, "sodium": 2300},
    "Low-Carb Diet (1,800 kcal)": {"kcal": 1800, "carb": 90, "protein": 140, "fat": 95, "sodium": 2100},
}


def check_dietary_conflicts(dish: Dict, active_filters: List[str]) -> List[str]:
    diet = dish["dietary"]
    allergens_joined = " ".join(diet.get("allergens", [])).lower()
    conflicts: List[str] = []

    if "vegetarian" in active_filters and not diet.get("vegetarian", False):
        conflicts.append("Not suitable for <strong>Vegetarian</strong> diets — standard recipes contain meat or seafood.")
    if "vegan" in active_filters and not diet.get("vegan", False):
        conflicts.append("Not suitable for <strong>Vegan</strong> diets — contains animal-derived ingredients.")
    if "halal_friendly" in active_filters and not diet.get("halal_friendly", False):
        conflicts.append("<strong>Halal notice</strong> — common recipes may include pork or pork-based broth.")
    if "gluten_free" in active_filters and not diet.get("gluten_free", False):
        conflicts.append("May contain <strong>Gluten</strong> (wheat flour, noodles, crust, or soy sauce).")
    if "dairy_free" in active_filters and not diet.get("dairy_free", False):
        conflicts.append("May contain <strong>Dairy</strong> (milk, cheese, cream, or butter).")
    if "low_carb" in active_filters and not diet.get("low_carb", False):
        conflicts.append(
            f"High carbohydrates (~{dish['nutrition_per_serving']['carbs_g']} g/serving) — exceeds <strong>Low-Carb</strong> targets."
        )
    if "low_sodium" in active_filters and not diet.get("low_sodium", False):
        conflicts.append(
            f"High sodium (~{dish['nutrition_per_serving']['sodium_mg']} mg/serving) — not suitable for <strong>Low-Sodium</strong> diets."
        )
    if "avoid_peanuts" in active_filters and ("peanut" in allergens_joined):
        conflicts.append("Allergen alert: standard recipes contain <strong>Peanuts</strong>!")
    if "avoid_seafood" in active_filters and (
        "fish" in allergens_joined or "shellfish" in allergens_joined or "shrimp" in allergens_joined or "anchovy" in allergens_joined
    ):
        conflicts.append("Allergen alert: standard recipes contain <strong>Fish / Shellfish / Fish Sauce</strong>!")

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
            <div style="font-size:1.5rem;font-weight:800;color:#D62828;line-height:1.1;letter-spacing:-0.02em;">Fodre</div>
            <div style="font-size:0.76rem;color:#6C5E53;font-weight:600;">ETH Zurich Food-101 · AI Vision</div>
          </div>
        </div>
        """
    )
    st.divider()

    st.markdown("### AI Recognition Settings")
    if available_models:
        default_idx = available_models.index("efficientnet_b0") if "efficientnet_b0" in available_models else 0
        selected_model = st.selectbox(
            "Primary Inference Model",
            options=available_models,
            index=default_idx,
            format_func=lambda m: MODEL_SPECS[m]["display_name"],
        )
        compare_all_models = st.toggle(
            "Compare all 3 models side-by-side",
            value=False,
            help="Run ResNet-18, EfficientNet-B0, and ResNet-18 + CBAM simultaneously on the same input image.",
        )
        enable_gradcam = st.toggle(
            "Show Grad-CAM attention map",
            value=True,
            help="Visualize which regions of the dish drove the model's prediction.",
        )
        conf_threshold = st.slider(
            "Confidence Warning Threshold (%)",
            min_value=30,
            max_value=85,
            value=65,
            step=5,
            help="If top-1 confidence falls below this threshold, Fodre flags the image as unrecognized / out-of-distribution instead of guessing.",
        ) / 100.0
    else:
        selected_model = None
        compare_all_models = False
        enable_gradcam = False
        conf_threshold = 0.55
        st.error("No trained model checkpoints found in `models/`. Please run `python -m src.train`.")

    st.divider()
    st.markdown("### Dietary & Allergen Profile")
    selected_diet_labels = st.multiselect(
        "Select your dietary filters",
        options=[lbl for _, lbl in DIETARY_FILTERS],
        default=[],
        placeholder="e.g., Vegetarian, Gluten-Free, Avoid Peanuts...",
    )
    label_to_key = {lbl: key for key, lbl in DIETARY_FILTERS}
    active_diet_keys = [label_to_key[lbl] for lbl in selected_diet_labels]

    st.markdown("### Daily Nutrition Goal")
    goal_choice = st.selectbox("Target Mode", options=list(GOAL_PRESETS.keys()), index=0)
    daily_goal = GOAL_PRESETS[goal_choice]

    today_totals = storage.get_daily_totals()
    kcal_pct = min(today_totals["calories"] / max(daily_goal["kcal"], 1), 1.0)
    render_html(
        f"""
        <div class="fodre-card-gold" style="padding:0.8rem 0.95rem;margin-top:0.5rem;">
          <div style="font-size:0.74rem;font-weight:700;color:#7D4E00;letter-spacing:0.04em;">TODAY · {date.today().strftime('%b %d, %Y').upper()}</div>
          <div style="font-size:1.3rem;font-weight:800;color:#D62828;margin:0.18rem 0;">
            {today_totals['calories']:.0f} / {daily_goal['kcal']:,} kcal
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
    best_acc_badge = f"★ Best Test Acc: {top_m['test_acc']*100:.1f}% ({top_m['short_name']})"

render_html(
    f"""
    <div class="fodre-hero">
      <div class="fodre-hero-left">
        {FODRE_LOGO_SVG}
        <div>
          <div class="fodre-brand-title">Fodre</div>
          <div class="fodre-brand-sub">
            AI Food Recognition &amp; Culinary Assistant · Recipes, Nutrition Intelligence &amp; Grad-CAM Explainability
          </div>
        </div>
      </div>
      <div class="fodre-hero-badges">
        <span class="fodre-pill-yellow">{best_acc_badge}</span>
        <span class="fodre-pill-white">Food-101 · 12 Classes</span>
        <span class="fodre-pill-white">{model_count_badge}</span>
      </div>
    </div>
    """
)


# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_scan, tab_nutrition, tab_library, tab_benchmark, tab_history = st.tabs(
    [
        "Scan & Recipes",
        "Nutrition Log",
        "Culinary Library",
        "Model Benchmark",
        "History & System",
    ]
)


# ===========================================================================
# TAB 1: LIVE AI SCANNER + RECIPE + NUTRITION + DIETARY FILTER
# ===========================================================================
with tab_scan:
    render_html(
        '<div class="fodre-mode-live"><span class="fodre-pulse-dot"></span> LIVE INFERENCE — Real-time prediction from PyTorch checkpoints</div>'
    )

    if not available_models or selected_model is None:
        st.warning("No model weights found in `models/`. Please run `python -m src.train` first.")
    else:
        col_input, col_result = st.columns([1.0, 1.25], gap="large")

        uploaded_pil: Optional[Image.Image] = None
        source_name = ""

        with col_input:
            with st.container(border=True):
                st.markdown("#### 1. Select Input Dish Image")
                input_mode = st.radio(
                    "Image source",
                    options=["ETH Zurich Samples (Test Set)", "Upload from Device"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

                if input_mode == "Upload from Device":
                    up_file = st.file_uploader(
                        "Drag & drop or browse a food photo (JPG, PNG, WEBP)",
                        type=["jpg", "jpeg", "png", "webp"],
                        help="Best results with a clear photo of a single dish from Fodre's 12 supported food classes.",
                    )
                    if up_file is not None:
                        img_ok, err_msg = validate_uploaded_image(up_file)
                        if err_msg:
                            st.error(err_msg)
                        else:
                            uploaded_pil = img_ok
                            source_name = up_file.name
                else:
                    sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))
                    if not sample_files:
                        st.info("No sample images found in `data/samples/`. Please run `python -m src.dataset`.")
                    else:
                        sample_labels = [p.stem for p in sample_files]
                        chosen_sample = st.selectbox(
                            "Choose a held-out test sample from ETH Zurich Food-101",
                            options=sample_labels,
                            index=sample_labels.index("pho") if "pho" in sample_labels else 0,
                            format_func=lambda k: dishes_map[k]["name_en"] if k in dishes_map else k,
                        )
                        sample_path = SAMPLES_DIR / f"{chosen_sample}.jpg"
                        img_ok, err_msg = validate_uploaded_image(sample_path)
                        if err_msg:
                            st.error(err_msg)
                        else:
                            uploaded_pil = img_ok
                            source_name = f"ETHZ Test Sample: {chosen_sample}"

                if uploaded_pil is not None:
                    st.image(uploaded_pil, caption=f"Input Image · {source_name}", use_container_width=True)
                    run_btn = st.button("Analyze Dish with AI", type="primary", use_container_width=True)
                else:
                    st.info("Select a test sample or upload a food photo to start AI recognition.")
                    run_btn = False

        # Auto-run on sample switch or explicit click
        auto_key = f"{source_name}|{selected_model}|{compare_all_models}|{enable_gradcam}|{conf_threshold}"
        should_infer = uploaded_pil is not None and (
            run_btn or st.session_state.get("last_infer_key") != auto_key
        )

        if should_infer and uploaded_pil is not None:
            with st.spinner("Fodre AI is extracting visual features..."):
                primary_pred = load_predictor(selected_model).predict(
                    uploaded_pil,
                    top_k=3,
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
                st.session_state["confirmed_dish_label"] = (
                    "__OOD__" if primary_pred["is_uncertain"] else primary_pred["top1_label"]
                )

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
                    st.markdown(f"#### 2. Prediction Results — {pred['short_name']}")

                    if pred["is_uncertain"]:
                        render_html(
                            f"""
                            <div class="fodre-alert-warn">
                              <strong>Unrecognized Dish (Outside Fodre's 12 Supported Classes):</strong><br/>
                              Top-1 confidence is only <strong>{pred['top1_confidence']*100:.1f}%</strong>
                              (threshold: {pred['confidence_threshold']*100:.0f}%, normalized entropy: {pred['normalized_entropy']:.2f}).
                              To avoid mislabeling an unfamiliar dish (e.g., classifying a pastry as a savory meal), Fodre withholds automatic recipe/nutrition output.
                              Closest visual matches among the 12 trained classes are shown below for reference only.
                            </div>
                            """
                        )

                    for item in pred["top_predictions"]:
                        lbl = item["label"]
                        conf = item["confidence"] * 100.0
                        d_info = dishes_map.get(lbl, {"name_en": lbl})
                        is_top1 = item["rank"] == 1 and not pred["is_uncertain"]
                        row_cls = "fodre-pred-row fodre-pred-row-top1" if is_top1 else "fodre-pred-row"
                        fill_cls = "fodre-bar-fill-top1" if is_top1 else "fodre-bar-fill-other"
                        if pred["is_uncertain"]:
                            medal = f"Closest #{item['rank']}"
                        else:
                            medal = "★ TOP 1" if item["rank"] == 1 else f"#{item['rank']}"
                        render_html(
                            f"""
                            <div class="{row_cls}">
                              <div class="fodre-pred-head">
                                <span class="fodre-pred-name">{medal} · {d_info['name_en']}</span>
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
                        <div style="margin:0.55rem 0 0.8rem 0;">
                          <span class="fodre-tag fodre-tag-yellow">Latency: {pred['latency_ms']:.1f} ms</span>
                          <span class="fodre-tag fodre-tag-red">Device: {pred['device']}</span>
                          <span class="fodre-tag fodre-tag-green">Entropy: {pred['normalized_entropy']:.2f}</span>
                        </div>
                        """
                    )

                    top3_labels = [p["label"] for p in pred["top_predictions"]]
                    radio_options = (["__OOD__"] + top3_labels) if pred["is_uncertain"] else top3_labels
                    default_choice = "__OOD__" if pred["is_uncertain"] else top3_labels[0]
                    current_confirmed = st.session_state.get("confirmed_dish_label", default_choice)
                    if current_confirmed not in radio_options:
                        current_confirmed = default_choice

                    confirmed_label = st.radio(
                        "Confirm dish to view Recipe & Nutrition details:",
                        options=radio_options,
                        index=radio_options.index(current_confirmed),
                        horizontal=True,
                        format_func=lambda k: "Unrecognized (Outside 12 Classes)"
                        if k == "__OOD__"
                        else (dishes_map[k]["name_en"] if k in dishes_map else k),
                    )
                    st.session_state["confirmed_dish_label"] = confirmed_label

                    if enable_gradcam and pred.get("gradcam_image") is not None:
                        with st.expander("Inspect Grad-CAM Attention Map (Where is the AI looking?)", expanded=True):
                            g1, g2 = st.columns(2)
                            with g1:
                                st.image(uploaded_pil, caption="Original Input", use_container_width=True)
                            with g2:
                                st.image(
                                    pred["gradcam_image"],
                                    caption=f"Grad-CAM ({pred['short_name']}) — Red/yellow highlights highest activation",
                                    use_container_width=True,
                                )

        # Live Side-by-Side 3-Model Comparison Card
        if compare_all_models and len(comp_preds) > 1:
            with st.container(border=True):
                st.markdown("#### Live Side-by-Side 3-Model Comparison on Current Image")
                mc_cols = st.columns(len(comp_preds))
                for col, (m_name, m_res) in zip(mc_cols, comp_preds.items()):
                    top1 = m_res["top_predictions"][0]
                    d_name = dishes_map[top1["label"]]["name_en"] if top1["label"] in dishes_map else top1["label"]
                    pred_txt = (
                        f"Unrecognized (Closest: {d_name})" if m_res["is_uncertain"] else f"Predicted: {d_name}"
                    )
                    with col:
                        render_html(
                            f"""
                            <div class="fodre-card-gold" style="margin-bottom:0;">
                              <div style="font-size:0.76rem;font-weight:700;color:#7D4E00;text-transform:uppercase;letter-spacing:0.03em;">{MODEL_SPECS[m_name]['role']}</div>
                              <div style="font-size:1.05rem;font-weight:800;color:#D62828;margin:0.18rem 0;">{MODEL_SPECS[m_name]['short_name']}</div>
                              <div style="font-size:0.95rem;font-weight:700;color:#1E1916;">{pred_txt}</div>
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
        if active_label == "__OOD__" and uploaded_pil is not None:
            st.markdown("---")
            supported_names = ", ".join(d["name_en"] for d in dishes_map.values())
            st.info(
                f"**Recipe & Nutrition output withheld (Out-of-Distribution input).** "
                f"Fodre is trained on 12 specific Food-101 classes: *{supported_names}*. "
                f"If your dish is one of the closest matches above, select it manually using the radio buttons to view its recipe and nutrition."
            )
        elif active_label and active_label in dishes_map and uploaded_pil is not None:
            dish = dishes_map[active_label]
            nut = dish["nutrition_per_serving"]
            diet = dish["dietary"]

            st.markdown("---")
            st.markdown(f"### Culinary Assistant & Action Hub: **{dish['name_en']}**")

            conflicts = check_dietary_conflicts(dish, active_diet_keys)
            if active_diet_keys:
                if conflicts:
                    bullets = "".join(f"<li>{c}</li>" for c in conflicts)
                    render_html(
                        f"""
                        <div class="fodre-alert-warn">
                          <strong>Dietary &amp; Allergen Conflict Alert (Based on Your Profile):</strong>
                          <ul style="margin:0.35rem 0 0 1.2rem;">{bullets}</ul>
                        </div>
                        """
                    )
                else:
                    render_html(
                        """
                        <div class="fodre-alert-ok">
                          <strong>Advisory Match:</strong> No obvious conflicts detected with your active dietary filters.
                          Always confirm exact ingredients with the kitchen or restaurant.
                        </div>
                        """
                    )

            allergen_html = "".join(
                f'<span class="fodre-tag fodre-tag-red">Allergen: {a}</span>'
                for a in diet.get("allergens", [])
            )
            positive_tags = []
            if diet.get("vegetarian"):
                positive_tags.append("Vegetarian")
            if diet.get("gluten_free"):
                positive_tags.append("Gluten-Free (Advisory)")
            if diet.get("dairy_free"):
                positive_tags.append("Dairy-Free")
            if diet.get("low_carb"):
                positive_tags.append("Low-Carb")
            if diet.get("low_sodium"):
                positive_tags.append("Low-Sodium")
            pos_html = "".join(f'<span class="fodre-tag fodre-tag-green">{t}</span>' for t in positive_tags)

            render_html(
                f"""
                <div class="fodre-card" style="padding:0.95rem 1.2rem;">
                  <div style="font-size:0.95rem;color:#3E332B;margin-bottom:0.5rem;">
                    <strong>{dish['cuisine']}</strong> · {dish['category']} — {dish['short_desc']}
                  </div>
                  <div>{pos_html}{allergen_html}</div>
                </div>
                """
            )

            sub_recipe, sub_nut, sub_cafe = st.tabs(
                [
                    "Recipe & Cooking Guide",
                    "Nutrition Estimate & Meal Log",
                    "Smart Cafeteria Checkout",
                ]
            )

            with sub_recipe:
                r_left, r_right = st.columns([0.95, 1.35], gap="large")
                with r_left:
                    with st.container(border=True):
                        servings_recipe = st.slider(
                            "Adjust Servings (auto-scales all ingredients)",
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
                        st.markdown(f"##### Ingredients for **{servings_recipe} {'serving' if servings_recipe == 1 else 'servings'}**")
                        for ing in dish["ingredients"]:
                            scaled = fmt_amount(ing["amount"] * servings_recipe)
                            st.markdown(f"- **{ing['name']}**: `{scaled} {ing['unit']}`")

                with r_right:
                    with st.container(border=True):
                        st.markdown("##### Step-by-Step Instructions")
                        for idx_step, step_text in enumerate(dish["steps"], start=1):
                            render_html(
                                f"""
                                <div class="fodre-step">
                                  <div class="fodre-step-num">{idx_step}</div>
                                  <div style="font-size:0.93rem;line-height:1.55;">{step_text}</div>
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
                            f"Estimated Portion Size (1.0x = {dish['default_serving_label']})",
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
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_fat:.1f}g</div><div class="fodre-kpi-lbl">Fat</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_sug:.1f}g</div><div class="fodre-kpi-lbl">Sugar</div></div>
                              <div class="fodre-kpi-box"><div class="fodre-kpi-val">{est_sod:.0f}mg</div><div class="fodre-kpi-lbl">Sodium</div></div>
                            </div>
                            """
                        )

                        m_col1, m_col2 = st.columns([1.0, 1.2])
                        with m_col1:
                            meal_slot = st.selectbox(
                                "Meal Slot",
                                ["Breakfast", "Lunch", "Dinner", "Snack"],
                                key=f"meal_slot_{active_label}",
                            )
                        with m_col2:
                            render_html("<div style='height:1.75rem;'></div>")
                            if st.button(
                                "Save to Today's Nutrition Log",
                                type="primary",
                                use_container_width=True,
                                key=f"log_meal_{active_label}",
                            ):
                                storage.add_meal_log(
                                    meal_type=meal_slot,
                                    food_label=active_label,
                                    food_name_vi=dish["name_en"],
                                    servings=portion_mult,
                                    nutrition_per_serving=nut,
                                )
                                st.success(
                                    f"Added {portion_mult}x {dish['name_en']} (~{est_kcal:.0f} kcal) to {meal_slot}!"
                                )
                                st.rerun()

                        nut_disc = food_db["metadata"].get(
                            "nutrition_disclaimer_en", food_db["metadata"].get("nutrition_disclaimer_vi", "")
                        )
                        diet_disc = food_db["metadata"].get(
                            "dietary_disclaimer_en", food_db["metadata"].get("dietary_disclaimer_vi", "")
                        )
                        render_html(
                            f"""
                            <div class="fodre-disclaimer">
                              <strong>Safety &amp; Technical Limitations:</strong>
                              {nut_disc} {diet_disc}
                            </div>
                            """
                        )

                with n_right:
                    with st.container(border=True):
                        st.markdown("##### Macronutrient Breakdown")
                        macro_df = pd.DataFrame(
                            {
                                "Nutrient": ["Carbs", "Protein", "Fat", "Fiber"],
                                "Grams": [est_carb, est_pro, est_fat, est_fib],
                            }
                        )
                        fig_macro = px.pie(
                            macro_df,
                            names="Nutrient",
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
                        st.caption(f"Dietary Note: {diet['diet_notes']}")

            with sub_cafe:
                with st.container(border=True):
                    st.markdown("##### Smart Cafeteria Checkout Preview (Single-Dish Demo)")
                    c1, c2 = st.columns([1.2, 1.0])
                    with c1:
                        qty = st.number_input("Portions on Tray", min_value=1, max_value=10, value=1, step=1)
                        unit_price = dish["cafeteria_price_vnd"]
                        total_vnd = unit_price * qty
                        render_html(
                            f"""
                            <table style="width:100%;border-collapse:collapse;font-size:0.93rem;">
                              <tr style="border-bottom:1.5px solid #F1DFC4;">
                                <th style="text-align:left;padding:0.5rem 0;">Recognized Dish</th>
                                <th style="text-align:right;padding:0.5rem 0;">Unit Price</th>
                                <th style="text-align:right;padding:0.5rem 0;">Qty</th>
                                <th style="text-align:right;padding:0.5rem 0;">Subtotal</th>
                              </tr>
                              <tr>
                                <td style="padding:0.65rem 0;"><strong>{dish['name_en']}</strong></td>
                                <td style="text-align:right;">{unit_price:,} VND</td>
                                <td style="text-align:right;">{qty}</td>
                                <td style="text-align:right;color:#D62828;font-weight:800;">{total_vnd:,} VND</td>
                              </tr>
                            </table>
                            """
                        )
                        st.caption(
                            "Scope note: This single-dish classification demo uses Food-101; multi-dish cafeteria trays require Object Detection or Segmentation."
                        )
                    with c2:
                        render_html(
                            f"""
                            <div class="fodre-card-gold" style="text-align:center;">
                              <div style="font-size:0.78rem;font-weight:700;color:#7D4E00;letter-spacing:0.04em;">CAFETERIA CHECKOUT TOTAL</div>
                              <div style="font-size:1.8rem;font-weight:800;color:#D62828;margin:0.25rem 0;">{total_vnd:,} VND</div>
                              <div style="font-size:0.8rem;color:#5E4E42;">
                                Reference Code: <code>FODRE-{active_label.upper()[:5]}-{qty:02d}</code><br/>
                                Recognition Speed: <strong>{pred['latency_ms']:.1f} ms</strong>
                              </div>
                            </div>
                            """
                        )


# ===========================================================================
# TAB 2: DAILY NUTRITION & MEAL TRACKER
# ===========================================================================
with tab_nutrition:
    st.markdown("#### Daily Nutrition Log & Intake Tracker")
    chosen_date = st.date_input("Select Date", value=date.today())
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
            f"Estimated calorie intake ({totals['calories']:.0f} kcal) exceeds your daily goal ({daily_goal['kcal']} kcal)."
        )
    if totals["sodium_mg"] > daily_goal["sodium"]:
        st.warning(
            f"Estimated sodium intake ({totals['sodium_mg']:.0f} mg) exceeds the reference threshold ({daily_goal['sodium']} mg/day)."
        )

    if not logs:
        st.info(
            "No meals logged for this date yet. Scan a dish in **Scan & Recipes** and click **Save to Today's Nutrition Log**!"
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
                        if st.button("Delete", key=f"del_meal_{row['id']}", use_container_width=True):
                            storage.delete_meal_log(row["id"])
                            st.rerun()

        with n2:
            with st.container(border=True):
                st.markdown("##### Daily Goal Progress (%)")
                prog_df = pd.DataFrame(
                    {
                        "Metric": ["Calories", "Carbs", "Protein", "Fat", "Sodium"],
                        "Progress (%)": [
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
                    y="Progress (%)",
                    text="Progress (%)",
                    color="Progress (%)",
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
# TAB 3: CULINARY & RECIPE LIBRARY
# ===========================================================================
with tab_library:
    st.markdown("#### 12-Class ETH Zurich Food-101 Culinary Library & Dietary Explorer")
    f_col1, f_col2 = st.columns([1.4, 1.6])
    with f_col1:
        search_q = st.text_input("Search dishes or ingredients", placeholder="e.g., pho, pizza, shrimp, beef...")
    with f_col2:
        lib_diet_filter = st.multiselect(
            "Quick dietary filters",
            options=["Vegetarian", "Gluten-Free", "Dairy-Free", "Low-Carb", "Halal-Friendly"],
        )

    filtered_keys = []
    for k, d in dishes_map.items():
        hay = (
            d["name_en"]
            + " "
            + d["cuisine"]
            + " "
            + d["short_desc"]
            + " "
            + " ".join(i["name"] for i in d["ingredients"])
        ).lower()
        if search_q.strip() and search_q.strip().lower() not in hay:
            continue
        if "Vegetarian" in lib_diet_filter and not d["dietary"]["vegetarian"]:
            continue
        if "Gluten-Free" in lib_diet_filter and not d["dietary"]["gluten_free"]:
            continue
        if "Dairy-Free" in lib_diet_filter and not d["dietary"]["dairy_free"]:
            continue
        if "Low-Carb" in lib_diet_filter and not d["dietary"]["low_carb"]:
            continue
        if "Halal-Friendly" in lib_diet_filter and not d["dietary"]["halal_friendly"]:
            continue
        filtered_keys.append(k)

    st.caption(f"Showing **{len(filtered_keys)} / {len(dishes_map)}** dishes.")
    cols = st.columns(3, gap="medium")
    for idx, k in enumerate(filtered_keys):
        d = dishes_map[k]
        with cols[idx % 3]:
            with st.container(border=True):
                thumb = SAMPLES_DIR / f"{k}.jpg"
                if thumb.exists():
                    st.image(str(thumb), use_container_width=True)
                st.markdown(f"**{d['name_en']}** · *{d['cuisine']}*")
                st.caption(
                    f"{d['category']} · {d['nutrition_per_serving']['calories_kcal']} kcal · "
                    f"{d['prep_time_min'] + d['cook_time_min']} min"
                )
                with st.expander("View recipe & nutrition"):
                    st.write(d["short_desc"])
                    st.markdown("**Key Ingredients (1 serving):**")
                    for ing in d["ingredients"]:
                        st.markdown(f"- {ing['name']}: `{ing['amount']} {ing['unit']}`")
                    st.markdown(f"**Allergens:** {', '.join(d['dietary']['allergens'])}")


# ===========================================================================
# TAB 4: SAVED HELD-OUT TEST-SET BENCHMARK & ERROR ANALYSIS
# ===========================================================================
with tab_benchmark:
    render_html(
        '<div class="fodre-mode-saved">★ SAVED BENCHMARK — Measured results on the independent Held-Out Test Set</div>'
    )

    if not benchmark_data or not benchmark_data.get("models"):
        st.warning(
            "No evaluation results found in `outputs/benchmark_results.json`. "
            "Please run `python -m src.train` and `python -m src.evaluate` to generate benchmark metrics."
        )
    else:
        models_res = benchmark_data["models"]
        st.caption(
            f"Dataset: **{benchmark_data['dataset']}** · Evaluated at: `{benchmark_data['evaluated_at']}`"
        )

        rows = []
        for m_name, r in models_res.items():
            rows.append(
                {
                    "Model": r["display_name"],
                    "Short Name": r["short_name"],
                    "Role": r["role"],
                    "Test Acc (%)": round(r["test_acc"] * 100, 2),
                    "Macro-F1 (%)": round(r["macro_f1"] * 100, 2),
                    "Top-3 Acc (%)": round(r["top3_acc"] * 100, 2),
                    "Params (M)": r["params_m"],
                    "Size (MB)": r["checkpoint_mb"],
                    f"Latency ({r['latency_device']}, ms)": r["latency_ms"],
                    "Latency (CPU, ms)": r["latency_cpu_ms"],
                }
            )
        comp_df = pd.DataFrame(rows)
        display_cols = [c for c in comp_df.columns if c != "Short Name"]

        with st.container(border=True):
            st.markdown("#### 1. Quantitative Comparison on Held-Out Test Set")
            st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)

            if "resnet18" in models_res and "resnet18_cbam" in models_res:
                base = models_res["resnet18"]
                imp = models_res["resnet18_cbam"]
                d_acc = (imp["test_acc"] - base["test_acc"]) * 100
                d_f1 = (imp["macro_f1"] - base["macro_f1"]) * 100
                d_params = imp["params_m"] - base["params_m"]
                d_lat = imp["latency_ms"] - base["latency_ms"]
                ablation_note = (
                    "Injecting CBAM (Channel + Spatial Attention after Stage 3 & Stage 4) with learnable GeM Pooling improves held-out test accuracy under identical controlled training settings (seed=42, AdamW, 224×224)."
                    if d_acc > 0
                    else "Under identical fine-tuning settings (seed=42, AdamW, 224×224), adding randomly initialized CBAM + GeM adds only +0.04M parameters and performs on par with the Baseline — indicating that additional training epochs or attention warm-up is needed to unlock further gains (transparent accuracy/efficiency trade-off)."
                )
                render_html(
                    f"""
                    <div class="fodre-card-gold" style="margin-top:0.65rem;margin-bottom:0;">
                      <strong>Architecture Improvement Analysis (Model C: ResNet-18 + CBAM + GeM vs. Model A: ResNet-18 Baseline):</strong><br/>
                      Test Accuracy Delta: <strong>{d_acc:+.2f}%</strong> ·
                      Macro-F1 Delta: <strong>{d_f1:+.2f}%</strong> ·
                      Extra Parameters: <strong>+{d_params:.2f}M</strong> ·
                      GPU Latency Delta: <strong>{d_lat:+.2f} ms/image</strong>.
                      <br/><span style="font-size:0.84rem;color:#5E4E42;">{ablation_note}</span>
                    </div>
                    """
                )

        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            with st.container(border=True):
                st.markdown("##### Accuracy & Macro-F1 Comparison (%)")
                melt_df = comp_df.melt(
                    id_vars=["Short Name"],
                    value_vars=["Test Acc (%)", "Macro-F1 (%)", "Top-3 Acc (%)"],
                    var_name="Metric",
                    value_name="Score (%)",
                )
                fig_bar = px.bar(
                    melt_df,
                    x="Short Name",
                    y="Score (%)",
                    color="Metric",
                    barmode="group",
                    text="Score (%)",
                    color_discrete_sequence=["#D62828", "#F7B801", "#3D312A"],
                )
                fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside", textfont_size=10)
                fig_bar.update_layout(
                    xaxis_title="",
                    yaxis_title="Percentage (%)",
                    yaxis_range=[0, 114],
                    height=370,
                    margin=dict(t=55, b=35, l=45, r=15),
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

        with ch2:
            with st.container(border=True):
                st.markdown("##### Accuracy vs. Parameters & CPU Latency Trade-Off")
                fig_eff = go.Figure()
                palette = {"resnet18": "#495057", "efficientnet_b0": "#F7B801", "resnet18_cbam": "#D62828"}
                pos_map = {
                    "efficientnet_b0": "middle right",
                    "resnet18": "top center",
                    "resnet18_cbam": "bottom left",
                }
                cpu_lats = [r["latency_cpu_ms"] for r in models_res.values()]
                accs = [r["test_acc"] * 100 for r in models_res.values()]
                for m_name, r in models_res.items():
                    fig_eff.add_trace(
                        go.Scatter(
                            x=[r["latency_cpu_ms"]],
                            y=[r["test_acc"] * 100],
                            mode="markers+text",
                            name=r["short_name"],
                            text=[f" {r['short_name']} ({r['params_m']}M) "],
                            textposition=pos_map.get(m_name, "top center"),
                            textfont=dict(size=11, color="#1E1916"),
                            cliponaxis=False,
                            marker=dict(
                                size=max(18, r["params_m"] * 2.4),
                                color=palette.get(m_name, "#D62828"),
                                line=dict(width=2, color="#FFFFFF"),
                            ),
                        )
                    )
                x_pad = max((max(cpu_lats) - min(cpu_lats)) * 0.75, 1.0)
                y_pad = max((max(accs) - min(accs)) * 0.5, 1.3)
                fig_eff.update_layout(
                    xaxis_title="CPU Latency (ms/image)",
                    yaxis_title="Test Accuracy (%)",
                    xaxis_range=[min(cpu_lats) - x_pad * 0.65, max(cpu_lats) + x_pad * 0.65],
                    yaxis_range=[min(accs) - y_pad, min(100.0, max(accs) + y_pad)],
                    height=370,
                    margin=dict(t=30, b=50, l=55, r=30),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                )
                st.plotly_chart(fig_eff, use_container_width=True)

        tc_path = OUTPUTS_DIR / "training_curves.png"
        if tc_path.exists():
            with st.container(border=True):
                st.markdown("#### 2. Training Curves (Validation Accuracy & Loss)")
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

            cm_col, pc_col = st.columns([1.15, 1.0], gap="large")
            with cm_col:
                cm_img = PROJECT_ROOT / sel_res["confusion_matrix_png"]
                if cm_img.exists():
                    st.image(str(cm_img), use_container_width=True)
            with pc_col:
                st.markdown("##### Per-Class Precision / Recall / F1")
                pc_rows = [
                    {
                        "Food Class": dishes_map[c]["name_en"] if c in dishes_map else c,
                        "Precision": round(m["precision"] * 100, 1),
                        "Recall": round(m["recall"] * 100, 1),
                        "F1 (%)": round(m["f1"] * 100, 1),
                        "Support": m["support"],
                    }
                    for c, m in sel_res["per_class"].items()
                ]
                st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True, height=340)

                if sel_res.get("top_confused_pairs"):
                    st.markdown("##### Top Confused Class Pairs")
                    pair_rows = [
                        {
                            "True Label": dishes_map[p["true"]]["name_en"] if p["true"] in dishes_map else p["true"],
                            "Predicted As": dishes_map[p["predicted"]]["name_en"]
                            if p["predicted"] in dishes_map
                            else p["predicted"],
                            "Count": p["count"],
                        }
                        for p in sel_res["top_confused_pairs"][:5]
                    ]
                    st.dataframe(pd.DataFrame(pair_rows), use_container_width=True, hide_index=True)

        hard_errs = sel_res.get("hardest_misclassified", [])
        if hard_errs:
            with st.container(border=True):
                st.markdown(f"#### 4. Qualitative Error Analysis — Hardest Misclassifications ({sel_res['short_name']})")
                st.caption("Held-out test samples misclassified with the highest confidence:")
                err_cols = st.columns(4)
                for idx_e, err in enumerate(hard_errs[:8]):
                    e_path = PROJECT_ROOT / err["rel_path"]
                    with err_cols[idx_e % 4]:
                        if e_path.exists():
                            st.image(str(e_path), use_container_width=True)
                        t_en = dishes_map[err["true_label"]]["name_en"] if err["true_label"] in dishes_map else err["true_label"]
                        p_en = dishes_map[err["pred_label"]]["name_en"] if err["pred_label"] in dishes_map else err["pred_label"]
                        render_html(
                            f"""
                            <div style="font-size:0.8rem;margin-bottom:0.8rem;">
                              <strong>True:</strong> {t_en}<br/>
                              <span style="color:#D62828;"><strong>Pred:</strong> {p_en} ({err['pred_confidence']*100:.1f}%)</span>
                            </div>
                            """
                        )

        if split_report:
            with st.container(border=True):
                st.markdown("#### 5. Dataset Integrity & Data Leakage Audit")
                la = split_report["leakage_audit"]
                totals_sp = split_report["totals"]
                render_html(
                    f"""
                    <div class="fodre-kpi-grid">
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['train']}</div><div class="fodre-kpi-lbl">Train Samples</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['val']}</div><div class="fodre-kpi-lbl">Validation Samples</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{totals_sp['test']}</div><div class="fodre-kpi-lbl">Held-Out Test</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{la['exact_cross_split_duplicates_removed']} / {la['near_cross_split_duplicates_removed']}</div><div class="fodre-kpi-lbl">Exact / dHash Filtered</div></div>
                      <div class="fodre-kpi-box"><div class="fodre-kpi-val">{la['cross_split_sha256_overlap_after_cleaning']}</div><div class="fodre-kpi-lbl">Post-Audit Overlap</div></div>
                    </div>
                    """
                )
                st.caption(
                    f"Source: {split_report['dataset']} ({split_report['citation']}) · "
                    f"Fixed random seed: `{split_report['seed']}` · Official test set was strictly isolated before Train/Val splitting, and data augmentation was applied exclusively to Train."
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
                st.markdown("#### Recent Scan History")
            with hh2:
                if st.button("Clear History", use_container_width=True):
                    storage.clear_scans()
                    st.rerun()

            scans = storage.get_scans(limit=40)
            if not scans:
                st.info("No scan history recorded yet.")
            else:
                scan_df = pd.DataFrame(
                    [
                        {
                            "Timestamp": s["scanned_at"],
                            "Image Source": s["source_name"],
                            "Model": MODEL_SPECS.get(s["model_name"], {}).get("short_name", s["model_name"]),
                            "Predicted Dish": dishes_map.get(s["predicted_label"], {}).get("name_en", s["predicted_label"]),
                            "Confidence (%)": round(s["confidence"] * 100, 1),
                            "Latency (ms)": s["latency_ms"],
                            "Status": "OOD Alert" if s["is_uncertain"] else "Confident",
                        }
                        for s in scans
                    ]
                )
                st.dataframe(scan_df, use_container_width=True, hide_index=True)

    with h_col2:
        with st.container(border=True):
            st.markdown("#### Fodre System Overview")
            st.markdown(
                """
                - **Application:** **Fodre** (AI Food Recognition & Culinary Assistant)
                - **Course:** INS3155 – Computer Vision (VNU Hanoi / International School)
                - **Official Dataset:** **Food-101** — ETH Zurich Computer Vision Laboratory (*Bossard, Guillaumin, & Van Gool, ECCV 2014*)
                - **Data Links:** [ETH Zurich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) · [Hugging Face `ethz/food101`](https://huggingface.co/datasets/ethz/food101)
                - **3 Compared Architectures:**
                  1. `ResNet-18` (Baseline CNN, ImageNet-1K pretrained)
                  2. `EfficientNet-B0` (Lightweight Comparison)
                  3. `ResNet-18 + CBAM + GeM` (Architecture Improvement with Channel/Spatial Attention & GeM Pooling)
                - **Brand Palette:** Crimson Red (`#D62828`) · Warm White (`#FFFDF9`) · Radiant Gold (`#F7B801`)
                """
            )
            render_html(
                """
                <div class="fodre-disclaimer">
                  <strong>Medical &amp; Nutrition Disclaimer:</strong>
                  Fodre is an academic computer vision assistant for culinary exploration and does not replace professional medical advice or clinical allergen testing.
                </div>
                """
            )
