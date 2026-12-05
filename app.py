"""
app.py - Streamlit dashboard: single-car inspection + macro market context.

Three input modes:
  1. Manual Search (default, works immediately - no CV model needed):
     free-text fuzzy search or brand/model browse over data/car_specs.csv.
  2. Photo Recognition (requires models/car_resnet50.pth from train.py):
     upload a car photo -> ResNet50 predicts one of 196 Stanford Cars
     labels -> the label is fuzzy-matched to a spec sheet row.
     If the weights are missing the app shows a friendly notice and
     invites the user to use Manual Search instead of crashing.
  3. AI Car Advisor (RAG):
     natural-language car search -> FAISS retrieves top-K matches via
     multilingual MiniLM embeddings -> HKUST GPT-4o-mini filters specs
     and recommends best fits.
     If the index files or API key are missing the app shows a friendly
     notice instead of crashing.

For the selected car the dashboard shows:
  - spec metrics (HP, torque, 0-100, fuel, HP/litre, efficiency score)
  - the macro *Horsepower vs Fuel Consumption* scatter with the car as a
    prominent STAR marker
  - market percentile rankings (HP, acceleration, fuel economy)
  - HP-per-litre vs brand average and top market competitors
  - one-click AI RAG competitor recommendation (when API key is provided)

Run from the project root:  streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from PIL import Image

from utils.specs_matcher import (
    load_specs,
    match_car,
    search_cars,
    percentile_rank,
    brand_average,
)
from utils.rag_advisor import CarRAGAdvisor

MODEL_PATH = os.path.join("models", "car_resnet50.pth")
FAISS_INDEX_PATH = os.path.join("models", "car_faiss.index")
ENRICHED_CSV_PATH = os.path.join("data", "car_specs_enriched.csv")

MODE_MANUAL = "manual"
MODE_IMAGE = "image"
MODE_RAG = "rag"

GOLD = "#FFD700"

# ----------------------------------------------------------------- page setup
st.set_page_config(
    page_title="Car Vision Analytics & AI Advisor",
    page_icon="🚗",
    layout="wide",
)


@st.cache_data
def get_specs() -> pd.DataFrame:
    """Load & standardize the spec table once (cached across reruns)."""
    return load_specs("data/car_specs.csv")

@st.cache_resource
def get_rag_advisor(api_key: str) -> CarRAGAdvisor:
    """Load & cache the FAISS index, embedding model, and OpenAI client once."""
    return CarRAGAdvisor(
        index_path=FAISS_INDEX_PATH,
        csv_path=ENRICHED_CSV_PATH,
        api_key=api_key,
    )

# --------------------------------------------------------------- input modes
# 1. Manual search / browse
def manual_picker(specs: pd.DataFrame) -> pd.Series | None:
    """Free-text fuzzy search OR brand->model browse. Always available."""
    st.subheader("🔍 Manual car selector")
    st.markdown(
        "Search free text (e.g. *BMW M3*, *Ferrari 458*) or browse by brand — "
        "this mode works **immediately**, no trained CV model required."
    )

    query = st.text_input(
        "Search a car", placeholder="e.g. Porsche 911 GT3"
    ).strip()

    if len(query) >= 2:
        results = search_cars(query, specs, n=12)
        if not results:
            st.warning("No match found — try a shorter query or browse below.")
        else:
            options = [
                f"{row['full_name']}  ·  {row['engine_type']}  ·  "
                f"{int(row['year']) if pd.notna(row['year']) else 'n/a'}"
                f"  (match {score:.0f}%)"
                for row, score in results
            ]
            choice = st.selectbox("Best matches", options)
            return results[options.index(choice)][0]

    # Browse fallback: brand -> model/variant
    makes = sorted(specs["make"].unique())
    default_make = makes.index("BMW") if "BMW" in makes else 0
    make = st.selectbox("Brand", makes, index=default_make)
    cars = sorted(specs.loc[specs["make"] == make, "full_name"].unique())
    full_name = st.selectbox("Model / variant", cars)
    rows = specs[specs["full_name"] == full_name]
    return rows.iloc[0]


# 2. Photo recognition
def load_cv_model(path: str):
    """Load ResNet50 checkpoint (weights + class names). Cached as a resource."""
    import torch
    from torchvision import models, transforms

    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt["classes"]
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tfm = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(ckpt.get("imagenet_mean"),
                                 ckpt.get("imagenet_std")),
        ]
    )
    return model, tfm, classes

@st.cache_resource
def _cached_cv_model(path: str, _mtime: float):
    return load_cv_model(path)

def predict_topk(model, tfm, classes, pil_img, topk: int = 5):
    import torch

    x = tfm(pil_img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits[0], dim=0)
    values, indices = torch.topk(probs, topk)
    return [(classes[i], float(p)) for p, i in zip(values, indices)]

def image_recognizer(specs: pd.DataFrame) -> pd.Series | None:
    """Photo upload -> ResNet50 inference -> fuzzy link to spec sheet."""
    st.subheader("📷 Photo recognition")

    model_exists = os.path.exists(MODEL_PATH)
    if not model_exists:
        st.info(
            "ℹ️ **No trained model yet** (`models/car_resnet50.pth` not found). "
            "Run `train.py` on Google Colab (see README, ~15 min on GPU) and "
            "drop the resulting file into the `models/` folder to unlock this "
            "mode. Meanwhile, **Manual Search works right now** — switch the "
            "mode in the sidebar."
        )

    uploaded = st.file_uploader(
        "Upload a car photo", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded is None:
        return None
    if not model_exists:
        st.warning("Cannot run inference without the trained weights — "
                   "please use Manual Search.")
        return None

    try:
        import torch  # noqa: F401  (torch is only needed in this mode)
    except ImportError:
        st.error("`torch`/`torchvision` are not installed. "
                 "Install them via `pip install -r requirements.txt`.")
        return None

    try:
        model, tfm, classes = _cached_cv_model(
            MODEL_PATH, os.path.getmtime(MODEL_PATH)
        )
    except Exception as exc:  # corrupted / incompatible checkpoint
        st.error(f"Failed to load the CV model: {exc}")
        return None

    img = Image.open(uploaded)
    st.image(img, caption="Uploaded photo", use_container_width='stretch')

    preds = predict_topk(model, tfm, classes, img)
    top_label, top_conf = preds[0]
    st.success(f"Identified as **{top_label}** "
               f"({top_conf * 100:.1f}% confidence)")
    st.dataframe(
        pd.DataFrame(preds, columns=["Prediction", "Probability"])
        .style.format({"Probability": "{:.2%}"}),
        use_container_width='stretch',
        hide_index=True,
    )

    row, score = match_car(top_label, specs)
    if row is None or score < 40:
        st.warning(
            "Couldn't confidently link this prediction to the spec sheet "
            "(the Stanford Cars label may not have a counterpart in the "
            "Kaggle dataset). Falling back — please pick the car manually."
        )
        return manual_picker(specs)
    st.caption(f"Linked to spec-sheet entry **{row['full_name']}** "
               f"(fuzzy match {score:.0f}%)")
    return row


# 3. AI RAG Advisor
def rag_advisor_mode() -> None:
    """Natural-language semantic car search + LLM reasoning mode."""
    st.subheader("🤖 AI Smart Car Spec Advisor (RAG)")
    st.markdown(
        "Describe your car-buying needs in natural language. The system uses **FAISS vector search** "
        "to retrieve the closest matching models from the database, followed by an **LLM** for strict criteria filtering and expert recommendations."
    )

    if not (os.path.exists(FAISS_INDEX_PATH) and os.path.exists(ENRICHED_CSV_PATH)):
        st.error(
            f"Vector index files not found (`{FAISS_INDEX_PATH}` or `{ENRICHED_CSV_PATH}`). "
            "Please run the index-building script first to generate the index files."
        )
        return

    api_key = st.session_state.get("hkust_api_key", "")
    gpt_model = st.session_state.get("gpt_model", "gpt-4o-mini")
    top_k = st.session_state.get("rag_top_k", 10)

    if not api_key:
        st.info("👈 Please enter your **HKUST / OpenAI API Key** in the left sidebar to launch the AI Advisor.")
        return

    advisor = get_rag_advisor(api_key)

    user_query = st.text_input(
        "Describe the car specifications or features you are looking for:",
        placeholder="e.g., I want a fuel-efficient, manual transmission wagon or SUV suitable for family road trips"
    ).strip()

    if st.button("🔍 Analyze & Recommend", type="primary") and user_query:
        with st.spinner(f"Retrieving and analyzing from {len(advisor.df):,} car records..."):
            answer, matched_cars = advisor.ask(
                user_query, top_k=top_k, gpt_model=gpt_model
            )

        st.subheader("💡 AI Advisor Recommendation & Analysis")
        st.markdown(answer)

        with st.expander(f"📊 View Raw Data of Top {top_k} Candidate Cars Retrieved by FAISS"):
            display_cols = [
                c for c in [
                    "make", "model", "year", "horsepower",
                    "fuel_l100km", "similarity_score", "doc_text"
                ]
                if c in matched_cars.columns
            ]
            st.dataframe(matched_cars[display_cols], use_container_width="stretch")


# ----------------------------------------------------------------- analytics
def _fmt(value, suffix: str = "", decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:,.{decimals}f}{suffix}"


def render_car_analytics(row: pd.Series, specs: pd.DataFrame) -> None:
    """Spec metrics + market-position visualizations for one car."""
    st.header(f"🏁 {row['full_name']}")
    st.caption(
        f"{row['make']} · {row['model']} · "
        f"{int(row['year']) if pd.notna(row['year']) else 'n/a'} · "
        f"{row['engine_type']} · {row['fuel_type']} · {row['drive_type']}"
    )

    # --- headline metrics -------------------------------------------------
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Horsepower", _fmt(row["horsepower"], " HP", 0))
    c2.metric("Torque", _fmt(row["torque_nm"], " Nm", 0))
    c3.metric("0–100 km/h", _fmt(row["accel_0_100_s"], " s"))
    c4.metric("Fuel consumption", _fmt(row["fuel_l100km"], " L/100km"))
    c5.metric("Power-to-liter", _fmt(row["hp_per_liter"], " HP/L"))
    c6.metric("Efficiency score", _fmt(row["efficiency_score"], " / 100", 0),
              help="0–100 blend: 40% HP per litre, 30% acceleration, "
                   "30% fuel economy (higher = better).")

    st.divider()

    # --- macro scatter with star marker ------------------------------------
    st.subheader("Market position — Horsepower vs Fuel Consumption")
    if np.isnan(row["fuel_l100km"]) or np.isnan(row["horsepower"]):
        st.info("This car lacks fuel/HP data, so it cannot be placed on the "
                "scatter plot (common for EVs and rare classics).")
    else:
        market = specs.dropna(subset=["horsepower", "fuel_l100km"])
        fig = go.Figure()
        for engine_type, group in market.groupby("engine_type"):
            fig.add_trace(
                go.Scatter(
                    x=group["fuel_l100km"],
                    y=group["horsepower"],
                    mode="markers",
                    name=str(engine_type),
                    opacity=0.35,
                    text=group["full_name"],
                    hovertemplate="%{text}<extra>" + str(engine_type) +
                                  "</extra>",
                    marker=dict(size=6),
                )
            )
        # The star of the show: the inspected car
        fig.add_trace(
            go.Scatter(
                x=[row["fuel_l100km"]],
                y=[row["horsepower"]],
                mode="markers",
                name=str(row["full_name"]),
                text=[row["full_name"]],
                hovertemplate="%{text}<extra>selected car</extra>",
                marker=dict(
                    symbol="star", size=26, color=GOLD,
                    line=dict(color="#333", width=2),
                ),
            )
        )
        fig.update_layout(
            template="plotly_white", height=620,
            xaxis_title="Fuel consumption (L/100km)",
            yaxis_title="Horsepower (HP)",
            legend_title="Engine type",
        )
        st.plotly_chart(fig, use_container_width='stretch')

    # --- percentile rankings ------------------------------------------------
    st.subheader("Market percentile rankings")
    p_hp = percentile_rank(specs["horsepower"], row["horsepower"])
    p_accel = percentile_rank(specs["accel_0_100_s"], row["accel_0_100_s"])
    p_fuel = percentile_rank(specs["fuel_l100km"], row["fuel_l100km"])

    faster_than = 100 - p_accel if not np.isnan(p_accel) else np.nan
    thriftier_than = 100 - p_fuel if not np.isnan(p_fuel) else np.nan

    p1, p2, p3 = st.columns(3)
    p1.metric("Horsepower", f"{p_hp:.0f}th percentile",
              help="Share of the market with less power.")
    p2.metric("Acceleration", f"faster than {faster_than:.0f}% of market",
              help="Based on 0–100 km/h time (lower = faster).")
    p3.metric("Fuel economy", f"thriftier than {thriftier_than:.0f}% of market",
              help="Based on L/100km (lower = more economical).")

    b1, b2, b3 = st.columns(3)
    for col_bar, value, label in (
        (b1, p_hp, "Horsepower"),
        (b2, faster_than, "Acceleration (faster than market)"),
        (b3, thriftier_than, "Fuel economy (better than market)"),
    ):
        if not np.isnan(value):
            col_bar.progress(min(value, 100.0) / 100.0, text=label)
        else:
            col_bar.caption(f"{label}: no data")

    # --- power density vs brand average & competitors ------------------------
    st.subheader("Power-to-liter (HP/L) — brand average & top competitors")
    if np.isnan(row["hp_per_liter"]):
        st.info("No displacement data for this car (likely an EV), so "
                "HP-per-litre comparisons are not available.")
    else:
        b_avg = brand_average(specs, row["make"])
        competitors = (
            specs.dropna(subset=["hp_per_liter"])
            .loc[lambda d: d["make"] != row["make"]]
            .nlargest(5, "hp_per_liter")
        )
        labels = [str(row["full_name"]), f"{row['make']} brand average"]
        values = [float(row["hp_per_liter"]),
                  float(b_avg) if not np.isnan(b_avg) else 0.0]
        colors = [GOLD, "#4C72B0"]
        for _, comp in competitors.iterrows():
            labels.append(f"{comp['make']} {comp['model']} (top market)")
            values.append(float(comp["hp_per_liter"]))
            colors.append("#88B04B")

        fig2 = go.Figure(
            go.Bar(
                x=values, y=labels, orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
            )
        )
        fig2.update_layout(
            template="plotly_white", height=420,
            xaxis_title="HP per litre of displacement",
            yaxis_title=None,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig2, use_container_width='stretch')
        st.caption("Gold = selected car · blue = its brand average · "
                   "green = five highest specific-output cars on the market.")
        
    # --- one-click AI search for class competitors of the current car ------------
    st.divider()
    st.subheader(f"🤖 Let AI Analyze Class Competitors for {row['full_name']}")
    api_key = st.session_state.get("hkust_api_key", "")
    if not api_key:
        st.caption("💡 Enter your API Key in the left sidebar to let AI recommend competitors with similar specs in one click.")
    elif os.path.exists(FAISS_INDEX_PATH) and os.path.exists(ENRICHED_CSV_PATH):
        if st.button(f"✨ Find Alternative Models with Similar Specs to {row['full_name']}"):
            advisor = get_rag_advisor(api_key)
            auto_query = (
                f"I am currently looking at the {row['full_name']} (approx. {row['horsepower']} HP, "
                f"fuel consumption {row['fuel_l100km']} L/100km, {row['drive_type']}). "
                "Please recommend and compare 3 competitors from other brands in the database with the closest specs and market positioning."
            )
            with st.spinner("AI is retrieving class competitors and writing a comparison analysis..."):
                answer, _ = advisor.ask(auto_query, top_k=10)
            st.markdown(answer)


# --------------------------------------------------------------------- main
def main() -> None:
    st.title("🚗 Car Vision Analytics")
    st.markdown(
        "Computer-vision car identification + macro market analytics: "
        "inspect any car against ~30,000 models from 124 brands."
    )

    if not os.path.exists("data/car_specs.csv"):
        st.error("`data/car_specs.csv` not found — download the Kaggle "
                 "*Car Specification Dataset* and place it there "
                 "(see README).")
        return

    specs = get_specs()

    with st.sidebar:
        st.header("Input mode")
        mode = st.radio(
            "How do you want to pick a car?",
            [MODE_MANUAL, MODE_IMAGE, MODE_RAG],
            format_func={
                MODE_MANUAL: "🔍 Manual search / browse",
                MODE_IMAGE: "📷 Photo recognition",
                MODE_RAG: "🤖 AI RAG Advisor",
            }.get,
        )
        st.caption(
            f"Spec database: {len(specs):,} cars · "
            f"{specs['make'].nunique()} brands"
        )
        st.caption(
            "Photo recognition needs `models/car_resnet50.pth` — "
            "train it with `train.py` on Google Colab."
        )

        # Add AI Advisor Settings section to the sidebar
        st.divider()
        st.header("🤖 AI Advisor Settings")
        st.text_input(
            "HKUST / OpenAI API Key",
            type="password",
            key="hkust_api_key",
            help="Enter your API key to enable the 'AI RAG Advisor' and the 'Class Competitor Analysis' at the bottom of the single-car page."
        )
        if mode == MODE_RAG:
            st.selectbox("Select GPT Model", ["gpt-4o-mini", "gpt-4o"], key="gpt_model")
            st.slider("FAISS Retrieval Candidates (Top-K)", 3, 20, 10, key="rag_top_k")


    if mode == MODE_MANUAL:
        row = manual_picker(specs)
    elif mode == MODE_IMAGE:
        row = image_recognizer(specs)
    elif mode == MODE_RAG:
        rag_advisor_mode()
        return

    
    if row is None:
        st.stop()

    st.divider()
    render_car_analytics(row, specs)


if __name__ == "__main__":
    main()
