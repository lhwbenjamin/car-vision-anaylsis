# Car Vision Analytics

**Computer Vision + Tabular Data Science + Multilingual RAG** — identify a single car from a photo (ResNet50 on Stanford Cars, 196 classes), inspect it against a macro market analysis of ~26,400+ cleaned cars from 124 brands (Kaggle *Car Specification Dataset*), or ask an **AI Car Advisor (RAG)** in natural language (English/Chinese) to filter specs and recommend matching vehicles.

> Works **out of the box in Manual Search mode** — photo-recognition unlocks after training on Colab, and the **AI Car Advisor (RAG)** unlocks after a one-time local FAISS index build + API key setup.

---

## How it works

1. **Train (Optional, Colab GPU):** `train.py` fine-tunes ResNet50 on 196 car models and saves the weights + labels to `models/car_resnet50.pth`.
2. **Build Vector Index (Optional, Local CPU):** `build_rag_index.py` aligns cleaned specs with natural-language descriptions, encodes them into 384-dim embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and saves a fast `FAISS` inner-product index (`models/car_faiss.index`).
2. **Inspect (`app.py`):** Upload a photo (uses the ResNet50 model) or search manually. `specs_matcher.py` fuzzy-matches the car name to `car_specs.csv` and plots its market rankings.
3. **Analyze (`analysis.ipynb`):** Cleans all ~30,000 car specs, generates market trade-off charts, and trains Random Forest & XGBoost models to predict fuel consumption and acceleration.

## Project structure

```
car-vision-analytics/
├── data/
│   ├── car_specs.csv            # Kaggle "Car Specification Dataset" (you place it here)
│   └── car_specs_enriched.csv   # aligned specs + NLP text descriptions (created by build_rag_index.py)
├── models/
│   ├── car_resnet50.pth         # trained CV checkpoint (created by train.py on Colab)
│   ├── car_vectors.npy          # raw 384-dim float32 embedding matrix backup (created by build_rag_index.py)
│   └── car_faiss.index          # 384-dim FAISS vector index (created by build_rag_index.py)
├── reports/
│   ├── figures/
│   └── FINDINGS.md              # anaylsis.ipynb findings and outputs
├── utils/
│   ├── parses.py                # raw CSV parsing, unit standardization, and NLP feature extraction
│   ├── specs_matcher.py         # CSV cleaning, fuzzy matching, engineered features
│   ├── nlp_extractor.py         # regex NLP extraction + row_to_text
│   └── rag_advisor.py           # FAISS retrieval + OpenAI/HKUST LLM reasoning pipeline
├── train.py                     # ResNet50 transfer learning (run on Colab GPU)
├── analysis.ipynb               # macro market analysis + tabular ML
├── build_rag_index.py           # offline embedding & FAISS index builder (run once locally)
├── app.py                       # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 1 · Setup

1. **Get the tabular dataset**
   Download [`usefashrfi/car-specification-dataset`](https://www.kaggle.com/datasets/usefashrfi/car-specification-dataset) from Kaggle (~30,000 cars, 124 brands) and save it as:

   ```
   data/car_specs.csv
   ```

2. **Install dependencies** (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

> `torch` is only needed for photo mode / training — tabular analytics and the RAG advisor run on CPU.

## 2 · Run the analytics (no CV model needed)

**Notebook — macro market analysis & ML**

```bash
jupyter notebook analysis.ipynb     # run from the project root
```

Cleans/standardizes the ~54 raw columns (cc→L, mixed MPG/L-100km formats, lbs→kg), engineers `hp_per_liter`, then:
- trade-off scatters: *Horsepower vs Fuel Consumption*, *Displacement vs Acceleration*
- brand & engine-technology leaderboards (Turbo vs Naturally Aspirated vs Hybrid)
- `RandomForestRegressor` + `XGBRegressor` predicting **fuel consumption** and **acceleration** (R², RMSE, feature importances)

> [!TIP]
> **Don't want to run the notebook?** View all exported charts, macro market insights, and feature importance results directly in **[`reports/FINDINGS.md`](reports/FINDINGS.md)**.

**Dashboard — single-car inspection**

```bash
streamlit run app.py
```

Use **Manual Search mode** right away: free-text search (*"BMW M3"*, *"Ferrari 458"*) or browse brand → model. You get:
- spec metrics incl. **Power-to-Liter (HP/L)** and a normalized **Performance Efficiency Score** (40% HP/L + 30% acceleration + 30% fuel economy)
- the car as a **gold star ⭐** on the horsepower-vs-fuel-consumption market scatter
- market percentile rankings (HP, acceleration, fuel economy)
- HP-per-litre vs **its brand average** and the **top-5 specific-output cars** on the market
- **one-click AI competitor recommendation** at the bottom of the inspection view (when RAG index & API key are provided)

## 3 · Unlock photo recognition (optional, Google Colab)

`train.py` fine-tunes an ImageNet-pretrained **ResNet50** on [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) (196 classes): phase 1 trains the fresh classifier head, phase 2 fine-tunes all layers.

1. Open [colab.research.google.com](https://colab.research.google.com), choose a **GPU runtime** (`Runtime → Change runtime type → T4 GPU`).
2. Upload `train.py` (or clone the repo) into the Colab machine, then:

   ```bash
   !pip install torch torchvision datasets
   !python train.py
   ```

3. When training finishes, download `models/car_resnet50.pth` from Colab and place it into your local `models/` folder.

The checkpoint contains the weights **and the class-label mapping**, so `app.py` can translate predictions into names like *"Ferrari 458 Italia Coupe 2012"* and fuzzy-match them to a spec-sheet row. Until the file exists, the dashboard simply shows a friendly notice and points you to Manual Search.

## 4 · Unlock AI Car Advisor (RAG) (optional, Local CPU)

Combines **dense vector retrieval** with an **LLM reasoning layer** so users can query the spec database in natural language (including Chinese, English, or mixed queries) with strict numerical filtering (e.g., *"2018+ manual SUV under 7.5 L/100km"*).

1. **Build the FAISS vector index** (one-time offline step, ~40 min on CPU after first model download):

   ```bash
   python build_rag_index.py
   ```

   This preserves original row indices (`org_idx`) during spec cleaning so `car_specs_enriched.csv` aligns 1:1 with the 384-dim normalized `float32` vectors stored in `models/car_faiss.index`.

2. **Provide your API Key & launch the app:**
   Run `streamlit run app.py`, switch to **🤖 AI RAG Advisor** in the sidebar, and enter your **HKUST Azure-OpenAI / OpenAI API Key** (or pre-set `HKUST_API_KEY` / `OPENAI_API_KEY` as an environment variable).

---

## Data pipeline notes

| Raw CSV (examples) | Standardized column | Parsing rule |
|---|---|---|
| `Company` / `Serie` / `Model` | `make` / `model` / `full_name` | strip text |
| `Model` `"AC Ace (1993-1996)"` | `year` | range midpoint |
| `Displacement` `"4942 cm3"` | `displacement_l` | cc → litres |
| `Power(HP)` `"260 HP @ 5250 RPM"` | `horsepower` | first number; BHP/KW fallbacks |
| `Torque(Nm)` `"434 Nm @ 3250 RPM"` | `torque_nm` | lb-ft × 1.356 fallback |
| `Acceleration 0-62 Mph (0-100 kph)` `"5.6 s"` | `accel_0_100_s` | seconds |
| `Combined mpg` `"27.4 mpg US (8.6 L/100Km)"` | `fuel_l100km` | explicit L/100km wins, else 235.215/mpg; City/Highway/WLTP fallback chain |
| `Unladen Weight` `"3175 lbs (1440 kg)"` | `curb_weight_kg` | metric parenthetical preferred |
| `Fuel System` / `Specification summary` / electric columns | `engine_type` | Electric / Hybrid / Turbo / Supercharged / Naturally Aspirated |
| — | `hp_per_liter` | `horsepower / displacement_l` |
| — | `efficiency_score` | winsorized min-max blend, 0–100 |

## Tech stack

PyTorch · torchvision (ResNet50 transfer learning) · Hugging Face `datasets` · `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) · FAISS · OpenAI SDK (`gpt-4o-mini`)· pandas / numpy / scikit-learn / XGBoost · plotly / seaborn / matplotlib · rapidfuzz · Streamlit

## Data credits

- **Images:** Stanford Cars dataset (Krause et al., 2013) via [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) — 196 classes.
- **Specs:** Kaggle [*Car Specification Dataset*](https://www.kaggle.com/datasets/usefashrfi/car-specification-dataset) by `usefashrfi` (~30k cars, 124 brands).
