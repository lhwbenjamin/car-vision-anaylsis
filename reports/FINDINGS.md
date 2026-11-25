# Macro Market Analysis & ML Findings

This report summarizes the exploratory data analysis, engine technology comparisons, and feature importance findings from [`analysis.ipynb`](../analysis.ipynb).

---

## 1. Performance vs. Economy Frontier

### Horsepower vs. Fuel Consumption
![Horsepower vs Fuel Consumption](figures/hp_vs_fuel.png)

* **Diminishing returns past 250 HP:** Horsepower and fuel consumption form a curve that bends sharply upward—beyond roughly **250 HP**, each extra horsepower costs progressively more fuel.
* **The Hybrid sweet spot:** Hybrids occupy the economical low-left zone while remaining competitive on power output.

### Engine Displacement vs. Acceleration (0–100 km/h)
![Displacement vs Acceleration](figures/displace_vs_acc.png)

* **Power-to-sprint relationship:** Larger engine displacement drives faster 0–100 km/h times, though forced induction allows smaller-displacement engines to match larger traditional engines.

---

## 2. Technology & Brand Efficiency

### Specific Output by Engine Technology & Brand (`HP/L`)
![Engine Technology and Brand Leaderboards](figures/tech_brand_leaderboard.png)

* **Forced induction vs. Naturally Aspirated:** Turbocharged and supercharged engines clearly out-punch naturally aspirated ones (**67.8 HP/L** median) on specific output.
* **Hybrid specific output:** Hybrids match forced induction (**99.2 HP/L** median) as total combined system power is divided by ICE displacement.
* **Hypercar & performance leaders:** At the brand level, hypercar and dedicated performance marques—such as **Koenigsegg**, **McLaren**, and **Mercedes-AMG**—lead the pack at **over 140 median HP/L**.

---

## 3. Feature Importance (Random Forest & XGBoost)

![Random Forest and XGBoost Feature Importance](figures/feature_importance.png)

Tree-based ensemble models (`RandomForestRegressor` and `XGBRegressor`) were trained to identify which vehicle specifications most strongly govern real-world performance and fuel economy:

* **What drives acceleration:** **Horsepower** is the primary driver of 0–100 km/h acceleration times.
* **What drives fuel consumption:** **Engine displacement** (alongside cylinder count) dictates baseline fuel consumption (L/100km).

---

## 4. Explore Individual Cars

Launch the interactive dashboard from the project root to inspect any vehicle against these market trends:

```bash
streamlit run app.py
```

* Browse any car in **Manual Search mode** (or upload a photo once `train.py` has produced `models/car_resnet50.pth`).
* View the selected car highlighted with a **gold star (⭐)** on the horsepower-vs-fuel scatter, alongside its market percentile rankings and HP-per-litre comparison against brand averages and top competitors.
