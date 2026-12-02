# Macro Market Analysis & ML Findings

This report summarizes the exploratory data analysis, engine technology comparisons, physics-based feature engineering, and machine learning findings from [`analysis.ipynb`](../analysis.ipynb).

---

### Horsepower vs. Fuel Consumption (250 HP Inflection & Pareto Frontier)
![Horsepower vs Fuel Consumption](figures/hp_vs_fuel_pareto.png)
* **Piecewise fuel penalty around 250 HP:** Splitting the regression at the **250 HP** inflection point reveals that below 250 HP, every additional +100 HP increases average fuel consumption by **+1.68 L/100km** (+1.72 L/100km across all non-zero records). Above 250 HP, the marginal fuel penalty flattens to **+1.20 L/100km** per +100 HP (+1.18 L/100km across all non-zero records) due to high-efficiency forced induction and hybrid assistance.
* **Pareto Frontier by engine technology:** Mapping the upper-left efficiency boundary across each engine type shows that **Hybrid / PHEV powertrains** (e.g., *Porsche Cayenne Turbo E-Hybrid*, *Ferrari 296 GTB*) break past traditional combustion limits—delivering 575 HP-class performance at minimal fuel consumption and outperforming Naturally Aspirated and Supercharged frontiers.

### Engine Displacement vs. Acceleration (0–100 km/h)
![Displacement vs Acceleration](figures/displace_vs_acc.png)

* **Limitations of raw displacement:** While larger engine displacement generally correlates with faster 0–100 km/h times ($r = -0.584$, $R^2 = 0.342$), modern forced induction and electric torque allow smaller-displacement engines to match or beat larger traditional engines, while heavy SUVs remain penalized by curb weight.

### Power-to-Weight Ratio (`hp_per_ton`) vs. Acceleration (0–100 km/h)
![Power-to-Weight vs Acceleration](figures/hp_per_ton_vs_acc.png)

* **Nearly 2× stronger explanatory power:** Normalizing output by curb weight (`hp_per_ton`) yields a strong negative correlation of **$r = -0.788$** and explains **62.1% ($R^2 = 0.621$)** of 0–100 km/h variance—nearly double the explanatory power of raw displacement ($R^2 = 0.342$, a **+27.9%** gain).

---

## 2. Technology & Brand Efficiency

### Specific Output by Engine Technology & Overall Brand (`HP/L`)
![Engine Technology and Brand Leaderboards](figures/tech_brand_leaderboard.png)

* **Forced induction vs. Naturally Aspirated:** Turbocharged and supercharged engines clearly out-punch naturally aspirated ones (**67.8 HP/L** median) on specific output.
* **Hybrid specific output:** Hybrids match forced induction (**99.2 HP/L** median) as total combined system power is divided by ICE displacement.
* **Hypercar & performance leaders:** Across all brands, hypercar and dedicated performance marques—such as **Koenigsegg**, **McLaren**, and **Mercedes-AMG**—lead the pack at **over 140 median HP/L**.

### Mass-Market Brand Efficiency by Fuel Type (`Median HP/L`)
![Mass-Market Brand Leaderboard by Fuel Type](figures/mass_market_hp_per_liter_by_fuel.png)

* **Filtering out exotic outliers:** Removing hypercar and bespoke tuner brands (e.g., Koenigsegg, McLaren, Ferrari, Lamborghini, AMG) and separating powertrains into **Hybrid**, **Petrol**, and **Diesel** highlights real-world engineering efficiency across everyday manufacturers.
* **Powertrain hierarchy:** **Hybrid** and modern turbocharged **Petrol** models dominate the top of each brand's efficiency rankings, whereas **Diesel** powertrains consistently post lower median HP/L due to lower rev ceilings and a tuning focus on low-RPM torque rather than peak horsepower.

---

## 3. Machine Learning Modeling & Feature Impact

Tree-based ensemble models (`RandomForestRegressor` and `XGBRegressor`) were trained on an identical train/test split to quantify how physics-informed features (**`curb_weight_kg`**, **`torque_nm`**, **`hp_per_ton`**, and One-Hot encoded **`drive_type`**) improve predictive accuracy over baseline engine specs (`displacement_l`, `horsepower`, `cylinders`, `year`, `engine_type`).

### Model Accuracy ($R^2$) & Error ($RMSE$) Comparison

| Target Variable | Model | Baseline $R^2$ (No Weight/Torque) | Upgraded $R^2$ (With New Features) | $R^2$ Gain | Upgraded $RMSE$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fuel (`fuel_l100km`)** | **Random Forest** | 0.8831 | **0.9103** | **+0.0272 (+2.72%)** | **0.860 L/100km** |
| **Fuel (`fuel_l100km`)** | **XGBoost** | 0.8686 | **0.9075** | **+0.0388 (+3.88%)** | **0.874 L/100km** |
| **0–100 km/h (`accel_0_100_s`)** | **Random Forest** | 0.8962 | **0.9341** | **+0.0379 (+3.79%)** | **0.814 s** |
| **0–100 km/h (`accel_0_100_s`)** | **XGBoost** | 0.8921 | **0.9374** | **+0.0453 (+4.53%)** | **0.794 s** |

* **All models surpass $R^2 > 0.90$:** Adding vehicle mass, torque, power-to-weight ratio, and drivetrain layout lifts $R^2$ across every experiment—reaching **$R^2 = 0.9374$** ($RMSE = 0.794\text{ s}$) for acceleration with `XGBoost`, and **$R^2 = 0.9103$** ($RMSE = 0.860\text{ L/100km}$) for fuel consumption with `Random Forest`.

### SHAP Feature Attribution (`XGBoost`)

| Fuel Consumption SHAP Summary | 0–100 km/h Acceleration SHAP Summary |
| :---: | :---: |
| ![SHAP Fuel Consumption](figures/shap_fuel.png) | ![SHAP Acceleration](figures/shap_accel.png) |

* **What drives fuel consumption:** High **`curb_weight_kg`** and **`horsepower`** push fuel consumption upward (positive SHAP values), whereas **`engine_type_Hybrid`** exerts the strongest downward pull on fuel usage.
* **What drives acceleration:** High **`hp_per_ton`** strongly drives negative SHAP values (dramatically cutting 0–100 km/h sprint times), while **`drive_type`** (AWD) further reduces launch traction losses.

---

## 4. Residual Analysis & Error Diagnostics (`XGBoost` Top 5 Outliers)

Inspecting the largest prediction errors highlights both **unobserved structural vehicle traits** (aerodynamic drag, commercial gearing, PHEV electric-only test cycles) and **source-data unit anomalies**:

### Top 5 Fuel Consumption (`fuel_l100km`) Prediction Errors

| Vehicle (`full_name`) | Actual | Predicted | Residual (Actual - Pred) | Engineering & Data Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **CHEVROLET Camaro Super Sport (1971-1972)** | 9.30 | 18.73 | **-9.43** | **Source Unit Anomaly:** A 1971 big-block V8 muscle car cannot achieve 9.3 L/100km in reality (likely a US MPG value misrecorded as L/100km). |
| **HONDA CR-V (2007-2009)** | 18.40 | 9.22 | **+9.18** | **Source Data Outlier:** Typical consumption for a 2007–2009 CR-V is ~9–10 L/100km; the model's 9.22 prediction reflects true vehicle physics. |
| **2014 Porsche 918 Spyder** | 3.40 | 12.49 | **-9.09** | **PHEV Regulatory Test Cycle:** Plug-in hybrid hypercar runs on electric power during the initial NEDC/WLTP test phase, yielding a rated floor value despite 880+ HP. |
| **MERCEDES BENZ E-Klasse (W212) (2009-2012)** | 3.40 | 11.83 | **-8.43** | **Diesel-Hybrid Test Floor:** High-efficiency diesel-hybrid variants (e.g., E300 BlueTEC Hybrid) hit the 1st-percentile lower clipping boundary. |
| **ARO 24 (1972-1991)** | 18.40 | 10.35 | **+8.05** | **Off-Road Aero & Drivetrain Drag:** Boxy body-on-frame 1970s 4x4 with heavy transfer-case losses and carbureted fuel delivery consumes far more fuel than modern equivalents. |

### Top 5 0–100 km/h Acceleration (`accel_0_100_s`) Prediction Errors

| Vehicle (`full_name`) | Actual (s) | Predicted (s) | Residual (Actual - Pred) | Engineering & Data Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| **CHRYSLER 200 (2014-2016)** | 19.50 | 6.67 | **+12.83** | **Source Scraping Error:** Model accurately estimates V6 performance at 6.67s; the 19.50s record is an erroneous field entry capped at the 99th-percentile limit. |
| **BMW Z3 Roadster (E36) (1996-2003)** | 19.50 | 8.69 | **+10.81** | **Source Scraping Error:** Real-world Z3 roadsters run 0–100 km/h in ~6.5–10.5s; the model's 8.69s prediction accurately captures its true capability. |
| **AUDI 100 Avant (C3) (1983-1991)** | 13.50 | 8.55 | **+4.95** | **Legacy Transmission Losses:** Early 1980s 3-/4-speed automatic torque converters suffered from high drivetrain slip and wide gear spacing. |
| **CITROEN Berlingo (2002-2008)** | 19.50 | 15.26 | **+4.24** | **Commercial Van Gearing & Drag:** Tall frontal area and short, heavy-duty cargo gearing in 1st/2nd gears prioritize payload hauling over 0–100 km/h sprint speed. |
| **CITROEN XM Break (1994-1997)** | 16.90 | 12.78 | **+4.12** | **Wagon Aerodynamics & 1990s Auto:** Long-wheelbase estate body combined with an older 4-speed automatic slows acceleration relative to raw power-to-weight specs. |

---

## 5. Explore Individual Cars

Launch the interactive dashboard from the project root to inspect any vehicle against these market trends:

```bash
streamlit run app.py
```

* Browse any car in **Manual Search mode** (or upload a photo once `train.py` has produced `models/car_resnet50.pth`).
* View the selected car highlighted with a **gold star (⭐)** on the horsepower-vs-fuel scatter, alongside its market percentile rankings and HP-per-litre comparison against brand averages and top competitors.
