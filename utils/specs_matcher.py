"""
specs_matcher.py - cleaning, standardization and fuzzy matching for the
Kaggle "Car Specification Dataset" (~30k cars, 124 brands, ~54 raw columns).

The raw CSV mixes column naming conventions and embeds units inside string
values, e.g.:

    Model                "AC Ace (1993-1996)"
    Company              "AC"
    Production years     "1993, 1994, 1995, 1996"
    Cylinders            "V8"
    Displacement         "4942 cm3"
    Power(HP)            "260 HP @ 5250 RPM"
    Torque(Nm)           "434 Nm @ 3250 RPM"
    Acceleration ...     "5.6 s"                    (0-62 mph == 0-100 km/h)
    Combined mpg         "27.4 mpg US (8.6 L/100Km)"
    Unladen Weight       "3175 lbs (1440 kg)"

This module turns that into a tidy DataFrame with clean numeric columns
(displacement_l, horsepower, torque_nm, accel_0_100_s, fuel_l100km, ...)
plus engineered features:

    hp_per_liter      = horsepower / displacement_l   (specific power output)
    efficiency_score  = 0-100 weighted blend of specific output, acceleration
                        and fuel consumption (higher = better, see
                        `compute_efficiency_score` for the exact formula)

It also provides fuzzy matching (rapidfuzz) so that a CV prediction such as
"Ferrari 458 Italia Coupe 2012" or a free-text user query can be linked to
the closest row in the spec table.

Public API (used by analysis.ipynb and app.py):
    load_specs(csv_path)          -> cleaned & enriched DataFrame
    match_car(query, spec_df)     -> (row, score) best fuzzy match
    search_cars(query, spec_df,n) -> [(row, score), ...] top-n matches
    percentile_rank(series, v)    -> share of market below value (0-100)
    brand_average(spec_df, make)  -> mean hp_per_liter for one brand
"""
import re
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz

from .parsers import (
    _first_float,
    _is_missing,
    detect_engine_type,
    extract_year,
    parse_cylinders,
    parse_displacement,
    parse_top_speed_kmh,
    parse_weight_kg,
    parse_fuel_l100km,
    parse_cylinder_layout
)

DEFAULT_CSV = "data/car_specs.csv"

# ---------------------------------------------------------------- constants
MPG_TO_L100 = 235.215      # L/100km = 235.215 / mpg (US gallon)
LBFT_TO_NM = 1.35582
LBS_TO_KG = 0.453592
MPH_TO_KMH = 1.60934

# Robust column mapping: normalized key -> list of acceptable raw names
COLUMN_ALIASES = {
    "make":             ["company", "make", "brand", "manufacturer"],
    "model":            ["serie", "model_name", "model_trim", "serie_name"],
    "full_name":        ["model", "name", "full_name", "car_name"],
    "production_years": ["production_years", "years", "year_range"],
    "cylinders":        ["cylinders", "engine_cylinders"],
    "displacement":     ["displacement", "engine_displacement", "displacement_cm3"],
    "power_hp":         ["power_hp", "hp", "horsepower", "power"],
    "power_bhp":        ["power_bhp", "bhp"],
    "power_kw":         ["power_kw", "kw"],
    "torque_nm":        ["torque_nm", "torque"],
    "torque_lbft":      ["torque_lb_ft", "torque_lbft", "torque_lb_ft"],
    "e_motor_power":    ["electrical_motor_power", "electric_motor_power"],
    "e_motor_torque":   ["electrical_motor_torque", "electric_motor_torque"],
    "fuel_system":      ["fuel_system"],
    "fuel":             ["fuel", "fuel_type"],
    "top_speed":        ["top_speed"],
    "acceleration":     ["acceleration_0_62_mph_0_100_kph", "acceleration_0_100_kph",
                         "acceleration", "acceleration_0_60_mph"],
    "drive_type":       ["drive_type", "drivetrain"],
    "gearbox":          ["gearbox", "transmission"],
    "unladen_weight":   ["unladen_weight", "curb_weight", "weight"],
    "combined_mpg":     ["combined_mpg", "combined_fuel_consumption"],
    "city_mpg":         ["city_mpg"],
    "highway_mpg":      ["highway_mpg"],
    "medium_mpg":       ["medium_mpg"],
    "high_mpg":         ["high_mpg"],
    "extra_high_mpg":   ["extra_high_mpg"],
    "low_mpg":          ["low_mpg"],
    "power_pack":       ["power_pack", "battery"],
    "ev_range":         ["ev_range", "range"],
    "spec_summary":     ["specification_summary", "summary"],
    "segment":          ["segment"],
    "body_style":       ["body_style"],
}

# ------------------------------------------------------------- name matching
_PAREN_RE = re.compile(r"\([^)]*\)")
_NONWORD_RE = re.compile(r"[^a-z0-9 ]+")


def clean_car_name(name) -> str:
    """
    Lowercase, drop parenthetical content (usually year ranges) and
    punctuation: 'Ferrari 458 Italia Coupe 2012' -> 'ferrari 458 italia coupe 2012'
    'AC Ace (1993-1996)'                        -> 'ac ace'
    """
    s = str(name).lower()
    s = _PAREN_RE.sub(" ", s)
    s = _NONWORD_RE.sub(" ", s)
    return " ".join(s.split())


def build_match_key(make, model) -> str:
    return clean_car_name(f"{make} {model}")


def match_car(query, spec_df: pd.DataFrame, score_cutoff: float = 0):
    """
    Fuzzy-match a free-text query or a CV prediction label (e.g.
    "Ferrari 458 Italia Coupe 2012") to the closest row in `spec_df`.

    Returns (row_as_Series, score_0_100) or (None, 0.0).
    """
    if _is_missing(query) or spec_df.empty or "match_key" not in spec_df:
        return None, 0.0
    keys = spec_df["match_key"].tolist()
    result = process.extractOne(
        clean_car_name(query), keys, scorer=fuzz.token_sort_ratio,
        score_cutoff=score_cutoff,
    )
    if result is None:
        return None, 0.0
    _, score, idx = result
    return spec_df.iloc[idx], float(score)


def search_cars(query, spec_df: pd.DataFrame, n: int = 10):
    """Top-n fuzzy matches. Returns a list of (row, score) tuples."""
    if _is_missing(query) or spec_df.empty or "match_key" not in spec_df:
        return []
    keys = spec_df["match_key"].tolist()
    results = process.extract(
        clean_car_name(query), keys, scorer=fuzz.token_sort_ratio, limit=n
    )
    return [(spec_df.iloc[idx], float(score)) for _, score, idx in results]


# ------------------------------------------------------ engineered features
def compute_efficiency_score(df: pd.DataFrame) -> pd.Series:
    """
    Performance Efficiency Score (0-100, higher = better) blending:

        40%  hp_per_liter    (specific output - engineering efficiency)
        30%  acceleration    (faster 0-100 km/h = better)
        30%  fuel economy    (lower L/100km = better)

    Each component is min-max normalized after winsorizing the 1st/99th
    percentiles so single outliers cannot squash the whole scale. Cars with
    missing values in any component get NaN (displayed as "n/a" in app.py).
    """
    out = pd.Series(np.nan, index=df.index)
    components = ["hp_per_liter", "accel_0_100_s", "fuel_l100km"]
    sub = df[components].dropna()
    if sub.empty:
        return out

    def _winsor_minmax(s: pd.Series) -> pd.Series:
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        if hi <= lo:
            return pd.Series(0.5, index=s.index)
        return ((s.clip(lo, hi) - lo) / (hi - lo)).clip(0, 1)

    p_power = _winsor_minmax(sub["hp_per_liter"])
    p_accel = 1 - _winsor_minmax(sub["accel_0_100_s"])
    p_fuel = 1 - _winsor_minmax(sub["fuel_l100km"])
    out.loc[sub.index] = 100 * (0.40 * p_power + 0.30 * p_accel + 0.30 * p_fuel)
    return out


# --------------------------------------------------------------- loader
def load_specs(csv_path: str = DEFAULT_CSV) -> pd.DataFrame:
    """
    Load the raw Kaggle CSV and return a tidy, analysis-ready DataFrame.

    Output columns:
        make, model, full_name, year, engine_type, fuel_type, drive_type,
        gearbox, cylinders, displacement_l, horsepower, torque_nm,
        accel_0_100_s, fuel_l100km, curb_weight_kg, top_speed_kmh,
        hp_per_liter, efficiency_score, match_key
    """
    raw = pd.read_csv(csv_path, index_col=0, low_memory=False)

    # Normalize header names: 'Power(HP)' -> 'power_hp', 'Torque(lb-ft)' -> 'torque_lb_ft'
    raw.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        for c in raw.columns
    ]

    def col(*logical_names) -> str | None:
        for logical in logical_names:
            for raw_name in COLUMN_ALIASES[logical]:
                if raw_name in raw.columns:
                    return raw_name
        return None

    def series(*logical_names) -> pd.Series:
        name = col(*logical_names)
        return raw[name] if name is not None else pd.Series("", index=raw.index)

    # --- identity -------------------------------------------------------
    df = pd.DataFrame(index=raw.index)
    df["make"] = series("make").astype(str).str.strip()
    df["model"] = series("model").astype(str).str.strip()
    df["full_name"] = series("full_name").astype(str).str.strip()
    
    years = []
    for fn, py in zip(series("full_name"), series("production_years")):
        year = extract_year(fn, py)
        years.append(year)

    df["year"] = years

    # --- numeric specs ---------------------------------------------------
    df["displacement_l"] = series("displacement").map(parse_displacement)

    hp = series("power_hp").map(_first_float)
    hp = hp.fillna(series("power_bhp").map(_first_float))
    hp = hp.fillna(series("power_kw").map(lambda v: _first_float(v) * 1.34102))
    df["horsepower"] = hp.where(hp < 2000, np.nan)

    torque = series("torque_nm").map(_first_float)
    torque = torque.fillna(series("torque_lbft").map(lambda v: _first_float(v) * LBFT_TO_NM))
    df["torque_nm"] = torque

    df["accel_0_100_s"] = series("acceleration").map(_first_float)
    df["cylinders"] = series("cylinders").map(parse_cylinders)
    df["cylinder_layout"] = series("cylinders").map(parse_cylinder_layout)
    df["curb_weight_kg"] = series("unladen_weight").map(parse_weight_kg)
    df["top_speed_kmh"] = series("top_speed").map(parse_top_speed_kmh)

    # --- fuel consumption (L/100km) with fallback chain ------------------
    # Combined -> mean(City, Highway) -> WLTP cycle columns
    def fuel_row(row) -> float:
        # 1. have combine_mpg
        v = parse_fuel_l100km(row.get(col("combined_mpg"), ""))
        if not np.isnan(v):
            return v

        # 2. use city and highway mpg
        pair = []
        for k in ("city_mpg", "highway_mpg"):
            val = parse_fuel_l100km(row.get(col(k), ""))
            if not np.isnan(val):
                pair.append(val)
        if pair:
            return float(np.mean(pair))

        # 3. use wltp
        wltp = []
        for k in ("medium_mpg", "high_mpg", "extra_high_mpg", "low_mpg"):
            val = parse_fuel_l100km(row.get(col(k), ""))
            if not np.isnan(val):
                wltp.append(val)
        if wltp:
            return float(np.mean(wltp))

        return np.nan

    df["fuel_l100km"] = raw.apply(fuel_row, axis=1)

    # --- categorical / text ----------------------------------------------
    df["fuel_type"] = series("fuel").astype(str).str.strip()
    df["drive_type"] = series("drive_type").astype(str).str.strip()
    df["gearbox"] = series("gearbox").astype(str).str.strip()
    df["spec_summary"] = series("spec_summary").astype(str).str.strip()
    df["segment"] = series("segment").astype(str).str.strip()

    engine_rows = pd.DataFrame(
        {
            "fuel": series("fuel"),
            "fuel_system": series("fuel_system"),
            "spec_summary": series("spec_summary"),
            "power_pack": series("power_pack"),
            "ev_range": series("ev_range"),
            "e_motor_power": series("e_motor_power"),
            "e_motor_torque": series("e_motor_torque"),
            "gearbox": series("gearbox"),
            "drive_type": series("drive_type"),
            "displacement": series("displacement"),
        }
    )
    df["engine_type"] = engine_rows.apply(detect_engine_type, axis=1)

    # --- engineered features ----------------------------------------------
    mask = (df["displacement_l"] > 0.3) & (df["horsepower"] > 0)
    df["hp_per_liter"] = np.where(mask, df["horsepower"] / df["displacement_l"], np.nan)

    df["hp_per_ton"] = (df["horsepower"] / df["curb_weight_kg"].replace(0, np.nan)) * 1000
    df["torque_per_ton"] = (df["torque_nm"] / df["curb_weight_kg"].replace(0, np.nan)) * 1000
    df["hp_to_torque_ratio"] = df["horsepower"] / df["torque_nm"].replace(0, np.nan)

    df["efficiency_score"] = compute_efficiency_score(df)

    # --- fuzzy-matching key ------------------------------------------------
    df["match_key"] = [
        build_match_key(mk, md) for mk, md in zip(df["make"], df["model"])
    ]

    # --- drop rows (safety net for dirty CSVs) -----------------------------
    # Condition 1: Safety net for missing identifiers
    cond_identity = df["make"].str.len() > 0

    # Condition 2: Custom fuel economy filter (limits normal cars to 25L, relaxes for legendary Benzes)
    cond_fuel = (df['fuel_l100km'] <= 25) | \
                (df['full_name'].str.lower().str.contains('benz|ssk|grosser', na=False) & (df['fuel_l100km'] <= 50))

    # Condition 3: Horsepower filter (caps normal cars at 1300 hp, allows hypercars like Bugatti/Koenigsegg, preserves NaNs)
    cond_horsepower = (df['horsepower'] <= 1300) | \
                      (df['make'].str.lower().isin(['bugatti', 'koenigsegg'])) | \
                      (df['horsepower'].isna())

    # Condition 4: Wipes out the 833 Audi TT RS while fully preserving Koenigsegg (259) and AMG One (359)
    cond_hp_liter = (df['hp_per_liter'] <= 400) | (df['hp_per_liter'].isna())

    #save index for nlp match index
    df['org_idx'] = df.index
    df = df[cond_identity & cond_fuel & cond_horsepower & cond_hp_liter].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- helpers
def percentile_rank(values: pd.Series, value: float) -> float:
    """Share (0-100) of non-missing `values` strictly below `value`."""
    s = pd.Series(values).dropna()
    if s.empty or value is None or np.isnan(value):
        return np.nan
    return float((s < value).mean() * 100)


def brand_average(spec_df: pd.DataFrame, make: str,
                  column: str = "hp_per_liter") -> float:
    s = spec_df.loc[spec_df["make"] == make, column].dropna()
    return float(s.mean()) if not s.empty else np.nan


def format_car_option(row) -> str:
    """
    Build the frontend option label for a car row:
    '{full_name} — {spec_summary}' when a version summary exists,
    otherwise just '{full_name}'. Never part of match_key.
    """
    full_name = str(row.get("full_name", "") or "").strip()
    summary = str(row.get("spec_summary", "") or "").strip()
    if summary.lower() in ("", "nan", "none"):
        return full_name
    return f"{full_name} — {summary}"


if __name__ == "__main__":
    specs = load_specs()
    print(f"Loaded {len(specs):,} cars | "
          f"{specs['make'].nunique()} brands | "
          f"engine types: {specs['engine_type'].value_counts().to_dict()}")
    
    print("\nNumeric coverage (% non-missing):")
    print((specs[["displacement_l", "horsepower", "torque_nm", "accel_0_100_s",
                  "fuel_l100km", "hp_per_liter"]].notna().mean() * 100).round(1))

    row, score = match_car("Ferrari 458 Italia Coupe 2012", specs)
    if row is not None:
        print(f"\nMatch demo: 'Ferrari 458 Italia Coupe 2012' -> "
              f"{row['full_name']} (score {score:.0f})")
        print(row[["make", "year", "engine_type", "horsepower", "torque_nm",
                   "accel_0_100_s", "fuel_l100km", "hp_per_liter",
                   "efficiency_score"]].to_string())
