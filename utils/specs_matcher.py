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

DEFAULT_CSV = "data/car_specs.csv"

# ---------------------------------------------------------------- constants
MPG_TO_L100 = 235.215      # L/100km = 235.215 / mpg (US gallon)
LBFT_TO_NM = 1.35582
LBS_TO_KG = 0.453592
MPH_TO_KMH = 1.60934

# Robust column mapping: normalized key -> list of acceptable raw names
# (first hit wins; extend the lists if the upstream CSV renames columns).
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
}

# ------------------------------------------------------------- value parsers
def _is_missing(value) -> bool:
    # if value is None:
    #     return True
    # if isinstance(value, float) and np.isnan(value):
    #     return True

    # pd.isna == None + np.nan
    if pd.isna(value):
        return True
    
    if str(value).strip() == "":
        return True
    return False


def _first_float(value):
    """Extract the first float from a messy string like '260 HP @ 5250 RPM'."""
    if _is_missing(value):
        return np.nan
    s = str(value).replace(",", "")
    m = re.search(r"[-+]?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan


def parse_displacement(value):
    """'4942 cm3' -> 4.942 (liters)."""
    v = _first_float(value)
    # Column stores cc; guard against rows already in liters (e.g. '3.5 L').
    return v / 1000.0 if v > 15 else v


def parse_acceleration(value):
    """'5.6 s' -> 5.6 (seconds, 0-100 km/h)."""
    return _first_float(value)


def parse_fuel_l100km(value):
    """
    Normalize mixed formats to L/100km (lower = more economical).

    Handles:
      '27.4 mpg US (8.6 L/100Km)'  -> 8.6   (explicit L/100km wins)
      '11.8 mpg US (19.9 L/100Km)' -> 19.9
      '27.4 mpg'                   -> 235.215 / 27.4
      '8.6 L/100km'                -> 8.6
      bare number: values < 15 are read as L/100km, otherwise as mpg.
    """
    if _is_missing(value):
        return np.nan
    s = str(value)

    # 1. have L/100Km
    m = re.search(r"([\d.]+)\s*L\s*/\s*100", s, re.IGNORECASE)
    if m:
        return float(m.group(1))

    # 2. only mpg
    m = re.search(r"([\d.]+)\s*mpg", s, re.IGNORECASE)
    if m:
        mpg = float(m.group(1))
        return MPG_TO_L100 / mpg if mpg > 0 else np.nan
    
    # 3. Electric efficiency (km/L or kWh/100km) is out of scope -> NaN
    if re.search(r"(?:kWh|km\s*/\s*(?:L|l)|Le/100)", s, re.IGNORECASE):
        return np.nan

    v = _first_float(s)
    if np.isnan(v):
        return np.nan
    return v if v < 15 else MPG_TO_L100 / v


def parse_weight_kg(value):
    """'3175 lbs (1440 kg)' -> 1440.0 (prefers the metric parenthetical)."""
    if _is_missing(value):
        return np.nan
    s = str(value)

    m = re.search(r"([\d,.]+)\s*kg", s, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    
    m = re.search(r"([\d,.]+)\s*lbs", s, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", "")) * LBS_TO_KG
    
    return np.nan


def parse_top_speed_kmh(value):
    """'140 mph (225 km/h)' -> 225.0."""
    if _is_missing(value):
        return np.nan
    s = str(value)

    m = re.search(r"([\d,.]+)\s*km\s*/\s*h", s, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    
    m = re.search(r"([\d,.]+)\s*mph", s, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", "")) * MPH_TO_KMH
    
    return np.nan


def parse_cylinders(value):
    """'V8' -> 8, 'Inline 6' -> 6, '(W12)' -> 12."""
    if _is_missing(value):
        return np.nan
    # Avoid misreading '32V' valve counts: the cylinders column uses layouts
    # like V8 / I4 / W12 / Inline 6, so any standalone number works.
    m = re.search(r"(\d+)", str(value))
    return float(m.group(1)) if m else np.nan


def extract_year(full_name, production_years=None):
    """
    Derive a representative model year from production years or the car's full name.

    1. Prioritize `production_years` (e.g., '2016, 2017, ..., 2023') and return the midpoint.
    2. Fall back to `full_name`, checking for parenthesized year ranges (e.g., '(2006-2008)'
       or '(2016-Present)') or a leading 4-digit year (e.g., '2013 Mercedes-Benz...').
    """
    # 1. Extract all years from production_years and return the midpoint
    if not _is_missing(production_years):
        years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", str(production_years))]
        if years:
            return int((min(years) + max(years)) / 2)

    # 2. Fall back to full_name: check parenthesized year ranges or a leading year
    if not _is_missing(full_name):
        s = str(full_name).replace("Present", "2026").replace("present", "2026").strip()
        
        # Match year ranges inside parentheses, e.g., (2006-2008) or (2016-2026)
        m = re.search(r"\((19\d{2}|20\d{2})\s*[-\u2013]\s*(19\d{2}|20\d{2})\)", s)
        if m:
            return int((int(m.group(1)) + int(m.group(2))) / 2)
            
        # Match a 4-digit year at the very beginning, e.g., "2013 Mercedes-Benz..."
        m = re.match(r"^(\d{4})\b", s)
        if m:
            return int(m.group(1))

    return np.nan


# ------------------------------------------------- engine / aspiration type
def detect_engine_type(row: dict) -> str:
    """
    Classify the powertrain into one of:
    Electric / Hybrid / Turbo / Supercharged / Naturally Aspirated / Other.

    Priority: EV bits (no displacement) -> hybrid electric motor -> turbo ->
    supercharged -> naturally aspirated.
    """
    fuel = str(row.get("fuel", "") or "").lower()
    texts = " ".join(
        str(row.get(k, "") or "") for k in
        ("fuel_system", "spec_summary", "power_pack", "gearbox", "drive_type")
    ).lower()

    has_e_motor = (
        not _is_missing(row.get("e_motor_power"))
        or not _is_missing(row.get("e_motor_torque"))
        or "hybrid" in texts
    )
    has_ev_bits = (
        "electric" in fuel
        or not _is_missing(row.get("power_pack"))
        or not _is_missing(row.get("ev_range"))
    )
    has_displacement = not _is_missing(row.get("displacement"))

    if has_ev_bits and not has_displacement:
        return "Electric"
    if has_e_motor:
        return "Hybrid"
    if "turbo" in texts:
        return "Turbo"
    if "supercharg" in texts:
        return "Supercharged"
    if "naturally aspirated" in texts or "injection" in texts:
        return "Naturally Aspirated"
    return "Naturally Aspirated" if has_displacement else "Other"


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

    df["accel_0_100_s"] = series("acceleration").map(parse_acceleration)
    df["cylinders"] = series("cylinders").map(parse_cylinders)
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
