"""
parsers.py

Shared utility functions to extract numeric values from raw unit strings
(e.g., cm³, L, mph, kW, lb-ft) and convert them to standard units.

How to Import:
    from .parsers import (
        _first_float,
        _is_missing,
        detect_engine_type,
        extract_year,
        parse_cylinders,
        parse_displacement,
        parse_top_speed_kmh,
        parse_weight_kg,

        parse_gears,
        parse_transmission_type,
        parse_drive_type
    )

Usage Examples:
    df["col"] = df["col"].map(parse_function)
    df["engine_type"] = df.apply(detect_engine_type, axis=1)
"""

import re
import pandas as pd
import numpy as np

# ===========================================================================
# Function Index (Declaration / Export List)
# ===========================================================================
__all__ = [
    # [Used by: specs_matcher, nlp_extractor]
    "_is_missing",
    "_first_float",
    "parse_displacement",
    "parse_cylinders",
    "detect_engine_type",

    # [Used by: specs_matcher]
    "parse_cylinder_layout",
    "parse_top_speed_kmh",
    "parse_weight_kg",
    "parse_fuel_l100km",
    "extract_year",

    # [Used by: nlp_extractor]
    "parse_gears",
    "parse_transmission_type",
    "parse_drive_type",
]


# ---------------------------------------------------------------- constants
MPG_TO_L100 = 235.215      # L/100km = 235.215 / mpg (US gallon)
LBFT_TO_NM = 1.35582
LBS_TO_KG = 0.453592
MPH_TO_KMH = 1.60934

# ------------------------------------------------------------- value parsers
def _is_missing(value) -> bool:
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
    
    # 3. electric efficiency (km/L or kWh/100km) is out of scope -> NaN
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

def parse_cylinder_layout(value):
    """
    Extract the engine cylinder arrangement from the raw 'Cylinders' field.

    'V8' / 'V6'            -> 'V'
    'Inline 4' / 'I4' / 'L4' -> 'Inline'
    'W12'                  -> 'W'
    'Boxer' / 'Flat 6' / 'H4' -> 'Boxer'
    Pure digits (layout unknown) or EV rows (empty) -> np.nan.
    The original numeric `cylinders` column is kept unchanged.
    """
    if _is_missing(value):
        return np.nan
    s = str(value).strip().lower()
    if "boxer" in s or s.startswith("flat") or re.search(r"\bh\s*\d", s):
        return "Boxer"
    if re.search(r"\bw\s*\d", s):
        return "W"
    if "inline" in s or re.match(r"^[il]\s*\d", s):
        return "Inline"
    if re.match(r"^v\s*\d", s):
        return "V"
    return np.nan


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


_GEARS_SPEED_RE = re.compile(
    r"(\d{1,2})\s*[-\s.]?(?:[a-z]+\s+)?[-\s]?\s*speed", re.IGNORECASE
)
_GEARS_SHORT_RE = re.compile(r"(\d{1,2})\s*(?:MT|AT|DCT)(?:\b|$)", re.IGNORECASE)

def parse_gears(value) -> float:
    """'8-speed automatic DCT' -> 8, '6MT' -> 6, '6-manual speed' -> 6."""
    if _is_missing(value):
        return np.nan
    s = str(value)
    m = _GEARS_SPEED_RE.search(s) or _GEARS_SHORT_RE.search(s)
    return float(m.group(1)) if m else np.nan

def parse_transmission_type(value) -> str:
    """-> 'CVT' / 'DCT' / 'Manual' / 'Automatic' / 'Other'."""
    if _is_missing(value):
        return "Other"
    s = str(value).lower()
    if any(k in s for k in ("cvt", "variator", "multitronic",
                            "xtronic", "ecvt", "e-cvt")):
        return "CVT"
    if any(k in s for k in ("dct", "dual clutch", "double clutch",
                            "dsg", "pdk")):
        return "DCT"
    if "manual" in s or re.search(r"\d\s*mt\b", s) or "stick" in s:
        return "Manual"
    if ("automatic" in s or "auto" in s or re.search(r"\d\s*at\b", s)
            or "tiptronic" in s or "tronic" in s):
        return "Automatic"
    return "Other"


def parse_drive_type(value) -> str:
    """'Rear Wheel Drive' -> 'RWD' (unified AWD / FWD / RWD / Other)."""
    if _is_missing(value):
        return "Other"
    s = str(value).lower().replace("-", " ")
    if any(k in s for k in ("all wheel", "awd", "4wd", "4x4", "quattro",
                            "4matic", "xdrive", "syncro")):
        return "AWD"
    if any(k in s for k in ("rear wheel", "rwd")):
        return "RWD"
    if any(k in s for k in ("front wheel", "fwd")):
        return "FWD"
    return "Other"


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
        or not _is_missing(row.get("electrical_motor_power"))
        or not _is_missing(row.get("electrical_motor_torque"))
        or "hybrid" in texts
    )
    has_ev_bits = (
        "electric" in fuel
        or not _is_missing(row.get("power_pack"))
        or not _is_missing(row.get("ev_range"))
    )
    has_displacement = not _is_missing(row.get("displacement")) \
        and parse_displacement(row.get("displacement")) > 0.3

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
