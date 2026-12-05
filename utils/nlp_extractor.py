"""
utils/nlp_extractor.py

regex-based NLP feature extraction & text normalization for the
raw Kaggle "Car Specification Dataset" (~30k cars, ~54 raw columns).

Responsibilities
----------------
1. Parse numeric/text features out of the messy raw strings:
     - Displacement (L)            "4942 cm3"          -> 4.942
     - Cylinders                   "V8" / "Inline 6"   -> 8 / 6
     - Aspiration                  "Turbocharge Common Rail" / summary
                                   -> Turbo / Supercharged / Naturally
                                      Aspirated / Hybrid / Electric / Other
     - Gearbox gears               "8-speed automatic DCT" / "6MT" -> 8 / 6
     - Transmission type           -> Automatic / Manual / CVT / DCT / Other
     - Drive type normalization    "Rear Wheel Drive"  -> "RWD"
2. `row_to_text(row)`: assemble every car's key specs into one fluent
   natural-language sentence, used as the document for the multilingual
   embedding model (so Traditional-Chinese queries can match English docs).

This module is intentionally standalone (only re/np/pd) so it can be reused
by build_rag_index.py and utils/rag_advisor.py without pulling in torch.
"""

import re

import numpy as np
import pandas as pd

from .parsers import (
    detect_engine_type,
    parse_cylinders,
    parse_displacement,
    parse_gears,
    parse_transmission_type,
    parse_drive_type
)


# ---------------------------------------------------------- batch extraction
def extract_nlp_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the NLP-extracted columns for every raw CSV row.

    Returns a DataFrame indexed exactly like `raw` (positional alignment is
    preserved) with columns:
        aspiration, gears, transmission_type, drive_norm, body_style, segment
    """
    def series(name: str) -> pd.Series:
        if name in raw.columns:
            return raw[name]
        return pd.Series("", index=raw.index)

    out = pd.DataFrame(index=raw.index)

    gearbox = series("gearbox").astype(str)
    out["gears"] = gearbox.map(parse_gears)
    out["transmission_type"] = gearbox.map(parse_transmission_type)

    out["drive_norm"] = series("drive_type").astype(str).map(parse_drive_type)

    aspiration_rows = pd.DataFrame(
        {
            "fuel": series("fuel"),
            "fuel_system": series("fuel_system"),
            "spec_summary": series("spec_summary"),
            "power_pack": series("power_pack"),
            "ev_range": series("ev_range"),
            "electrical_motor_power": series("electrical_motor_power"),
            "electrical_motor_torque": series("electrical_motor_torque"),
            "gearbox": series("gearbox"),
            "drive_type": series("drive_type"),
            "displacement": series("displacement"),
        }
    )
    out["aspiration"] = aspiration_rows.apply(detect_engine_type, axis=1)

    out["body_style"] = series("body_style").astype(str).str.strip()
    return out


# ------------------------------------------------------- nlp document builder
_DRIVE_PHRASES = {
    "AWD": "all-wheel drive",
    "FWD": "front-wheel drive",
    "RWD": "rear-wheel drive",
}

def row_to_text(row) -> str:
    """
    Assemble one enriched car row into a fluent English spec sentence.

    Works with both the full enriched row (specs + NLP columns, preferred)
    and the plain `load_specs()` row (missing keys are skipped gracefully).
    The multilingual embedding model maps Traditional-Chinese queries onto
    these English documents, so the text itself stays English.
    """
    def num(key):
        try:
            f = float(row.get(key, np.nan))
            return None if np.isnan(f) else f
        except (TypeError, ValueError):
            return None

    def txt(key):
        v = row.get(key, "")
        s = str(v).strip() if v is not None else ""
        return "" if s.lower() in ("", "nan", "none") else s

    make = txt("make")
    full_name = txt("full_name") or txt("model")
    year = txt("year")
    # full_name usually already contains the brand ("AUDI A4 (2018-2019)"),
    # so only prepend make when it is missing from the name.
    if make and not full_name.upper().startswith(make.upper()):
        base = f"{make} {full_name}".strip()
    else:
        base = full_name
    name = f"{year} {base}" if year else base

    engine_bits = []
    if num("displacement_l"):
        engine_bits.append(f"{num('displacement_l'):.1f} litre")
    if num("cylinders"):
        engine_bits.append(f"{int(num('cylinders'))}-cylinder")
    aspiration = txt("aspiration") or txt("engine_type")
    if aspiration:
        engine_bits.append(aspiration.lower())
    fuel = txt("fuel_type")
    if fuel:
        engine_bits.append(f"{fuel.lower()} powered")


    # [1] 2018 AUDI A4 (2018-2019) is a 2.0 litre, 4-cylinder, turbo, petrol powered car.
    sentences = []
    if engine_bits:
        sentences.append(f"{name} is a {', '.join(engine_bits)} car.")
    else:
        sentences.append(f"{name}.")

    # [2] It produces 190 HP and 320 Nm of torque.
    perf_bits = []
    if num("horsepower"):
        perf_bits.append(f"{num('horsepower'):.0f} HP")
    if num("torque_nm"):
        perf_bits.append(f"{num('torque_nm'):.0f} Nm of torque")
    if perf_bits:
        sentences.append(f"It produces {' and '.join(perf_bits)}.")

    # [3] It accelerates 0-100 km/h in 8.9 seconds. Combined fuel consumption is 3.9 L/100km.
    if num("accel_0_100_s"):
        sentences.append(f"It accelerates 0-100 km/h in {num('accel_0_100_s'):.1f} seconds.")
    if num("fuel_l100km"):
        sentences.append(f"Combined fuel consumption is {num('fuel_l100km'):.1f} L/100km.")
    if num("top_speed_kmh"):
        sentences.append(f"Top speed is {num('top_speed_kmh'):.0f} km/h.")

    # [4] It comes with front-wheel drive and 6-speed manual transmission.
    drive = txt("drive_norm") or txt("drive_type")
    drive_phrase = _DRIVE_PHRASES.get(drive, drive.lower() if drive else "")
    gears, trans = num("gears"), txt("transmission_type")
    driveline_bits = []
    if drive_phrase:
        driveline_bits.append(drive_phrase)
    if gears and trans:
        driveline_bits.append(f"{int(gears)}-speed {trans.lower()} transmission")
    elif trans:
        driveline_bits.append(f"{trans.lower()} transmission")
    elif gears:
        driveline_bits.append(f"{int(gears)}-speed transmission")

    if driveline_bits:
        sentences.append("It comes with " + " and ".join(driveline_bits) + ".")

    # [5] Body style: Sedan. Segment: Medium.
    body = txt("body_style")
    if body:
        sentences.append(f"Body style: {body}.")
    segment = txt("segment")
    if segment:
        sentences.append(f"Segment: {segment}.")

    return " ".join(sentences)


# ---------------------------------------------------------------- helpers
def normalize_headers(columns) -> list:
    """'Power(HP)' -> 'power_hp'; same convention as utils/specs_matcher."""
    return [
        re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        for c in columns
    ]


if __name__ == "__main__":
    tests = [
        ("4942 cm3", parse_displacement),
        ("V8", parse_cylinders),
        ("8-speed automatic DCT", parse_gears),
        ("6MT", parse_gears),
        ("6-manual speed", parse_gears),
    ]
    for raw_val, fn in tests:
        print(f"{raw_val!r:30s} -> {fn(raw_val)}")

    
    for gb in ("8-speed automatic DCT", "6-manual speed", "CVT",
               "5-speed manual", "4AT"):
        print(f"{gb!r:30s} -> trans={parse_transmission_type(gb)}")


    for drv in ("Rear Wheel Drive", "All Wheel Drive",
                "Front Wheel Drive"):
        print(f"{drv!r:30s} -> {parse_drive_type(drv)}")


    demo = {
        "make": "AUDI", "full_name": "AUDI A4 (2018-2019)", "year": "2018",
        "displacement_l": 2.0, "cylinders": 4, "aspiration": "Turbo",
        "fuel_type": "Diesel", "horsepower": 150.0, "torque_nm": 320.0,
        "accel_0_100_s": 8.9, "fuel_l100km": 3.9,
        "drive_norm": "FWD", "gears": 6, "transmission_type": "Manual",
        "body_style": "", "segment": "Medium",
    }
    print("\nrow_to_text demo:\n", row_to_text(demo))
