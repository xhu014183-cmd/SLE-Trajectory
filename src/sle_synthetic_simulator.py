from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any


STATES = (
    "remission_or_low_activity",
    "serologic_activity",
    "renal_flare_suspected",
    "severe_organ_threatening_flare",
    "infection_mimic_or_overlap",
    "recovery",
)

TRANSITIONS = {
    "remission_or_low_activity": [
        ("remission_or_low_activity", 0.55),
        ("serologic_activity", 0.30),
        ("infection_mimic_or_overlap", 0.10),
        ("renal_flare_suspected", 0.05),
        ("severe_organ_threatening_flare", 0.00),
    ],
    "serologic_activity": [
        ("serologic_activity", 0.35),
        ("renal_flare_suspected", 0.30),
        ("severe_organ_threatening_flare", 0.05),
        ("recovery", 0.20),
        ("infection_mimic_or_overlap", 0.10),
    ],
    "renal_flare_suspected": [
        ("renal_flare_suspected", 0.30),
        ("severe_organ_threatening_flare", 0.12),
        ("recovery", 0.38),
        ("serologic_activity", 0.15),
        ("infection_mimic_or_overlap", 0.05),
    ],
    "severe_organ_threatening_flare": [
        ("severe_organ_threatening_flare", 0.28),
        ("renal_flare_suspected", 0.18),
        ("recovery", 0.34),
        ("infection_mimic_or_overlap", 0.10),
        ("serologic_activity", 0.10),
    ],
    "infection_mimic_or_overlap": [
        ("infection_mimic_or_overlap", 0.30),
        ("severe_organ_threatening_flare", 0.06),
        ("recovery", 0.39),
        ("serologic_activity", 0.15),
        ("renal_flare_suspected", 0.10),
    ],
    "recovery": [
        ("remission_or_low_activity", 0.45),
        ("recovery", 0.25),
        ("serologic_activity", 0.20),
        ("infection_mimic_or_overlap", 0.10),
        ("severe_organ_threatening_flare", 0.00),
    ],
}

STATE_LABS = {
    "remission_or_low_activity": {
        "anti-dsDNA": (35, 12, "IU/mL"),
        "C3": (0.95, 0.08, "g/L"),
        "C4": (0.18, 0.03, "g/L"),
        "UPCR": (0.18, 0.08, "g/g"),
        "creatinine": (65, 8, "umol/L"),
        "eGFR": (105, 12, "mL/min/1.73m2"),
        "CRP": (4, 2, "mg/L"),
        "PCT": (0.04, 0.02, "ng/mL"),
    },
    "serologic_activity": {
        "anti-dsDNA": (120, 35, "IU/mL"),
        "C3": (0.65, 0.10, "g/L"),
        "C4": (0.10, 0.03, "g/L"),
        "UPCR": (0.32, 0.12, "g/g"),
        "creatinine": (70, 10, "umol/L"),
        "eGFR": (98, 12, "mL/min/1.73m2"),
        "CRP": (8, 4, "mg/L"),
        "PCT": (0.05, 0.02, "ng/mL"),
    },
    "renal_flare_suspected": {
        "anti-dsDNA": (240, 60, "IU/mL"),
        "C3": (0.45, 0.10, "g/L"),
        "C4": (0.07, 0.02, "g/L"),
        "UPCR": (1.65, 0.55, "g/g"),
        "creatinine": (98, 20, "umol/L"),
        "eGFR": (72, 14, "mL/min/1.73m2"),
        "CRP": (14, 8, "mg/L"),
        "PCT": (0.06, 0.03, "ng/mL"),
    },
    "severe_organ_threatening_flare": {
        "anti-dsDNA": (280, 70, "IU/mL"),
        "C3": (0.38, 0.09, "g/L"),
        "C4": (0.055, 0.02, "g/L"),
        "UPCR": (2.2, 0.7, "g/g"),
        "creatinine": (125, 28, "umol/L"),
        "eGFR": (55, 14, "mL/min/1.73m2"),
        "CRP": (35, 18, "mg/L"),
        "PCT": (0.18, 0.12, "ng/mL"),
    },
    "infection_mimic_or_overlap": {
        "anti-dsDNA": (95, 40, "IU/mL"),
        "C3": (0.70, 0.12, "g/L"),
        "C4": (0.11, 0.03, "g/L"),
        "UPCR": (0.45, 0.18, "g/g"),
        "creatinine": (78, 14, "umol/L"),
        "eGFR": (90, 12, "mL/min/1.73m2"),
        "CRP": (80, 25, "mg/L"),
        "PCT": (1.20, 0.45, "ng/mL"),
    },
    "recovery": {
        "anti-dsDNA": (80, 25, "IU/mL"),
        "C3": (0.78, 0.10, "g/L"),
        "C4": (0.13, 0.03, "g/L"),
        "UPCR": (0.55, 0.25, "g/g"),
        "creatinine": (78, 12, "umol/L"),
        "eGFR": (92, 12, "mL/min/1.73m2"),
        "CRP": (10, 6, "mg/L"),
        "PCT": (0.06, 0.03, "ng/mL"),
    },
}


def simulate_dataset(
    patients: int = 50,
    visits: int = 6,
    seed: int = 7,
    start_date: date = date(2026, 1, 1),
    age_mode: str = "adult",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    lab_events: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []

    for patient_idx in range(1, patients + 1):
        patient_id = f"syn_sle_{patient_idx:04d}"
        patient_age = _sample_age(age_mode, rng)
        patient_sex = rng.choice(["F", "M"])
        patient_race = rng.choice(["Asian", "Black", "Hispanic", "White", "Other"])
        state = "remission_or_low_activity"
        patient_states: list[tuple[date, str]] = []
        for visit_idx in range(visits):
            visit_date = start_date + timedelta(days=visit_idx * 60)
            if visit_idx > 0:
                state = _sample_next_state(state, rng)
            patient_states.append((visit_date, state))
            states.append({"patient_id": patient_id, "visit": visit_idx + 1, "date": visit_date.isoformat(), "state": state})
            for lab_name, (mean, sd, unit) in STATE_LABS[state].items():
                value = max(0.0, rng.gauss(mean, sd))
                lab_events.append({
                    "patient_id": patient_id,
                    "date": visit_date.isoformat(),
                    "lab_name": lab_name,
                    "value": round(value, 4),
                    "unit": unit,
                })

        for visit_date, state_at_index in patient_states[:-1]:
            future_states = [
                s for d, s in patient_states
                if visit_date < d <= visit_date + timedelta(days=90)
            ]
            labels.append({
                "patient_id": patient_id,
                "index_date": visit_date.isoformat(),
                "target_renal_flare_90d": int("renal_flare_suspected" in future_states),
                "target_infection_overlap_90d": int("infection_mimic_or_overlap" in future_states),
                "target_severe_organ_90d": int("severe_organ_threatening_flare" in future_states),
                "age": patient_age if patient_age is not None else "",
                "sex": patient_sex,
                "race": patient_race,
                "known_lupus_nephritis": int(state_at_index in {"renal_flare_suspected", "severe_organ_threatening_flare"}),
                "fever": int(state_at_index == "infection_mimic_or_overlap"),
                "culture_positive": 0,
                "pyuria": int(state_at_index in {"infection_mimic_or_overlap", "renal_flare_suspected", "severe_organ_threatening_flare"}),
                "localizing_infection": int(state_at_index == "infection_mimic_or_overlap"),
                "active_urine_sediment": int(state_at_index in {"renal_flare_suspected", "severe_organ_threatening_flare"}),
            })

    return lab_events, labels, states


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _sample_next_state(state: str, rng: random.Random) -> str:
    draw = rng.random()
    cumulative = 0.0
    for next_state, probability in TRANSITIONS[state]:
        cumulative += probability
        if draw <= cumulative:
            return next_state
    return TRANSITIONS[state][-1][0]


def _sample_age(age_mode: str, rng: random.Random) -> int | None:
    if age_mode == "pediatric":
        return rng.randint(8, 17)
    if age_mode == "adult":
        return rng.randint(18, 75)
    if age_mode == "mixed":
        return rng.randint(8, 17) if rng.random() < 0.25 else rng.randint(18, 75)
    if age_mode == "unknown":
        return None
    raise ValueError(f"unknown age_mode: {age_mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic longitudinal SLE trajectory data.")
    parser.add_argument("--patients", type=int, default=50)
    parser.add_argument("--visits", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--age-mode", choices=["adult", "pediatric", "mixed", "unknown"], default="adult")
    parser.add_argument("--out-dir", type=Path, default=Path("build/synthetic_sle"))
    args = parser.parse_args()

    lab_events, labels, states = simulate_dataset(args.patients, args.visits, args.seed, age_mode=args.age_mode)
    write_csv(args.out_dir / "lab_events.csv", lab_events)
    write_csv(args.out_dir / "labels.csv", labels)
    write_csv(args.out_dir / "states.csv", states)
    print(f"wrote synthetic data -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
