"""Generates the SYNTHETIC maternal dataset (1000 rows x 25 columns) for Title 1.
NOT real RHU data. Run from this folder:  python generate_data.py
"""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
N = 1000

def pick(opts, p=None): return rng.choice(opts, N, p=p)

def maternal():
    brgys = ["Poblacion", "Maligaya", "Bayugan Road", "Del Monte", "Sagmone", "Libertad", "Tagbayagan", "Wawa"]
    bw = rng.uniform(0.7, 1.4, len(brgys))          # barangay-level risk differences
    b = pick(brgys); bi = np.array([brgys.index(x) for x in b])
    grp = rng.choice(4, N, p=[.22, .22, .38, .18])          # latent profiles
    age = np.clip(rng.normal(np.array([18.5, 36, 25, 31])[grp], 3.2).round(), 15, 45).astype(int)
    age_group = pd.cut(age, [14, 19, 24, 29, 34, 60], labels=["15-19", "20-24", "25-29", "30-34", "35+"]).astype(str)
    parity = np.clip(rng.poisson(np.array([0.3, 4, 1.2, 2.4])[grp]), 0, 7)
    gravidity = parity + rng.integers(0, 2, N) + 1
    gest = np.clip(rng.normal(12, 4.5, N).round(), 5, 30).astype(int)
    bmi = np.clip(rng.normal(np.array([17.5, 24, 22, 28.5])[grp], 1.8), 14.5, 38).round(1)
    bmi_cat = np.where(bmi < 18.5, "Under", np.where(bmi < 25, "Normal", "Over"))
    bp = np.where(rng.random(N) < np.array([.03, .1, .03, .35])[grp], "High", np.where(rng.random(N) < .1, "Elevated", "Normal"))
    anemia = (rng.random(N) < np.array([.55, .15, .06, .2])[grp]).astype(int)
    tt = pick(["Complete", "Partial", "None"], [.6, .27, .13])
    prev = (rng.random(N) < 0.08 + 0.05 * (parity > 2)).astype(int)
    travel = np.where(rng.random(N) < np.array([.55, .2, .08, .2])[grp], "Far", np.where(rng.random(N) < .5, "Mid", "Near"))
    score = (-3.6 + 1.6 * (age < 20) + 1.0 * (age >= 35) + 0.4 * (parity > 3) + 1.2 * (bmi_cat == "Under")
             + 1.1 * (bp == "High") + 0.9 * anemia + 1.4 * prev + 0.8 * (travel == "Far")
             + 0.05 * (gest - 12) + np.log(bw[bi]) * 1.5 + rng.normal(0, .4, N))
    hr = (rng.random(N) < 1 / (1 + np.exp(-score))).astype(int)
    visits = np.clip((8 - 2.2 * hr - (travel == "Far") * 1.5 + rng.normal(0, 1.6, N)).round(), 0, 10).astype(int)
    overdue = (rng.random(N) < 0.12 + 0.12 * (visits < 4)).astype(int)
    nxt = np.where(overdue == 1, -rng.integers(1, 30, N), rng.integers(0, 35, N))
    return pd.DataFrame({
        "pseudo_id": [f"M-{i:04d}" for i in range(1, N + 1)], "reg_year": pick([2021, 2022, 2023, 2024, 2025]),
        "barangay": b, "purok": [f"Purok {rng.integers(1, 6)}" for _ in range(N)], "age": age, "age_group": age_group,
        "parity": parity, "gravidity": gravidity, "gest_wk_first_visit": gest, "bmi": bmi, "bmi_cat": bmi_cat,
        "bp_cat": bp, "anemia_flag": anemia, "tetanus_status": tt, "prev_complication": prev, "travel_time_cat": travel,
        "visits_done": visits, "overdue_flag": overdue, "next_contact_days": nxt,
        "delivery_type": pick(["Vaginal", "Cesarean"], [.88, .12]),
        "birth_attendant": pick(["Midwife", "Doctor", "Nurse", "Hilot"], [.5, .3, .15, .05]),
        "birth_weight_cat": pick(["Normal", "Low"], [.91, .09]),
        "preterm_flag": (rng.random(N) < 0.06 + 0.1 * hr).astype(int),
        "referral_flag": (rng.random(N) < 0.1 + 0.3 * hr).astype(int), "high_risk_outcome": hr})


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    df = maternal()
    assert df.shape == (1000, 25), df.shape
    df.to_csv(out / "maternal_rosario.csv", index=False)
    print("maternal_rosario.csv", df.shape)
