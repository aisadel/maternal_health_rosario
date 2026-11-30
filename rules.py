"""Decision rules for Title 1 - kept separate from the dashboard (app.py) so they are easy to explain and defend.
All weights and cut-offs are STARTING PROPOSALS to be agreed with the Rosario RHU (Section 6.4)."""
import numpy as np

# Attribute roles (Section 5.1) - prevents leakage
PRED_NUM = ["parity", "gravidity", "gest_wk_first_visit", "bmi", "anemia_flag", "prev_complication"]
PRED_CAT = ["age_group", "bmi_cat", "bp_cat", "tetanus_status", "travel_time_cat", "barangay"]
LEAK = ["visits_done", "overdue_flag", "delivery_type", "birth_attendant", "birth_weight_cat",
        "preterm_flag", "referral_flag"]          # never used to train the classifier
TARGET = "high_risk_outcome"

# Priority score = 0.5 x P(high risk) + 0.3 x cluster risk + 0.2 x overdue flag
W_PROB, W_CLUSTER, W_OVERDUE = 0.5, 0.3, 0.2
HIGH_CUT, MED_CUT = 0.60, 0.35          # initial tiers: High >= 0.60, Medium 0.35-0.59, Low < 0.35
WEEKS_PER_MONTH = 4


def priority_score(prob, cluster_risk, overdue):
    return (W_PROB * prob + W_CLUSTER * cluster_risk + W_OVERDUE * overdue).round(3)


def assign_tiers(priority, fit_capacity=False, visits_per_week=25):
    """Return tier labels. With fit_capacity the High tier is the top (visits/week x 4) women."""
    if fit_capacity:
        cap = visits_per_week * WEEKS_PER_MONTH
        cut = priority.sort_values(ascending=False).iloc[min(cap, len(priority)) - 1]
        hi, med = cut, cut * 0.6
    else:
        hi, med = HIGH_CUT, MED_CUT
    return np.where(priority >= hi, "High", np.where(priority >= med, "Medium", "Low"))


def risk_markers(r):
    flags = [("age<20", r.age < 20), ("age>=35", r.age >= 35), ("low BMI", r.bmi_cat == "Under"),
             ("high BP", r.bp_cat == "High"), ("anemia", r.anemia_flag == 1),
             ("prev. compl.", r.prev_complication == 1), ("far", r.travel_time_cat == "Far")]
    return ", ".join(name for name, on in flags if on)


def suggested_action(overdue_flag):
    return np.where(overdue_flag == 1, "Earlier recall / home visit", "Home visit")


# Recommended interventions (Module 5): rule -> who decides. Applied to High + Medium tier women.
INTERVENTIONS = [
    ("Earlier case-finding through BHWs and community outreach", "First visit at 16+ weeks",
     lambda d: d.gest_wk_first_visit >= 16, "Municipal Health Officer, midwives"),
    ("Outreach clinics or scheduled home visits", "Far from the RHU",
     lambda d: d.travel_time_cat == "Far", "Public Health Nurse, RHU"),
    ("Linkage to nutrition and supplementation programs", "Low BMI or anemia flag",
     lambda d: (d.bmi_cat == "Under") | (d.anemia_flag == 1), "RHU, Municipal Nutrition office"),
    ("Adolescent / advanced-age pregnancy counseling", "Age under 20 or 35+",
     lambda d: (d.age < 20) | (d.age >= 35), "Midwives, Public Health Nurse"),
    ("Recall of overdue prenatal contacts", "Next contact overdue",
     lambda d: d.overdue_flag == 1, "RHU midwives, BHWs"),
]


def recommended_interventions(d):
    """d = women in the current view. Counts High/Medium-tier women meeting each trigger."""
    import pandas as pd
    pool = d[d.tier.isin(["High", "Medium"])]
    rows = [{"Recommended intervention": name, "Trigger": trig, "Women flagged": int(fn(pool).sum()),
             "Decided by": who} for name, trig, fn, who in INTERVENTIONS]
    return pd.DataFrame(rows).sort_values("Women flagged", ascending=False).reset_index(drop=True)
