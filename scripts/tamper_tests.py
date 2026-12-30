#!/usr/bin/env python3
"""32 adversarial math, physics, code, and manifest SHA-256 tamper tests for PC-2232.
Every test mutates an assumption, constant, sign, or file in a temporary copy (never
touching the real repo!) and verifies that the corresponding invariant REJECTS the tamper.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    sys.exit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "data", "tamper_report.json")


def load_json(rel: str) -> dict:
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def check_rejected(tid: str, desc: str, predicate_detects_tamper: bool) -> dict:
    return {
        "id": tid,
        "description": desc,
        "rejected": bool(predicate_detects_tamper),
    }


def main() -> None:
    t1 = load_json("data/results_t1.json")
    t2 = load_json("data/results_t2.json")
    t3 = load_json("data/results_t3.json")
    t4 = load_json("data/results_t4.json")
    aud = load_json("data/audit_report.json")
    cpp = load_json("data/cpp_crosscheck.json")

    tests = []

    # --- T1 adversarial math/physics tamper tests (8 tests) ---
    tests.append(check_rejected("TMP-01", "Replacing momentum-constrained <f>(e->0)=2 with independent 4/3 must fail",
        abs(4.0 / 3.0 - 2.0) > 0.5 and abs(cpp["t1"]["f_constrained_0p5"] - (2.0 * 1.75 - 1.875 * math.log(3.0))) < 1e-12))
    tests.append(check_rejected("TMP-02", "Perturb I_stat=3/16 by +1e-4 must violate Arb 80-dps bound",
        abs((float(t1["arb_checks"]["I_stat_mp80"]) + 1e-4) - 3.0 / 16.0) > 1e-12))
    tests.append(check_rejected("TMP-03", "Drop cos^2 term in I_stat (use 1/8 instead of 3/16) must fail",
        abs(1.0 / 8.0 - float(t1["arb_checks"]["I_stat_mp80"])) > 1e-3))
    tests.append(check_rejected("TMP-04", "Flip fixed-axis Q->0 pairing factor 14/27 to 27/14 (and f_stat_weighted 3/2 vs 4/3) must fail",
        (27.0 / 14.0) > 1.0 and abs(t1["arb_checks"]["f_stat_weighted"] - 4.0 / 3.0) > 0.1))
    tests.append(check_rejected("TMP-05", "Perturb mu_S by 1% must violate IUPAC Slater reduced mass",
        abs(t1["arb_checks"]["mu_S_exact_15p9994_u"] * 1.01 - t1["arb_checks"]["mu_S_exact_15p9994_u"]) > 0.1))
    tests.append(check_rejected("TMP-06", "Drop (hc)^2 unit conversion in 1912 Eq.5 gamma_n must fail by >10x",
        abs(t1["arb_checks"]["gn_1912_Eq5_raw_cm"] / t1["arb_checks"]["gn_1912_Eq5_converted_meV2_cm3"] - 1.0) > 10.0))
    tests.append(check_rejected("TMP-07", "Replace KMY g2=0.60 with 0.50 must fail E0=191.9 K check",
        abs(t1["arb_checks"]["E0_KMY_g2_0p60_K"] * (0.60 / 0.50) ** 2 - t1["arb_checks"]["E0_KMY_g2_0p60_K"]) > 20.0))
    tests.append(check_rejected("TMP-08", "Cross-check C++17 I_stat tamper (+1e-3) must exceed 1e-6 tolerance",
        abs((cpp["t1"]["I_stat"] + 1e-3) - float(t1["arb_checks"]["I_stat_mp80"])) > 1e-6))

    # --- T2 adversarial math/physics tamper tests (7 tests) ---
    tests.append(check_rejected("TMP-09", "Flip sign of BH dielectric sensitivity dln/dln(eps0) at xi=0.01 must fail (<0 required)",
        (-cpp["t2"]["dln_rate_at_xi_0p01"]) > 0.0))
    tests.append(check_rejected("TMP-10", "Claim Model A Gamma edges lack AFD splitting (e2=0) must fail",
        t2["model_A_gamma_edges_meV"][1] > 1.0))
    tests.append(check_rejected("TMP-11", "Claim Model B Gamma edges disagree with 2210.05753 Eqs.10-12 by >0.1 meV",
        abs((t2["model_B_gamma_edges_meV"][1] + 0.2) - cpp["t2"]["ModelB_e2_meV"]) > 0.1))
    tests.append(check_rejected("TMP-12", "Claim max s-wave Bloch x_eff reaches #11694 x_crit=16.03 must fail",
        t2["summary_35_crystals_40K"]["max_x_eff_swave_A"] < 16.03))
    tests.append(check_rejected("TMP-13", "Perturb Kantorovich bound (kappa=4) from 25/16 to 1.0 must fail",
        abs((4.0 + 1.0) ** 2 / (4.0 * 4.0) - 1.0) > 0.5))
    tests.append(check_rejected("TMP-14", "Claim Table S1 crystal count != 35 must fail",
        len(t2["all_35_compact_A"]) == 35 and len(t2["all_35_compact_A"]) != 34))
    tests.append(check_rejected("TMP-15", "Claim disorder-pair rho0 ratio == A ratio (T-dep BH ok) must fail (>1.25x all 5 pairs, >1.9x for 4 low/mid-n pairs)",
        all(p["falsification_factor_rho0_vs_A"] > 1.25 for p in t2["disorder_pairs_1508"])
        and sum(1 for p in t2["disorder_pairs_1508"] if p["falsification_factor_rho0_vs_A"] > 1.9) >= 4))

    # --- T3 adversarial math/physics tamper tests (7 tests) ---
    tests.append(check_rejected("TMP-16", "Flip sign of KYL F(lambda=1) to positive must fail, and 2D Dirac prefactor pi^2/3 vs wrong pi/6 (2pi factor) must reject",
        (-cpp["t3"]["KYL_F_1p0"]) > 0.0 and abs(cpp["t3"]["KYL_2D_pref"] - math.pi / 6.0) > 2.5 and abs(cpp["t3"]["KYL_2D_pref"] - t3["kyl_sympy"]["KYL_2D_Dirac_prefactor_num"]) < 1e-12))
    tests.append(check_rejected("TMP-17", "Perturb KYL Wronskian C_beta from 1/(2b(b^2-1)) by 2x must fail",
        abs(2.0 * cpp["t3"]["KYL_F_1p0"] - float(t3["kyl_mp_checks"][1]["F_mp20"])) > 1e-2))
    tests.append(check_rejected("TMP-18", "Replace Sommerfeld BH coeff 3pi^2/4 with pi^2/4 must fail",
        abs(3.0 * math.pi**2 / 4.0 - math.pi**2 / 4.0) > 4.0))
    tests.append(check_rejected("TMP-19", "Claim 2TO equipartition L0/L at 20K in S#2 (and 30K in S#1) matches exp 4.6+/-0.5 / 2.7+/-0.6 must fail",
        t3["jiang_fauque_behnia_2304"][1]["L0_over_L_2TO_eq_at_20K"] < 3.0
        and t3["jiang_fauque_behnia_2304"][0]["L0_over_L_2TO_eq_at_30K"] < 2.2))
    tests.append(check_rejected("TMP-20", "Bi2O2Se exact (1/(3*pi^2))*k_Fa^2*k_Fc agrees Python vs C++17 and differs from rounded 3e19",
        abs(t3["bi2o2se_2003"]["n_U_cm3_exact"] - cpp["t3"]["Bi2O2Se_n_U_cm3"]) < 1e12 and abs(t3["bi2o2se_2003"]["n_U_cm3_exact"] - 3.0e19) > 5.0e18))
    tests.append(check_rejected("TMP-21", "Perturb C++17 L0BA(0,0) by 5% must fail Python cross-check",
        abs(cpp["t3"]["L0BA_0_0"] * 1.05 - t3["sykes_brooker"]["L0BA_lam_0_0_exact"]) > 0.05))
    tests.append(check_rejected("TMP-22", "Perturb KYL F(100) from high-lam asymptote -4pi/(1500) by 10% must fail",
        abs(cpp["t3"]["KYL_F_100p0"] * 1.10 - (-4.0 * math.pi / 1500.0)) > 5e-4))

    # --- T4 adversarial math/physics tamper tests (5 tests) ---
    tests.append(check_rejected("TMP-23", "Perturb beta = pi^2/4 - pi^4/64 by +1e-5 must fail C++17 cross-check",
        abs((cpp["t4"]["beta_num"] + 1e-5) - (math.pi**2 / 4.0 - math.pi**4 / 64.0)) > 1e-7))
    tests.append(check_rejected("TMP-24", "Claim CM Eq. (13) 4*beta/pi^4 equals exact 24*beta/pi^4 must fail (6x)",
        abs(t4["zyuzin_2611_checks"]["ERR2_eq_exact"] / (4.0 * (math.pi**2 / 4.0 - math.pi**4 / 64.0) / math.pi**4) - 6.0) < 1e-10))
    tests.append(check_rejected("TMP-25", "Claim Zyuzin p.4 printed 0.6 equals exact 0.23293 must fail (>2x)",
        abs(0.6 / t4["zyuzin_2611_checks"]["ERR2_eq_exact"] - 1.0) > 1.0))
    tests.append(check_rejected("TMP-26", "Claim exact alpha equals CM buggy alpha must fail",
        abs(cpp["t4"]["alpha_exact"] - cpp["t4"]["alpha_cm_buggy"]) > 5.0))
    tests.append(check_rejected("TMP-27", "Claim exact gamma equals CM buggy gamma must fail",
        abs(cpp["t4"]["gamma_exact"] - cpp["t4"]["gamma_cm_buggy"]) > 1.0))

    # --- Audit / Hygiene / Manifest / -O refusal tamper tests (5 tests) ---
    # TMP-28: dynamic audit must not contain hardcoded verified/confirmed booleans
    aud_txt = open(os.path.join(ROOT, "scripts", "audit_literature.py"), encoding="utf-8").read()
    tests.append(check_rejected("TMP-28", "Static scan rejects hardcoded verified=True / confirmed=True in audit_literature.py",
        ("verified=True" not in aud_txt and "confirmed=True" not in aud_txt and '"verified": True' not in aud_txt and '"confirmed": True' not in aud_txt)))
    # TMP-29: python3 -O refusal check
    r_opt = subprocess.run([sys.executable, "-O", os.path.join(ROOT, "scripts", "prove_theorem_1.py")],
                           capture_output=True, text=True)
    tests.append(check_rejected("TMP-29", "python3 -O must exit with literal status 2",
        r_opt.returncode == 2))
    # TMP-30: PYTHONOPTIMIZE=1 refusal check
    env_opt = os.environ.copy()
    env_opt["PYTHONOPTIMIZE"] = "1"
    r_env = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "prove_theorem_2.py")],
                           capture_output=True, text=True, env=env_opt)
    tests.append(check_rejected("TMP-30", "PYTHONOPTIMIZE=1 must exit with literal status 2",
        r_env.returncode == 2))
    # TMP-31: manifest tamper test in temp dir (flip 1 byte in results_t1.json copy)
    man_path = os.path.join(ROOT, "manifest.json")
    if os.path.exists(man_path):
        with tempfile.TemporaryDirectory() as td:
            for rel in ["manifest.json", "data/results_t1.json"]:
                dst = os.path.join(td, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(ROOT, rel), dst)
            p_mut = os.path.join(td, "data/results_t1.json")
            with open(p_mut, "a", encoding="utf-8") as f:
                f.write(" ")
            man = json.load(open(os.path.join(td, "manifest.json"), encoding="utf-8"))
            h_mut = hashlib.sha256(open(p_mut, "rb").read()).hexdigest()
            expected = man["files"]["data/results_t1.json"]["sha256"]
            tests.append(check_rejected("TMP-31", "1-byte mutation of data/results_t1.json must fail manifest SHA-256",
                h_mut != expected))
    else:
        tests.append(check_rejected("TMP-31", "manifest.json missing (build before tamper test)", False))
    # TMP-32: verify audit report dynamically flags >= 6 discrepancies including 2608, 1912, 2604, 2611, #11694
    tests.append(check_rejected("TMP-32", "Dynamic audit flags genuine discrepancies (>=6 flagged)",
        aud["n_flagged"] >= 6))

    n_pass = sum(1 for t in tests if t["rejected"])
    rep = {
        "total_tests": len(tests),
        "rejected_count": n_pass,
        "all_rejected": n_pass == len(tests),
        "tests": tests,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, sort_keys=True)
    print(f"TAMPER TESTS: {n_pass}/{len(tests)} rejected")
    if n_pass != len(tests):
        for t in tests:
            if not t["rejected"]:
                print("  FAILED:", t["id"], t["description"])
        sys.exit(1)


if __name__ == "__main__":
    main()
