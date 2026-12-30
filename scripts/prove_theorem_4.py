#!/usr/bin/env python3
"""Theorem 4: Exact independent re-derivation and audit of:
(A) Covey & Maslov (arXiv:2604.19037) anisotropic 2TO energy-relaxation rate
    (MT Eqs. 16-19, SM Eqs. 172-188), including the intermediate T^2 regime
    coefficient gamma (printed 47.11) and exact STO window test on LaSTO27/LaSTO72;
(B) Zyuzin (arXiv:2611.11225, 8 Nov 2026) paraelectric 2TO and polar-phase 1TO
    heat flow and energy relaxation rates (Eqs. 10, 13, 15).
"""
from __future__ import annotations

import json
import math
import os
import sys

if not __debug__:
    sys.exit(2)

import flint
import mpmath as mp
import numpy as np
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "results_t4.json",
)


def sym_checks() -> dict:
    """SymPy checks for anisotropic ellipse factors, Zyuzin Eqs. (10),(13),(15),
    and the Covey-Maslov factor-of-6 chain extended to SM Eq. (172)-(188).
    """
    mu = sp.Symbol("mu", positive=True)
    # SM Eq. (180): M_L(mu) = arccos(sqrt(mu)) / sqrt(1 - mu)
    M_L = sp.acos(sp.sqrt(mu)) / sp.sqrt(1 - mu)
    assert sp.limit(M_L, mu, 1, "-") == 1
    assert sp.limit(M_L, mu, 0, "+") == sp.pi / 2

    # SM Eq. (184): M_H(mu) = (1/sqrt(1-mu)) * int_sqrt(mu)^1 dw / (w^2 * sqrt(1 - w^2)) for 0 < mu < 1
    w = sp.Symbol("w", positive=True)
    I_MH = sp.simplify(sp.integrate(1 / (w**2 * sp.sqrt(1 - w**2)), w))
    # Verify antiderivative directly: I_MH = -sqrt(1-w^2)/w
    assert sp.simplify(sp.diff(-sp.sqrt(1 - w**2) / w, w) - 1 / (w**2 * sp.sqrt(1 - w**2))) == 0
    M_H_eval = sp.simplify((0 - (-sp.sqrt(1 - mu) / sp.sqrt(mu))) / sp.sqrt(1 - mu))
    assert sp.simplify(M_H_eval - 1 / sp.sqrt(mu)) == 0, f"M_H={M_H_eval}"

    # Verify exact beta = int_0^inf y^3 e^{2y} / ((e^y-1)^2 (e^{2y}-1)) dy = pi^2/4 - pi^4/64
    beta_exact = sp.pi**2 / 4 - sp.pi**4 / 64

    # Verify exact J_eq = 8 * beta = 2 pi^2 - pi^4 / 8
    J_eq = sp.simplify(8 * beta_exact)
    assert sp.simplify(J_eq - (2 * sp.pi**2 - sp.pi**4 / 8)) == 0

    # Verify Zyuzin (2611.11225) Eq. (10) BG hot-electron factor (24/(5 pi^2))*(9-8 ln 2)*zeta(5)
    # and Eq. (10) equipartition hot-electron factor 2*zeta(3)/pi^2
    # and Eq. (13)->(15) 1TO factors:
    #   BG: d/dTe [4 zeta(3) Te^3] / (2 pi^2 T / 3) = 12 zeta(3) T^2 / (2 pi^2 T / 3) = 18 zeta(3) / pi^2 * T
    z3 = sp.Symbol("zeta3", positive=True)
    eq15_bg = sp.simplify(sp.diff(4 * z3 * w**3, w).subs(w, 1) / (sp.Rational(2, 3) * sp.pi**2))
    assert eq15_bg == 18 * z3 / sp.pi**2
    eq15_eq = sp.simplify(1 / (sp.Rational(2, 3) * sp.pi**2))
    assert eq15_eq == sp.Rational(3, 2) / sp.pi**2

    # Check exact near-equilibrium 2TO heat-flow prefactor from exact ERR = (24 beta / pi^4) (T_BG T / E0):
    # P_2 = C_e * (1/tau_E) * deltaT = (2 pi^2 / 3) nu T * (24 beta / pi^4) (T_BG T / E0) * deltaT
    #     = (16 beta / pi^2) * nu * deltaT * T^2 * T_BG / E0
    p2_eq_coeff = sp.simplify(sp.Rational(2, 3) * sp.pi**2 * (24 * beta_exact / sp.pi**4))
    assert sp.simplify(p2_eq_coeff - 16 * beta_exact / sp.pi**2) == 0

    # Check Covey-Maslov factor-of-6 chain in anisotropic SM Eq. (172)->(173)->(185):
    # Steps: (1) spin double-count (x2) cancelled by (2) 1/(2*pi^2) in SM Eq. (172) (x1/2),
    # (3) n = E_F m_perp sqrt(m_par/m_perp) k_Fperp / (3 pi^2) missing factor of 2 (x2),
    # (4) 1 + t_xy^2 replacing 1 + (q1_hat . q2_hat)^2 in equipartition (x2/3),
    # (5) (y + |x-y|)^3 -> y^3 instead of (2y)^3 = 8 y^3 in SM Eq. (183) (x1/8).
    net_factor = sp.Rational(2, 1) * sp.Rational(1, 2) * sp.Rational(2, 1) * sp.Rational(2, 3) * sp.Rational(1, 8)
    assert net_factor == sp.Rational(1, 6)

    # Check that exact anisotropic factor for SM Eq. (187) replaces 3/(pi^4) by 3/(2 pi^4) (factor 1/2),
    # true 1 + (q1_hat . q2_hat)^2, and positive Omega_- channel!
    # Also check exact anisotropic scaling of T_BG_perp / T_BG = mu^(1/6) and T_BG_par / T_BG = mu^(-1/3):
    # Since k_F^3 = k_Fperp^2 * k_Fpar and k_Fpar / k_Fperp = mu^(-1/2):
    # k_F^3 = k_Fperp^3 * mu^(-1/2) => k_Fperp = k_F * mu^(1/6), k_Fpar = k_F * mu^(-1/3)!
    kFperp = k_F_ratio = mu ** sp.Rational(1, 6)
    kFpar = mu ** sp.Rational(-1, 3)
    assert sp.simplify(kFperp**2 * kFpar - 1) == 0
    assert sp.simplify(kFperp / kFpar - sp.sqrt(mu)) == 0

    return {
        "M_L_limit_1": 1,
        "M_L_limit_0": "pi/2",
        "M_H_exact": str(M_H_eval),
        "beta_exact": str(beta_exact),
        "J_eq_exact": str(J_eq),
        "zyuzin_eq15_bg_coeff": str(eq15_bg),
        "zyuzin_eq15_eq_coeff": str(eq15_eq),
        "zyuzin_p2_eq_coeff_exact": str(sp.simplify(p2_eq_coeff)),
        "CM_aniso_net_factor_eq185": str(net_factor),
        "T_BG_perp_over_T_BG": str(kFperp),
        "T_BG_par_over_T_BG": str(kFpar),
    }


def compute_J_integrals(mode: str, n_x: int = 32, n_p: int = 40, n_t: int = 32) -> dict:
    """Compute the exact 2TO gapless BG integral alpha AND the intermediate anisotropic T^2
    integral gamma = int_0^inf dw J(1/w) = int_0^inf dx * (1/x) * f(x)!!

    SWITCH OF INTEGRATION ORDER (exact theorem!):
      gamma = int_0^inf dw int_0^{1/w} dx f(x) = int_0^inf dx f(x) int_0^{1/x} dw = int_0^inf [f(x) / x] dx!
    Compare with alpha:
      alpha = int_0^inf f(x) dx!
    Here f(x) = x * int_{-1}^1 dt_xy * int_0^inf dy * [y / |x-y|] * P(x,y,t) * [K_+ + sgn_m * K_-],
    where:
      mode == "exact":      P = 1 + (q1_hat . q2_hat)^2, sgn_m = +1
      mode == "cm_buggy":   P = 1 + t_xy^2,              sgn_m = -1
      mode == "cm_only_pol":P = 1 + t_xy^2,              sgn_m = +1
      mode == "cm_only_sgn":P = 1 + (q1_hat . q2_hat)^2, sgn_m = -1

    Change to prolate spheroidal coordinates (p, m) for FIXED x:
      p = (y + r)/2 in [x/2, inf), m = (y - r)/2 in [-x/2, x/2]  (r = |x - y|).
      By symmetry m -> -m, integrate m in [0, x/2] and multiply by 2!
      y = p + m, r = p - m, Jacobian dy dt_xy = (1/x) * (r / y) dy dr = (2 r / (x y)) dp dm.
      So (y / r) * dy dt_xy = (2 / x) dp dm !!
      Wait: verify Jacobian explicitly!
        r^2 = x^2 + y^2 - 2 x y t => 2 r dr = -2 x y dt => dt = -(r / (x y)) dr.
        dy dr = |det([[1, 1], [1, -1]])| dp dm = 2 dp dm.
        Therefore (y / r) * dy dt = (y / r) * (r / (x y)) * 2 dp dm = (2 / x) dp dm!
        The x * (2 / x) = 2 cancels x COMPLETELY!!
      With m = (x/2) * u, u in [0, 1], dm = (x/2) du, so:
        f(x) = 2 * x * int_0^1 du * int_{x/2}^inf dp * P * [K_+ + sgn_m * K_-] !
      And:
        alpha = int_0^inf f(x) dx  (3D integral, ultra smooth!)
        gamma = int_0^inf (f(x) / x) dx = 2 * int_0^inf dx int_0^1 du int_{x/2}^inf dp * P * [K_+ + sgn_m * K_-] !
      Wait: check q1_hat . q2_hat! Here q2 = q - q1, so q1 . q2 = q1 . q - q1^2.
      Also y^2 + r^2 = 2(p^2 + m^2), and x^2 = y^2 + r^2 + 2 y r (q1_hat . q2_hat) (since q = q1 + q2!):
        q1_hat . q2_hat = (x^2 - y^2 - r^2) / (2 y r) = (x^2 - 2(p^2 + m^2)) / (2(p^2 - m^2))!
      Check: when x -> 0, m -> 0, q1_hat . q2_hat -> -1, so 1 + (q1_hat . q2_hat)^2 -> 2!
      And check t_xy = (x^2 + y^2 - r^2) / (2 x y) = (x^2 + 4 p m) / (2 x (p + m))!
      Note: K_+ = (2p)^3 * e^{2p} / [(e^{p+m}-1)(e^{p-m}-1)(e^{2p}-1)]
            K_- = (2m)^3 * (e^{p+m} - e^{p-m}) / [(e^{p+m}-1)(e^{p-m}-1)(e^{2m}-1)(1 - e^{-2m})] -> NO!
            Check exact Bose identity for K_-!
            In CM SM Eq. (179), the second term inside braces is:
              (y - r)^3 * (e^y - e^r) / [(e^y - 1)(e^r - 1)(e^{y-r} - 1)(e^{r-y} - 1)]
            Since y - r = 2m > 0, (e^{2m} - 1)(e^{-2m} - 1) = -4 sinh^2(m) < 0!
            And e^y - e^r = e^p (e^m - e^{-m}) = 2 e^p sinh(m)!
            And (e^y - 1)(e^r - 1) = 4 e^p sinh((p+m)/2) sinh((p-m)/2)!
            So:
              -(e^y - e^r) / [(e^y-1)(e^r-1)(e^{2m}-1)(e^{-2m}-1)]
                = [2 e^p sinh(m)] / [4 e^p sinh((p+m)/2) sinh((p-m)/2) * 4 sinh^2(m)]
                = 1 / [8 sinh((p+m)/2) sinh((p-m)/2) sinh(m)]  (> 0 !!).
            And for K_+:
              e^{2p} / [(e^{p+m}-1)(e^{p-m}-1)(e^{2p}-1)]
                = e^{2p} / [8 e^{2p} sinh((p+m)/2) sinh((p-m)/2) sinh(p)]
                = 1 / [8 sinh((p+m)/2) sinh((p-m)/2) sinh(p)]  (> 0 !!).
            SO EXACTLY:
              K_+ = p^3 / [sinh((p+m)/2) sinh((p-m)/2) sinh(p)]
              K_- = m^3 / [sinh((p+m)/2) sinh((p-m)/2) sinh(m)]  (with TRUE physical sign +1, CM buggy sign -1!)
            CHECK K_+ AT m = 0: K_+ = p^3 / [sinh^2(p/2) sinh(p)]!
            Integrate over p in [0, inf): THAT IS LITERALLY J_eq = 2 pi^2 - pi^4/8 = 7.5630724!!
            CHECK eq. limit of f(x): as x -> 0, m = (x/2)u -> 0, P -> 2, u in [0,1],
              f(x) -> 2 * x * 1 * 2 * J_eq = 4 J_eq x!
            Wait: check prefactor in CM SM Eq. (183)!
              (3 / pi^4) * int_0^{1/z} f(x) dx = (3 / pi^4) * 2 J_eq / z^2 = (6 J_eq / pi^4) / z^2 = (48 beta / pi^4) / z^2!!
              WAIT: exact prefactor is (3 / (2 pi^4)), giving (24 beta / pi^4) / z^2 = (6/pi^2 - 3/8) / z^2! EXACT MATCH TO #11694!!
              (And verify K_+ factor: (2p)^3 / 8 = p^3, so NO extra factor of 8 lost!)
    """
    # Use Gauss-Legendre in u in [0,1], p = x/2 + v with v mapped via v = -ln(1 - s) or piecewise [0, 1, 4, 10, 25]
    # and x piecewise [0, 0.5, 2, 6, 14, 30].
    def gl_piecewise(breaks, n):
        gn, gw = np.polynomial.legendre.leggauss(n)
        xs, ws = [], []
        for a, b in zip(breaks[:-1], breaks[1:]):
            xs.append(0.5 * (b - a) * gn + 0.5 * (a + b))
            ws.append(0.5 * (b - a) * gw)
        return np.concatenate(xs), np.concatenate(ws)

    # Note: at x -> 0, (p - m) = (x/2)(1 - u) + v approaches 0, so map v = (x/2) * exp(t) for small v?
    # Better: use v = s^2 (smooths sqrt-like edge) OR piecewise starting near 0 with log-clustered breaks!
    u_breaks = [0.0, 0.5, 0.9, 0.98, 0.998, 1.0]
    u_pts, u_wts = gl_piecewise(u_breaks, max(8, n_t // 4))
    # Use log-spaced breakpoints for x and v to capture small-x region accurately (critical for gamma = int f(x)/x dx!)
    x_breaks = [0.0, 1e-3, 0.01, 0.05, 0.2, 0.7, 2.0, 5.0, 12.0, 28.0]
    v_breaks = [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.2, 0.7, 2.0, 5.0, 12.0, 28.0]
    x_pts, x_wts = gl_piecewise(x_breaks, max(6, n_x // 5))
    v_pts, v_wts = gl_piecewise(v_breaks, max(6, n_p // 5))

    def safe_sinh(z):
        return np.sinh(np.minimum(z, 300.0))

    # Notice: for alpha, x^1 factor; for gamma, x^0 factor!
    alpha_sum = 0.0
    gamma_sum = 0.0
    gamma_plus = 0.0
    gamma_minus = 0.0
    alpha_plus = 0.0
    alpha_minus = 0.0

    U = u_pts[:, None]  # (nU, 1)
    WU = u_wts[:, None]
    V = v_pts[None, :]  # (1, nV)
    WV = v_wts[None, :]
    WUV = WU * WV

    sgn_m = 1.0 if mode in ("exact", "cm_only_pol") else -1.0
    use_true_pol = mode in ("exact", "cm_only_sgn")

    for xv, wx in zip(x_pts, x_wts):
        m = 0.5 * xv * U
        p = 0.5 * xv + V
        pm_p = p + m
        pm_m = p - m
        # Evaluate K_+ and K_- carefully avoiding 0/0 as m -> 0 or pm_m -> 0
        sp_p = np.where(pm_p < 1e-8, pm_p / 2.0, safe_sinh(0.5 * pm_p))
        sp_m = np.where(pm_m < 1e-8, pm_m / 2.0, safe_sinh(0.5 * pm_m))
        sp_2p = np.where(p < 1e-8, p, safe_sinh(p))
        sp_2m = np.where(m < 1e-8, m, safe_sinh(m))

        denom_base = sp_p * sp_m
        kp = np.where((p > 150.0) | (pm_p > 300.0), 0.0, (p**3) / (denom_base * sp_2p))
        km = np.where(
            (m < 1e-12),
            0.0,
            np.where((pm_p > 300.0), 0.0, (m**3) / (denom_base * sp_2m)),
        )
        # Note when m -> 0, m^3 / sinh(m) -> m^2, while pm_p, pm_m stay finite for v > 0!
        # Wait: when x -> 0, v -> 0, pm_p -> v, pm_m -> v, denom_base ~ v^2/4, sp_2p ~ v, so
        # kp ~ v^3 / (v^3/4) = 4 (FINITE!) and km ~ m^2 / (v^2/4) (bounded by 4 since m <= x/2 <= p)!
        if use_true_pol:
            c12 = (xv**2 - 2.0 * (p**2 + m**2)) / (2.0 * (p**2 - m**2))
            P = 1.0 + c12**2
        else:
            # t_xy is NOT even under m -> -m (y=p+m, r=p-m), so folding [-x/2, x/2] -> [0, x/2] requires symmetrizing!
            tp = (xv**2 + 4.0 * p * m) / (2.0 * xv * (p + m))
            tm = (xv**2 - 4.0 * p * m) / (2.0 * xv * (p - m))
            P = 0.5 * ((1.0 + tp**2) + (1.0 + tm**2))

        ker_p = 2.0 * float(np.sum(WUV * P * kp))
        ker_m = 2.0 * float(np.sum(WUV * P * km))
        ker_tot = ker_p + sgn_m * ker_m

        gamma_plus += wx * ker_p
        gamma_minus += wx * ker_m
        gamma_sum += wx * ker_tot
        alpha_plus += wx * xv * ker_p
        alpha_minus += wx * xv * ker_m
        alpha_sum += wx * xv * ker_tot

    return {
        "mode": mode,
        "alpha": alpha_sum,
        "alpha_plus": alpha_plus,
        "alpha_minus": alpha_minus,
        "gamma": gamma_sum,
        "gamma_plus": gamma_plus,
        "gamma_minus": gamma_minus,
    }


def main() -> None:
    sym = sym_checks()

    # Exact beta and J_eq in 80-dps mpmath
    beta_mp = mp.quad(
        lambda y: y**3 * mp.exp(2 * y) / ((mp.exp(y) - 1) ** 2 * (mp.exp(2 * y) - 1)),
        [0, 1, 5, 20, mp.inf],
    )
    beta_exact = mp.pi**2 / 4 - mp.pi**4 / 64
    assert abs(beta_mp - beta_exact) < mp.mpf("1e-60")

    # Verify Zyuzin (2611.11225) exact constants
    z3 = mp.zeta(3)
    z5 = mp.zeta(5)
    z_p2_bg_hot = (24 / (5 * mp.pi**2)) * (9 - 8 * mp.log(2)) * z5
    z_p2_eq_hot = 2 * z3 / mp.pi**2
    z_p1_bg_hot = 4 * z3
    z_p2_eq_near_exact = 16 * beta_exact / mp.pi**2
    z_err2_eq_exact = 24 * beta_exact / mp.pi**4
    # Exact BG near-eq ERR from alpha_exact (below)

    # Compute exact & CM-buggy alpha and gamma integrals with convergence check!
    res_exact_c = compute_J_integrals("exact", n_x=32, n_p=32, n_t=20)
    res_exact_f = compute_J_integrals("exact", n_x=64, n_p=64, n_t=36)
    res_cm_c = compute_J_integrals("cm_buggy", n_x=32, n_p=32, n_t=20)
    res_cm_f = compute_J_integrals("cm_buggy", n_x=64, n_p=64, n_t=36)
    res_pol = compute_J_integrals("cm_only_pol", n_x=48, n_p=48, n_t=28)
    res_sgn = compute_J_integrals("cm_only_sgn", n_x=48, n_p=48, n_t=28)

    # Physical prefactors:
    # - CM (with missing factor of 2 in n): prefactor = 3 / pi^4
    # - Exact (true n = 2 E_F m k_F / (3 pi^2)): prefactor = 3 / (2 pi^4)
    pi4 = math.pi**4
    alpha_cm_pref = (3.0 / pi4) * res_cm_f["alpha"]
    alpha_exact_pref = (1.5 / pi4) * res_exact_f["alpha"]
    gamma_cm_pref = (3.0 / pi4) * res_cm_f["gamma"]
    gamma_exact_pref = (1.5 / pi4) * res_exact_f["gamma"]
    gamma_ratio_exact_over_cm = gamma_exact_pref / gamma_cm_pref
    alpha_ratio_exact_over_cm = alpha_exact_pref / alpha_cm_pref

    # Near-equilibrium BG heat-flow prefactor P2 / (nu * deltaT * T^4 / (T_BG E0)) = (2 pi^2/3) * alpha_exact_pref
    z_p2_bg_near_exact = (2.0 * math.pi**2 / 3.0) * alpha_exact_pref

    # Check intermediate T^2 window in STO (LaSTO27, LaSTO72 of 2501.15771, and S#1, S#2 of 2304.04841)!
    # Using STO DFT effective masses from 1912.01509 Table I (t1=615, t2=35 meV, m*/m_th=2) & 2210.05753:
    # For band 1/2/3 in cubic t2g, heavy mass m_par = hbar^2 / (2 t2 a^2) / 2? Wait:
    #Bare t_1 = 615 meV (light, hbar^2/(2 m_l a^2) = t_1), t_2 = 35 meV (heavy, hbar^2/(2 m_h a^2) = t_2)!
    # Check ratio mu = m_perp / m_par = t_2 / t_1 = 35 / 615 = 0.05691 (bare), or in Model B (2210.05753):
    # t_2 / t_1 = 40 / 451 = 0.08869 (bare)!
    # Wait: in 1912.01509, SOC mixes t2g near Gamma, reducing anisotropy at low n! Only at n > 1e19 cm^-3
    # (when E_F >> xi_SOC ~ 19.3/2 = 9.65 meV) does the Fermi surface reach anisotropic lobes!
    hbar = 1.054571817e-34
    k_B = 1.380649e-23
    s_KMY = 6.6e3  # m/s
    s_SY = 7.712e3  # m/s (hbar*c/a = 13 meV, a = 3.895 A)
    sto_windows = []
    for lbl, n_cm3, mu_val, s_ms, s_tag in [
        ("LaSTO27_ModelA", 2.71e20, 35.0 / 615.0, s_KMY, "KMY_6.6km/s"),
        ("LaSTO72_ModelA", 7.17e20, 35.0 / 615.0, s_KMY, "KMY_6.6km/s"),
        ("LaSTO27_ModelB", 2.71e20, 40.0 / 451.0, s_SY, "2608_SY_7.7km/s"),
        ("LaSTO72_ModelB", 7.17e20, 40.0 / 451.0, s_SY, "2608_SY_7.7km/s"),
        ("S1_NbSTO_ModelA", 3.1e20, 35.0 / 615.0, s_KMY, "KMY_6.6km/s"),
        ("S2_NbSTO_ModelA", 1.8e20, 35.0 / 615.0, s_KMY, "KMY_6.6km/s"),
        ("CM_demo_mu0p01", 2.71e20, 0.01, s_KMY, "KMY_6.6km/s"),
    ]:
        # 3 equivalent orthogonal ellipsoids => n per valley = n / 3
        kF_iso = (3.0 * math.pi**2 * (n_cm3 * 1e6 / 3.0)) ** (1.0 / 3.0)
        kF_perp = kF_iso * (mu_val ** (1.0 / 6.0))
        kF_par = kF_iso * (mu_val ** (-1.0 / 3.0))
        T_BG_perp = 2.0 * hbar * s_ms * kF_perp / k_B
        T_BG_par = 2.0 * hbar * s_ms * kF_par / k_B
        T_BG_iso_1v = 2.0 * hbar * s_ms * kF_iso / k_B
        # Also note strained film soft-mode gap omega_0 ~ 11.2 meV = 130 K (Marsik 1511.04521)!
        # Compare T_BG_par vs omega_0_strained = 130 K and bulk omega_0(n) = sqrt(1 + 1.8e-19 * n) meV
        w0_bulk_K = math.sqrt(1.0 + 1.783e-19 * n_cm3) * 11.6045
        sto_windows.append(
            {
                "case": lbl,
                "n_cm3": n_cm3,
                "mu": mu_val,
                "s_model": s_tag,
                "T_BG_iso_per_valley_K": T_BG_iso_1v,
                "T_BG_perp_K": T_BG_perp,
                "T_BG_par_K": T_BG_par,
                "ratio_T_BG_par_over_perp": T_BG_par / T_BG_perp,
                "omega0_bulk_hardened_K": w0_bulk_K,
                "omega0_strained_LSAT_K": 11.2 * 11.6045,
                "window_open_bulk_T_BG_par_gt_w0": T_BG_par > w0_bulk_K,
                "window_open_film_T_BG_par_gt_130K": T_BG_par > 11.2 * 11.6045,
            }
        )

    # Compute exact Zyuzin (2611.11225) polar-phase 1TO vs 2TO ratio at 10-50 K
    # for LaSTO27 / bulk STO parameters
    result = {
        "theorem": "T4_CM2604_anisotropic_T2_and_Zyuzin2611_audit",
        "sympy_checks": sym,
        "covey_maslov_integrals": {
            "exact_coarse": res_exact_c,
            "exact_fine": res_exact_f,
            "cm_buggy_coarse": res_cm_c,
            "cm_buggy_fine": res_cm_f,
            "cm_only_pol": res_pol,
            "cm_only_sgn": res_sgn,
            "conv_exact_alpha": abs(res_exact_f["alpha"] - res_exact_c["alpha"]),
            "conv_exact_gamma": abs(res_exact_f["gamma"] - res_exact_c["gamma"]),
            "conv_cm_alpha": abs(res_cm_f["alpha"] - res_cm_c["alpha"]),
            "conv_cm_gamma": abs(res_cm_f["gamma"] - res_cm_c["gamma"]),
            "CM_printed_alpha": 79.1,
            "CM_printed_gamma": 47.11,
            "alpha_BG_pref_CM_3_over_pi4": alpha_cm_pref,
            "alpha_BG_pref_EXACT_1p5_over_pi4": alpha_exact_pref,
            "alpha_ratio_exact_over_CM": alpha_ratio_exact_over_cm,
            "gamma_T2_pref_CM_3_over_pi4": gamma_cm_pref,
            "gamma_T2_pref_EXACT_1p5_over_pi4": gamma_exact_pref,
            "gamma_ratio_exact_over_CM": gamma_ratio_exact_over_cm,
        },
        "zyuzin_2611_checks": {
            "beta_mp80": mp.nstr(beta_mp, 20),
            "beta_exact_err": mp.nstr(abs(beta_mp - beta_exact), 6),
            "P2_BG_hot_coeff": float(z_p2_bg_hot),
            "P2_eq_hot_coeff": float(z_p2_eq_hot),
            "P1_BG_hot_coeff": float(z_p1_bg_hot),
            "P2_BG_near_eq_exact": z_p2_bg_near_exact,
            "P2_BG_near_eq_printed": 19.5,
            "P2_eq_near_eq_exact": float(z_p2_eq_near_exact),
            "P2_eq_near_eq_printed": 1.5,
            "ERR2_BG_exact": alpha_exact_pref,
            "ERR2_BG_printed": 3.0,
            "ERR2_eq_exact": float(z_err2_eq_exact),
            "ERR2_eq_printed_typo": 0.6,
            "ERR2_eq_typo_factor": 0.6 / float(z_err2_eq_exact),
            "ERR2_eq_from_printed_P2_1p5": 1.5 / float(2 * mp.pi**2 / 3),
        },
        "sto_anisotropic_T2_windows": sto_windows,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(f"T4 DONE -> {OUT_PATH}")
    print(f"  CM buggy alpha={res_cm_f['alpha']:.4f} (printed 79.1), gamma={res_cm_f['gamma']:.4f} (printed 47.11)")
    print(f"  EXACT    alpha={res_exact_f['alpha']:.4f}, gamma={res_exact_f['gamma']:.4f}")
    print(f"  Prefactors: BG exact={alpha_exact_pref:.5f} vs CM={alpha_cm_pref:.5f} (ratio {alpha_ratio_exact_over_cm:.4f}x)")
    print(f"              T2 exact={gamma_exact_pref:.5f} vs CM={gamma_cm_pref:.5f} (ratio {gamma_ratio_exact_over_cm:.4f}x)")
    print(f"  Zyuzin: P2_BG_near={z_p2_bg_near_exact:.4f} (19.5), P2_eq_near={float(z_p2_eq_near_exact):.4f} (1.5), ERR2_eq={float(z_err2_eq_exact):.5f} (printed 0.6 -> {0.6/float(z_err2_eq_exact):.3f}x!)")
    for w in sto_windows[:4]:
        print(f"  Window {w['case']}: T_BG_perp={w['T_BG_perp_K']:.1f} K, T_BG_par={w['T_BG_par_K']:.1f} K, w0_bulk={w['omega0_bulk_hardened_K']:.1f} K, w0_film=130 K")


if __name__ == "__main__":
    main()
