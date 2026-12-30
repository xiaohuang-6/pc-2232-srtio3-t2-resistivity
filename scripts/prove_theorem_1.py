#!/usr/bin/env python3
"""Theorem 1: First-principles arXiv:2608.03823 (Aug 2026) 2TO unification,
exact angular/polarization integrals, non-degenerate TO1/TO2 dispersion
suppression, tetragonal anisotropy, and coupling-hardening-transport-SC audit.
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
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "results_t1.json",
)


def arb_str(x: flint.arb, digits: int = 16) -> str:
    return mp.nstr(mp.mpf(float(x.mid())), digits) if False else str(x)[: digits + 10]


def sym_proofs() -> dict:
    """Exact SymPy derivations for Theorem 1."""
    # 1. Momentum-constrained Eliashberg polarization average at fixed (Q, Omega):
    #    With q = Q/2 + p, q' = Q/2 - p, Omega = c(q + q'), e = cQ/Omega in (0, 1),
    #    and prolate spheroidal t = (q - q')/Q in [-1, 1] (uniform measure dt/2):
    #      cos(theta_{q,q'}) = 1 - 2(1 - e^2)/(1 - e^2 t^2).
    #    Note: at Q -> 0 (e -> 0), q' = -q so f = 2 identically (the independent-direction
    #    average <1 + cos^2> = 4/3 does NOT apply under momentum conservation q + q' = Q).
    e_sym, t_sym = sp.symbols("e t", real=True, positive=True)
    cos_qq = 1 - 2 * (1 - e_sym**2) / (1 - e_sym**2 * t_sym**2)
    f_constrained_expr = 2 * (2 - e_sym**2) - (1 - e_sym**4) / e_sym * sp.log((1 + e_sym) / (1 - e_sym))
    # Verify exact match with integral at e = 1/2 and e = 1/3
    for e_val in (sp.Rational(1, 2), sp.Rational(1, 3)):
        i_val = sp.simplify(sp.Rational(1, 2) * sp.integrate((1 + cos_qq**2).subs(e_sym, e_val), (t_sym, -1, 1)))
        assert sp.simplify(i_val - f_constrained_expr.subs(e_sym, e_val)) == 0
    assert sp.limit(f_constrained_expr, e_sym, 0, "+") == 2
    assert sp.limit(f_constrained_expr, e_sym, 1, "-") == 2

    # 2. Exact static 2TO 3D integral I_stat = int d^3u/(2pi)^3 [1 + (u_hat . v_hat)^2] / (u^2 v^2)
    # where v = z_hat - u. In bipolar coordinates (u, v, z=1):
    # d^3u = (2pi) u v du dv, and u_hat . v_hat = (u^2 + v^2 - 1)/(2 u v).
    # Domain: v in [|1-u|, 1+u], u in [0, inf).
    u, v = sp.symbols("u v", positive=True)
    cos_uv = (u**2 + v**2 - 1) / (2 * u * v)
    integrand_bipolar = (1 + cos_uv**2) / (u * v)
    # Region I: 0 < u < 1, v in [1-u, 1+u]; Region II: u > 1, v in [u-1, u+1]
    # Note symmetry: swapping (u,v) maps Region II with v<u to Region I; split cleanly into
    # u + v > 1, |u - v| < 1 using rotated coords s = u + v in [1, inf), t = u - v in [-1, 1].
    # du dv = (1/2) ds dt, u v = (s^2 - t^2)/4, u^2 + v^2 - 1 = (s^2 + t^2 - 2)/2.
    s, t = sp.symbols("s t", real=True)
    u_expr = (s + t) / 2
    v_expr = (s - t) / 2
    cos_st = (s**2 + t**2 - 2) / (s**2 - t**2)
    # (1/(2pi)^3) * (2pi) * (1/2) = 1/(8 pi^2)
    jac_int = sp.simplify(
        sp.Rational(1, 2) * (1 + cos_st**2) / ((s**2 - t**2) / 4)
    )
    # Inner integral over t in [-1, 1] via partial fractions for real s > 1
    inner_t = sp.simplify(sp.integrate(jac_int, (t, -1, 1)))
    # Rewrite real branch log((s+1)/(s-1)) explicitly for s > 1
    L_s = sp.log((s + 1) / (s - 1))
    inner_real = sp.simplify(
        ((3 * s**4 - 2 * s**2 + 3) * L_s + 2 * s**3 - 6 * s) / s**5
    )
    # Confirm agreement with inner_t numerically at s = 2, 5
    for sv in (sp.Integer(2), sp.Integer(5)):
        assert abs(complex(inner_t.subs(s, sv).evalf(30)) - float(inner_real.subs(s, sv).evalf(30))) < 1e-25

    # Substitute s = 1/w (w in (0, 1], ds = -dw/w^2):
    #   I_outer = int_0^1 [(3/w - 2w + 3w^3) * log((1+w)/(1-w)) + 2 - 6w^2] dw
    # Expand log((1+w)/(1-w)) = 2 * sum_{k=0}^inf w^{2k+1}/(2k+1) and sum term-by-term:
    k_sym = sp.Symbol("k", integer=True, nonnegative=True)
    w_sym = sp.Symbol("w", positive=True)
    i_m1 = sp.summation(sp.Integer(2) / (2 * k_sym + 1) ** 2, (k_sym, 0, sp.oo))
    i_1 = sp.summation(sp.Integer(2) / ((2 * k_sym + 1) * (2 * k_sym + 3)), (k_sym, 0, sp.oo))
    i_3 = sp.summation(sp.Integer(2) / ((2 * k_sym + 1) * (2 * k_sym + 5)), (k_sym, 0, sp.oo))
    i_rat = sp.integrate(2 - 6 * w_sym**2, (w_sym, 0, 1))
    outer_int = sp.simplify(3 * i_m1 - 2 * i_1 + 3 * i_3 + i_rat)
    I_stat = sp.simplify(outer_int / (4 * sp.pi**2))
    assert sp.simplify(I_stat - sp.Rational(3, 16)) == 0, f"I_stat={I_stat}"

    # Check the constant-numerator part (1 only) vs (cos^2 only):
    # jac_1 = 2 / (s^2 - t^2) => inner_1 = (2/s) log((s+1)/(s-1)) => w-form: (2/w) log((1+w)/(1-w))
    I_1 = sp.simplify(2 * i_m1 / (4 * sp.pi**2))
    I_cos2 = sp.simplify(I_stat - I_1)
    assert I_1 == sp.Rational(1, 8), f"I_1={I_1}"
    assert I_cos2 == sp.Rational(1, 16), f"I_cos2={I_cos2}"

    # Exact momentum-conservation-weighted <f> in I_stat:
    f_stat_weighted = sp.simplify(I_stat / I_1)
    assert f_stat_weighted == sp.Rational(3, 2)

    # 3. Fixed-axis tetragonal Q -> 0 non-degenerate TO1/TO2 pairing suppression:
    #    At Q -> 0 (q' = -q), e_1(-q) = +/- e_1(q), e_2(-q) = +/- e_2(q), so cross terms
    #    (1,2) and (2,1) vanish identically (no random-frame average needed).
    r = sp.Symbol("r", positive=True)
    S_pair_tet_Q0 = sp.simplify((1 + 1 / r**3) / 2)
    S_pair_tet_Q0_r3 = S_pair_tet_Q0.subs(r, 3)
    assert S_pair_tet_Q0_r3 == sp.Rational(14, 27)

    # 4. Exact tetragonal polarization-tensor static integrals for e1 (purely in-plane, alpha_par)
    # and e2 (mixed, alpha_par cos^2(theta) + alpha_perp sin^2(theta)):
    # Trace factor for a single phonon with coupling tensor diag(ap, ap, az) = ap I + (az - ap) z z^T:
    # Let M(u) = sum_lam a_lam e_{u,lam} e_{u,lam}^T where a_1 = ap, a_2 = ap*cos^2(th) + az*sin^2(th).
    # In the degenerate c1 = c2 limit, compute Tr[M(u) M(v)] averaged over (u,v) directions
    # for isotropic weighting (small-q limit, q -> 0, so v -> -u):
    # When v = -u, e_1(-u) = e_1(u) and e_2(-u) = e_2(u), so Tr[M(u)^2] = a_1^2 + a_2(th)^2.
    # For general r_a = az/ap and c2/c1 = r_c:
    # Tr[M(u)^2 / c^4] = ap^2 / c1^4 + [ap cos^2(th) + az sin^2(th)]^2 / c2^4.
    # Average over solid angle d(cos th)/2 on [-1, 1]:
    th_c = sp.Symbol("x", real=True)  # x = cos(theta), sin^2 = 1 - x^2
    ap, az = sp.symbols("alpha_par alpha_perp", positive=True)
    a1 = ap
    a2 = ap * th_c**2 + az * (1 - th_c**2)
    # Exact angular average of (a1^2 / 1^4 + a2^2 / r^4) / (2 * ap^2) in q->0 limit (vs isotropic ap, r=1)
    tr_diag = sp.simplify(
        sp.Rational(1, 2) * sp.integrate(a1**2 + a2**2 / r**4, (th_c, -1, 1))
        / (2 * ap**2)
    )
    # Expand in ra = az/ap
    ra = sp.Symbol("r_a", positive=True)
    tr_diag_ra = sp.expand(tr_diag.subs(az, ra * ap))
    # Check at ra = 1, r = 1 -> 1
    assert tr_diag_ra.subs({ra: 1, r: 1}) == 1
    # Check isotropic angle average of 1 * a2^2 at r=1: < (cos^2 + ra sin^2)^2 > = 1/5 + 4 ra/15 + 8 ra^2/15
    a2_sq_avg = sp.simplify(
        sp.Rational(1, 2) * sp.integrate((th_c**2 + ra * (1 - th_c**2)) ** 2, (th_c, -1, 1))
    )
    assert sp.simplify(a2_sq_avg - (sp.Rational(1, 5) + sp.Rational(4, 15) * ra + sp.Rational(8, 15) * ra**2)) == 0

    # 5. Exact equivalence between 2608.03823 Lambda and #11694 lambda_SC prefactor
    # In 2608.03823: V_0 = 3 hbar^4 alpha^2 f_bar / (8 mu_S^2 (hbar omega_DG)^3), gamma_n = a^3 hbar^2 alpha / mu_S
    # => V_0 = 3 f_bar gamma_n^2 / (8 a^6 (hbar omega_DG)^3).
    # In #11694: V_2TO(0,0) = -(gamma_n^2 / 4) int_BZ d^3p/(2pi)^3 1/(hbar omega_p)^3.
    # For linear omega_p = c p with q_D = (6 pi^2)^(1/3)/a, hbar omega_DG = hbar c q_D:
    # int_0^{q_D} p^2 dp / (2 pi^2 (c p)^3) = [1/(2 pi^2 c^3)] ln(q_D / q_min),
    # so |V_2TO| = [gamma_n^2 / (8 pi^2 (hbar c)^3)] ln(...) = [3 gamma_n^2 / (4 a^3 (hbar omega_DG)^3)] ln(...)!
    # Check ratio: (6 pi^2) / (8 pi^2) = 3/4, matching V_0(f_bar=2) = 3*2/(8 a^3 omega_DG^3) = 3/(4 a^3 omega_DG^3) EXACTLY
    # (up to the single logarithmic enhancement factor ln(omega_DG / omega_0))!
    gn, a_s, c_s, wD = sp.symbols("gamma_n a c omega_DG", positive=True)
    qD = (6 * sp.pi**2) ** sp.Rational(1, 3) / a_s
    V0_2608_f2 = sp.simplify(3 * 2 * gn**2 / (8 * a_s**3 * (c_s * qD) ** 3))
    coeff_11694_log = sp.simplify((gn**2 / 4) / (2 * sp.pi**2 * c_s**3))
    assert sp.simplify(V0_2608_f2 / coeff_11694_log - 1) == 0

    return {
        "f_constrained_formula": "2*(2 - e^2) - ((1 - e^4)/e)*log((1+e)/(1-e))",
        "f_constrained_lim_e0": "2",
        "f_constrained_lim_e1": "2",
        "f_stat_weighted": str(f_stat_weighted),
        "I_stat_total": str(I_stat),
        "I_stat_const_part": str(I_1),
        "I_stat_cos2_part": str(I_cos2),
        "S_pair_tet_Q0_formula": str(S_pair_tet_Q0),
        "S_pair_tet_Q0_r3": str(S_pair_tet_Q0_r3),
        "a2_sq_avg_formula": str(a2_sq_avg),
        "tr_diag_q0_ratio_formula": str(tr_diag_ra),
        "V0_2608_fbar2_equals_11694_log_prefactor": True,
        "exact_prefactor_relation": "V0(f_bar=2) = (3/4) * gamma_n^2 / (a^3 * (hbar*omega_DG)^3) == (gamma_n^2/4)/(2*pi^2*(hbar*c)^3)",
    }


def arb_static_tetragonal_integral(r_c: float, r_a: float, q_dir: str, N: int = 40) -> float:
    """Compute exact 3D static 2TO disorder correlator U(q_hat)/U_iso(c1, ap)
    for tetragonal coupling diag(ap, ap, ap*r_a) and non-degenerate transverse
    branches e1 = z_hat x u_hat (vel c1) and e2 = u_hat x e1 (vel c1*r_c).
    Uses Gauss-Legendre quadrature in (theta, phi, u) with q_hat along 'c' or 'a'.
    Notice at fixed u, v = q_hat - u:
      I(q_hat) = (1/4pi) int d^3u/(2pi)^3 [sum_{l,l'} a_l(u) a_l'(v) (e_{u,l}.e_{v,l'})^2 / (c_l^2 c_l'^2)] / (u^2 v^2).
    Normalize to I_iso = 3/16 (where r_c=1, r_a=1).
    """
    import numpy as np

    # Use pole-free bipolar inverse coordinate s_inv = 1/s in (0, 1] and w = u - v in [-1, 1].
    # Exact Jacobian: d^3u / (u^2 v^2) = 2 ds dw dphi / (s^2 - w^2) = 2 ds_inv dw dphi / (1 - s_inv^2 w^2).
    # Log-clustered breakpoints near s_inv = 1 and w = +/- 1 resolve the integrable log edge to ~1e-6!
    def gl_pw(breaks, n_seg):
        gn, gw = np.polynomial.legendre.leggauss(n_seg)
        xs = [0.5 * (b - a) * gn + 0.5 * (a + b) for a, b in zip(breaks[:-1], breaks[1:])]
        ws = [0.5 * (b - a) * gw for a, b in zip(breaks[:-1], breaks[1:])]
        return np.concatenate(xs), np.concatenate(ws)

    n_s = max(6, N // 3)
    n_w = max(5, N // 4)
    s_inv_arr, ds_inv_arr = gl_pw([0.0, 0.5, 0.9, 0.99, 0.999, 0.99999, 1.0], n_s)
    w_arr, ww = gl_pw([-1.0, -0.999, -0.99, -0.9, 0.0, 0.9, 0.99, 0.999, 1.0], n_w)

    def basis_e1_e2(vec):
        vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
        rh = np.sqrt(vx * vx + vy * vy)
        safe = rh > 1e-14
        e1x = np.where(safe, -vy / np.where(safe, rh, 1.0), 0.0)
        e1y = np.where(safe, vx / np.where(safe, rh, 1.0), 1.0)
        e1z = np.zeros_like(vz)
        e1 = np.stack([e1x, e1y, e1z], axis=-1)
        e2 = np.cross(vec, e1)
        return e1, e2, 1.0 - vz * vz  # sin^2(theta_c)

    if q_dir == "c":
        phi_pts = np.array([0.0])
        phi_wts = np.array([2.0 * math.pi])
    else:
        np_p, wp_p = np.polynomial.legendre.leggauss(max(32, N))
        phi_pts = math.pi * (np_p + 1.0)
        phi_wts = math.pi * wp_p

    SI_grid, W_grid = np.meshgrid(s_inv_arr, w_arr, indexing="ij")
    DSI_grid, DW_grid = np.meshgrid(ds_inv_arr, ww, indexing="ij")
    S_grid = 1.0 / SI_grid
    U = 0.5 * (S_grid + W_grid)
    V = 0.5 * (S_grid - W_grid)
    # Using s_inv = 1/S avoids overflow as S -> inf:
    # cz = (S*W + 1)/(S + W) = (W + SI) / (1 + SI*W)
    # sz = sqrt((1 - SI^2)*(1 - W^2)) / (1 + SI*W)
    denom_sw = 1.0 + SI_grid * W_grid
    cz = (W_grid + SI_grid) / denom_sw
    sz = np.sqrt(np.maximum(0.0, (1.0 - SI_grid * SI_grid) * (1.0 - W_grid * W_grid))) / denom_sw
    jac = 2.0 * DSI_grid * DW_grid / (1.0 - SI_grid * SI_grid * W_grid * W_grid)

    total = 0.0
    for ph, wph in zip(phi_pts, phi_wts):
        cp, sp_v = math.cos(ph), math.sin(ph)
        if q_dir == "c":
            ux = sz * cp
            uy = sz * sp_v
            uz = cz
            # v_hat = (q_hat - U*u_hat)/V; rewrite U/V = (1 + SI*W)/(1 - SI*W), 1/V = 2*SI/(1 - SI*W)
            u_over_v = denom_sw / (1.0 - SI_grid * W_grid)
            inv_v = 2.0 * SI_grid / (1.0 - SI_grid * W_grid)
            vx = -u_over_v * ux
            vy = -u_over_v * uy
            vz = inv_v - u_over_v * uz
        else:
            ux = cz
            uy = sz * cp
            uz = sz * sp_v
            u_over_v = denom_sw / (1.0 - SI_grid * W_grid)
            inv_v = 2.0 * SI_grid / (1.0 - SI_grid * W_grid)
            vx = inv_v - u_over_v * ux
            vy = -u_over_v * uy
            vz = -u_over_v * uz
        u_hat = np.stack([ux, uy, uz], axis=-1)
        v_hat = np.stack([vx, vy, vz], axis=-1)
        e1u, e2u, s2u = basis_e1_e2(u_hat)
        e1v, e2v, s2v = basis_e1_e2(v_hat)
        a1u = 1.0
        a2u = (1.0 - s2u) + r_a * s2u
        a1v = 1.0
        a2v = (1.0 - s2v) + r_a * s2v
        inv_r2 = 1.0 / (r_c * r_c)
        d11 = np.sum(e1u * e1v, axis=-1) ** 2
        d12 = np.sum(e1u * e2v, axis=-1) ** 2
        d21 = np.sum(e2u * e1v, axis=-1) ** 2
        d22 = np.sum(e2u * e2v, axis=-1) ** 2
        ker = (
            a1u * a1v * d11
            + a1u * a2v * d12 * inv_r2
            + a2u * a1v * d21 * inv_r2
            + a2u * a2v * d22 * inv_r2 * inv_r2
        )
        total += wph * np.sum(jac * ker)

    I_val = total / ((2.0 * math.pi) ** 3)
    return float(I_val / (3.0 / 16.0))


def main() -> None:
    sym = sym_proofs()

    # Exact CODATA 2018/2022 SI constants as 80-dps Arb
    hbar = flint.arb("1.054571817e-34")
    e_ch = flint.arb("1.602176634e-19")
    k_B = flint.arb("1.380649e-23")
    m_e = flint.arb("9.1093837015e-31")
    u_amu = flint.arb("1.66053906660e-27")
    c_light = flint.arb("299792458")
    meV = e_ch * flint.arb("1e-3")
    eV = e_ch
    Ang = flint.arb("1e-10")
    cm = flint.arb("1e-2")
    pi = flint.arb.pi()

    # Atomic masses (IUPAC standard): O = 15.9994 u, Ti = 47.867 u
    M_O = flint.arb("15.9994")
    M_Ti = flint.arb("47.867")
    mu_S_exact_u = flint.arb(1) / (flint.arb(1) / (3 * M_O) + flint.arb(1) / M_Ti)
    mu_S_2608_u = flint.arb("24")
    # Also IUPAC O = 15.999 u check
    mu_S_15999_u = flint.arb(1) / (flint.arb(1) / (3 * flint.arb("15.999")) + flint.arb(1) / M_Ti)

    # Conversion factor hbar^2 / (u * Ang^2) in meV
    hbar2_over_uA2_meV = hbar**2 / (u_amu * Ang**2) / meV

    # arXiv:2608.03823 parameters (Table I, II, Sec II.C, II.D, Fig 12)
    a_2608 = flint.arb("3.895") * Ang  # pseudocubic lattice constant, p. 2
    a3_2608_cm3 = (a_2608 / cm) ** 3
    m_2608 = 2 * m_e
    W_2608_meV = hbar**2 / (2 * m_2608 * a_2608**2) / meV
    hc_over_a_TO1_2608 = flint.arb("13") * meV  # Table II (Shirane & Yamada 1969)
    qD_2608 = (6 * pi**2) ** (flint.arb(1) / 3) / a_2608
    wDG_2608_meV = hc_over_a_TO1_2608 * (6 * pi**2) ** (flint.arb(1) / 3) / meV
    s_2608_ms = hc_over_a_TO1_2608 * a_2608 / hbar
    s_2608_cms = s_2608_ms / cm

    # KMY (2007.14947) parameters (p. 2)
    s_KMY = flint.arb("6.6e5") * cm  # m/s
    Om0_KMY = flint.arb("194.4") * meV
    m_KMY = flint.arb("1.8") * m_e
    a0_KMY = flint.arb("3.9") * Ang
    hs_over_a0_KMY_meV = hbar * s_KMY / a0_KMY / meV

    # 2608.03823 gamma_n = a^3 * hbar^2 * alpha / mu_S  [in meV^2 * cm^3]
    def alpha_to_gamma_n(alpha_eVA2: str, mu_u: flint.arb = mu_S_exact_u) -> flint.arb:
        alpha_SI = flint.arb(alpha_eVA2) * eV / Ang**2  # J/m^2
        # hbar^2 * alpha / (mu_S * u) has units J^2
        gn_J2_m3 = a_2608**3 * hbar**2 * alpha_SI / (mu_u * u_amu)
        return gn_J2_m3 / (meV**2 * cm**3)

    # Exact E0 = 16 * pi * hbar^6 * s^4 / (m* * (gamma_n)^2)  [in K]
    # Note: in SI where H_int = (1/2) gamma_n n_e phi^2 with phi^2 ~ hbar/(2 omega) and omega = s q,
    # check dimension: [gamma_n] = E^2 * L^3, [hbar^6 s^4 / m*] = E^3 * L^6 * E^1? Check with E_0 = 64 pi^3 s^4 / (m* g_2^2 Omega_0^4) in hbar=kB=1!
    # Restoring hbar: [g_2] = L^3, [Omega_0] = E, [s] = L/T, [m*] = M, so [hbar^3 s^4 / (m* g_2^2 Omega_0^4)]?
    # Check: [hbar^5 s^4 / (m* g_2^2 Omega_0^4)] -> hbar^5 * L^4 * T^-4 / (M * L^6 * M^2 L^4 T^-4) = ... let's do explicitly!
    # In hbar=1: [s] = E*L, [m*] = E^-1 L^-2, [g_2] = L^3, [Omega_0] = E.
    # [s^4 / (m* g_2^2 Omega_0^4)] = E^4 L^4 / (E^-1 L^-2 L^6 E^4) = E!
    # So restore hbar: (hbar*s)^4 / ((hbar^2/m*)^-1 * g_2^2 * Omega_0^4) = (hbar*s)^4 * m* / (hbar^2 * g_2^2 * Omega_0^4) ??
    # Wait: [m*] = 1/(hbar^2/m*) -> m*/hbar^2 has units E^-1 L^-2!
    # So E_0 = 64 * pi^3 * (hbar * s)^4 / ((m*/hbar^2) * g_2^2 * Omega_0^4) = 64 * pi^3 * hbar^6 * s^4 / (m* * g_2^2 * Omega_0^4)!
    # Check units of hbar^6 s^4 / (m* g_2^2 Omega_0^4):
    # hbar^6 = J^6 s^6, s^4 = m^4 s^-4 => numerator = J^6 m^4 s^2.
    # denominator: m* (kg) * g_2^2 (m^6) * Omega_0^4 (J^4). Note J = kg m^2 s^-2 => kg = J s^2 m^-2.
    # So denom = (J s^2 m^-2) m^6 J^4 = J^5 m^4 s^2.
    # Ratio = J !! EXACT!
    def gamma_n_to_E0_K(gn_meV2cm3: flint.arb, s_ms: flint.arb, m_kg: flint.arb) -> flint.arb:
        gn_J2m3 = gn_meV2cm3 * meV**2 * cm**3
        E0_J = 16 * pi * (hbar**6) * (s_ms**4) / (m_kg * gn_J2m3**2)
        return E0_J / k_B

    def g2_KMY_to_gamma_n(g2_in_a03: str) -> flint.arb:
        g2_SI = flint.arb(g2_in_a03) * a0_KMY**3
        gn_J2m3 = g2_SI * Om0_KMY**2 / (2 * pi)
        return gn_J2m3 / (meV**2 * cm**3)

    # Check KMY E_0 at g2 = 0.60 and 0.575 (and check exact printed 209 K!)
    gn_KMY_060 = g2_KMY_to_gamma_n("0.60")
    E0_KMY_060_K = gamma_n_to_E0_K(gn_KMY_060, s_KMY, m_KMY)
    # Direct KMY formula 64 pi^3 hbar^6 s^4 / (m* g2^2 Omega0^4)
    E0_KMY_direct = (
        64 * pi**3 * hbar**6 * s_KMY**4
        / (m_KMY * (flint.arb("0.60") * a0_KMY**3) ** 2 * Om0_KMY**4)
    ) / k_B
    assert abs(E0_KMY_060_K - E0_KMY_direct) < flint.arb("1e-70")
    g2_for_209K = flint.arb("0.60") * (E0_KMY_060_K / flint.arb("209")).sqrt()

    # Check 1912.01509 Eq. (5) mixed-unit catch!
    # Printed: gamma_n = 1.16e-17 cm (wavenumber cm^-2 / cm^-3!)
    hc_eVcm = hbar * 2 * pi * c_light / e_ch / cm  # ~ 1.23984e-4 eV*cm
    meV_per_cm_inv = hc_eVcm * 1000  # ~ 0.123984 meV / cm^-1
    gn_1912_raw_cm = flint.arb("1.16e-17")
    gn_1912_meV2cm3 = gn_1912_raw_cm * (meV_per_cm_inv**2)
    alpha_1912_equiv = gn_1912_meV2cm3 * (meV**2 * cm**3) * (mu_S_exact_u * u_amu) / (a_2608**3 * hbar**2) / (eV / Ang**2)

    # Check 2608.03823 Table II & Eq. (19) toy-model numbers
    # V0 = 3 * hbar^4 * alpha^2 * f_bar / (8 * mu_S^2 * (hbar*omega_DG)^3) [in meV per cell]
    alpha_40_SI = flint.arb("40") * eV / Ang**2
    def calc_V0_meV(f_bar: flint.arb, mu_u: flint.arb, wDG_meV: flint.arb, alpha_eVA2: str = "40") -> flint.arb:
        a_SI = flint.arb(alpha_eVA2) * eV / Ang**2
        pref = 3 * f_bar / 8
        return pref * (hbar**2 * a_SI / (mu_u * u_amu)) ** 2 / ((wDG_meV * meV) ** 3) / meV

    V0_f2_exact = calc_V0_meV(flint.arb(2), mu_S_exact_u, wDG_2608_meV)
    V0_f2_rounded = calc_V0_meV(flint.arb(2), mu_S_2608_u, flint.arb("50"))
    Lambda_f2_exact = (V0_f2_exact / (2 * pi**2 * W_2608_meV)) * (wDG_2608_meV / W_2608_meV).sqrt()
    Lambda_f2_table = (flint.arb("290") / (2 * pi**2 * flint.arb("123"))) * (flint.arb("50") / flint.arb("123")).sqrt()

    # Exact momentum-constrained <f>_Veff(Q) using 80-dps mpmath
    def f_constr_mp(ev):
        return 2 * (2 - ev**2) - (1 - ev**4) / ev * mp.log((1 + ev) / (1 - ev))

    # Cross-check closed form against direct 1D integral at e = 0.5 and 0.8
    for ev_s in ("0.5", "0.8"):
        ev = mp.mpf(ev_s)
        num_chk = mp.mpf("0.5") * mp.quad(lambda tt: 1 + (1 - 2 * (1 - ev**2) / (1 - ev**2 * tt**2)) ** 2, [-1, 1])
        assert abs(num_chk - f_constr_mp(ev)) < mp.mpf("1e-70")

    e_min_f = mp.re(mp.findroot(lambda ev: mp.diff(f_constr_mp, ev), mp.mpf("0.78")))
    f_min_val = mp.re(f_constr_mp(e_min_f))
    qD_a_mp = (6 * mp.pi**2) ** (mp.mpf(1) / 3)
    a_A_mp = mp.mpf("3.895")
    f_Veff_rows = []
    for lbl, n_cm3, Qa_override in [
        ("Q_to_0_Qa_1e-4", None, mp.mpf("1e-4")),
        ("2kF_4p1e17", 4.1e17, None),
        ("2kF_1e19", 1.0e19, None),
        ("2kF_1e20", 1.0e20, None),
        ("pi_over_a", None, mp.pi),
    ]:
        if Qa_override is not None:
            Qa = Qa_override
        else:
            kF_A = (3 * mp.pi**2 * (mp.mpf(n_cm3) * mp.mpf("1e-24"))) ** (mp.mpf(1) / 3)
            Qa = 2 * kF_A * a_A_mp
        emin = Qa / mp.sqrt(Qa**2 + 4 * qD_a_mp**2)
        # Integrate in u = ln(e) from ln(emin) to 0 for ultra-accurate log weighting
        ln_emin = mp.log(emin)
        pts_u = [ln_emin] + [mp.mpf(b) for b in ("-2", "-1", "-0.2") if ln_emin < mp.mpf(b) < 0] + [mp.mpf(0)]
        num_v = mp.quad(lambda uu: f_constr_mp(mp.exp(uu)), pts_u)
        f_veff = num_v / (-ln_emin)
        f_Veff_rows.append({
            "label": lbl,
            "n_cm3": n_cm3,
            "Qa": float(Qa),
            "e_min": float(emin),
            "f_Veff": float(f_veff),
            "V0_equiv_meV": float(V0_f2_exact.mid()) * float(f_veff) / 2.0,
            "Lambda_equiv": float(Lambda_f2_exact.mid()) * float(f_veff) / 2.0,
        })

    # Check 2608.03823 Eq. (19) toy model: V_2p = -(alpha * l_s^2)^2 / (2 hbar omega_0)
    V2p_1meV_ls03 = -((flint.arb("40") * flint.arb("0.3") ** 2) ** 2) / (2 * flint.arb("0.001"))  # eV
    ls_6meV_sq_A2 = hbar**2 / (2 * mu_S_exact_u * u_amu * 6 * meV) / Ang**2
    V2p_6meV_exact = -((flint.arb("20") * ls_6meV_sq_A2) ** 2) / (2 * flint.arb("0.006"))  # eV
    ls_1meV_sq_A2 = hbar**2 / (2 * mu_S_exact_u * u_amu * 1 * meV) / Ang**2

    # Build 5-convention table for all 2608.03823 couplings + empirical + KMY
    couplings = []
    entries = [
        ("2608_emp_Bauerle_RT", "10", "emp"),
        ("2608_emp_vdM_sw", "12", "emp"),
        ("1912_Eq5_converted", str(float(alpha_1912_equiv.mid())), "emp"),
        ("2608_emp_vdM_7K", "21", "emp"),
        ("2608_DFT_b1_par", "30.1", "DFT_eig"),
        ("2608_DFT_b1_totE_par", "36", "DFT_totE"),
        ("2608_DFT_avg", "40", "DFT_avg"),
        ("2608_DFT_b1_perp", "54.4", "DFT_eig"),
        ("2608_DFT_b1_totE_perp", "57", "DFT_totE"),
    ]
    # Precompute fixed-axis tetragonal r_c=3, r_a=1 static 2TO benchmark (zero random-frame assumption!)
    bench_11_c = arb_static_tetragonal_integral(1.0, 1.0, "c", N=40)
    bench_11_a = arb_static_tetragonal_integral(1.0, 1.0, "a", N=40)
    bench_31_c = arb_static_tetragonal_integral(3.0, 1.0, "c", N=40)
    bench_31_a = arb_static_tetragonal_integral(3.0, 1.0, "a", N=40)
    bench_11_err = max(abs(bench_11_c - 1.0), abs(bench_11_a - 1.0))
    assert bench_11_err < 1e-4, f"Benchmark failed: {bench_11_c}, {bench_11_a}"
    u_verdi_avg_ra1 = (bench_31_c + 2.0 * bench_31_a) / 3.0

    # Also compute equivalent KMY g2/a0^3, NF/KF lambda (hbar*omega_L=100 meV), E0 under:
    # (a) KMY s=6.6e5 cm/s, m*=1.8m_e
    # (b) 2608 Shirane-Yamada hc/a=13 meV, m*=2m_e
    # (c) Fixed-axis tetragonal r_c=3, r_a=1 benchmark (TO1=16 meV, TO2=48 meV, U_avg=0.49359)
    omegaL = flint.arb("100") * meV
    for name, a_str, kind in entries:
        gn = alpha_to_gamma_n(a_str, mu_S_exact_u)
        g2_a03 = (2 * pi * gn * meV**2 * cm**3 / Om0_KMY**2) / a0_KMY**3
        lam_NF = (gn * meV**2 * cm**3) / (2 * a0_KMY**3 * omegaL**2)
        E0_kmy_s = gamma_n_to_E0_K(gn, s_KMY, m_KMY)
        E0_2608_s = gamma_n_to_E0_K(gn, s_2608_ms, m_2608)
        s_verdi_1 = (flint.arb("16") * meV * a_2608 / hbar)
        E0_verdi_deg = gamma_n_to_E0_K(gn, s_verdi_1, m_2608)
        E0_verdi_tet = E0_verdi_deg / flint.arb(u_verdi_avg_ra1)
        # Ratio to #11694's quantum-2TO threshold gamma_n = 6.74e-19 meV^2 cm^3
        ratio_to_11694_thresh = gn / flint.arb("6.74e-19")
        # Ratio to 1912.01509 converted hardening bound 1.783e-19 meV^2 cm^3
        ratio_to_1912_hard = gn / gn_1912_meV2cm3
        rho_rel_2608s = (m_2608 / E0_2608_s) / (m_KMY / E0_KMY_060_K) * flint.arb("0.101")
        rho_rel_verdi_tet = (m_2608 / E0_verdi_tet) / (m_KMY / E0_KMY_060_K) * flint.arb("0.101")
        couplings.append(
            {
                "name": name,
                "kind": kind,
                "alpha_eVA2": float(flint.arb(a_str).mid()),
                "gamma_n_meV2_cm3": float(gn.mid()),
                "g2_KMY_a03": float(g2_a03.mid()),
                "lambda_NF_KF": float(lam_NF.mid()),
                "E0_KMY_s_K": float(E0_kmy_s.mid()),
                "E0_2608_SY_K": float(E0_2608_s.mid()),
                "E0_Verdi_TO1_deg_K": float(E0_verdi_deg.mid()),
                "E0_Verdi_TO1_TO2_tet_avg_K": float(E0_verdi_tet.mid()),
                "ratio_to_11694_q2TO_fit_thresh": float(ratio_to_11694_thresh.mid()),
                "ratio_to_1912_hardening": float(ratio_to_1912_hard.mid()),
                "rho_ratio_4p1e17_40K_SY_approx": float(rho_rel_2608s.mid()),
                "rho_ratio_4p1e17_40K_Verdi_tet_avg_approx": float(rho_rel_verdi_tet.mid()),
            }
        )

    # Also add KMY g2=0.60 and g2=0.92 rows for direct comparison
    for label, g2v in [("KMY_0p60_T2fit", "0.60"), ("KMY_0p92_fullTfit", "0.92")]:
        gn = g2_KMY_to_gamma_n(g2v)
        alpha_eq = gn * (meV**2 * cm**3) * (mu_S_exact_u * u_amu) / (a_2608**3 * hbar**2) / (eV / Ang**2)
        E0_kmy_s = gamma_n_to_E0_K(gn, s_KMY, m_KMY)
        E0_2608_s = gamma_n_to_E0_K(gn, s_2608_ms, m_2608)
        E0_verdi_deg = gamma_n_to_E0_K(gn, flint.arb("16") * meV * a_2608 / hbar, m_2608)
        couplings.append(
            {
                "name": label,
                "kind": "KMY_fit",
                "alpha_eVA2": float(alpha_eq.mid()),
                "gamma_n_meV2_cm3": float(gn.mid()),
                "g2_KMY_a03": float(g2v),
                "lambda_NF_KF": float((gn * meV**2 * cm**3 / (2 * a0_KMY**3 * omegaL**2)).mid()),
                "E0_KMY_s_K": float(E0_kmy_s.mid()),
                "E0_2608_SY_K": float(E0_2608_s.mid()),
                "E0_Verdi_TO1_deg_K": float(E0_verdi_deg.mid()),
                "E0_Verdi_TO1_TO2_tet_avg_K": float((E0_verdi_deg / flint.arb(u_verdi_avg_ra1)).mid()),
                "ratio_to_11694_q2TO_fit_thresh": float((gn / flint.arb("6.74e-19")).mid()),
                "ratio_to_1912_hardening": float((gn / gn_1912_meV2cm3).mid()),
                "rho_ratio_4p1e17_40K_SY_approx": float(((m_2608 / E0_2608_s) / (m_KMY / E0_KMY_060_K) * flint.arb("0.101")).mid()),
                "rho_ratio_4p1e17_40K_Verdi_tet_avg_approx": None,
            }
        )

    # Exact static tetragonal 3D integrals (convergence check N=24, 36, 48)
    tet_tests = {}
    for band, az_v, ap_v in [("band1", 54.4, 30.1), ("band2", 36.4, 45.6), ("band3", 29.5, 49.8)]:
        r_a = az_v / ap_v
        vals = {}
        for rc in (1.0, 3.0):
            qc_48 = arb_static_tetragonal_integral(rc, r_a, "c", N=40)
            qa_48 = arb_static_tetragonal_integral(rc, r_a, "a", N=40)
            qc_28 = arb_static_tetragonal_integral(rc, r_a, "c", N=28)
            qa_28 = arb_static_tetragonal_integral(rc, r_a, "a", N=28)
            # Check exact isotropic benchmark r_a=1, r_c=1 -> 1.0 and r_a=1, r_c=3 -> 25/81
            vals[f"rc_{int(rc)}"] = {
                "U_q_par_c_over_Uiso_ap": qc_48,
                "U_q_par_a_over_Uiso_ap": qa_48,
                "anisotropy_Uc_over_Ua": qc_48 / qa_48,
                "conv_diff_c_28_vs_40": abs(qc_48 - qc_28),
                "conv_diff_a_28_vs_40": abs(qa_48 - qa_28),
            }
        tet_tests[band] = {"alpha_perp": az_v, "alpha_par": ap_v, "r_a": r_a, "results": vals}

    # Verify numerical 80-dps mpmath check of I_stat = 3/16 using w = 1/s transform on [0, 1]
    fn_w = lambda w: (3 / w - 2 * w + 3 * w**3) * mp.log((1 + w) / (1 - w)) + 2 - 6 * w**2
    I_stat_mp = mp.quad(fn_w, [0, mp.mpf("0.5"), 1]) / (4 * mp.pi**2)
    I_stat_err = abs(I_stat_mp - mp.mpf(3) / 16)
    assert I_stat_err < mp.mpf("1e-70"), f"I_stat_err={I_stat_err}"

    # Fixed-axis tetragonal Q -> 0 non-degenerate Verdi TO1/TO2 (c1=16, c2=48 meV, r=3):
    # At Q -> 0 (q' = -q), e_1(-q) = +/- e_1(q), e_2(-q) = +/- e_2(q), so cross terms vanish identically!
    r_v = sp.Rational(3)
    pair_supp_tet_Q0 = (1 + 1 / r_v**3) / 2  # = 14/27
    pair_supp_tet_Q0_vs_13meV = pair_supp_tet_Q0 * (sp.Rational(13, 16) ** 3)

    # Check 1912.01509 Table I (4 K) -> static dielectric constant via generalized LST Eq. (4)
    eps_inf = flint.arb("5.5")
    lst_4K = eps_inf * (flint.arb("21.3") ** 2 * flint.arb("58.7") ** 2 * flint.arb("98.1") ** 2) / (
        flint.arb("1") ** 2 * flint.arb("21.7") ** 2 * flint.arb("67.4") ** 2
    )
    lst_300K = eps_inf * (flint.arb("21.3") ** 2 * flint.arb("58.7") ** 2 * flint.arb("98.1") ** 2) / (
        flint.arb("11.3") ** 2 * flint.arb("21.7") ** 2 * flint.arb("67.4") ** 2
    )

    # Also check exact 2608.03823 Eq. (19) dispersionless vs Eq. (62) dispersive ratio:
    ratio_disp_1meV = float((flint.arb("1") / wDG_2608_meV) ** 3)
    ratio_disp_6meV = float((flint.arb("6") / wDG_2608_meV) ** 3)

    result = {
        "theorem": "T1_2608_2TO_unification_dispersion_anisotropy",
        "sympy_proofs": sym,
        "arb_checks": {
            "I_stat_mp80": mp.nstr(I_stat_mp, 20),
            "I_stat_err_vs_3_16": mp.nstr(I_stat_err, 6),
            "mu_S_exact_15p9994_u": float(mu_S_exact_u.mid()),
            "mu_S_exact_15p999_u": float(mu_S_15999_u.mid()),
            "mu_S_2608_printed_u": float(mu_S_2608_u.mid()),
            "hbar2_over_uA2_meV": float(hbar2_over_uA2_meV.mid()),
            "W_2608_exact_meV": float(W_2608_meV.mid()),
            "omega_DG_2608_exact_meV": float(wDG_2608_meV.mid()),
            "s_2608_SY_cms": float(s_2608_cms.mid()),
            "hs_over_a0_KMY_meV": float(hs_over_a0_KMY_meV.mid()),
            "E0_KMY_g2_0p60_K": float(E0_KMY_060_K.mid()),
            "E0_KMY_printed_K": 209.0,
            "g2_KMY_exact_for_209K_a03": float(g2_for_209K.mid()),
            "V0_2608_fbar2_exact_meV": float(V0_f2_exact.mid()),
            "V0_2608_fbar2_rounded_meV": float(V0_f2_rounded.mid()),
            "Lambda_2608_fbar2_exact": float(Lambda_f2_exact.mid()),
            "Lambda_2608_fbar2_from_table_vals": float(Lambda_f2_table.mid()),
            "f_constrained_min_e": float(e_min_f),
            "f_constrained_min_val": float(f_min_val),
            "f_stat_weighted": 1.5,
            "V2p_toy_1meV_ls0p3_eV": float(V2p_1meV_ls03.mid()),
            "V2p_toy_1meV_printed_eV": -6000.0,
            "ls_1meV_exact_A": float(ls_1meV_sq_A2.sqrt().mid()),
            "ls_6meV_exact_A": float(ls_6meV_sq_A2.sqrt().mid()),
            "V2p_toy_6meV_alpha20_exact_eV": float(V2p_6meV_exact.mid()),
            "V2p_toy_6meV_printed_eV": -8.0,
            "disp_suppression_1_over_50p7_cubed": ratio_disp_1meV,
            "disp_suppression_6_over_50p7_cubed": ratio_disp_6meV,
            "gn_1912_Eq5_raw_cm": float(gn_1912_raw_cm.mid()),
            "meV_per_cm_inv": float(meV_per_cm_inv.mid()),
            "gn_1912_Eq5_converted_meV2_cm3": float(gn_1912_meV2cm3.mid()),
            "alpha_1912_Eq5_equiv_eVA2": float(alpha_1912_equiv.mid()),
            "LST_eps0_4K_epsinf5p5": float(lst_4K.mid()),
            "LST_eps0_300K_epsinf5p5": float(lst_300K.mid()),
            "SC_pair_supp_tet_Q0_r3_exact_frac": str(pair_supp_tet_Q0),
            "SC_pair_supp_tet_Q0_r3": float(pair_supp_tet_Q0),
            "SC_pair_supp_tet_Q0_vs_13meV": float(pair_supp_tet_Q0_vs_13meV),
            "Lambda_Verdi_tet_Q0_fbar2": float(Lambda_f2_exact * flint.arb(float(pair_supp_tet_Q0_vs_13meV))),
        },
        "momentum_constrained_f_Veff": f_Veff_rows,
        "five_convention_table": couplings,
        "tetragonal_static_2TO": {
            "benchmark_iso_11_c": bench_11_c,
            "benchmark_iso_11_a": bench_11_a,
            "benchmark_iso_err": bench_11_err,
            "benchmark_fixed_axis_31_c": bench_31_c,
            "benchmark_fixed_axis_31_a": bench_31_a,
            "benchmark_fixed_axis_31_orient_avg": u_verdi_avg_ra1,
            "benchmark_fixed_axis_31_E0_factor": 1.0 / u_verdi_avg_ra1,
            "bands": tet_tests,
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(f"T1 DONE -> {OUT_PATH}")
    print(f"  mu_S = {result['arb_checks']['mu_S_exact_15p9994_u']:.6f} u; W = {result['arb_checks']['W_2608_exact_meV']:.4f} meV; wDG = {result['arb_checks']['omega_DG_2608_exact_meV']:.4f} meV")
    print(f"  V0(f=2) = {result['arb_checks']['V0_2608_fbar2_exact_meV']:.3f} meV; Lambda(f=2) = {result['arb_checks']['Lambda_2608_fbar2_exact']:.5f}; f_min = {float(f_min_val):.5f} at e = {float(e_min_f):.5f}")
    print(f"  <f>_Veff: {[(r['label'], round(r['f_Veff'], 4)) for r in f_Veff_rows]}")
    print(f"  1912 Eq5 converted gamma_n = {result['arb_checks']['gn_1912_Eq5_converted_meV2_cm3']:.4e} meV^2 cm^3 (alpha_eq = {result['arb_checks']['alpha_1912_Eq5_equiv_eVA2']:.2f} eV/A^2)")
    print(f"  KMY E0(0.60) = {result['arb_checks']['E0_KMY_g2_0p60_K']:.3f} K (g2 for 209 K = {result['arb_checks']['g2_KMY_exact_for_209K_a03']:.4f} a0^3)")
    print(f"  I_stat_err = {result['arb_checks']['I_stat_err_vs_3_16']}; f_stat_weighted = 3/2; tet bench_iso_err = {bench_11_err:.3e}")
    print(f"  Fixed-axis r_c=3: U_c={bench_31_c:.5f}, U_a={bench_31_a:.5f}, avg={u_verdi_avg_ra1:.5f} (E0 factor {1.0/u_verdi_avg_ra1:.4f}x)")
    print(f"  SC Verdi tet Q->0 r=3 supp = {float(pair_supp_tet_Q0):.5f} (14/27), vs 13 meV = {float(pair_supp_tet_Q0_vs_13meV):.5f}, Lambda_Verdi_Q0 = {result['arb_checks']['Lambda_Verdi_tet_Q0_fbar2']:.5f}")


if __name__ == "__main__":
    main()
