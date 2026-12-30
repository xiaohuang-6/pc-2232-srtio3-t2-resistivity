# Computation and Bug-Catch Log (`PC-2232` / `PC-002232`)

Chronological record of literature checks, Slurm executions, bugs caught and fixed, and final verification gates.

## 1. Literature & Prior-Submission Audit
- Queried `OpenRSI-Foundation/physics-commons` (`--state all`) for `PC-2232` and read accepted submission `#11694` (`TianyuCodings`, commit `3128a13ae34c635b7106a495d130c779cededd6a`, accepted 2026-12-29) plus all reviewer comments in full.
- Downloaded 15 primary PDFs outside the repository (`1912.01509`, `2007.14947`, `2402.18767`, `1508.07812`, `1903.08394`, `2003.11697`, `2106.09530`, `2106.11295`, `2210.05753`, `2304.04841`, `2501.15771`, `2604.19037`, `2605.21774v4`, `2608.03823v1`, `2611.11225v1`), rendered key tables/equations/figures via Ghostscript `png16m`, and visually inspected them. Zero PDFs or `.tex` sources enter this repository.
- Confirmed `arXiv:2608.03823` and `arXiv:2003.11697` are completely absent from `#11694`, and verified `#11694` had not solved the KYL (`2605.21774`) kernel or `2604.19037` anisotropic `gamma` integral or flagged Zyuzin (`2611.11225`) p. 4's printed `0.6` typo.
- Verified HTTP `200` on all 19 reference URLs.

## 2. Slurm Runs and Bugs Caught
- **`64172143` (packed into `64172353` -> `dbgPackA = 64173459`):** `prove_theorem_1.py` hung in `sp.integrate` on complex logs -> fixed using explicit real branch `log((s+1)/(s-1))`, `w = 1/s`, and `sp.summation` (0.48s) + 80-dps `mp.quad` (`0.0` err).
- **Local/static fixes before v2–v3:** `prove_theorem_2.py` slow `sp.limit(..., xi, oo)` replaced with `sp.series` in `u = 1/xi`; `prove_theorem_3.py` Wronskian sign fixed to `+2*beta*(beta^2-1)`; `prove_theorem_4.py` `M_H_eval` `Piecewise` replaced by direct `sp.diff` antiderivative check.
- **`64173797` (packed into `dbgPackD = 64174599`, `RC=1`):** `arb_static_tetragonal_integral` gave `2.91e6` because `alpha` crossed the `tan(pi/2)` pole -> replaced with pole-free `s_inv = 1/s` piecewise GL on `(0, 1]` (`bench_iso_err = 3.229e-6`).
- **`64183725` (packed into `dbgPackF = 64184260`, `RC=1`):** `prove_theorem_3.py` raised `NameError: main` (body nested inside helper) -> fixed top-level `def main()`. Inspecting `results_t1.json` and `results_t2.json` also caught:
  - `s_2608_cms` (cm/s) passed instead of `s_2608_ms` (m/s) in `prove_theorem_1.py` (`10^8` error in `E0_2608_SY_K`) -> fixed to `s_2608_ms`, bumping `phi` nodes to `max(32, N)`.
  - `prove_theorem_2.py` used `T`-dependent `eps_r` in `R_0` for BH Kohler ceiling and reversed `pair_2.0e20` dirty/clean ordering -> fixed to `eval_kohler(tau_bh_ref, tau_bh_ref)` (jumping BH violations from `5/35, 2/35` to `20/35, 22/35`) and swapped `NbSTO_2.1e20`/`NbSTO_1.95e20` (`pair_2.0e20 = 1.274`).
- **Pre-run citation audit:** Updated `audit_literature.py` `note` strings to compute dynamically from JSON outputs, fixed `Sec. 2.6 (L158)` (was `p. 158`), fixed `prove_theorem_3.py` comment `0.25 m_e`, and restored `mp.mp.dps = 80` before the `I_5_quad` check.
- **`64185513` (packed into `dbgPackG = 64186634`, `RC=1`):** T1 and T2 completed cleanly; T3 hit `AssertionError` on `r1 = I1 / base` because `mp.quad(..., [-30, 0, 30])` truncated `e^-30` tails -> fixed to `[-120, -10, 0, 10, 120]` and `1e-18` branch threshold.
- **`64188829` (`pc2232_v5`, `FAILED`, 59s):** T3 hit `AssertionError` on `I_kappa_0_nys` (`L=14.0` tail error `1.27e-5`) -> raised Nyström domain to `L=30.0, N=240` (`ik_err = 1.48e-12`, `iel_err = 1.44e-15`) and renamed JSON keys to `I_th_N180`/`I_th_N240`.
- **`64189267` (`pc2232_v6`, `FAILED`, 1m36s):** T3 caught a subtle `1.47e-4` diagonal-cusp error in `kyl_F_fast_2d_check` (and `cpp/crosscheck.cpp`) from `|u - u'|` in `exp(-beta |u - u'|)` on a shared GL grid -> replaced both with a cusp-free cumulative panel-split GL quadrature (Py vs `mpmath`: `7.65e-14`, `0.0`, `2.12e-16`; Py vs C++17: `<= 5.1e-15`), tightened assert to `1e-11`, silenced line-529 `RuntimeWarning`.
- **`64189492` (`pc2232_v7`, `FAILED`, 1m51s):** T1–T3 passed cleanly; T4 hit SymPy structural-equality `assert J_eq == ...` -> changed to `assert sp.simplify(J_eq - ...) == 0`.
- **`64189822` (`pc2232_v8`, `FAILED`, 1m56s):** Built all 7 JSONs (`31/32` tamper tests, zero C++17 warnings, zero stderr). Two final catches found by inspection:
  - In `prove_theorem_4.py` and `cpp/crosscheck.cpp`, `t_xy` is not even in `m -> -m`, so folding `[-x/2, x/2] -> [0, x/2]` needed symmetrization `0.5*((1+tp^2)+(1+tm^2))`; applying this snapped the buggy CM integrals from `88.357 / 52.352` directly onto the paper's printed values **`79.0591` (vs `79.1`)** and **`47.1088` (vs `47.11`)**. Also added boundary-clustered `u`/`v`/`x` panels and switched C++17 `I_stat` to `w = 1/s` (`rel = 1.62e-6`).
  - `TMP-19` caught an over-strong statement about `S#1` at `20 K` (`2.64` vs `2.7±0.6` is coincidental; `S#2` at `20 K` is `2.33` vs `4.6±0.5` and `S#1` at `30 K` is `2.10` vs `2.7±0.6`). Updated `TMP-19` accordingly.
- **`64190073` (`pc2232_v9`, `COMPLETED 0:0`, 3m31s):**
  - `./verify.sh generate` and `./verify.sh verify` both passed with zero stderr and zero C++17 warnings.
  - `32/32` tamper tests rejected; `BYTE_IDENTICAL=7/7`; `MANIFEST VERIFIED: 17 files OK`; `PYC_COUNT=0`; `LEAK_HITS=0`; `HYGIENE_OK=1`; `VERIFY_PASS=1`.
  - `audit_report.json`: `14` `checked_by_calculation` (`11` flagged, `3` within tolerance), `15` `manual_reading_only`.
  - Python vs ISO C++17 relative agreement: `5.93e-16` to `1.62e-6` (`T1 I_stat`), with `KYL` `<= 5.08e-15` and `T4` `<= 8.53e-15`.
