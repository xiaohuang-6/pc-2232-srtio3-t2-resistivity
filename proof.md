# Derivations, Cross-Checks, and Honest Scope for `PC-2232` (`PC-002232`)

**Status:** **partial result** toward the open problem **PC-2232** (*Microscopic origin of quadratic normal-state resistivity in dilute $\mathrm{SrTiO_3}$*).

## Prior work and accepted submission `#11694`

This work explicitly builds on the accepted OpenRSI Physics Commons submission [`#11694`](https://github.com/OpenRSI-Foundation/physics-commons/issues/11694) by `TianyuCodings` (pinned commit `3128a13ae34c635b7106a495d130c779cededd6a`, accepted 2026-12-29), which established:
- the conditional Kohler variational ceiling for momentum-conserving $e$–$e$ scattering under constant $\tau_i$, unscreened Brooks–Herring $\tau_i \propto \varepsilon^{3/2}$, and phenomenological $1:x:x$ ratios (`x_crit = 16.03` / `23.10` single-band, `34.43` / `47.52` all 35 crystals in Models A/B);
- the 4-convention 2TO coupling dictionary (`2007.14947`, `2103.11425`, `2106.09530`, `2106.11295`), the exact equipartition Wiedemann–Franz coefficient $4/\pi^2 - 1/4$, the factor-of-6 correction to `2604.19037` MT Eq. (13) / SM Eq. (151) (and its agreement with Zyuzin `2611.11225`'s near-equilibrium heat-flow prefactors $19.5$ and $1.5$), finite-($T/E_F$) quantum 2TO DC resistivity, damped-TO1 $T^4$ scaling, Holstein–Allen 2TO optical rate, and 2TO hardening triangle (`6.74e-19 meV^2 cm^3` quantum-2TO fit threshold vs `1.8e-19 meV^2 cm^3` upper empirical hardening bound);
- the *ab initio* generalized Rashba 1-TO + Toyozawa–Fröhlich LO1–LO3 transport audit (`2210.05753`, `1903.08394`); and
- Theorems A–C for extended-Drude lattice-reactance and multiband bias in `2402.18767`.

None of those results are claimed as new here. Instead, Theorems 1–4 close specific catalogue gaps and reviewer-flagged open loopholes left by `#11694`, while leaving the positive microscopic origin of dilute STO's $T^2$ resistivity explicitly **open**.

---

## Theorem 1 — First-Principles `arXiv:2608.03823` 2TO Unification, Dispersion Asymmetry, and Tetragonal Anisotropy

*Script:* `scripts/prove_theorem_1.py` | *Data:* `data/results_t1.json`

### 1.1 Five-convention dictionary and exact momentum-constrained angular average

`arXiv:2608.03823v1` (Santacesaria et al., 4 Aug 2026) was absent from `#11694`. Matching its Slater-mode Hamiltonian with deformation-potential stiffness $\alpha$ and reduced oxygen–titanium mass $\mu_S = [1/(3M_{\mathrm{O}}) + 1/M_{\mathrm{Ti}}]^{-1}$ gives the fifth exact conversion into canonical $\gamma_n^{\mathrm{2TO}} \equiv \partial(\hbar\omega_0)^2/\partial n_e$:

$$\gamma_n^{\mathrm{2TO}} = \frac{a^3 \hbar^2 \alpha}{\mu_S} = \frac{g_2^{\mathrm{KMY}}\Omega_0^2}{2\pi} = \frac{g_{\mathrm{VCC}}^{\mathrm{CGS}}\Omega_0^2}{2\pi} = 2\lambda_{\mathrm{NF/KF}}\,a_0^3(\hbar\omega_L)^2.$$

Using IUPAC masses $M_{\mathrm{O}} = 15.9994\,\mathrm{u}$, $M_{\mathrm{Ti}} = 47.867\,\mathrm{u}$ and `2608.03823` parameters ($a = 3.895\,\text{\AA}$, $m^* = 2m_e$, $\hbar c/a = 13\,\mathrm{meV}$):
- $\mu_S = 23.966255\,\mathrm{u}$ (printed `24 u`; `23.965956 u` if $M_{\mathrm{O}} = 15.999$),
- $W = \hbar^2/(2m^* a^2) = 125.5677\,\mathrm{meV}$ (printed `123 meV`),
- $\omega_{D\Gamma} = (\hbar c/a)(6\pi^2)^{1/3} = 50.6711\,\mathrm{meV}$ (printed `50 meV`, within `1.34%`).

*(Revision note following `#14717` review: we withdraw our earlier independent-direction average $\langle f\rangle = 4/3$, $V_0 = 187.066\,\mathrm{meV}\,a^3$, $\Lambda = 0.04794$, the random-frame suppression $S_{\mathrm{iso}}(3) = 25/81$, the pairing factor $37/108$, $\Lambda_{\mathrm{Verdi}} = 0.00881$, and the Verdi columns derived from $25/81$.)* Because momentum conservation $\mathbf{q} + \mathbf{q}' = \mathbf{Q}$ couples the two phonon directions, `2608.03823` Table II's $\bar f = 2$ is **exact** as $\mathbf{Q} \to 0$ ($\mathbf{q}' = -\mathbf{q}$, $\hat{\mathbf{q}}\cdot\hat{\mathbf{q}}' = -1$, $f = 2$), giving:
- $V_0(\bar f = 2) = 280.599\,\mathrm{meV}\,a^3$ (exact constants; `291.229` with table-rounded constants vs printed `290`, within `3.24%`),
- $\Lambda(\bar f = 2) = 0.07191$ (`0.07615` from table-rounded constants vs printed `0.08`).

For general $(\mathbf{Q}, \Omega)$ in the degenerate acoustic-dispersion Eliashberg function (`2608.03823` Eq. 54, $\mathbf{q} = \mathbf{Q}/2 + \mathbf{p}$, $\mathbf{q}' = \mathbf{Q}/2 - \mathbf{p}$, $\Omega = c(q+q')$, $e = cQ/\Omega \in (0,1)$, uniform prolate spheroidal measure $dt/2$ on $[-1, 1]$ with $\cos\theta_{\mathbf{q},\mathbf{q}'} = 1 - 2(1-e^2)/(1-e^2 t^2)$), SymPy proves the closed-form momentum-constrained angular average:
$$\langle f \rangle_{\alpha^2 F}(e) = 2(2 - e^2) - \frac{1 - e^4}{e}\ln\!\left(\frac{1 + e}{1 - e}\right),$$
satisfying $\lim_{e\to 0^+} = \lim_{e\to 1^-} = 2$ and attaining its unique minimum `1.09493` at `e = 0.77947` (verified to `< 1e-70` against 80-dps `mp.quad` and to `1e-15` in C++17 at `e = 0.5`: `1.44010195874729`). Integrating against the static pairing weight $d\Omega/\Omega = de/e$ up to `2608.03823` Eq. (59)'s $\omega_D(Q)$ ($e_{\min} = Q/\sqrt{Q^2 + 4q_D^2}$) yields:

| Momentum $Q$ | $Qa$ | $e_{\min}$ | $\langle f\rangle_{V_{\mathrm{eff}}}(Q)$ | $V_0^{\mathrm{eq}}$ ($\mathrm{meV}\,a^3$) | $\Lambda^{\mathrm{eq}}$ |
|---|---:|---:|---:|---:|---:|
| $Q \to 0$ (`Qa=1e-4`) | `0.0001` | `0.00001` | `1.9274` ($\to 2$ as $Q\to 0$) | `270.41` | `0.06930` |
| $2k_F$ (`4.1e17 cm^-3`) | `0.1790` | `0.02296` | `1.7834` | `250.21` | `0.06413` |
| $2k_F$ (`1.0e19 cm^-3`) | `0.5192` | `0.06646` | `1.7004` | `238.56` | `0.06114` |
| $2k_F$ (`1.0e20 cm^-3`) | `1.1186` | `0.14204` | `1.5944` | `223.70` | `0.05733` |
| $\pi/a$ | `3.1416` | `0.37379` | `1.3497` | `189.36` | `0.04853` |

SymPy proves exact algebraic equivalence between `2608.03823`'s $V_0(\bar f=2) = \frac{3}{4}\gamma_n^2/[a^3(\hbar\omega_{D\Gamma})^3]$ and `#11694`'s logarithmic pairing prefactor $(\gamma_n^2/4)/[2\pi^2(\hbar c)^3]$, and evaluates the static 2TO 3D integral analytically via real-branch transformation $w = 1/s$:
$$I_{\mathrm{stat}} = \underbrace{\frac{1}{8}}_{\text{const}} + \underbrace{\frac{1}{16}}_{\cos^2} = \frac{3}{16},$$
verified to `0.0` at 80-dps `mpmath` and to `1.62e-6` in C++17 (`0.187499697`). The corresponding momentum-conservation-weighted polarization factor is $\langle f\rangle_{\mathrm{stat}} = (1/8 + 1/16)/(1/8) = 3/2$.

### 1.2 Fixed-axis tetragonal non-degenerate TO1/TO2 (`r_c = 3`) pairing at $Q \to 0$ and static 2TO anisotropy

Because two distinct acoustic-like TO polarizations ($\mathbf{e}_1 \perp \hat{\mathbf{c}}$, $\mathbf{e}_2 = \hat{\mathbf{q}} \times \mathbf{e}_1$) cannot be assigned rotation-invariantly on $S^2$, we use only the physically well-defined **fixed-axis tetragonal** basis (citing `2608.03823` Fig. 12 and Verdi et al. `arXiv:2211.09616`, $c_1 = 16\,\mathrm{meV}$, $c_2 = 48\,\mathrm{meV}$, $r_c = 3$):
- **Pairing at $Q \to 0$ ($\mathbf{q}' = -\mathbf{q}$):** $\mathbf{e}_1(-\mathbf{q}) = \pm\mathbf{e}_1(\mathbf{q})$ and $\mathbf{e}_2(-\mathbf{q}) = \pm\mathbf{e}_2(\mathbf{q})$, so cross terms $(1,2)+(2,1)$ vanish identically with no random-frame assumption, giving
  $$S_{\mathrm{pair,tet}}^{Q\to 0}(r_c) = \frac{1 + r_c^{-3}}{2} \xrightarrow{r_c=3} \frac{14}{27} = 0.518519.$$
  Relative to `2608.03823`'s `13 meV` reference velocity this multiplies by $(13/16)^3$, yielding `0.278121` and the $Q\to 0$ upper bound $\Lambda_{\mathrm{Verdi}}^{Q\to 0}(\bar f=2) = 0.02000$ (`3.6×` below Table II's `0.07191` / `4.0×` below printed `0.08`). Finite-$Q$ non-degenerate fixed-axis pairing depends on $(Q, \hat{\mathbf{Q}}\cdot\hat{\mathbf{c}})$ and is left open.
- **Static 2TO transport anisotropy:** Pole-free fixed-axis tetragonal 3D quadrature (`benchmark_iso_11_a = benchmark_iso_11_c = 0.9999968`, error `3.229e-6`) yields, at $r_a = 1, r_c = 3$: `U_c = 0.67078`, `U_a = 0.40500`, orientation average `(U_c + 2 U_a)/3 = 0.49359` (raising $E_0$ by `2.0260×`). Including band-dependent $\alpha_\perp/\alpha_\parallel$: at $r_c = 1$, band 1 (`54.4/30.1`) gives $U_c/U_a = 0.7080$, band 2 (`36.4/45.6`) `1.1084`, band 3 (`29.5/49.8`) `1.2323`; at $r_c = 3$, the soft in-plane branch reverses band 1 to `1.6040` (band 2 `1.6672`, band 3 `1.6773`). Convergence diff between $N=28$ and $N=40$ at $r_c = 3$ is `2.35e-3` along $a$ (`3.82e-6` along $c$).

### 1.3 Unified coupling table and primary-source catches

| Source / Entry | $\alpha$ ($\mathrm{eV/\AA^2}$) | $\gamma_n$ ($\mathrm{meV^2\,cm^3}$) | $E_0^{\mathrm{SY}}$ (K) | $E_0^{\mathrm{Verdi,tet}}$ (K) | $\gamma_n / \gamma_n^{1912}$ | $\gamma_n / 6.74\times 10^{-19}$ | $\rho/\rho_{\mathrm{exp}}$ SY | $\rho/\rho_{\mathrm{exp}}$ Verdi tet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1912_Eq5_converted` | 17.30 | $1.783\times 10^{-19}$ | 459.5 | 2135.9 | 1.00 | 0.265 | 0.047 | 0.0101 |
| `KMY_0p60_T2fit` | 20.77 | $2.141\times 10^{-19}$ | 318.8 | 1482.0 | 1.20 | 0.318 | 0.068 | — |
| `2608_DFT_avg` | 40.0 | $4.123\times 10^{-19}$ | 85.96 | 399.6 | 2.31 | 0.612 | 0.251 | 0.0539 |
| `2608_DFT_b1_perp` | 54.4 | $5.607\times 10^{-19}$ | 46.47 | 216.0 | 3.14 | 0.832 | 0.463 | 0.0997 |
| `2608_DFT_b1_totE_perp` | 57.0 | $5.875\times 10^{-19}$ | 42.33 | 196.8 | 3.29 | 0.872 | 0.509 | 0.1094 |

*(Here `Verdi,tet` denotes the fixed-axis tetragonal $r_c = 3, r_a = 1$ benchmark `U_avg = 0.49359` with exact momentum conservation. Resistivity ratios at $n = 4.1\times 10^{17}\,\mathrm{cm}^{-3}$, $T = 40\,\mathrm{K}$ are leading-order scalings relative to `#11694`'s `0.101` benchmark at KMY $g_2 = 0.60\,a_0^3$.)*

Key printed-PDF discrepancies caught in Theorem 1:
- **`1912.01509` Eq. (5) (mixed wavenumber units):** printed $\gamma_n \approx 1.16\times 10^{-17}\,\mathrm{cm}$ is in $\mathrm{cm}^{-2}/\mathrm{cm}^{-3}$; multiplying by $(hc)^2 = (0.123984\,\mathrm{meV/cm^{-1}})^2$ converts to $1.7832\times 10^{-19}\,\mathrm{meV^2\,cm^3}$ ($\alpha_{\mathrm{eq}} = 17.30\,\mathrm{eV/\AA^2}$).
- **`2007.14947` KMY $E_0$:** at $g_2 = 0.60\,a_0^3$, exact $E_0 = 191.911\,\mathrm{K}$ vs printed `209 K` (`8.18%`; printed `209 K` corresponds to $g_2 = 0.5749\,a_0^3$).
- **`2608.03823` Sec. III Eq. (19) toy estimates:** `-6480 eV` vs printed `-6000 eV` (`8.0%`) at $\omega=1\,\mathrm{meV}, l_s=0.3\,\text{\AA}, \alpha=40\,\mathrm{eV/\AA^2}$; `-7.042 eV` vs printed `-8 eV` (`12.0%`) at $\omega=6\,\mathrm{meV}, \alpha=20\,\mathrm{eV/\AA^2}$ using exact $l_s = 0.12056\,\text{\AA}$.

---

## Theorem 2 — Short-Range $s$-Wave Bloch $\hat C_{ei}$, Separable Isotropic BH Approximation, and $T$-Dependent $\varepsilon_0(T)$ Screening Test

*Script:* `scripts/prove_theorem_2.py` | *Data:* `data/results_t2.json`

Directly addresses Reviewer Request #1 / Open Loophole #2 of `#11694` across all 35 bulk crystals of `arXiv:1508.07812` Table S1 at $T = 40\,\mathrm{K}$ on both Model A (`1912.01509`, $\Gamma$ edges `[0.0, 2.0214, 15.7536] meV`) and Model B (`2210.05753`, `[0.0, 4.5018, 18.3482] meV`).

### 2.1 Inter-band contrast $x_{\mathrm{eff}} = \tau_2/\tau_1$ and explicit scattering-rate formulas

- **Short-range $s$-wave Bloch ($\Gamma_{s\text{-wave}}(b,\mathbf{k}) = \sum_\mu |\langle\mu|u_{b,\mathbf{k}}\rangle|^2 D_\mu(E_{b,\mathbf{k}})$, Gaussian broadening $\sigma = 1.0\,\mathrm{meV}$):** Exact Fermi's golden rule for orbitally diagonal, $\mathbf{k}$-independent point defects ($V_{\mu\nu} = V_0\delta_{\mu\nu}$). Yields $\max x_{\mathrm{eff}} = 1.157$ (Model A), $1.104$ (Model B) — **`14×–21×` below** `#11694`'s single-band threshold $x_{\mathrm{crit}} = 16.03$ / $23.10$. Under $\max(\mathcal{R}_{\max}, \mathcal{R}_0)$, violations are **23/35** (`6/8` single-band) in Model A and **20/35** (`3/8`) in Model B (`R_max`-only in Model A: **25/35**, `8/8` single-band). Notably, for $n = 2.4\times 10^{17}\,\mathrm{cm}^{-3}$, thermal expansion into higher-$D(\varepsilon)$ states raises bare $\rho_0(T)$ and inflates $\mathcal{R}_0(\text{$s$-wave}) = 16.20$ (vs $\mathcal{R}_{\max} = 3.78$; at $4.1\times 10^{17}$, $\mathcal{R}_0 = 12.45$, $\mathcal{R}_{\max} = 3.78$ vs exp `14.19`). Crucially, $\mathcal{R}_0 > 1$ predicts $\Delta\rho(T) \propto \rho_0$, contradicted by the matched-density disorder pairs below.
- **Separable isotropic Brooks–Herring (BH) approximation *(revised after `#14717` review #2)*:** `prove_theorem_2.py` does **not** evaluate full screened-Coulomb matrix elements between Bloch states. Instead, it evaluates the separable isotropic surrogate
  $$\Gamma_{\mathrm{BH}}^{\mathrm{approx}}(b, \mathbf{k}) \propto \frac{\Gamma_{s\text{-wave}}(b, \mathbf{k})}{k_{\mathrm{safe}}^4\,\varepsilon_0^2(n, T)}\,F_{\mathrm{BH}}\!\left(\frac{q_{\mathrm{TF}}^2}{4k_{\mathrm{safe}}^2}\right), \qquad k_{\mathrm{safe}} = \max(|\mathbf{k}|, 10^{-4})\;\;[a_0^{-1}],$$
  which recovers parabolic scaling $D_\mu/k^4 \sim k^{-3} \sim \varepsilon_{\mathrm{kin}}^{-3/2} F_{\mathrm{BH}}/\varepsilon_0^2$ while **omitting** momentum-transfer-dependent screened-Coulomb matrix elements $|\langle u_{b',\mathbf{k}'}|u_{b,\mathbf{k}}\rangle|^2/(|\mathbf{k}-\mathbf{k}'|^2 + q_{\mathrm{TF}}^2)^2$ and the transport factor $(1 - v_{b',x}/v_{b,x})$. Within this approximation (not as a full microscopic screened-Coulomb Bloch calculation), $\max x_{\mathrm{eff}} = 0.480$ (Model A), $0.419$ (Model B) — `< 1` across all 35 crystals — and holding $\varepsilon_0, q_{\mathrm{TF}}$ fixed at $T_{\mathrm{ref}} = 2\,\mathrm{K}$ yields **20/35** violations in Model A and **22/35** in Model B.
- **Exact screening regime & Kantorovich identity:** SymPy verifies $F_{\mathrm{BH}}(\xi) = \ln(1 + 1/\xi) - 1/(1 + \xi)$, $\lim_{\xi\to 0} \partial\ln\Gamma_{\mathrm{BH}}/\partial\ln\varepsilon_0 = -2$, $\lim_{\xi\to\infty} = 0$, and Kantorovich bound $(\kappa+1)^2/(4\kappa)$. Across all 35 crystals, $\xi_{\mathrm{TF}}(2\,\mathrm{K}) \in [1.1854\times 10^{-3},\, 8.7892\times 10^{-3}] \ll 1$: STO is deep in the unscreened limit everywhere (at $4.1\times 10^{17}$, $\partial\ln\Gamma/\partial\ln\varepsilon_0 = -1.7296$ at $\xi = 0.01$).

### 2.2 $T$-dependent $\varepsilon_0(T)$ screening and matched-density disorder pairs

Allowing $\varepsilon_0(T)$ to fall from `35,520` (`2 K`) to `5,211` (`40 K`) at $4.1\times 10^{17}\,\mathrm{cm}^{-3}$ drives $\rho_0^{\mathrm{BH}}(40\,\mathrm{K})/\rho_0^{\mathrm{BH}}(2\,\mathrm{K}) = 41.93\times$ (`46.19×` at $2.4\times 10^{17}$, $3\times$ above exp `14.19×`), decaying to `1.153×` at $3.93\times 10^{20}\,\mathrm{cm}^{-3}$. Any $T$-dependent impurity mechanism requires $A_{\mathrm{dirty}}/A_{\mathrm{clean}} \approx \rho_{0,\mathrm{dirty}}/\rho_{0,\mathrm{clean}}$ at matched $n$; Table S1 falsifies this across all 5 pairs:

| Pair | Dirty / Clean | $\rho_{0,\mathrm{dirty}}/\rho_{0,\mathrm{clean}}$ | $A_{\mathrm{dirty}}/A_{\mathrm{clean}}$ | Falsification factor |
|---|---|---:|---:|---:|
| `pair_1.6e18` | `SrTiO3-d_1.55e18` / `NbSTO_1.6e18` | 5.430 | 1.173 | **4.63** |
| `pair_5.8e18` | `SrTiO3-d_5.4e18` / `NbSTO_6.2e18` | 2.601 | 1.144 | **2.27** |
| `pair_1.0e19` | `SrTiO3-d_9.6e18` / `SrTiO3-d_1.06e19` | 1.874 | 0.959 | **1.95** |
| `pair_3.7e19` | `SrTiO3-d_3.5e19` / `NbSTO_3.98e19` | 3.571 | 1.121 | **3.19** |
| `pair_2.0e20` | `NbSTO_2.1e20` / `NbSTO_1.95e20` | 1.392 | 1.093 | **1.27** |

---

## Theorem 3 — Exact Kiliptari–Yudson–Maslov Kernel $F(\lambda)$, $\mathrm{Bi_2O_2Se}$, and Sykes–Brooker WF Diagnostics

*Script:* `scripts/prove_theorem_3.py` | *Data:* `data/results_t3.json`

### 3.1 Exact KYL (`arXiv:2605.21774v4`, 13 Nov 2026) kernel $F(\lambda)$

SymPy verifies the Sturm–Liouville ODE solutions $u_\pm(s) = (s \mp \beta)\left(\frac{1+s}{1-s}\right)^{\pm \beta/2}$ ($\beta = \sqrt{1+\lambda}$) and Wronskian $(1-s^2)(u_+ u_-' - u_+' u_-) = 2\beta(\beta^2 - 1)$ (`C_beta = 1/W` giving $L_s R = +\delta(s-s')$). Transforming $s = \tanh u$ and propagating left/right cumulative integrals with direct local Gauss–Legendre sub-intervals $[a, u_i]$ and $[u_i, b]$ eliminates the $|u - u'|$ diagonal cusp completely:

| $\lambda$ | $F_{\mathrm{GL}}(\lambda)$ | `mpmath` 20-dps | Rel. err (Py vs mp) | Rel. err (C++ vs Py) | Asymptote |
|---:|---:|---:|---:|---:|---:|
| `0.001` | `-0.5232063992` | — | — | — | `-0.5232060765` |
| `0.01` | `-0.5197038060` | `-0.5197038060` | `7.65e-14` | `2.78e-15` | `-0.5196717848` |
| `1.0` | `-0.3054153674` | `-0.3054153674` | `0.0` | `4.54e-15` | — |
| `100.0` | `-0.0081932516` | `-0.0081932516` | `2.12e-16` | `5.08e-15` | `-0.0083775804` |
| `1000.0` | `-0.0008358508` | — | — | — | `-0.0008377580` |

*(Revision note following `#14717` review #2: we correct the 2D KYL prefactor from $\pi/6$ to $\pi^2/3$ and withdraw all 3D violation claims against it.)* From `arXiv:2605.21774v4` Eqs. (2a)–(2b), $\sigma_i(0) = e^2 \nu_F v_F^2 \tau_i(0)$ with 2D Dirac density of states per spin $\nu_F = \varepsilon_F / (2\pi v_F^2)$ and $\Phi(0, T) = T^2/\varepsilon_F^2$, so
$$\frac{|\sigma_{ee}(0, T)|}{\sigma_i(0)} = 2\pi \left|\mathcal{F}\!\left(\frac{\tau_{ee}}{\tau_i}\right)\right|\left(\frac{T}{\varepsilon_F}\right)^2 \le 2\pi\cdot\frac{\pi}{6}\left(\frac{T}{\varepsilon_F}\right)^2 = \frac{\pi^2}{3}\left(\frac{T}{\varepsilon_F}\right)^2 \approx 3.28987\left(\frac{T}{\varepsilon_F}\right)^2.$$
Crucially, `arXiv:2605.21774v4` analyzes strictly a **2D single-valley linear-dispersion (Dirac) model** (relevant to HgTe/CdTe quantum wells), NOT a 3D multi-band $t_{2g}$ metal. It therefore does **not** establish a rigorous bound on 3D $\mathrm{SrTiO_3}$ or 3D $\mathrm{Bi_2O_2Se}$. Below we report $(\pi^2/3)/T_F^2$ solely as a 2D order-of-magnitude dimensional reference alongside the 3D parabolic Sommerfeld BH reference $(3\pi^2/4)/T_F^2$:

| Sample (`1508.07812`) | $T_F$ (K) | $A/\rho_0$ exp ($\mathrm{K}^{-2}$) | 2D Dirac KYL ref ($\pi^2/(3T_F^2)$) | `exp / KYL_2D_ref` | 3D BH Sommerfeld ($3\pi^2/(4T_F^2)$) | `exp / BH_3D` |
|---|---:|---:|---:|---:|---:|---:|
| `SrTiO3-d_4p1e17` | `13.23` | `8.264e-3` | `1.880e-2` | `0.440` | `4.230e-2` | `0.195` |
| `NbSTO_1p6e18` | `25.99` | `2.020e-2` | `4.869e-3` | `4.149` | `1.095e-2` | `1.844` |
| `NbSTO_3p98e19` | `119.29` | `2.694e-3` | `2.312e-4` | `11.653` | `5.201e-4` | `5.179` |
| `NbSTO_1p88e20` | `293.01` | `8.264e-4` | `3.832e-5` | `21.567` | `8.622e-5` | `9.585` |
| `LaSTO_3p81e20` | `500.97` | `1.515e-4` | `1.311e-5` | `11.557` | `2.949e-5` | `5.136` |

### 3.2 $\mathrm{Bi_2O_2Se}$ (`arXiv:2003.11697v2`) audit

Visual inspection of `arXiv:2003.11697v2` PDF p. 4 confirms it prints $n_U = \frac{1}{3\pi^2} k_{Fa}^2 k_{Fc} = 3\times 10^{19}\,\mathrm{cm}^{-3}$ (**no formula typo**; our earlier draft was misled by plain-text extraction splitting the fraction bar, and we withdraw that typo claim). Using $c = 12.16\,\text{\AA}$, $k_{Fc} = \pi/(2c)$, $\alpha = 1.8$, exact arithmetic gives $n_U = 2.247\times 10^{19}\,\mathrm{cm}^{-3}$ (`25.1%` below rounded `3e19`, still above all measured densities). At $n = 4.3\times 10^{18}\,\mathrm{cm}^{-3}$ ($F_{H\parallel c} = 51\,\mathrm{T}$, $m_{H\parallel c} = 0.17\,m_e$, $m_{H\parallel ab} \approx 0.25\,m_e$), $E_F = 403.0\,\mathrm{K}$ gives 3D Sommerfeld BH $A/\rho_0 = 4.557\times 10^{-5}\,\mathrm{K}^{-2}$ ($22\times$ below the paper's `~10^-3 K^-2` claim) and 2D Dirac KYL dimensional reference `2.025e-5 K^-2` (parabolic $E_F = 444.8\,\mathrm{K}$: BH `3.741e-5`, 2D KYL ref `1.663e-5 K^-2`). Even at $n = 5.1\times 10^{17}\,\mathrm{cm}^{-3}$ ($E_F = 107.4\,\mathrm{K}$), 3D BH is $6.420\times 10^{-4}\,\mathrm{K}^{-2}$ (`0.642×` of `10^-3`) and 2D KYL ref is $2.853\times 10^{-4}\,\mathrm{K}^{-2}$.

### 3.3 Exact Sykes–Brooker Nyström WF diagnostic vs `arXiv:2304.04841v2` Table I

Solved with midpoint Nyström on $[-30, 30]$ ($N = 180$ vs $240$; `conv_diff <= 2.87e-9` at $\lambda_{\mathrm{th}} = 2.9$, `1.6e-12` at $\lambda_{\mathrm{th}} = 5/3$):
- Exact benchmarks: $I_{\mathrm{el}}(0) = 2/3$ ($C_{\mathrm{el}}(0) = \pi^2/9 = 1.09662$), $I_{\mathrm{th}}(0) = 1.420264$ ($C_{\mathrm{th}}(0) = 1.27824$), $I_{\mathrm{th}}(1) = 2.0000000000$ ($C_{\mathrm{th}}(1) = 6/5$), $I_{\mathrm{th}}(5/3) = 2.852322$, and $L_0 B/A(0,0) = 1.54425$ (C++17 agrees to `1.54e-10`).
- Against `2304.04841` Table I (`S#1`, $3.1\times 10^{20}$, $L_0 B/A = 2.7 \pm 0.6$, $T_{\mathrm{BG}}^{\mathrm{KMY}} = 211.7\,\mathrm{K}$; `S#2`, $1.8\times 10^{20}$, $4.6 \pm 0.5$, $T_{\mathrm{BG}}^{\mathrm{KMY}} = 171.4\,\mathrm{K}$):
  - Equipartition 2TO gives `S#1`: `2.64` at `20 K` (coincidental, dropping to `2.10` at `30 K`) and `S#2`: `2.33` at `20 K` ($4.5\sigma$ below `4.6±0.5`), and neither crystal satisfies $T \gg T_{\mathrm{BG}}$.
  - Implied FL momentum-relaxing fraction $r_m = 1 - \lambda_{\mathrm{el}}$: at $\lambda_{\mathrm{th}} = 1$, $r_m = 0.385$ (`S#1`) and $0.223$ (`S#2`); at $\lambda_{\mathrm{th}} = 5/3$, $0.267$ (`S#1`) and $0.155$ (`S#2`).
  - Acoustic deformation potential in the BG limit yields $\Gamma_M/\Gamma_E \sim (T/T_{\mathrm{BG}})^2 \ll 1$, opposite to `2501.15771` (`30–50× >> 1`).

---

## Theorem 4 — Anisotropic Intermediate-$T^2$ ERR (`arXiv:2604.19037`) and Zyuzin (`arXiv:2611.11225v1`) Audit

*Script:* `scripts/prove_theorem_4.py` | *Data:* `data/results_t4.json`

### 4.1 Reproducing `2604.19037` MT Eq. (12) / SM Eq. (188) and exact physical values

Switching integration order yields $\gamma = \int_0^\infty dw\,J(1/w) = \int_0^\infty [f(x)/x]\,dx$ alongside $\alpha = \int_0^\infty f(x)\,dx$. Because $t_{\mathbf{x},\mathbf{y}}(m) = (x^2 + 4pm)/(2x(p+m))$ is **not** even under $m \to -m$, folding $m \in [-x/2, x/2]$ onto $[0, x/2]$ requires symmetrizing $P_{\mathrm{CM}} = \frac{1}{2}[(1+t_+^2) + (1+t_-^2)]$. With exact polarization $1 + (\hat{\mathbf{q}}_1\cdot\hat{\mathbf{q}}_2)^2$ and true $+K_-$ sign vs CM's buggy integrand:

| Case | $\alpha$ ($\alpha_+$, $\alpha_-$) | BG prefactor | $\gamma$ ($\gamma_+$, $\gamma_-$) | $T^2$ prefactor |
|---|---|---:|---|---:|
| CM buggy (`SM 142/187–188`, `3/pi^4`) | `79.0591` (`151.229`, `72.170`) | `2.43486` | `47.1088` (`66.345`, `19.236`) | `1.45085` |
| CM printed | `79.1` | — | `47.11` | — |
| Exact (`1.5/pi^4`) | `192.4007` (`132.709`, `59.691`) | **`2.96277`** | `83.2961` (`66.989`, `16.307`) | **`1.28267`** |
| Ratio Exact / CM | — | `1.2168×` | — | `0.8841×` |

All four integrals agree with zero-dependency C++17 to $\le 8.53\times 10^{-15}$ (Python refinement diffs: `conv_exact_alpha = 7.78e-4`, `conv_exact_gamma = 2.38e-4`, `conv_cm_alpha = 2.79e-6`, `conv_cm_gamma = 1.93e-6`). SymPy also verifies $M_L(1)=1$, $M_L(0^+)=\pi/2$, $M_H(\mu) = \mu^{-1/2}$ (`0 < mu < 1`), and the exact factor-of-6 equipartition deficit (`24\beta/\pi^4 = 0.23293` vs `4\beta/\pi^4 = 0.03882`, $\beta = \pi^2/4 - \pi^4/64 = 0.9453840528660516$, error `1.05e-81`).

For `LaSTO27` ($2.71\times 10^{20}\,\mathrm{cm}^{-3}$) and `LaSTO72` ($7.17\times 10^{20}\,\mathrm{cm}^{-3}$), the anisotropic interval $T_{\mathrm{BG},\perp} \ll T \ll T_{\mathrm{BG},\parallel}$ is wide open above $\omega_0$ in both bulk and strained films (`LaSTO27` Model A: `86.8`–`363.9 K` vs $\omega_0^{\mathrm{bulk}} = 81.5\,\mathrm{K}$, $\omega_0^{\mathrm{film}} = 130\,\mathrm{K}$; `LaSTO72` Model A: `120.1`–`503.2 K` vs `131.7` / `130 K`).

### 4.2 Zyuzin (`arXiv:2611.11225v1`, 8 Nov 2026) audit

SymPy verifies Eqs. (10), (13), and (15): $P_2^{\mathrm{BG,hot}} = 1.74227$, $P_2^{\mathrm{eq,hot}} = 0.24359$, $P_1^{\mathrm{BG,hot}} = 4.80823$. Near equilibrium, $P_2^{\mathrm{BG,near}} = (2\pi^2/3)(1.5\alpha_{\mathrm{exact}}/\pi^4) = 19.4943$ (matches printed `19.5` within `0.03%`), $P_2^{\mathrm{eq,near}} = 4 - \pi^2/4 = 1.5326$ (matches printed `1.5`), whereas **p. 4 prints $1/\tau^{(2)} \simeq 0.6(T_{\mathrm{BG}}/E_0)T$**, which is **`2.576×` too large** compared to both exact `0.23293` and Zyuzin's own $1.5 / (2\pi^2/3) = 0.2280$.

---

## Explicitly Remaining Open

This submission does **not** solve `PC-2232` completely:
1. No positive microscopic mechanism is established that simultaneously matches $\rho = \rho_0 + A T^2$ ($A \propto E_F^{-2}$, $\rho_0$-independent across $2.4\times 10^{17}$–$4\times 10^{20}\,\mathrm{cm}^{-3}$), constant $L_0 B/A = 2.7\text{–}4.6$ (`2304.04841`), $\Gamma_E = 0.025\text{–}0.045\,\mathrm{THz}$ (`2501.15771`), and the comparable $T^2$ resistivity in non-soft-mode $\mathrm{Bi_2O_2Se}$ (`2003.11697`).
2. Direct experimental re-analysis of raw TDTS spectra (`2402.18767`) subtracting sample-specific $\sigma_{\mathrm{lat}}(\omega,T)$ remains open.
3. Direct measurement of inter-band $\tau_2/\tau_1$ at $T \le 40\,\mathrm{K}$ and full screened-Coulomb Bloch-state matrix-element evaluation of $\hat C_{ei}$ (beyond the separable isotropic BH approximation used in Theorem 2) remain open.
