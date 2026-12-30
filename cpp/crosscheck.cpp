// Zero-dependency ISO C++17 cross-check for PC-2232 (Theorems 1, 2, 3, 4).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o crosscheck crosscheck.cpp -lm
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;

// Gauss-Legendre nodes/weights on [-1, 1] via Newton-Raphson on P_n(x).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(n, 0.0);
    w.assign(n, 0.0);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

void gl_piecewise(const std::vector<double>& breaks, int nseg,
                  std::vector<double>& pts, std::vector<double>& wts) {
    std::vector<double> gn, gw;
    gauss_legendre(nseg, gn, gw);
    pts.clear();
    wts.clear();
    for (size_t i = 0; i + 1 < breaks.size(); ++i) {
        double a = breaks[i], b = breaks[i + 1];
        double half = 0.5 * (b - a), mid = 0.5 * (a + b);
        for (int j = 0; j < nseg; ++j) {
            pts.push_back(half * gn[j] + mid);
            wts.push_back(half * gw[j]);
        }
    }
}

// T1: Exact static 2TO 3D integral I_stat = 3/16 via analytic t + w=1/s GL quadrature,
//     plus 2608.03823 Table II constants & non-degenerate Verdi TO1/TO2 r=3 suppression.
void check_t1() {
    std::vector<double> w_pts, w_wts;
    gl_piecewise({0.0, 0.2, 0.5, 0.8, 0.95, 0.995, 1.0}, 32, w_pts, w_wts);
    double sum = 0.0;
    for (size_t i = 0; i < w_pts.size(); ++i) {
        double w = w_pts[i];
        double w2 = w * w;
        double lg = std::log((1.0 + w) / (1.0 - w));
        double val = (3.0 / w - 2.0 * w + 3.0 * w * w2) * lg + 2.0 - 6.0 * w2;
        sum += w_wts[i] * val;
    }
    double I_stat = sum / (4.0 * PI * PI);

    const double hbar = 1.054571817e-34;
    const double e_ch = 1.602176634e-19;
    const double k_B = 1.380649e-23;
    const double m_e = 9.1093837015e-31;
    const double u_amu = 1.66053906660e-27;
    const double meV = 1e-3 * e_ch;
    const double Ang = 1e-10;
    const double cm = 1e-2;

    double mu_S = 1.0 / (1.0 / (3.0 * 15.9994) + 1.0 / 47.867);
    double a = 3.895 * Ang;
    double qD_a = std::cbrt(6.0 * PI * PI);
    double wDG_meV = 13.0 * qD_a;
    double W_meV = (hbar * hbar) / (2.0 * (2.0 * m_e) * a * a) / meV;
    double gn_40 = (a * a * a) * (hbar * hbar) * (40.0 * e_ch / (Ang * Ang)) / (mu_S * u_amu) / (meV * meV * cm * cm * cm);
    double alpha_SI = 40.0 * e_ch / (Ang * Ang);
    double e_scale = (hbar * hbar * alpha_SI) / (mu_S * u_amu);
    double V0_fbar2 = (3.0 * 2.0 / 8.0) * e_scale * e_scale / std::pow(wDG_meV * meV, 3) / meV;
    double Lambda_fbar2 = (V0_fbar2 / (2.0 * PI * PI * W_meV)) * std::sqrt(wDG_meV / W_meV);
    double f_constr_0p5 = 2.0 * (2.0 - 0.25) - ((1.0 - 0.0625) / 0.5) * std::log(3.0);
    double E0_KMY_060 = (64.0 * PI * PI * PI * std::pow(hbar, 6) * std::pow(6.6e3, 4))
                      / (1.8 * m_e * std::pow(0.60 * std::pow(3.9 * Ang, 3), 2) * std::pow(194.4 * meV, 4)) / k_B;

    std::cout << std::setprecision(15)
              << "  \"t1\": {\n"
              << "    \"I_stat\": " << I_stat << ",\n"
              << "    \"I_stat_err\": " << std::abs(I_stat - 3.0 / 16.0) << ",\n"
              << "    \"f_stat_weighted\": " << I_stat / (1.0 / 8.0) << ",\n"
              << "    \"f_constrained_0p5\": " << f_constr_0p5 << ",\n"
              << "    \"mu_S_u\": " << mu_S << ",\n"
              << "    \"W_2608_meV\": " << W_meV << ",\n"
              << "    \"wDG_2608_meV\": " << wDG_meV << ",\n"
              << "    \"gn_40_meV2cm3\": " << gn_40 << ",\n"
              << "    \"V0_fbar2_meV\": " << V0_fbar2 << ",\n"
              << "    \"Lambda_fbar2\": " << Lambda_fbar2 << ",\n"
              << "    \"E0_KMY_060_K\": " << E0_KMY_060 << "\n"
              << "  },\n";
}

// T2: Exact Brooks-Herring dielectric sensitivity & eps_0(n, T) check + Model B Gamma edges.
void check_t2() {
    auto eps0_sto = [](double n_cm3, double T_K) {
        double fixed = std::pow(21.3 * 58.7 * 98.1 / (21.7 * 67.4), 2);
        double w2 = 1.0 + std::pow(0.063 * T_K, 2) + 1.7832e-19 * n_cm3;
        return 5.5 * fixed / w2;
    };
    double xi = 0.01;
    double F = std::log1p(1.0 / xi) - 1.0 / (1.0 + xi);
    double dF = -1.0 / (xi * (1.0 + xi)) + 1.0 / ((1.0 + xi) * (1.0 + xi));
    double dln = -2.0 - xi * dF / F;
    double xi2 = 28.0 / 3.0;
    double Delta = 17.7;
    double e2_bare = 0.5 * (3.0 * xi2 + Delta - std::sqrt(9.0 * xi2 * xi2 - 2.0 * xi2 * Delta + Delta * Delta));
    double e3_bare = 0.5 * (3.0 * xi2 + Delta + std::sqrt(9.0 * xi2 * xi2 - 2.0 * xi2 * Delta + Delta * Delta));
    std::cout << std::setprecision(15)
              << "  \"t2\": {\n"
              << "    \"eps0_4p1e17_2K\": " << eps0_sto(4.1e17, 2.0) << ",\n"
              << "    \"eps0_4p1e17_40K\": " << eps0_sto(4.1e17, 40.0) << ",\n"
              << "    \"dln_rate_at_xi_0p01\": " << dln << ",\n"
              << "    \"ModelB_e2_meV\": " << 0.5 * e2_bare << ",\n"
              << "    \"ModelB_e3_meV\": " << 0.5 * e3_bare << "\n"
              << "  },\n";
}

// T3: Exact Kiliptari-Yudson-Maslov Eq. (17) F(lambda) via cusp-free panel-split GL quadrature
//     + Bi2O2Se n_U + RTA I_el(0)/I_th(0).
double kyl_F(double lam) {
    double beta = std::sqrt(1.0 + lam);
    double C_beta = 1.0 / (2.0 * beta * (beta * beta - 1.0));
    const double U_max = 18.0;
    std::vector<double> b_pos = {0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 7.0, 11.0, U_max};
    double step = std::min(1.0, 2.0 / beta);
    for (int k = 1; k < 20; ++k) {
        double v = k * step;
        if (v < U_max) b_pos.push_back(v);
    }
    std::sort(b_pos.begin(), b_pos.end());
    b_pos.erase(std::unique(b_pos.begin(), b_pos.end()), b_pos.end());
    std::vector<double> b_all;
    for (int i = static_cast<int>(b_pos.size()) - 1; i > 0; --i) b_all.push_back(-b_pos[i]);
    for (double x : b_pos) b_all.push_back(x);

    std::vector<double> gn, gw, gs, gws;
    gauss_legendre(24, gn, gw);
    gauss_legendre(24, gs, gws);

    const size_t np = b_all.size() - 1;
    std::vector<std::vector<double>> us(np), ws(np), ts(np), cs(np), IL(np), IR(np);
    std::vector<double> totL(np, 0.0), totR(np, 0.0);

    for (size_t p = 0; p < np; ++p) {
        double a = b_all[p], b = b_all[p + 1];
        double h = 0.5 * (b - a), m = 0.5 * (a + b);
        us[p].resize(gn.size()); ws[p].resize(gn.size());
        ts[p].resize(gn.size()); cs[p].resize(gn.size());
        IL[p].resize(gn.size()); IR[p].resize(gn.size());
        for (size_t i = 0; i < gn.size(); ++i) {
            double u = h * gn[i] + m;
            double w = h * gw[i];
            double t = std::tanh(u);
            double c = 1.0 / std::cosh(u);
            us[p][i] = u; ws[p][i] = w; ts[p][i] = t; cs[p][i] = c;

            double hL = 0.5 * (u - a), mL = 0.5 * (u + a), accL = 0.0;
            for (size_t j = 0; j < gs.size(); ++j) {
                double uL = hL * gs[j] + mL;
                double tL = std::tanh(uL), cL = 1.0 / std::cosh(uL);
                accL += hL * gws[j] * (tL - beta) * tL * cL * cL * cL * std::exp(-beta * (u - uL));
            }
            IL[p][i] = accL;

            double hR = 0.5 * (b - u), mR = 0.5 * (b + u), accR = 0.0;
            for (size_t j = 0; j < gs.size(); ++j) {
                double uR = hR * gs[j] + mR;
                double tR = std::tanh(uR), cR = 1.0 / std::cosh(uR);
                accR += hR * gws[j] * (tR + beta) * tR * cR * cR * cR * std::exp(-beta * (uR - u));
            }
            IR[p][i] = accR;

            double tc3 = t * c * c * c;
            totL[p] += w * (t - beta) * tc3 * std::exp(-beta * (b - u));
            totR[p] += w * (t + beta) * tc3 * std::exp(-beta * (u - a));
        }
    }

    std::vector<std::vector<double>> Ls(np), Rs(np);
    double L_prev = 0.0;
    for (size_t p = 0; p < np; ++p) {
        double a = b_all[p], b = b_all[p + 1];
        Ls[p].resize(us[p].size());
        for (size_t i = 0; i < us[p].size(); ++i)
            Ls[p][i] = L_prev * std::exp(-beta * (us[p][i] - a)) + IL[p][i];
        L_prev = L_prev * std::exp(-beta * (b - a)) + totL[p];
    }
    double R_next = 0.0;
    for (size_t idx = np; idx-- > 0;) {
        double a = b_all[idx], b = b_all[idx + 1];
        Rs[idx].resize(us[idx].size());
        for (size_t i = 0; i < us[idx].size(); ++i)
            Rs[idx][i] = R_next * std::exp(-beta * (b - us[idx][i])) + IR[idx][i];
        R_next = R_next * std::exp(-beta * (b - a)) + totR[idx];
    }
    double total = 0.0;
    for (size_t p = 0; p < np; ++p) {
        if (b_all[p] >= 0.0) {
            for (size_t i = 0; i < us[p].size(); ++i)
                total += ws[p][i] * ts[p][i] * cs[p][i] * ((ts[p][i] + beta) * Ls[p][i] + (ts[p][i] - beta) * Rs[p][i]);
        }
    }
    return 2.0 * PI * C_beta * total;
}

void check_t3() {
    double f001 = kyl_F(0.01);
    double f1 = kyl_F(1.0);
    double f100 = kyl_F(100.0);
    // I_el(0) and I_th(0) via piecewise GL
    std::vector<double> x, w;
    gl_piecewise({0.0, 2.0, 8.0, 25.0}, 48, x, w);
    double i_el0 = 0.0, i_th0 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double xi = x[i];
        double ch = std::cosh(0.5 * xi);
        double ker = 4.0 / ((xi * xi + PI * PI) * ch * ch);
        i_el0 += w[i] * ker;
        i_th0 += w[i] * ker * xi * xi;
    }
    double c_bose = 12.16e-10;
    double k_Fc = (2.0 * PI / c_bose) / 4.0;
    double k_Fa = k_Fc / 1.8;
    double n_U = (k_Fa * k_Fa * k_Fc) / (3.0 * PI * PI) * 1e-6;
    double KYL_2D_pref = 2.0 * PI * (PI / 6.0);
    std::cout << std::setprecision(15)
              << "  \"t3\": {\n"
              << "    \"KYL_F_0p01\": " << f001 << ",\n"
              << "    \"KYL_F_1p0\": " << f1 << ",\n"
              << "    \"KYL_F_100p0\": " << f100 << ",\n"
              << "    \"KYL_2D_pref\": " << KYL_2D_pref << ",\n"
              << "    \"I_el_0\": " << i_el0 << ",\n"
              << "    \"I_th_0\": " << i_th0 << ",\n"
              << "    \"L0BA_0_0\": " << (PI * PI / 3.0) * i_el0 / i_th0 << ",\n"
              << "    \"Bi2O2Se_n_U_cm3\": " << n_U << "\n"
              << "  },\n";
}

// T4: Exact beta = pi^2/4 - pi^4/64 + Covey-Maslov alpha & gamma integrals (exact vs buggy).
struct JRes {
    double alpha;
    double gamma;
};

JRes compute_J(bool use_true_pol, double sgn_m) {
    std::vector<double> x_breaks = {0.0, 1e-3, 0.01, 0.05, 0.2, 0.7, 2.0, 5.0, 12.0, 28.0};
    std::vector<double> v_breaks = {0.0, 1e-4, 1e-3, 0.01, 0.05, 0.2, 0.7, 2.0, 5.0, 12.0, 28.0};
    std::vector<double> u_breaks = {0.0, 0.5, 0.9, 0.98, 0.998, 1.0};
    std::vector<double> x_pts, x_wts, v_pts, v_wts, u_pts, u_wts;
    gl_piecewise(x_breaks, 12, x_pts, x_wts);
    gl_piecewise(v_breaks, 12, v_pts, v_wts);
    gl_piecewise(u_breaks, 9, u_pts, u_wts);
    auto ssinh = [](double z) { return std::sinh(std::min(z, 300.0)); };
    double alpha = 0.0, gamma = 0.0;
    for (size_t ix = 0; ix < x_pts.size(); ++ix) {
        double xv = x_pts[ix], wx = x_wts[ix];
        double ker_tot = 0.0;
        for (size_t iu = 0; iu < u_pts.size(); ++iu) {
            double uv = u_pts[iu], wu = u_wts[iu];
            double m = 0.5 * xv * uv;
            double sp_2m = (m < 1e-8) ? m : ssinh(m);
            for (size_t iv = 0; iv < v_pts.size(); ++iv) {
                double vv = v_pts[iv], wv = v_wts[iv];
                double p = 0.5 * xv + vv;
                double pm_p = p + m;
                double pm_m = p - m;
                if (pm_p > 300.0) continue;
                double sp_p = (pm_p < 1e-8) ? 0.5 * pm_p : ssinh(0.5 * pm_p);
                double sp_m = (pm_m < 1e-8) ? 0.5 * pm_m : ssinh(0.5 * pm_m);
                double sp_2p = (p < 1e-8) ? p : ssinh(p);
                double denom = sp_p * sp_m;
                double kp = (p > 150.0) ? 0.0 : (p * p * p) / (denom * sp_2p);
                double km = (m < 1e-12) ? 0.0 : (m * m * m) / (denom * sp_2m);
                double P;
                if (use_true_pol) {
                    double c12 = (xv * xv - 2.0 * (p * p + m * m)) / (2.0 * (p * p - m * m));
                    P = 1.0 + c12 * c12;
                } else {
                    double tp = (xv * xv + 4.0 * p * m) / (2.0 * xv * (p + m));
                    double tm = (xv * xv - 4.0 * p * m) / (2.0 * xv * (p - m));
                    P = 0.5 * ((1.0 + tp * tp) + (1.0 + tm * tm));
                }
                ker_tot += 2.0 * wu * wv * P * (kp + sgn_m * km);
            }
        }
        gamma += wx * ker_tot;
        alpha += wx * xv * ker_tot;
    }
    return {alpha, gamma};
}

void check_t4() {
    std::vector<double> y, w;
    gl_piecewise({0.0, 0.5, 2.0, 8.0, 25.0}, 48, y, w);
    double beta_num = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        double yi = y[i];
        double ey = std::expm1(yi);
        double e2y = std::expm1(2.0 * yi);
        beta_num += w[i] * (yi * yi * yi * std::exp(2.0 * yi)) / (ey * ey * e2y);
    }
    double beta_ex = PI * PI / 4.0 - std::pow(PI, 4) / 64.0;
    JRes ex = compute_J(true, 1.0);
    JRes cm = compute_J(false, -1.0);
    std::cout << std::setprecision(15)
              << "  \"t4\": {\n"
              << "    \"beta_num\": " << beta_num << ",\n"
              << "    \"beta_err\": " << std::abs(beta_num - beta_ex) << ",\n"
              << "    \"alpha_exact\": " << ex.alpha << ",\n"
              << "    \"gamma_exact\": " << ex.gamma << ",\n"
              << "    \"alpha_cm_buggy\": " << cm.alpha << ",\n"
              << "    \"gamma_cm_buggy\": " << cm.gamma << ",\n"
              << "    \"ERR2_eq_exact\": " << 24.0 * beta_ex / std::pow(PI, 4) << "\n"
              << "  }\n";
}

}  // namespace

int main() {
    std::cout << "{\n";
    check_t1();
    check_t2();
    check_t3();
    check_t4();
    std::cout << "}\n";
    return 0;
}
