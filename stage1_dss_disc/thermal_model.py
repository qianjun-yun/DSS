"""
M3 - Thermal model (transient) for exo-atmospheric midcourse objects.

Energy balance per node:
    m*c dT/dt = Q_solar + Q_albedo + Q_earthIR - Q_radiated

  Q_solar    = alpha * S      * A_proj_sun
  Q_albedo   = alpha * a * S  * A_proj_earth * F_earth
  Q_earthIR  = eps   * q_IR   * A_proj_earth * F_earth
  Q_radiated = eps   * sigma  * A_total * T^4

Stage-1 deliverables:
  - temperature time history for canonical RV vs Tier-1 balloon
  - analytic equilibrium temperature & linearized radiative time constant
  - spectral radiant exitance in MWIR (3-5 um) and LWIR (8-12 um) bands

Verification hooks (VVA-001):
  - equilibrium temperature compared to closed-form steady state
  - linearized time-constant compared to numerically observed approach rate

All SI units. Temperatures in kelvin.
"""

import numpy as np
from scipy.integrate import solve_ivp

# ---- physical constants ----
SIGMA = 5.670374419e-8     # Stefan-Boltzmann, W/(m^2 K^4)
S_SOLAR = 1361.0           # solar constant at 1 AU, W/m^2
ALBEDO = 0.30              # Earth Bond albedo (typical)
Q_EARTH_IR = 240.0         # Earth outgoing longwave, W/m^2
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZ = 1.380649e-23


# ----------------------------------------------------------------------
# Flux model
# ----------------------------------------------------------------------
def environment_fluxes(node, sun_factor=1.0, earth_view_factor=0.15):
    """Absorbed environmental power (W), excluding self-radiation.

    sun_factor       : 0..1, fraction of full solar projected area illuminated
                       (1 = full sun on projected area; 0 = eclipse / shadow side)
    earth_view_factor: geometric view factor to Earth (0..~0.3 in midcourse)
    """
    A_sun = node.area_proj * sun_factor
    A_earth = node.area_proj * earth_view_factor

    Q_solar = node.alpha * S_SOLAR * A_sun
    Q_albedo = node.alpha * ALBEDO * S_SOLAR * A_earth
    Q_earthIR = node.eps * Q_EARTH_IR * A_earth
    return Q_solar + Q_albedo + Q_earthIR


def equilibrium_temperature(node, sun_factor=1.0, earth_view_factor=0.15):
    """Closed-form steady-state temperature (analytic check, VVA-001)."""
    Q_in = environment_fluxes(node, sun_factor, earth_view_factor)
    T_eq = (Q_in / (node.eps * SIGMA * node.area_total)) ** 0.25
    return T_eq


def radiative_time_constant(node, T_ref):
    """Linearized radiative time constant tau = m c / (4 eps sigma A T_ref^3)."""
    return (node.mass * node.c) / (4.0 * node.eps * SIGMA * node.area_total * T_ref**3)


# ----------------------------------------------------------------------
# Transient solver
# ----------------------------------------------------------------------
def solve_temperature(node, t_span, sun_profile=None,
                      earth_view_factor=0.15, n_eval=600):
    """Integrate the lumped energy balance.

    sun_profile : callable t -> sun_factor in [0,1]; default constant full sun.
    Returns dict with t, T, and band exitances.
    """
    if sun_profile is None:
        sun_profile = lambda t: 1.0

    def rhs(t, T):
        sf = sun_profile(t)
        Q_in = environment_fluxes(node, sun_factor=sf,
                                  earth_view_factor=earth_view_factor)
        Q_rad = node.eps * SIGMA * node.area_total * T[0]**4
        return [(Q_in - Q_rad) / (node.mass * node.c)]

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    sol = solve_ivp(rhs, t_span, [node.T0], t_eval=t_eval,
                    method="RK45", rtol=1e-8, atol=1e-6, max_step=5.0)

    T = sol.y[0]
    return {
        "t": sol.t,
        "T": T,
        "M_MWIR": planck_band_exitance(T, 3e-6, 5e-6) * node.eps,
        "M_LWIR": planck_band_exitance(T, 8e-6, 12e-6) * node.eps,
        "node": node,
        "ok": sol.success,
    }


# ----------------------------------------------------------------------
# Planck band radiance (for passive-channel handover, M5a)
# ----------------------------------------------------------------------
def planck_band_exitance(T, lam1, lam2, n_lam=200):
    """Blackbody radiant exitance (W/m^2) integrated over [lam1, lam2].
    Multiply by emissivity externally for graybody.
    Vectorized over T (array)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    lam = np.linspace(lam1, lam2, n_lam)
    # spectral exitance M_lambda = 2 pi h c^2 / lam^5 / (exp(hc/lam k T)-1)
    out = np.zeros_like(T)
    for i, Ti in enumerate(T):
        x = (H_PLANCK * C_LIGHT) / (lam * K_BOLTZ * Ti)
        M_lam = (2.0 * np.pi * H_PLANCK * C_LIGHT**2) / (lam**5) / (np.expm1(x))
        out[i] = np.trapezoid(M_lam, lam)
    return out if out.size > 1 else out[0]


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon

    for obj in (canonical_RV(), tier1_balloon()):
        node = obj.thermal_node()
        T_eq = equilibrium_temperature(node)
        tau = radiative_time_constant(node, T_ref=T_eq)
        print(f"\n=== {obj.name} ===")
        print(f"  analytic T_eq (full sun)   = {T_eq:7.2f} K")
        print(f"  linearized tau @ T_eq      = {tau:9.1f} s  ({tau/60:.2f} min)")

        # transient run: 30 minutes
        res = solve_temperature(node, (0, 1800))
        print(f"  solver ok                  = {res['ok']}")
        print(f"  T(0)                       = {res['T'][0]:7.2f} K")
        print(f"  T(end, 30 min)             = {res['T'][-1]:7.2f} K")
        print(f"  MWIR exitance(end)         = {res['M_MWIR'][-1]:.3e} W/m^2")
        print(f"  LWIR exitance(end)         = {res['M_LWIR'][-1]:.3e} W/m^2")

        # VVA-001 check: does transient settle toward analytic T_eq?
        err = abs(res['T'][-1] - T_eq)
        print(f"  |T(end) - T_eq|            = {err:7.3f} K")
