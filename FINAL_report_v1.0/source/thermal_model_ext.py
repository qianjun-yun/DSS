"""
M3 extension - active thermal control + eclipse-response discriminant.

Adds:
  - solve_temperature_ext: handles objects with an active heater (Tier-4) that
    holds surface temperature near a setpoint via a simple proportional control.
  - eclipse_response: the D2 discriminant probe. Subject the object to a step
    loss of solar flux (entering Earth shadow) and measure how fast its
    temperature drops. High-thermal-mass RV barely moves; passive low-mass
    decoy (Tier-3) drops fast; active-managed decoy (Tier-4) holds via heater.

All SI units.
"""

import numpy as np
from scipy.integrate import solve_ivp
import thermal_model as thm


def solve_temperature_ext(obj, t_span, sun_profile=None,
                          earth_view_factor=0.15, n_eval=600,
                          heater_max=200.0):
    """Transient temperature with optional active thermal control.

    If obj has attribute active_thermal=True, a proportional heater (capped at
    heater_max watts) drives temperature toward obj.T_setpoint.
    """
    node = obj.thermal_node()
    if sun_profile is None:
        sun_profile = lambda t: 1.0
    active = getattr(obj, "active_thermal", False)
    T_set = getattr(obj, "T_setpoint", None)
    # proportional gain: enough to hold setpoint against radiative loss
    Kp = heater_max / 10.0   # W/K

    def rhs(t, T):
        sf = sun_profile(t)
        Q_in = thm.environment_fluxes(node, sun_factor=sf,
                                      earth_view_factor=earth_view_factor)
        Q_rad = node.eps * thm.SIGMA * node.area_total * T[0]**4
        Q_heat = 0.0
        if active and T_set is not None:
            err = T_set - T[0]
            Q_heat = np.clip(Kp * err, 0.0, heater_max)   # heater can only add heat
        return [(Q_in + Q_heat - Q_rad) / (node.mass * node.c)]

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    sol = solve_ivp(rhs, t_span, [node.T0], t_eval=t_eval, method="RK45",
                    rtol=1e-8, atol=1e-6, max_step=5.0)
    T = sol.y[0]
    return {"t": sol.t, "T": T,
            "M_MWIR": thm.planck_band_exitance(T, 3e-6, 5e-6) * node.eps,
            "M_LWIR": thm.planck_band_exitance(T, 8e-6, 12e-6) * node.eps,
            "obj": obj, "ok": sol.success}


def eclipse_response(obj, t_pre=300.0, t_eclipse=1200.0, n_eval=400):
    """D2 probe: object in full sun for t_pre, then enters shadow (sun=0) for
    t_eclipse. Returns the temperature drop during eclipse -- the thermal-mass
    discriminant.

    Returns dict with t, T, and dT_eclipse (K dropped over the shadow pass).
    """
    def sun_profile(t):
        return 1.0 if t < t_pre else 0.0
    # start near equilibrium
    node = obj.thermal_node()
    T_eq = thm.equilibrium_temperature(node)
    # for active objects, start at setpoint
    T0 = getattr(obj, "T_setpoint", T_eq)
    obj_local = obj
    obj_local.T0 = T0
    res = solve_temperature_ext(obj_local, (0, t_pre + t_eclipse),
                                sun_profile=sun_profile, n_eval=n_eval)
    # temperature at eclipse entry vs exit
    idx_entry = np.searchsorted(res["t"], t_pre)
    T_entry = res["T"][min(idx_entry, len(res["T"])-1)]
    T_exit = res["T"][-1]
    return {"t": res["t"], "T": res["T"],
            "T_entry": T_entry, "T_exit": T_exit,
            "dT_eclipse": T_entry - T_exit,
            "t_pre": t_pre, "t_eclipse": t_eclipse}


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon
    from objects_ext import (tier2_shaped_balloon, tier3_thermal_replica,
                             tier4_active_managed)

    print("D2 discriminant: temperature drop over a 20-min eclipse pass\n")
    print(f"{'object':28s} {'T_entry':>8s} {'T_exit':>8s} {'dT_eclipse':>10s}")
    for obj in (canonical_RV(), tier1_balloon(), tier2_shaped_balloon(),
                tier3_thermal_replica(), tier4_active_managed()):
        er = eclipse_response(obj)
        print(f"{obj.name:28s} {er['T_entry']:8.1f} {er['T_exit']:8.1f} "
              f"{er['dT_eclipse']:10.2f}")
