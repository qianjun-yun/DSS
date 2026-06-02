"""
Boost-phase IR radiation - equivalent-graybody plume + hardbody (M-plume).

Represents the boost-phase target (a unitary ICBM, cluster not yet deployed) by
two equivalent-graybody emitters:
  - PLUME: hot exhaust (~2000 K), MWIR-dominant (CO2 4.3um, H2O 2.7um band),
    modeled as an equivalent graybody with a representative temperature and a
    radiating area, giving in-band radiant intensity (W/sr). Intensity follows a
    altitude profile: strong afterburning at low altitude, dropping to an
    "intrinsic core" at high altitude (per Wilkening / survey anchors).
  - HARDBODY: ~300 K skin, LWIR, ~2 orders of magnitude dimmer than the plume.

FIDELITY STATEMENT (per project decision): the equivalent-graybody simplification
is adequate for DETECTION by an overhead MWIR Missile-Track / Tracking-Layer
sensor (PWSA MWTD), because boost-phase plume detection is easy and precise --
the plume is an extremely bright MWIR source. The simplification would be
inadequate only for FINE SPECTRAL DISCRIMINATION of plume chemistry, which is
NOT a boost-phase task here. This boundary is documented.

Survey anchors used:
  - plume gas temperature > 2000 K; MWIR bands CO2 4.3um, H2O 2.7um
  - ICBM peak afterburning intensity ~1-10 MW/sr-um below 40 km
  - high-altitude intrinsic core ~ hundreds to ~few thousand W/sr
  - Wilkening: ~200 W/sr in 2.6-2.8um for a Minuteman-III-class upper stage
  - hardbody ~300 K LWIR, plume ~100x brighter than hardbody

All SI. Bands: MWIR 3-5um, LWIR 8-12um.
"""

import numpy as np
import thermal_model as thm   # reuse planck_band_exitance, SIGMA


# canonical boost-phase emitter parameters (not fielded)
DEFAULT_PLUME = {
    "T_plume": 2200.0,         # equivalent graybody plume temperature, K
    "eps_plume": 0.3,          # effective plume emissivity (optically thin-ish in band)
    "A_plume_lowalt": 80.0,    # effective radiating plume area at low altitude, m^2
    "A_plume_highalt": 8.0,    # effective radiating area for high-altitude core, m^2
    "afterburn_alt_km": 40.0,  # altitude below which afterburning dominates
    "core_alt_km": 60.0,       # altitude above which only the intrinsic core remains
    "T_hardbody": 320.0,       # boost hardbody skin temperature, K (aero heating)
    "eps_hardbody": 0.8,       # hardbody emissivity
    "A_hardbody": 6.0,         # hardbody projected area, m^2
}


def _band_limits(band):
    return (3e-6, 5e-6) if band == "MWIR" else (8e-6, 12e-6)


def plume_area_at_altitude(alt_km, p):
    """Effective plume radiating area vs altitude.
    Low altitude: large afterburning plume (A_plume_lowalt).
    High altitude: small intrinsic core (A_plume_highalt).
    Smooth transition between afterburn_alt and core_alt.
    """
    lo, hi = p["afterburn_alt_km"], p["core_alt_km"]
    if alt_km <= lo:
        return p["A_plume_lowalt"]
    if alt_km >= hi:
        return p["A_plume_highalt"]
    # linear blend in the transition band
    f = (alt_km - lo) / (hi - lo)
    return (1 - f) * p["A_plume_lowalt"] + f * p["A_plume_highalt"]


def plume_intensity(alt_km, band="MWIR", p=None):
    """Equivalent-graybody plume in-band radiant intensity J (W/sr).
    J = eps * M_band(T_plume) * A_plume(alt) / pi   (Lambertian).
    """
    if p is None:
        p = DEFAULT_PLUME
    lam1, lam2 = _band_limits(band)
    M = thm.planck_band_exitance(np.array([p["T_plume"]]), lam1, lam2)[0]  # W/m^2
    A = plume_area_at_altitude(alt_km, p)
    J = p["eps_plume"] * M * A / np.pi
    return J


def hardbody_intensity(band="MWIR", p=None):
    """Hardbody in-band radiant intensity J (W/sr)."""
    if p is None:
        p = DEFAULT_PLUME
    lam1, lam2 = _band_limits(band)
    M = thm.planck_band_exitance(np.array([p["T_hardbody"]]), lam1, lam2)[0]
    J = p["eps_hardbody"] * M * p["A_hardbody"] / np.pi
    return J


def boost_signature(alt_km, band="MWIR", p=None):
    """Total boost-phase in-band radiant intensity (plume + hardbody), W/sr,
    plus the plume/hardbody breakdown and ratio."""
    if p is None:
        p = DEFAULT_PLUME
    Jp = plume_intensity(alt_km, band, p)
    Jh = hardbody_intensity(band, p)
    return {
        "band": band, "alt_km": alt_km,
        "J_plume": Jp, "J_hardbody": Jh, "J_total": Jp + Jh,
        "plume_hardbody_ratio": (Jp / Jh) if Jh > 0 else np.inf,
        "plume_area_m2": plume_area_at_altitude(alt_km, p),
    }


if __name__ == "__main__":
    p = DEFAULT_PLUME
    print("Boost-phase equivalent-graybody IR signature (survey-anchored)\n")
    print(f"plume T={p['T_plume']} K, eps={p['eps_plume']}; "
          f"hardbody T={p['T_hardbody']} K\n")
    print(f"{'alt km':>7s} | {'MWIR J_plume':>13s} {'J_hard':>9s} {'P/H':>7s} | "
          f"{'LWIR J_plume':>13s} {'J_hard':>9s} {'P/H':>7s}")
    for alt in [5, 20, 40, 50, 60, 100, 200]:
        mw = boost_signature(alt, "MWIR", p)
        lw = boost_signature(alt, "LWIR", p)
        print(f"{alt:7d} | {mw['J_plume']:13.0f} {mw['J_hardbody']:9.1f} "
              f"{mw['plume_hardbody_ratio']:7.1f} | "
              f"{lw['J_plume']:13.0f} {lw['J_hardbody']:9.1f} "
              f"{lw['plume_hardbody_ratio']:7.1f}")
    print("\nPlume dominates in MWIR (the boost detection band); plume/hardbody")
    print("ratio is large at low altitude (afterburning) and falls with altitude")
    print("as the plume shrinks to its intrinsic core. Hardbody is comparatively")
    print("brighter in LWIR but still far below the MWIR plume signal.")
