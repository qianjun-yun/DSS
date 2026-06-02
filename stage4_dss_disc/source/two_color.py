"""
M5a extension - MW/LW dual-color (two-color) passive discriminant (D7).

Physics
-------
A single-band channel measures in-band radiance, which conflates temperature
and emissivity. A TWO-COLOR ratio R_21 = L_MWIR / L_LWIR is, for a graybody,
a monotonic function of temperature ALONE (the gray emissivity cancels in the
ratio). This is why two-color is a classic robust temperature estimator.

The discriminant power against decoys comes from SPECTRAL emissivity. Real
materials are not gray: eps depends on wavelength. If a decoy is tuned so its
*broadband* equilibrium temperature T_eq matches the RV (closing D1), it can
STILL be separated if its spectral emissivity ratio eps_MW/eps_LW differs from
the RV's, because:

    R_21(measured) = [eps_MW * Int_MW B(T)] / [eps_LW * Int_LW B(T)]
                   = (eps_MW/eps_LW) * R_21,gray(T)

So the measured two-color ratio carries the factor (eps_MW/eps_LW) on top of
the temperature term. Two objects at the SAME apparent broadband T but with
different spectral-emissivity ratios yield different measured R_21.

This module:
  - extends objects with spectral emissivity (eps_MW, eps_LW); falls back to the
    gray eps if not specified.
  - computes the two-color ratio and an apparent two-color temperature.
  - provides D7 separability: difference in measured two-color ratio between
    decoy and RV (a discriminant that survives D1 closure when the decoy's
    spectral signature is not perfectly matched).

All SI units.
"""

import numpy as np
import thermal_model as thm


# Representative spectral emissivities (canonical, not fielded).
# RV: carbon-carbon / ablative -> relatively flat, high in both bands.
# Aluminized mylar: very low, and LOWER in MW than LW (metal emissivity rises
#   slightly with wavelength in IR) -> distinct spectral ratio.
# Painted / treated dielectric replica: high, fairly flat.
SPECTRAL_EPS = {
    "RV":              {"eps_MW": 0.82, "eps_LW": 0.80},   # ratio ~1.03
    "aluminized":      {"eps_MW": 0.03, "eps_LW": 0.06},   # ratio ~0.50 (metal)
    "dielectric_high": {"eps_MW": 0.85, "eps_LW": 0.80},   # ratio ~1.06
    "tuned_replica":   {"eps_MW": 0.78, "eps_LW": 0.80},   # ratio ~0.975 (close but not exact)
}


def get_spectral_eps(obj):
    """Return (eps_MW, eps_LW) for an object.
    Uses an attached `spectral_class` attribute if present, else infers from
    the gray eps / alpurpose surface type, else falls back to gray eps."""
    sc = getattr(obj, "spectral_class", None)
    if sc is not None and sc in SPECTRAL_EPS:
        d = SPECTRAL_EPS[sc]
        return d["eps_MW"], d["eps_LW"]
    # infer from gray eps: low eps => aluminized; high eps => dielectric
    if obj.eps <= 0.15:
        d = SPECTRAL_EPS["aluminized"]
        return d["eps_MW"], d["eps_LW"]
    # high-eps cone: RV vs replica distinguished by kind
    if obj.kind == "RV":
        d = SPECTRAL_EPS["RV"]
    else:
        d = SPECTRAL_EPS["tuned_replica"]
    return d["eps_MW"], d["eps_LW"]


def two_color_ratio(T, eps_MW, eps_LW):
    """Measured MW/LW in-band radiance ratio at temperature T."""
    L_MW = eps_MW * thm.planck_band_exitance(np.atleast_1d(T), 3e-6, 5e-6)
    L_LW = eps_LW * thm.planck_band_exitance(np.atleast_1d(T), 8e-6, 12e-6)
    return float(L_MW[0] / L_LW[0])


def gray_two_color_ratio(T):
    """Two-color ratio for a gray emitter (emissivity cancels) -- the pure
    temperature term."""
    L_MW = thm.planck_band_exitance(np.atleast_1d(T), 3e-6, 5e-6)
    L_LW = thm.planck_band_exitance(np.atleast_1d(T), 8e-6, 12e-6)
    return float(L_MW[0] / L_LW[0])


def apparent_two_color_temperature(R21_measured, t_lo=150.0, t_hi=600.0):
    """Invert the GRAY two-color ratio to recover an apparent temperature.
    A graybody reports its true T; a spectrally non-gray object reports a
    biased apparent T -- the bias is the discriminant."""
    Ts = np.linspace(t_lo, t_hi, 4000)
    ratios = np.array([gray_two_color_ratio(T) for T in Ts])
    # ratio is monotonic in T over IR bands; interpolate inverse
    order = np.argsort(ratios)
    return float(np.interp(R21_measured, ratios[order], Ts[order]))


def feat_D7_two_color(obj):
    """D7 feature: the measured two-color ratio at the object's equilibrium
    temperature, given its spectral emissivity. Returns (R21, T_eq, T_apparent)."""
    T_eq = thm.equilibrium_temperature(obj.thermal_node())
    eps_MW, eps_LW = get_spectral_eps(obj)
    R21 = two_color_ratio(T_eq, eps_MW, eps_LW)
    T_app = apparent_two_color_temperature(R21)
    return R21, T_eq, T_app


if __name__ == "__main__":
    from objects import canonical_RV, tier1_balloon
    from objects_ext import (tier2_shaped_balloon, tier3_thermal_replica,
                             tier4_active_managed)

    print("D7 two-color (MW/LW) discriminant\n")
    print(f"{'object':28s} {'T_eq':>7s} {'eps_MW/LW':>10s} {'R21':>7s} "
          f"{'T_app':>7s} {'app-bias':>8s}")
    rv = canonical_RV()
    R21_rv, Teq_rv, Tapp_rv = feat_D7_two_color(rv)
    for obj in (rv, tier1_balloon(), tier2_shaped_balloon(),
                tier3_thermal_replica(), tier4_active_managed()):
        R21, Teq, Tapp = feat_D7_two_color(obj)
        eMW, eLW = get_spectral_eps(obj)
        bias = Tapp - Teq
        print(f"{obj.name:28s} {Teq:7.1f} {eMW/eLW:10.3f} {R21:7.4f} "
              f"{Tapp:7.1f} {bias:+8.1f}")
    print("\nKey: even when T_eq matches the RV (Tier-3/4), a mismatch in the")
    print("spectral emissivity ratio eps_MW/eps_LW shifts the measured two-color")
    print("ratio R21 -> a passive discriminant that survives D1 (T_eq) closure.")
