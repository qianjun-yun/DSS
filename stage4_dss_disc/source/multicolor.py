"""
Multi-color passive discriminant (physics-deepening direction 2).

Deepens D7 (single MW/LW two-color ratio) to a SPECTRAL-SHAPE discriminant
across multiple IR bands. A thermal-replica decoy can match the RV in broadband
T_eq and even in one MW/LW ratio, but matching the RV's emissivity across SEVERAL
bands (the spectral slope/shape) is a much tighter constraint -- real materials
have wavelength-dependent emissivity that is hard to replicate simultaneously in
multiple bands.

Bands (representative, canonical):
   B1  3.0-4.0 um  (MWIR-1)
   B2  4.0-5.0 um  (MWIR-2)
   B3  8.0-10.0 um (LWIR-1)
   B4 10.0-12.0 um (LWIR-2)

For each object we compute a band-radiance vector (using a spectral emissivity
per band), normalize it to a SPECTRAL-SHAPE vector (remove the absolute level,
which depends on temperature/area/range), and discriminate on the shape distance
from the RV. This separates objects by their emissivity spectrum even when their
broadband apparent temperature matches.

Discriminant:
   shape_i = L_i / sum_j L_j           (normalized band fractions)
   D_multicolor = || shape(decoy) - shape(RV) ||   (Euclidean shape distance)

The single two-color ratio is the special case using only B2/B3.

All SI. Reuses thermal_model.planck_band_exitance.
"""

import numpy as np
import thermal_model as thm

# representative IR bands (um) -> (lam1, lam2) in meters
BANDS = {
    "B1": (3.0e-6, 4.0e-6),
    "B2": (4.0e-6, 5.0e-6),
    "B3": (8.0e-6, 10.0e-6),
    "B4": (10.0e-6, 12.0e-6),
}

# spectral emissivity per band for each material class (canonical).
# RV: carbon-carbon / ablative, fairly flat high.
# aluminized: metal, low and rising with wavelength.
# dielectric_high: high, flat.
# tuned_replica: tuned to match RV's MW/LW ratio (B2/B3) but NOT the full shape
#   -> deliberately differs in B1 and B4 (the extra colors expose it).
SPECTRAL_EPS_MULTI = {
    "RV":              {"B1": 0.80, "B2": 0.82, "B3": 0.80, "B4": 0.79},
    "aluminized":      {"B1": 0.025, "B2": 0.03, "B3": 0.06, "B4": 0.07},
    "dielectric_high": {"B1": 0.86, "B2": 0.85, "B3": 0.80, "B4": 0.78},
    "tuned_replica":   {"B1": 0.70, "B2": 0.80, "B3": 0.80, "B4": 0.88},
}


def get_multi_eps(obj):
    """Resolve an object's per-band emissivity vector."""
    sc = getattr(obj, "spectral_class", None)
    if sc in SPECTRAL_EPS_MULTI:
        d = SPECTRAL_EPS_MULTI[sc]
    elif obj.eps <= 0.15:
        d = SPECTRAL_EPS_MULTI["aluminized"]
    elif obj.kind == "RV":
        d = SPECTRAL_EPS_MULTI["RV"]
    else:
        d = SPECTRAL_EPS_MULTI["tuned_replica"]
    return np.array([d[b] for b in BANDS])


def band_radiance_vector(T, eps_vec):
    """In-band radiant exitance per band (W/m^2) at temperature T."""
    out = np.zeros(len(BANDS))
    for i, (b, (l1, l2)) in enumerate(BANDS.items()):
        M = thm.planck_band_exitance(np.array([T]), l1, l2)[0]
        out[i] = eps_vec[i] * M
    return out


def spectral_shape(T, eps_vec):
    """Normalized band-fraction vector (removes absolute level)."""
    L = band_radiance_vector(T, eps_vec)
    s = L.sum()
    return L / s if s > 0 else L


def multicolor_distance(obj, rv):
    """Euclidean spectral-shape distance between object and RV."""
    import thermal_model as thm
    T_o = thm.equilibrium_temperature(obj.thermal_node())
    T_r = thm.equilibrium_temperature(rv.thermal_node())
    sh_o = spectral_shape(T_o, get_multi_eps(obj))
    sh_r = spectral_shape(T_r, get_multi_eps(rv))
    return float(np.linalg.norm(sh_o - sh_r)), sh_o, sh_r


def two_color_distance(obj, rv):
    """For comparison: single two-color (B2/B3) ratio distance."""
    import thermal_model as thm
    T_o = thm.equilibrium_temperature(obj.thermal_node())
    T_r = thm.equilibrium_temperature(rv.thermal_node())
    eo = get_multi_eps(obj); er = get_multi_eps(rv)
    Lo = band_radiance_vector(T_o, eo); Lr = band_radiance_vector(T_r, er)
    r_o = Lo[1] / Lo[2]      # B2/B3
    r_r = Lr[1] / Lr[2]
    return abs(r_o - r_r) / r_r


if __name__ == "__main__":
    from objects import canonical_RV
    from objects_ext import all_stage3_objects

    objs = all_stage3_objects()
    rv = objs[0]
    print("Multi-color passive discriminant (4-band spectral shape)\n")
    print(f"bands: {list(BANDS.keys())} = "
          f"{[f'{l1*1e6:.0f}-{l2*1e6:.0f}um' for l1,l2 in BANDS.values()]}\n")
    print(f"{'object':26s} {'2-color rel':>12s} {'4-color shape dist':>19s} "
          f"{'separable?':>11s}")
    # threshold: 4-color shape distance > 0.02 considered separable
    SHAPE_THRESH = 0.02
    TWO_THRESH = 0.10
    for obj in objs[1:]:
        d2 = two_color_distance(obj, rv)
        d4, sh_o, sh_r = multicolor_distance(obj, rv)
        sep2 = d2 > TWO_THRESH
        sep4 = d4 > SHAPE_THRESH
        print(f"{obj.name:26s} {d2:11.3f} {d4:18.4f}  "
              f"{'2col=' + ('Y' if sep2 else 'n') + ' 4col=' + ('Y' if sep4 else 'n'):>11s}")
    print(f"\n  (two-color separable if rel>{TWO_THRESH}; 4-color if shape dist>{SHAPE_THRESH})")
    print("\n  The tuned replica is built to match the RV's B2/B3 two-color ratio")
    print("  (defeating single two-color) but differs in B1/B4 -> the 4-band")
    print("  spectral SHAPE still separates it. Multi-color tightens the constraint:")
    print("  a decoy must now match the RV emissivity in ALL bands, not just one ratio.")
