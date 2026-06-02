"""
M1 extension - Tier-2/3/4 decoy objects for Stage 3.

Design philosophy: each tier CLOSES one or more discriminant dimensions
relative to the previous tier, by adjusting physical descriptors. The
simulation then COMPUTES whether the dimension is actually closed -- we never
assert separability, we measure it.

Discriminant dimensions (see VV&A report 6.x):
  D1  passive equilibrium temperature   (T_eq)         -> alpha/eps ratio
  D2  passive thermal time constant     (tau)          -> thermal mass m*c (or active control)
  D3  passive geometry modulation       (shape)        -> non-spherical geometry
  D4  active range extent               (L along LOS)  -> longitudinal size
  D5  active tumbling rate              (omega -> I)    -> absolute moment of inertia
  D6  active micro-Doppler spectral shape (mass dist.) -> scatterer radial distribution

Tier ladder (what each tier additionally closes):
  Tier-1 balloon          : closes ~nothing (T_eq is WRONG - too hot; sphere)
  Tier-2 shaped balloon   : + D3, D4   (cone geometry mimics RV shape/length)
  Tier-3 thermal replica  : + D1       (alpha/eps tuned so T_eq matches RV)
  Tier-4 active managed   : + D2       (heater holds T through perturbation)

What NO light decoy can close without becoming as massive as the RV:
  D5, D6  -- the inertia / mass-distribution discriminants. This is the
  central thesis the separability matrix will quantify.

All values are GENERIC canonical representatives, not fielded systems. SI units.
"""

import numpy as np
from objects import (TargetObject, solid_cone_inertia, solid_cone_areas,
                     thin_shell_sphere_inertia, sphere_areas, canonical_RV)


def conical_shell_inertia(m, R, h):
    """Principal moments of a THIN conical lateral shell about its CoM.
    Mass concentrated on the lateral surface (lightweight replica).
    Axis 3 = symmetry axis.

    For a thin conical shell (lateral surface), about apex:
      I_axial   = (1/2) m R^2
      I_trans_apex = (1/4) m R^2 + (1/2) m h^2  (approx, lateral shell)
    CoM of a lateral conical shell is at 2h/3 from apex.
    Shift transverse to CoM via parallel axis.
    """
    I_axial = 0.5 * m * R**2
    # transverse about apex (approx for thin lateral shell)
    I_trans_apex = 0.25 * m * R**2 + 0.5 * m * h**2
    # CoM at 2h/3 from apex
    d = 2.0 * h / 3.0
    I_trans_com = I_trans_apex - m * d**2
    I_trans_com = max(I_trans_com, 0.05 * I_axial)  # floor to keep positive/physical
    return np.array([I_trans_com, I_trans_com, I_axial])


# ----------------------------------------------------------------------
# Tier-2: shaped (conical) balloon
# ----------------------------------------------------------------------
def tier2_shaped_balloon():
    """Conical aluminized balloon: mimics RV SHAPE and LENGTH (closes D3, D4)
    but still low thermal mass, aluminized surface (T_eq wrong), low inertia."""
    R, h = 0.25, 1.5                      # same external geometry as RV
    m = 2.0                               # kg, slightly heavier than sphere balloon
    total, proj = solid_cone_areas(R, h)
    return TargetObject(
        name="Tier-2 Shaped Balloon", kind="decoy", mass=m,
        geometry="cone", dims={"R": R, "h": h},
        c=900.0, eps=0.05, alpha=0.15,    # aluminized -> T_eq still ~371 K (D1 OPEN)
        area_total=total, area_proj_nominal=proj,
        T0=250.0,
        inertia=conical_shell_inertia(m, R, h),
    )


# ----------------------------------------------------------------------
# Tier-3: passively thermal-controlled rigid replica
# ----------------------------------------------------------------------
def tier3_thermal_replica():
    """Rigid lightweight cone with surface treatment tuned so alpha/eps ~ RV
    (closes D1: T_eq matches). Still low thermal mass (D2 OPEN), low inertia
    (D5/D6 OPEN)."""
    R, h = 0.25, 1.5
    m = 5.0                               # kg, rigid composite shell
    total, proj = solid_cone_areas(R, h)
    return TargetObject(
        name="Tier-3 Thermal Replica", kind="decoy", mass=m,
        geometry="cone", dims={"R": R, "h": h},
        c=1000.0, eps=0.80, alpha=0.70,   # tuned -> alpha/eps=0.875 -> T_eq ~= RV (D1 CLOSED)
        area_total=total, area_proj_nominal=proj,
        T0=275.0,
        inertia=conical_shell_inertia(m, R, h),
    )


# ----------------------------------------------------------------------
# Tier-4: active thermal-managed replica
# ----------------------------------------------------------------------
def tier4_active_managed():
    """Rigid cone with ACTIVE heater holding surface near RV temperature and
    able to maintain it through perturbations (closes D1 AND D2). Heavier
    (heater + power + structure) but still far below RV mass, so D5/D6 OPEN.

    The active thermal control is represented by a flag + setpoint consumed
    by the thermal model (see thermal_model_ext)."""
    R, h = 0.25, 1.5
    m = 15.0                              # kg, includes heater/power/structure
    total, proj = solid_cone_areas(R, h)
    obj = TargetObject(
        name="Tier-4 Active Managed", kind="decoy", mass=m,
        geometry="cone", dims={"R": R, "h": h},
        c=1000.0, eps=0.80, alpha=0.70,
        area_total=total, area_proj_nominal=proj,
        T0=290.0,
        inertia=conical_shell_inertia(m, R, h),
    )
    # attach active-control metadata (read by thermal_model_ext)
    obj.active_thermal = True
    obj.T_setpoint = 290.0                # hold near RV's sunlit operating temp
    return obj


# ----------------------------------------------------------------------
# Design intent table (what each tier is DESIGNED to close).
# The simulation will MEASURE whether it actually does.
# ----------------------------------------------------------------------
DESIGN_INTENT = {
    "Canonical RV":          {"is_target": True},
    "Tier-1 Balloon":        {"closes": set()},
    "Tier-2 Shaped Balloon": {"closes": {"D3", "D4"}},
    "Tier-3 Thermal Replica":{"closes": {"D1", "D3", "D4"}},
    "Tier-4 Active Managed": {"closes": {"D1", "D2", "D3", "D4"}},
}


def all_stage3_objects():
    from objects import tier1_balloon
    return [canonical_RV(), tier1_balloon(), tier2_shaped_balloon(),
            tier3_thermal_replica(), tier4_active_managed()]


if __name__ == "__main__":
    from thermal_model import equilibrium_temperature
    rv = canonical_RV()
    print(f"{'object':28s} {'mass':>6s} {'a/eps':>6s} {'I_trans':>8s} {'I_axial':>8s}  geometry")
    for obj in all_stage3_objects():
        ratio = obj.alpha / obj.eps
        print(f"{obj.name:28s} {obj.mass:6.1f} {ratio:6.2f} "
              f"{obj.inertia[0]:8.3f} {obj.inertia[2]:8.3f}  {obj.geometry}")
    print(f"\nRV inertia for reference: {rv.inertia}")
    print("\nInertia ratios (decoy / RV transverse):")
    for obj in all_stage3_objects()[1:]:
        print(f"  {obj.name:28s} I_trans ratio = {obj.inertia[0]/rv.inertia[0]:.4f}  "
              f"=> same dL tumbles {rv.inertia[0]/obj.inertia[0]:.1f}x faster")
