"""
M1 (minimal) - Object library for DSS discrimination M&S, Stage 1.

Defines canonical objects with the physical descriptors needed by:
  - M3 thermal model:  geometry, areas, mass, specific heat, emissivity (eps),
                       solar absorptivity (alpha)
  - M4 attitude model: mass, principal moments of inertia (inertia tensor)

Stage 1 scope: canonical RV (solid cone) and Tier-1 balloon decoy (thin sphere).
All values are GENERIC / canonical representatives, not any fielded system.
SI units throughout.

Reference frame for inertia: body principal axes.
  - For the RV: axis 3 is the symmetry (spin) axis; axes 1,2 are transverse.
  - For the balloon: isotropic (I1 = I2 = I3).
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class ThermalNode:
    """A single lumped thermal node."""
    name: str
    mass: float            # kg
    c: float               # specific heat, J/(kg.K)
    area_total: float      # total radiating area, m^2
    area_proj: float       # projected area toward an external flux, m^2
    eps: float             # IR emissivity (0-1)
    alpha: float           # solar absorptivity (0-1)
    T0: float              # initial temperature, K


@dataclass
class TargetObject:
    name: str
    kind: str                       # 'RV' or 'decoy'
    mass: float                     # kg
    # --- geometry ---
    geometry: str                   # 'cone' or 'sphere'
    dims: dict                      # geometric parameters, m
    # --- thermal (M3) ---
    c: float                        # specific heat J/(kg.K)
    eps: float                      # emissivity
    alpha: float                    # solar absorptivity
    area_total: float               # m^2
    area_proj_nominal: float        # nominal projected area, m^2
    T0: float                       # initial temperature, K
    # --- inertia (M4), principal moments [I1, I2, I3] kg.m^2 ---
    inertia: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def thermal_node(self) -> ThermalNode:
        return ThermalNode(
            name=self.name, mass=self.mass, c=self.c,
            area_total=self.area_total, area_proj=self.area_proj_nominal,
            eps=self.eps, alpha=self.alpha, T0=self.T0,
        )


# ----------------------------------------------------------------------
# Geometry / inertia helpers
# ----------------------------------------------------------------------
def solid_cone_inertia(M, R, h):
    """Principal moments of a solid right circular cone about its CoM.
    Axis 3 = symmetry axis; axes 1,2 = transverse through CoM.
    CoM lies at 3h/4 from apex (h/4 from base).
    """
    I_axial = (3.0 / 10.0) * M * R**2
    I_trans = (3.0 / 20.0) * M * R**2 + (3.0 / 80.0) * M * h**2
    return np.array([I_trans, I_trans, I_axial])


def solid_cone_areas(R, h):
    """Lateral + base area of a cone, and a nominal projected area."""
    slant = np.sqrt(R**2 + h**2)
    lateral = np.pi * R * slant
    base = np.pi * R**2
    total = lateral + base
    # nominal projection: average of side-on (triangle ~ R*h) and base-on (pi R^2)
    side_on = R * h
    base_on = np.pi * R**2
    proj_nominal = 0.5 * (side_on + base_on)
    return total, proj_nominal


def thin_shell_sphere_inertia(m, r):
    """Thin spherical shell, isotropic moment 2/3 m r^2."""
    I = (2.0 / 3.0) * m * r**2
    return np.array([I, I, I])


def sphere_areas(r):
    total = 4.0 * np.pi * r**2
    proj = np.pi * r**2
    return total, proj


# ----------------------------------------------------------------------
# Canonical object factory
# ----------------------------------------------------------------------
def canonical_RV():
    """Canonical solid-cone reentry vehicle (generic representative)."""
    M = 150.0          # kg
    R = 0.25           # base radius, m
    h = 1.5            # height, m
    total, proj = solid_cone_areas(R, h)
    return TargetObject(
        name="Canonical RV",
        kind="RV",
        mass=M,
        geometry="cone",
        dims={"R": R, "h": h},
        c=1100.0,                 # carbon-carbon / ablative, J/(kg.K)
        eps=0.80,                 # high-emissivity ablative/coated surface
        alpha=0.70,
        area_total=total,
        area_proj_nominal=proj,
        T0=300.0,                 # retains boost-heating residual
        inertia=solid_cone_inertia(M, R, h),
    )


def tier1_balloon():
    """Tier-1 simple aluminized-mylar spherical balloon decoy."""
    r = 1.0            # radius, m
    m = 1.2            # kg (thin shell + inflation hardware)
    total, proj = sphere_areas(r)
    return TargetObject(
        name="Tier-1 Balloon",
        kind="decoy",
        mass=m,
        geometry="sphere",
        dims={"r": r},
        c=900.0,                  # aluminized mylar ~ aluminum-dominated
        eps=0.05,                 # shiny aluminized surface: LOW emissivity
        alpha=0.15,               # low solar absorptivity
        area_total=total,
        area_proj_nominal=proj,
        T0=250.0,                 # near radiative equilibrium quickly
        inertia=thin_shell_sphere_inertia(m, r),
    )


if __name__ == "__main__":
    for obj in (canonical_RV(), tier1_balloon()):
        print(f"\n=== {obj.name} ({obj.kind}) ===")
        print(f"  mass            = {obj.mass:.2f} kg")
        print(f"  geometry        = {obj.geometry} {obj.dims}")
        print(f"  area_total      = {obj.area_total:.4f} m^2")
        print(f"  area_proj_nom   = {obj.area_proj_nominal:.4f} m^2")
        print(f"  eps / alpha     = {obj.eps:.2f} / {obj.alpha:.2f}  (alpha/eps={obj.alpha/obj.eps:.2f})")
        print(f"  c               = {obj.c:.0f} J/(kg.K)")
        print(f"  inertia [I1,I2,I3] = {obj.inertia} kg.m^2")
        print(f"  thermal mass m*c   = {obj.mass*obj.c:.1f} J/K")
