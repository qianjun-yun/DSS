"""
M6 - Discrimination metric & separability matrix.

For each decoy tier and each discriminant dimension, compute a separability
score against the canonical RV, then aggregate per sensor channel into a
confusion matrix answering AQ-1..AQ-5.

Discriminant dimensions and their feature extractors:
  D1 passive T_eq            : equilibrium temperature              (thermal_model)
  D2 passive thermal tau     : eclipse temperature drop             (thermal_model_ext)
  D3 passive geom modulation : attitude modulation depth            (passive_sensor)
  D4 active range extent     : longitudinal size along LOS          (geometry)
  D5 active tumbling rate    : population tumbling-rate distribution (release + attitude)
  D6 active uDoppler shape   : spectral near-DC / edge power ratio   (active_sensor)

Separability scoring:
  - deterministic scalar features (D1,D2,D3,D4,D6): relative separation
      S = |f_decoy - f_RV| / scale ; "discriminable" if S exceeds threshold.
  - population feature (D5): d-prime between RV and decoy tumbling-rate
      distributions: d' = |mu_d - mu_rv| / sqrt(0.5(var_d+var_rv)).
      "discriminable" if d' exceeds threshold.

Channel aggregation:
  passive channel sees {D1,D2,D3};  active channel sees {D4,D5,D6}.
  A tier is "discriminable by channel X" if ANY of channel-X's dimensions
  is discriminable.

We MEASURE separability; we never assert it from the design intent. The
design-intent table is only used afterward to sanity-check that closed
dimensions did, in fact, close.
"""

import numpy as np
import thermal_model as thm
import thermal_model_ext as tme
import attitude_dynamics as att
import passive_sensor as ps
import active_sensor as ac
import release_dynamics as rel
import two_color as tc


# discriminability thresholds
THRESH = {
    "rel_scalar": 0.10,     # 10% relative separation for deterministic features
    "dprime":     1.0,      # d' > 1 for population features (legacy)
    "overlap_sep": 0.30,    # overlap-based separability > 0.30 (distributions <70% overlap)
}


# ----------------------------------------------------------------------
# Feature extractors
# ----------------------------------------------------------------------
def feat_D1_Teq(obj):
    return thm.equilibrium_temperature(obj.thermal_node())


def feat_D2_eclipse(obj):
    return tme.eclipse_response(obj)["dT_eclipse"]


def feat_D3_modulation(obj, los, q0, dL_dir, dL_mag=0.25):
    """Attitude modulation depth (%) under a representative non-axial dL."""
    from objects import TargetObject
    T_eq = thm.equilibrium_temperature(obj.thermal_node())
    seeded = TargetObject(name=obj.name, kind=obj.kind, mass=obj.mass,
        geometry=obj.geometry, dims=obj.dims, c=obj.c, eps=obj.eps,
        alpha=obj.alpha, area_total=obj.area_total,
        area_proj_nominal=obj.area_proj_nominal, T0=T_eq, inertia=obj.inertia)
    dL = dL_mag * (dL_dir / np.linalg.norm(dL_dir))
    w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
    T_hist = thm.solve_temperature(seeded.thermal_node(), (0, 600))
    att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 600), q0=q0)
    sig = ps.modulated_signal(seeded, T_hist, att_res, los, 1500e3)
    feat = ps.modulation_features(sig)
    return feat["depth_osc"] * 100.0


def feat_D4_range_extent(obj, los, q0):
    """Longitudinal extent along LOS (m). For a cone aligned at q0, the
    range-profile length is the projection of the body length onto LOS."""
    from attitude_dynamics import quat_to_rotmat
    if obj.geometry == "cone":
        h = obj.dims["h"]
        Rmat = quat_to_rotmat(q0)
        axis_in = Rmat @ np.array([0, 0, 1.0])
        # length along LOS = h * |cos(angle between axis and LOS)| + diameter term
        cos_a = abs(np.dot(axis_in, los / np.linalg.norm(los)))
        return h * cos_a + 2 * obj.dims["R"] * np.sqrt(max(1 - cos_a**2, 0))
    elif obj.geometry == "sphere":
        return 2 * obj.dims["r"]
    return 1.0


def feat_D5_population(obj, impulse, tipoff_sigma, n=2000):
    """Return (mean, std) of population tumbling rate |w0|."""
    dL = rel.sample_dL_population(n, impulse, tipoff_sigma,
                                  rng=np.random.default_rng(7))
    wmag, _ = rel.omega0_population(dL, obj.inertia)
    return wmag.mean(), wmag.std()


def feat_D5_samples(obj, impulse, tipoff_sigma, n=4000, seed=7):
    """Return the raw population tumbling-rate samples |w0| (for overlap metric)."""
    dL = rel.sample_dL_population(n, impulse, tipoff_sigma,
                                  rng=np.random.default_rng(seed))
    wmag, _ = rel.omega0_population(dL, obj.inertia)
    return wmag


def feat_D6_spectral_shape(obj, los, q0, dL_dir, dL_mag=0.25):
    """Micro-Doppler spectral shape: ratio of near-DC (central) power to total.
    Center-filled (solid) spectra have high near-DC ratio; shell spectra are
    edge-dominated (low near-DC ratio). Scale-invariant w.r.t. tumbling rate."""
    dL = dL_mag * (dL_dir / np.linalg.norm(dL_dir))
    w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
    att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 30), q0=q0)
    md = ac.micro_doppler_spectrum(obj, att_res, los)
    freqs = md["freqs_Hz"]; spec = md["spectrum"].astype(float)
    if spec.sum() == 0:
        return 0.0
    fmax = md["fD_max"] if md["fD_max"] > 0 else 1.0
    near_dc = np.abs(freqs) < 0.25 * fmax       # central quarter band
    return spec[near_dc].sum() / spec.sum()


# ----------------------------------------------------------------------
# Separability scoring
# ----------------------------------------------------------------------
def rel_separation(f_decoy, f_rv, scale=None):
    if scale is None:
        scale = abs(f_rv) if abs(f_rv) > 1e-9 else 1.0
    return abs(f_decoy - f_rv) / scale


def d_prime(mu_d, sd_d, mu_rv, sd_rv):
    denom = np.sqrt(0.5 * (sd_d**2 + sd_rv**2))
    return abs(mu_d - mu_rv) / denom if denom > 0 else np.inf


def distribution_separability(samples_d, samples_rv, n_bins=80):
    """Robust population-level separability via the OVERLAP COEFFICIENT.

    Unlike d', this does not collapse to zero at a mean-crossing: two
    distributions with the same mean but different spread still have <1
    overlap and therefore non-zero separability. It also makes no Gaussian
    assumption (the tumbling-rate |w0| distribution is chi-like, not normal).

    separability = 1 - OVL,  where OVL = sum_i min(p_d[i], p_rv[i]) * dx
    Ranges 0 (identical distributions) to 1 (no overlap).
    """
    lo = min(samples_d.min(), samples_rv.min())
    hi = max(samples_d.max(), samples_rv.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    dx = edges[1] - edges[0]
    p_d, _ = np.histogram(samples_d, bins=edges, density=True)
    p_rv, _ = np.histogram(samples_rv, bins=edges, density=True)
    ovl = np.sum(np.minimum(p_d, p_rv)) * dx
    return float(1.0 - ovl)


# ----------------------------------------------------------------------
# Main separability matrix
# ----------------------------------------------------------------------
def build_separability_matrix(objects, scenario):
    """objects: [RV, decoy1, decoy2, ...]; scenario: dict of geometry params.
    Returns nested dict: results[decoy_name][dimension] = (value, separability, discriminable)
    plus channel-level discriminable flags.
    """
    rv = objects[0]
    los = scenario["los"]; q0 = scenario["q0"]; dL_dir = scenario["dL_dir"]
    impulse = scenario["impulse"]; tipoff = scenario["tipoff_sigma"]

    # RV reference features
    rv_D1 = feat_D1_Teq(rv)
    rv_D2 = feat_D2_eclipse(rv)
    rv_D3 = feat_D3_modulation(rv, los, q0, dL_dir)
    rv_D4 = feat_D4_range_extent(rv, los, q0)
    rv_D5_mu, rv_D5_sd = feat_D5_population(rv, impulse, tipoff)
    rv_D5_samples = feat_D5_samples(rv, impulse, tipoff)
    rv_D6 = feat_D6_spectral_shape(rv, los, q0, dL_dir)
    rv_D7, _, _ = tc.feat_D7_two_color(rv)

    results = {}
    for obj in objects[1:]:
        D1 = feat_D1_Teq(obj)
        D2 = feat_D2_eclipse(obj)
        D3 = feat_D3_modulation(obj, los, q0, dL_dir)
        D4 = feat_D4_range_extent(obj, los, q0)
        D5_mu, D5_sd = feat_D5_population(obj, impulse, tipoff)
        D5_samples = feat_D5_samples(obj, impulse, tipoff)
        D6 = feat_D6_spectral_shape(obj, los, q0, dL_dir)
        D7, _, _ = tc.feat_D7_two_color(obj)

        S1 = rel_separation(D1, rv_D1)
        S2 = rel_separation(D2, rv_D2, scale=max(abs(rv_D2), 5.0))  # floor scale 5K
        S3 = abs(D3 - rv_D3)                                       # absolute % points
        S4 = rel_separation(D4, rv_D4)
        # D5: distribution-overlap separability (robust to mean-crossing)
        S5 = distribution_separability(D5_samples, rv_D5_samples)
        S6 = rel_separation(D6, rv_D6, scale=max(abs(rv_D6), 0.05))
        S7 = rel_separation(D7, rv_D7)

        disc = {
            "D1": (D1, S1, S1 > THRESH["rel_scalar"]),
            "D2": (D2, S2, S2 > THRESH["rel_scalar"]),
            "D3": (D3, S3, S3 > 2.0),     # >2 percentage points modulation diff
            "D4": (D4, S4, S4 > THRESH["rel_scalar"]),
            "D5": (D5_mu, S5, S5 > THRESH["overlap_sep"]),
            "D6": (D6, S6, S6 > THRESH["rel_scalar"]),
            "D7": (D7, S7, S7 > THRESH["rel_scalar"]),
        }
        passive_disc = any(disc[d][2] for d in ("D1", "D2", "D3", "D7"))
        active_disc = any(disc[d][2] for d in ("D4", "D5", "D6"))
        disc["_passive_channel"] = passive_disc
        disc["_active_channel"] = active_disc
        disc["_any"] = passive_disc or active_disc
        results[obj.name] = disc

    results["_rv_ref"] = {"D1": rv_D1, "D2": rv_D2, "D3": rv_D3,
                          "D4": rv_D4, "D5": (rv_D5_mu, rv_D5_sd), "D6": rv_D6,
                          "D7": rv_D7}
    return results
