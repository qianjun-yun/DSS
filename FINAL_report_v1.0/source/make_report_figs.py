"""
Generate supplementary diagnostic figures specifically for the VV&A report.
These illustrate the physics discoveries we want to capture in writing.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from objects import canonical_RV, tier1_balloon, TargetObject
import thermal_model as thm
import attitude_dynamics as att
import passive_sensor as ps
import active_sensor as ac


def seed_at_equilibrium(obj):
    node = obj.thermal_node()
    T_eq = thm.equilibrium_temperature(node)
    return TargetObject(
        name=obj.name, kind=obj.kind, mass=obj.mass, geometry=obj.geometry,
        dims=obj.dims, c=obj.c, eps=obj.eps, alpha=obj.alpha,
        area_total=obj.area_total, area_proj_nominal=obj.area_proj_nominal,
        T0=T_eq, inertia=obj.inertia,
    )


# ---------- Fig A: thermal time-constant disparity (log time) ----------
def fig_thermal_timescales():
    """Show that RV and balloon settle on two orders of magnitude apart in tau."""
    rv = canonical_RV(); bal = tier1_balloon()
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.8))
    for obj, color, label in ((rv, "tab:red", "RV (m·c = 1.65e5 J/K)"),
                              (bal, "tab:blue", "Balloon (m·c = 1.08e3 J/K)")):
        node = obj.thermal_node()
        T_eq = thm.equilibrium_temperature(node)
        tau = thm.radiative_time_constant(node, T_eq)
        res = thm.solve_temperature(node, (0, 8*tau), n_eval=800)
        ax.semilogx(np.maximum(res["t"], 1) / 60, res["T"], color=color, lw=2, label=label)
        ax.axhline(T_eq, color=color, ls=":", alpha=0.6)
        ax.axvline(tau/60, color=color, ls="--", alpha=0.4)
        ax.text(tau/60, T_eq + 5, f"τ = {tau/60:.1f} min", color=color,
                fontsize=9, rotation=0, ha="left")
    ax.set_xlabel("time (min, log scale)"); ax.set_ylabel("temperature (K)")
    ax.set_title("Fig A: thermal time-constant disparity (~150× ratio)\n"
                 "balloon settles in minutes; RV retains boost residual for hours")
    ax.legend(loc="best"); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig("figA_thermal_timescales.png", dpi=130); plt.close()


# ---------- Fig B: dL-direction sensitivity for passive modulation ----------
def fig_dL_sensitivity():
    """Sweep dL direction; show RV modulation depth peaks for transverse dL."""
    rv = seed_at_equilibrium(canonical_RV())
    los = np.array([1.0, 0.0, 0.0])
    ang_init = np.pi/4
    q0 = np.array([np.cos(ang_init/2), 0, np.sin(ang_init/2), 0])
    angles = np.linspace(0, np.pi/2, 9)         # 0 = pure spin (axial), pi/2 = pure tumble (transverse)
    depths = np.zeros_like(angles)
    rates_rpm = np.zeros_like(angles)
    for i, a in enumerate(angles):
        dL = 0.25 * np.array([np.sin(a), 0.0, np.cos(a)])
        T_hist = thm.solve_temperature(rv.thermal_node(), (0, 600))
        w0 = att.angular_momentum_from_impulse(rv.inertia, dL)
        rates_rpm[i] = np.linalg.norm(w0) * 60 / (2*np.pi)
        att_res = att.solve_attitude(rv.inertia, w0, t_span=(0, 600), q0=q0)
        sig = ps.modulated_signal(rv, T_hist, att_res, los, 1500e3)
        feat = ps.modulation_features(sig)
        depths[i] = feat["depth_osc"] * 100
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    ax.plot(np.degrees(angles), depths, "o-", color="tab:green", lw=2, markersize=8,
            label="passive modulation depth (%)")
    ax2 = ax.twinx()
    ax2.plot(np.degrees(angles), rates_rpm, "s--", color="tab:gray", lw=1.5,
             alpha=0.6, label="tumbling rate (rpm)")
    ax.set_xlabel("ΔL direction (0° = pure axial, 90° = pure transverse)")
    ax.set_ylabel("passive modulation depth (%)", color="tab:green")
    ax2.set_ylabel("tumbling rate (rpm)", color="tab:gray")
    ax.set_title("Fig B: passive modulation depth depends strongly on ΔL direction\n"
                 "axial spin of a symmetric body produces NO area modulation")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, loc="upper left")
    fig.tight_layout(); fig.savefig("figB_dL_sensitivity.png", dpi=130); plt.close()


# ---------- Fig C: rotation-coherence tradeoff ----------
def fig_rotation_coherence():
    """Sweep tumbling rate; show T_int cap (down) and link SNR (down) - the
    fast-tumbler RRDI penalty."""
    rv = seed_at_equilibrium(canonical_RV())
    los = np.array([1.0, 0.0, 0.0])
    ang_init = np.pi/4
    q0 = np.array([np.cos(ang_init/2), 0, np.sin(ang_init/2), 0])
    spins = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])  # rad/s, transverse
    T_caps = []; SNRs = []; res_cr = []
    for s in spins:
        w0 = np.array([s, 0.0, 0.0])                 # purely transverse
        att_res = att.solve_attitude(rv.inertia, w0, t_span=(0, 5), q0=q0)
        out = ac.rrdi_image_quality(rv, att_res, los, 800e3)
        T_caps.append(out["T_int_rotation_cap"]*1e6)  # us
        SNRs.append(out["SNR"])
        res_cr.append(out["cross_range_res_m"])
    T_caps = np.array(T_caps); SNRs = np.array(SNRs); res_cr = np.array(res_cr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].loglog(spins, T_caps, "o-", color="tab:purple", lw=2)
    axes[0].set_xlabel("tumbling rate ω⊥ (rad/s)")
    axes[0].set_ylabel("rotation-cap T_int (μs)")
    axes[0].set_title("(C-1) coherent window shrinks with ω⁻¹\n"
                      "T_int_cap = λ / (4·ω·L_max)")
    axes[0].grid(alpha=0.3, which="both")
    # add slope reference
    ref = T_caps[0] * (spins/spins[0])**(-1)
    axes[0].loglog(spins, ref, "k--", alpha=0.4, label="ω⁻¹ reference")
    axes[0].legend()

    axes[1].loglog(spins, SNRs, "s-", color="tab:purple", lw=2, label="link SNR")
    axes[1].axhline(10, color="k", ls=":", alpha=0.5, label="threshold = 10")
    ref2 = SNRs[0] * (spins/spins[0])**(-1)
    axes[1].loglog(spins, ref2, "k--", alpha=0.4, label="ω⁻¹ reference")
    axes[1].set_xlabel("tumbling rate ω⊥ (rad/s)"); axes[1].set_ylabel("SNR")
    axes[1].set_title("(C-2) SNR ∝ T_int ∝ ω⁻¹\n"
                      "fast tumblers fall below detection threshold")
    axes[1].grid(alpha=0.3, which="both"); axes[1].legend()

    fig.suptitle(f"Fig C: RRDI rotation-coherence tradeoff (RV body, R=800 km)  "
                 f"|  cross-range resolution constant at {res_cr.mean():.2f} m = 2·L_max",
                 y=1.02, fontsize=11)
    fig.tight_layout(); fig.savefig("figC_rotation_coherence.png", dpi=130); plt.close()


# ---------- Fig D: w_perp recovery limitation under finite window ----------
def fig_w_perp_recovery():
    """Show that single-snapshot w_perp inversion under-estimates; longer
    observation (more attitude phase covered) improves the estimate."""
    rv = canonical_RV()
    los = np.array([1.0, 0.0, 0.0])
    ang_init = np.pi/4
    q0 = np.array([np.cos(ang_init/2), 0, np.sin(ang_init/2), 0])
    dL = np.array([0.15, 0.0, 0.10])
    w0 = att.angular_momentum_from_impulse(rv.inertia, dL)
    windows = np.array([2, 5, 10, 20, 50, 100, 200, 500])  # seconds
    w_perp_estimates = []
    w_perp_true_max = 0.0
    for T_obs in windows:
        att_res = att.solve_attitude(rv.inertia, w0, t_span=(0, float(T_obs)), q0=q0)
        out = ac.rrdi_image_quality(rv, att_res, los, 800e3)
        w_perp_estimates.append(out["w_perp_estimated"])
        w_perp_true_max = max(w_perp_true_max, out["w_perp_true"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogx(windows, w_perp_estimates, "o-", color="tab:purple", lw=2,
                label="recovered ω⊥ from f_D,max envelope")
    ax.axhline(w_perp_true_max, color="k", ls="--", alpha=0.6,
               label=f"true ω⊥ (mean over window) ≈ {w_perp_true_max:.4f} rad/s")
    ax.set_xlabel("observation window (s, log scale)")
    ax.set_ylabel("ω⊥ recovered (rad/s)")
    ax.set_title("Fig D: ω⊥ inversion improves as the observation window\n"
                 "covers more of the body precession phase\n(RV, dL non-axial, R=800 km)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig("figD_w_perp_recovery.png", dpi=130); plt.close()


# ---------- Fig E: object schematic for the report ----------
def fig_object_schematic():
    """Side-by-side schematic of the two canonical objects with key properties."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # left: RV cone profile
    ax = axes[0]
    R, h = 0.25, 1.5
    # cone outline (apex up, base down), CoM at h/4 above base
    apex_y = 0.75 * h
    base_y = -0.25 * h
    cone_x = [-R, R, 0, -R]; cone_y = [base_y, base_y, apex_y, base_y]
    ax.fill(cone_x, cone_y, color="tab:red", alpha=0.25, edgecolor="tab:red", lw=2)
    ax.plot(0, 0, "k+", markersize=15, mew=2)   # CoM marker
    ax.annotate("CoM", (0.02, 0.0), fontsize=10)
    ax.annotate("", xy=(0, apex_y), xytext=(0, base_y),
                arrowprops=dict(arrowstyle="<->", color="tab:gray"))
    ax.text(0.05, 0.5, "h = 1.5 m", fontsize=10, color="tab:gray")
    ax.annotate("", xy=(R, base_y - 0.1), xytext=(-R, base_y - 0.1),
                arrowprops=dict(arrowstyle="<->", color="tab:gray"))
    ax.text(0.0, base_y - 0.18, "2R = 0.5 m", fontsize=10, color="tab:gray", ha="center")
    ax.set_xlim(-1.0, 1.0); ax.set_ylim(-0.7, 1.3); ax.set_aspect("equal")
    ax.set_title("Canonical RV (solid cone)")
    info = ("M = 150 kg\n"
            "c = 1100 J/(kg·K)\n"
            "ε = 0.80, α = 0.70\n"
            "α/ε = 0.87  ⇒  T_eq ≈ 261 K\n"
            "I = [14.06, 14.06, 2.81] kg·m²\n"
            "m·c = 1.65×10⁵ J/K (high thermal mass)")
    ax.text(-0.95, -0.55, info, fontsize=9, family="monospace",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="tab:red"))
    ax.set_xticks([]); ax.set_yticks([])

    # right: balloon
    ax = axes[1]
    r = 1.0
    theta = np.linspace(0, 2*np.pi, 100)
    ax.fill(r*np.cos(theta), r*np.sin(theta), color="tab:blue", alpha=0.2,
            edgecolor="tab:blue", lw=2)
    ax.plot(0, 0, "k+", markersize=15, mew=2)
    ax.annotate("CoM", (0.05, 0.0), fontsize=10)
    ax.annotate("", xy=(r, -0.1), xytext=(-r, -0.1),
                arrowprops=dict(arrowstyle="<->", color="tab:gray"))
    ax.text(0.0, -0.22, "2r = 2 m", fontsize=10, color="tab:gray", ha="center")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.2, 1.5); ax.set_aspect("equal")
    ax.set_title("Tier-1 Balloon (thin shell sphere)")
    info = ("m = 1.2 kg\n"
            "c = 900 J/(kg·K)\n"
            "ε = 0.05, α = 0.15\n"
            "α/ε = 3.0  ⇒  T_eq ≈ 371 K (!)\n"
            "I = [0.80, 0.80, 0.80] kg·m² (isotropic)\n"
            "m·c = 1.08×10³ J/K (low thermal mass)")
    ax.text(-1.45, -1.10, info, fontsize=9, family="monospace",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="tab:blue"))
    ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Fig E: Stage-1 canonical objects (M1 library)", y=1.02)
    fig.tight_layout(); fig.savefig("figE_object_schematic.png", dpi=130); plt.close()


if __name__ == "__main__":
    fig_thermal_timescales(); print("figA done")
    fig_dL_sensitivity();     print("figB done")
    fig_rotation_coherence(); print("figC done")
    fig_w_perp_recovery();    print("figD done")
    fig_object_schematic();   print("figE done")
