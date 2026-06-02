"""
Stage-2 driver & VV&A test suite for the two sensor channels.

VV&A coverage:
  VVA-001  link-budget scaling laws (R^-2 passive, R^-4 active)
  VVA-002  unfavorable aspect (spin || LOS): RRDI cross-range degenerates
  VVA-003  rotation-coherence trade: faster tumble shrinks T_int -> SNR drop

Produces three figures:
  stage2_passive_modulation.png  - attitude-modulated passive signal traces
  stage2_active_doppler.png      - micro-Doppler spectra for RV vs balloon
  stage2_discriminants.png       - summary discriminants per object & channel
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


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def seed_at_equilibrium(obj):
    """Return a copy of obj with T0 set to its analytic equilibrium T."""
    node = obj.thermal_node()
    T_eq = thm.equilibrium_temperature(node)
    return TargetObject(
        name=obj.name, kind=obj.kind, mass=obj.mass,
        geometry=obj.geometry, dims=obj.dims, c=obj.c,
        eps=obj.eps, alpha=obj.alpha, area_total=obj.area_total,
        area_proj_nominal=obj.area_proj_nominal, T0=T_eq,
        inertia=obj.inertia,
    )


def main():
    # ----- Scenario -----
    R_passive = 1500e3   # 1500 km LOS distance for HBTSS-class
    R_active  =  800e3   # 800 km for DSS-class
    los = np.array([1.0, 0.0, 0.0])
    dL = np.array([0.15, 0.0, 0.10])             # transverse-leaning, more interesting
    ang = np.pi / 4
    q0 = np.array([np.cos(ang/2), 0, np.sin(ang/2), 0])
    rv = seed_at_equilibrium(canonical_RV())
    bal = seed_at_equilibrium(tier1_balloon())

    # ===================================================================
    banner("M5a  PASSIVE CHANNEL  (HBTSS-class)")
    passive_results = {}
    for obj in (rv, bal):
        lb = ps.passive_link_budget(thm.equilibrium_temperature(obj.thermal_node()),
                                    obj.eps, obj.area_proj_nominal, R_passive)
        T_hist = thm.solve_temperature(obj.thermal_node(), (0, 600))
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
        att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 600), q0=q0)
        sig = ps.modulated_signal(obj, T_hist, att_res, los, R_passive)
        feat = ps.modulation_features(sig)
        passive_results[obj.name] = dict(lb=lb, sig=sig, feat=feat)
        print(f"\n  {obj.name}  (R={R_passive/1e3:.0f} km, band={ps.DEFAULT_PASSIVE['band']})")
        print(f"    P_sig                = {lb['P_sig'][0]:.3e} W")
        print(f"    SNR (single frame)   = {lb['SNR'][0]:8.1f}")
        print(f"    attitude mod depth   = {feat['depth_osc']*100:6.2f}%   "
              f"(period {feat['period']:.1f} s)"
              if feat['period'] else
              f"    attitude mod depth   = {feat['depth_osc']*100:6.2f}%   (period unresolved)")

    # ===================================================================
    banner("M5b  ACTIVE RRDI CHANNEL  (DSS-class)")
    active_results = {}
    for obj in (rv, bal):
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
        att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 30), q0=q0)
        out = ac.rrdi_image_quality(obj, att_res, los, R_active)
        active_results[obj.name] = dict(out=out, att_res=att_res)
        print(f"\n  {obj.name}  (R={R_active/1e3:.0f} km)")
        print(f"    spin                 = {np.linalg.norm(w0):.4f} rad/s "
              f"({np.linalg.norm(w0)*60/(2*np.pi):.2f} rpm)")
        print(f"    w_perp true / est    = {out['w_perp_true']:.4f} / "
              f"{out['w_perp_estimated']:.4f} rad/s")
        print(f"    rotation-cap T_int   = {out['T_int_rotation_cap']*1e6:.1f} us")
        print(f"    link SNR             = {out['SNR']:8.1f}   "
              f"({'DETECT' if out['detectable'] else 'below threshold'})")
        print(f"    range res            = {out['range_res_m']:.2f} m")
        print(f"    cross-range res      = {out['cross_range_res_m']:.2f} m")
        print(f"    body L_max           = {out['L_max_body']:.2f} m")
        print(f"    # cross-range bins   = {out['n_cross_range_bins']:.2f}")
        print(f"    image resolvable     = {out['image_resolvable']}")

    # ===================================================================
    banner("VVA-001  LINK-BUDGET SCALING LAWS")
    # passive should be ~ R^-2; active ~ R^-4
    Rs = np.array([500e3, 1000e3, 2000e3, 4000e3])
    P_passive = []
    SNR_active = []
    for R in Rs:
        lb = ps.passive_link_budget(thm.equilibrium_temperature(rv.thermal_node()),
                                    rv.eps, rv.area_proj_nominal, R)
        P_passive.append(lb["P_sig"][0])
        w0 = att.angular_momentum_from_impulse(rv.inertia, dL)
        att_res = att.solve_attitude(rv.inertia, w0, t_span=(0, 10), q0=q0)
        out = ac.rrdi_image_quality(rv, att_res, los, R)
        SNR_active.append(out["SNR"])
    P_passive = np.array(P_passive)
    SNR_active = np.array(SNR_active)
    # log slopes
    slope_pas = np.polyfit(np.log(Rs), np.log(P_passive), 1)[0]
    slope_act = np.polyfit(np.log(Rs), np.log(SNR_active), 1)[0]
    print(f"\n  passive P_sig slope vs R : {slope_pas:+.3f}   (expect -2.000)   "
          f"{'PASS' if abs(slope_pas + 2) < 0.05 else 'FAIL'}")
    print(f"  active SNR slope vs R    : {slope_act:+.3f}   (expect -4.000)   "
          f"{'PASS' if abs(slope_act + 4) < 0.05 else 'FAIL'}")

    # ===================================================================
    banner("VVA-002  UNFAVORABLE ASPECT (spin || LOS  =>  no cross-range)")
    # initial orientation aligned: body-3 = LOS
    q_align = np.array([np.cos(0), np.sin(0)*0, np.sin(0)*0, np.sin(0)*0])  # identity
    # spin purely about body-3
    w0 = np.array([0, 0, 0.10])
    att_res = att.solve_attitude(rv.inertia, w0, t_span=(0, 10), q0=q_align)
    los_aligned = np.array([0, 0, 1.0])
    out = ac.rrdi_image_quality(rv, att_res, los_aligned, R_active)
    print(f"\n  RV spin || LOS:")
    print(f"    w_perp true            = {out['w_perp_true']:.3e} rad/s  "
          f"({'PASS (~0)' if out['w_perp_true'] < 1e-6 else 'FAIL'})")
    print(f"    fD_max observed        = {out['fD_max_Hz']:.3e} Hz  "
          f"({'PASS (~0)' if out['fD_max_Hz'] < 1.0 else 'FAIL'})")
    print(f"    image resolvable       = {out['image_resolvable']}  "
          f"({'PASS (False)' if not out['image_resolvable'] else 'FAIL'})")

    # ===================================================================
    banner("VVA-003  ROTATION-COHERENCE TRADE")
    print("\n  same dL, different inertia => different w_perp => different T_int_cap & SNR")
    for obj in (rv, bal):
        w0 = att.angular_momentum_from_impulse(obj.inertia, dL)
        att_res = att.solve_attitude(obj.inertia, w0, t_span=(0, 10), q0=q0)
        out = ac.rrdi_image_quality(obj, att_res, los, R_active)
        print(f"    {obj.name:25s} w_perp={out['w_perp_true']:.4f} rad/s   "
              f"T_int_cap={out['T_int_rotation_cap']*1e6:6.1f} us   "
              f"SNR={out['SNR']:6.1f}")

    # ===================================================================
    banner("GENERATING FIGURES")
    make_figures(rv, bal, passive_results, active_results,
                 Rs, P_passive, SNR_active)
    print("  saved: stage2_passive_modulation.png, "
          "stage2_active_doppler.png, stage2_discriminants.png")


def make_figures(rv, bal, passive_results, active_results,
                 Rs, P_passive, SNR_active):
    # ----- Fig 1: passive modulation -----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for obj, color in ((rv, "tab:red"), (bal, "tab:blue")):
        sig = passive_results[obj.name]["sig"]
        feat = passive_results[obj.name]["feat"]
        # left: projected area history
        ax[0].plot(sig["t"], sig["A_proj"], color=color, lw=2,
                   label=f"{obj.name}")
        # right: signal trace (normalized)
        Pn = sig["P_sig"] / sig["P_sig"].mean()
        depth_label = f"mod={feat['depth_osc']*100:.2f}%"
        if feat["period"]:
            depth_label += f", T={feat['period']:.0f}s"
        ax[1].plot(sig["t"], Pn, color=color, lw=2,
                   label=f"{obj.name} ({depth_label})")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("$A_{proj}$ toward LOS (m$^2$)")
    ax[0].set_title("M5a: projected-area history (from attitude)")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("normalized signal P/<P>")
    ax[1].set_title("M5a: passive-channel signal modulation")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("stage2_passive_modulation.png", dpi=130)
    plt.close(fig)

    # ----- Fig 2: micro-Doppler spectra -----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for ix, (obj, color) in enumerate(((rv, "tab:red"), (bal, "tab:blue"))):
        out = active_results[obj.name]["out"]
        md = out["micro_doppler"]
        ax[ix].plot(md["freqs_Hz"] / 1e3, md["spectrum"], color=color, lw=2)
        ax[ix].set_xlabel("Doppler shift (kHz)")
        ax[ix].set_ylabel("centers x snapshots")
        ax[ix].set_title(f"M5b: micro-Doppler spectrum, {obj.name}\n"
                         f"$f_{{D,max}}$ = {md['fD_max']/1e3:.1f} kHz, "
                         f"$\\omega_\\perp$ recovered = {out['w_perp_estimated']:.4f} rad/s")
        ax[ix].grid(alpha=0.3)
        ax[ix].axvline(md["fD_max"]/1e3, color=color, ls="--", alpha=0.5)
        ax[ix].axvline(-md["fD_max"]/1e3, color=color, ls="--", alpha=0.5)
    fig.tight_layout(); fig.savefig("stage2_active_doppler.png", dpi=130)
    plt.close(fig)

    # ----- Fig 3: scaling laws + discriminant summary -----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].loglog(Rs/1e3, P_passive, "o-", color="tab:green", label="passive P_sig (W)")
    ax[0].loglog(Rs/1e3, P_passive[0] * (Rs/Rs[0])**(-2), "k--", alpha=0.5,
                 label="$R^{-2}$ reference")
    ax2 = ax[0].twinx()
    ax2.loglog(Rs/1e3, SNR_active, "s-", color="tab:purple", label="active SNR")
    ax2.loglog(Rs/1e3, SNR_active[0] * (Rs/Rs[0])**(-4), "k:", alpha=0.5,
               label="$R^{-4}$ reference")
    ax[0].set_xlabel("range R (km)")
    ax[0].set_ylabel("passive P_sig (W)", color="tab:green")
    ax2.set_ylabel("active SNR", color="tab:purple")
    ax[0].set_title("VVA-001: scaling-law verification")
    ax[0].grid(alpha=0.3, which="both")

    # discriminant bar chart
    objs = [rv, bal]
    names = [o.name for o in objs]
    pass_depth = [passive_results[n]["feat"]["depth_osc"] * 100 for n in names]
    spins_rpm = [np.linalg.norm(att.angular_momentum_from_impulse(o.inertia,
                                np.array([0.15, 0.0, 0.10]))) * 60 / (2*np.pi)
                 for o in objs]
    x = np.arange(len(names))
    width = 0.35
    ax[1].bar(x - width/2, pass_depth, width, color="tab:green",
              label="passive mod depth (%)")
    ax3 = ax[1].twinx()
    ax3.bar(x + width/2, spins_rpm, width, color="tab:purple",
            label="tumbling rate (rpm)")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names)
    ax[1].set_ylabel("passive mod depth (%)", color="tab:green")
    ax3.set_ylabel("active tumbling rate (rpm)", color="tab:purple")
    ax[1].set_title("Stage-2 discriminants per channel")
    fig.tight_layout(); fig.savefig("stage2_discriminants.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
