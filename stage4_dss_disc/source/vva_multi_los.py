"""
VV&A for multi-LOS stereo RRDI |omega| reconstruction.

VVA-L1  noiseless orthonormal-triad closed form: |omega|^2 = (1/2) sum m_i^2
        recovers true |omega| exactly.
VVA-L2  |omega| modulation separates slender tri-axial RV (>0) from slender
        axisymmetric replica (~0) under good diversity + smoothing.
VVA-L3  low-pass smoothing suppresses white-noise inflation of the modulation
        estimate (replica modulation falls toward 0 with smoothing).
VVA-L4  poor LOS angular diversity (clustered sector) is flagged ill-conditioned
        (diversity below floor) -> honest limitation quantified.
VVA-L5  reconstruction degrades monotonically as noise rises (orthonormal triad).
"""

import numpy as np
import multi_los as ml
import inertia_asymmetry as ia


def banner(s):
    print("\n" + "=" * 64 + f"\n {s}\n" + "=" * 64)


def vva_l1_closed_form_exact():
    banner("VVA-L1  noiseless orthonormal-triad recovers |omega| exactly")
    rv = ia.realistic_rv_inertia(0.05)
    w0 = np.array([0.05, 0.04, 0.03])
    _, w_in = ml.omega_true_history(rv, w0)
    true = np.linalg.norm(w_in, axis=0)
    triad = ml.orthonormal_triad()
    M = ml.los_measurements(w_in, triad, noise_frac=0.0)
    rec = ml.reconstruct_omega_mag(M, triad)
    err = np.max(np.abs(rec - true)) / true.mean()
    print(f"  max |omega| reconstruction error (noiseless) = {err:.2e} "
          f"[{'PASS' if err < 1e-6 else 'FAIL'}]")
    return err < 1e-6


def vva_l2_separation():
    banner("VVA-L2  |omega| modulation separates tri-axial RV from axisym replica")
    rv = ia.realistic_rv_inertia(0.05)
    rep = ia.triaxial_inertia(0.70, 0.70, 0.16)
    w0 = np.array([0.05, 0.04, 0.03])
    triad = ml.orthonormal_triad()
    _, w_rv = ml.omega_true_history(rv, w0)
    _, w_rep = ml.omega_true_history(rep, w0)
    rng = np.random.default_rng(2)
    rv_m = ml.omega_mag_modulation(ml.reconstruct_omega_mag(
        ml.los_measurements(w_rv, triad, 0.03, rng), triad))
    rep_m = ml.omega_mag_modulation(ml.reconstruct_omega_mag(
        ml.los_measurements(w_rep, triad, 0.03, rng), triad))
    sep = (rv_m - rep_m) > 0.015
    print(f"  RV recon mod {rv_m*100:.2f}% vs replica {rep_m*100:.2f}% "
          f"[{'PASS' if sep else 'FAIL'}]")
    return sep


def vva_l3_smoothing():
    banner("VVA-L3  low-pass smoothing suppresses white-noise inflation")
    rep = ia.triaxial_inertia(0.70, 0.70, 0.16)   # axisymmetric -> true mod 0
    w0 = np.array([0.05, 0.04, 0.03])
    triad = ml.orthonormal_triad()
    _, w_rep = ml.omega_true_history(rep, w0)
    rng = np.random.default_rng(5)
    rec = ml.reconstruct_omega_mag(ml.los_measurements(w_rep, triad, 0.03, rng), triad)
    raw = ml.omega_mag_modulation(rec, do_smooth=False)
    sm = ml.omega_mag_modulation(rec, do_smooth=True)
    print(f"  replica modulation: raw {raw*100:.1f}% -> smoothed {sm*100:.1f}% "
          f"[{'PASS' if sm < raw else 'FAIL'}]")
    return sm < raw


def vva_l4_diversity_flag():
    banner("VVA-L4  poor LOS diversity flagged ill-conditioned")
    triad = ml.orthonormal_triad()
    clustered = ml.make_los_set(6, 20, seed=1)
    d_good = ml.los_diversity(triad)
    d_bad = ml.los_diversity(clustered)
    ok = d_good > 0.02 and d_bad < 0.02
    print(f"  orthonormal triad diversity = {d_good:.3f} (reliable)")
    print(f"  clustered 20deg diversity   = {d_bad:.3f} (ill-conditioned)")
    print(f"  diversity metric correctly separates good vs poor geometry "
          f"[{'PASS' if ok else 'FAIL'}]")
    return ok


def vva_l5_noise_monotonic():
    banner("VVA-L5  reconstruction degrades monotonically with noise")
    rep = ia.triaxial_inertia(0.70, 0.70, 0.16)
    w0 = np.array([0.05, 0.04, 0.03])
    triad = ml.orthonormal_triad()
    _, w_rep = ml.omega_true_history(rep, w0)
    mods = []
    for noise in [0.0, 0.02, 0.05, 0.10]:
        rng = np.random.default_rng(7)
        mods.append(ml.omega_mag_modulation(ml.reconstruct_omega_mag(
            ml.los_measurements(w_rep, triad, noise, rng), triad)))
    mono = all(mods[i] <= mods[i+1] + 1e-3 for i in range(len(mods)-1))
    print(f"  replica recon modulation by noise {[f'{m*100:.1f}%' for m in mods]} "
          f"[{'PASS' if mono else 'CHECK'}]")
    return mono


if __name__ == "__main__":
    results = {
        "VVA-L1": vva_l1_closed_form_exact(),
        "VVA-L2": vva_l2_separation(),
        "VVA-L3": vva_l3_smoothing(),
        "VVA-L4": vva_l4_diversity_flag(),
        "VVA-L5": vva_l5_noise_monotonic(),
    }
    banner("MULTI-LOS STEREO VV&A SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'NEEDS REVIEW'}")
