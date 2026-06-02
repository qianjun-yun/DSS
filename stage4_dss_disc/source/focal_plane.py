"""
Focal-plane PSF imaging layer (M5a upgrade for the end-to-end slice).

Models how an unresolved point target images onto an IR focal-plane array as a
diffraction-limited Airy pattern, pixelizes it, adds noise, and recovers the
centroid astrometric position. Calibrated with survey anchors:
  - Airy first null at 1.22 * lambda / D
  - centroid precision  sigma_theta ~ PSF_width / SNR
  - pixel pitch 10-18 um (HgCdTe/InSb space FPAs)
  - point target sub-lambda/D -> single PSF; multiple close objects blend

This layer takes the radiometric signal from the passive channel (M5a) plus the
geometry (slant range, look) and produces:
  - the angular size of the target vs the diffraction limit (resolved or not)
  - a simulated focal-plane image (Airy PSF sampled on a pixel grid + noise)
  - a recovered centroid and its astrometric precision
  - for multiple objects: whether they blend within the diffraction limit

All SI, angles in radians unless noted. Frame-agnostic (works in the sensor
focal plane).
"""

import numpy as np
from scipy.special import j1


# ---- default focal-plane sensor parameters (canonical, survey-anchored) ----
DEFAULT_FPA = {
    "lambda": 10e-6,        # LWIR band center (m) - hardbody/midcourse objects
    "D": 0.30,              # aperture diameter (m)
    "pixel_pitch": 15e-6,   # detector pixel pitch (m)
    "f_number": 2.0,        # focal ratio (focal length / D)
    "grid_pixels": 31,      # simulated FPA cutout size (odd)
    "well_capacity": 1e6,   # full-well electrons (for noise scale)
}


def airy_first_null(lam, D):
    """Angular radius to the first Airy null (rad)."""
    return 1.22 * lam / D


def airy_intensity(theta, lam, D):
    """Normalized Airy intensity at angular offset theta (rad) from center.
    I(theta) = [2 J1(x)/x]^2 with x = pi D sin(theta)/lambda."""
    x = np.pi * D * np.sin(theta) / lam
    # handle x=0 limit
    out = np.ones_like(x)
    nz = x != 0
    out[nz] = (2 * j1(x[nz]) / x[nz])**2
    return out


def target_angular_size(phys_size, slant_range):
    """Angular size (rad) of a target of physical extent phys_size at range."""
    return phys_size / slant_range


def is_resolved(phys_size, slant_range, lam, D):
    """A target is resolved if its angular size exceeds the diffraction limit."""
    ang = target_angular_size(phys_size, slant_range)
    return ang > airy_first_null(lam, D), ang


def focal_plane_image(source_angles, source_intensities, p=None,
                      noise=True, rng=None):
    """Render point sources onto a simulated FPA cutout.

    source_angles      : list of (ax, ay) angular offsets (rad) of each source
                         relative to the cutout center
    source_intensities : list of relative signal strengths (electrons-scale)
    Returns (image, axis_angles) where image is (grid,grid) electron counts.

    Each source is an Airy PSF centered at its angle; the pixel grid samples the
    summed continuous PSF. Below-diffraction-limit separations naturally blend.
    """
    if p is None:
        p = DEFAULT_FPA
    if rng is None:
        rng = np.random.default_rng(0)
    n = p["grid_pixels"]
    # angular sampling per pixel: plate scale = pixel_pitch / focal_length
    focal_length = p["f_number"] * p["D"]
    plate_scale = p["pixel_pitch"] / focal_length   # rad per pixel
    half = n // 2
    ax = (np.arange(n) - half) * plate_scale
    AX, AY = np.meshgrid(ax, ax)

    img = np.zeros((n, n))
    for (sx, sy), I0 in zip(source_angles, source_intensities):
        dth = np.sqrt((AX - sx)**2 + (AY - sy)**2)
        psf = airy_intensity(dth, p["lambda"], p["D"])
        img += I0 * psf

    if noise:
        # shot noise (Poisson) + a small read noise floor
        img = np.clip(img, 0, None)
        img = rng.poisson(np.clip(img, 0, p["well_capacity"])).astype(float)
        read_noise = rng.normal(0, np.sqrt(50.0), img.shape)  # ~7 e- RMS
        img = img + read_noise
    return img, ax


def centroid(image, axis_angles):
    """Intensity-weighted centroid (rad,rad) of a focal-plane image."""
    img = np.clip(image, 0, None)
    total = img.sum()
    if total <= 0:
        return 0.0, 0.0
    AX, AY = np.meshgrid(axis_angles, axis_angles)
    cx = (img * AX).sum() / total
    cy = (img * AY).sum() / total
    return cx, cy


def centroid_precision(snr, lam, D):
    """Predicted centroid astrometric precision (rad): ~ PSF_width / SNR.
    PSF_width taken as the Airy first-null radius (a standard proxy)."""
    if snr <= 0:
        return np.inf
    return airy_first_null(lam, D) / snr


def image_point_target(signal_e, snr, slant_range, phys_size=1.0, p=None,
                       rng=None):
    """Full single-target imaging: render, centroid, and report precision.

    signal_e    : total signal electrons (sets PSF peak scale)
    snr          : link SNR (from passive channel)
    slant_range  : m (for resolved/unresolved test)
    phys_size    : m (target physical extent)
    """
    if p is None:
        p = DEFAULT_FPA
    if rng is None:
        rng = np.random.default_rng(0)
    resolved, ang = is_resolved(phys_size, slant_range, p["lambda"], p["D"])
    # render a single on-axis source
    img, axis = focal_plane_image([(0.0, 0.0)], [signal_e], p=p, rng=rng)
    cx, cy = centroid(img, axis)
    sigma_pred = centroid_precision(snr, p["lambda"], p["D"])
    return {
        "image": img, "axis": axis, "centroid": (cx, cy),
        "resolved": resolved, "angular_size": ang,
        "diffraction_limit": airy_first_null(p["lambda"], p["D"]),
        "sigma_centroid": sigma_pred,
        "plate_scale": p["pixel_pitch"] / (p["f_number"] * p["D"]),
    }


def two_object_blend(sep_angle, lam, D, intensities=(1.0, 1.0), p=None, rng=None):
    """Render two point sources separated by sep_angle (rad); report whether
    they blend (separation below diffraction limit) and how many peaks the
    image actually shows."""
    if p is None:
        p = DEFAULT_FPA
    if rng is None:
        rng = np.random.default_rng(1)
    limit = airy_first_null(lam, D)
    srcs = [(-sep_angle / 2, 0.0), (sep_angle / 2, 0.0)]
    img, axis = focal_plane_image(srcs, list(intensities), p=p, noise=False, rng=rng)
    # count local maxima along the central row
    row = img[img.shape[0] // 2]
    peaks = 0
    for k in range(1, len(row) - 1):
        if row[k] > row[k - 1] and row[k] > row[k + 1] and row[k] > 0.2 * row.max():
            peaks += 1
    return {"blended": sep_angle < limit, "diffraction_limit": limit,
            "separation": sep_angle, "n_peaks": peaks, "image": img, "axis": axis}


if __name__ == "__main__":
    p = DEFAULT_FPA
    print("Focal-plane PSF layer self-test (survey-anchored)\n")
    dl = airy_first_null(p["lambda"], p["D"])
    print(f"  diffraction limit (1.22 lam/D) = {dl*1e6:.2f} urad "
          f"(lam={p['lambda']*1e6:.0f}um, D={p['D']}m)")
    fl = p["f_number"] * p["D"]
    ps = p["pixel_pitch"] / fl
    print(f"  plate scale                    = {ps*1e6:.2f} urad/pixel")

    # single target at 1000 km, 1 m size, varying SNR
    print("\n  single point target (1 m object at 1000 km):")
    for snr in [10, 100, 1000]:
        res = image_point_target(signal_e=snr*1000, snr=snr,
                                 slant_range=1000e3, phys_size=1.0)
        print(f"    SNR={snr:5d}: resolved={res['resolved']}, "
              f"ang_size={res['angular_size']*1e6:.3f}urad, "
              f"centroid_sigma={res['sigma_centroid']*1e6:.4f}urad "
              f"({res['sigma_centroid']*1000e3:.2f} m cross-range at 1000km)")

    # two-object blending sweep
    print("\n  two-object blend test (at the diffraction limit):")
    for factor in [0.5, 1.0, 2.0, 4.0]:
        sep = factor * dl
        out = two_object_blend(sep, p["lambda"], p["D"])
        print(f"    sep={factor:.1f}x limit ({sep*1e6:.2f}urad): "
              f"blended={out['blended']}, peaks_seen={out['n_peaks']}")
