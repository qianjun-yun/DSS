# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**DSS 探测与判别建模仿真平台** — A physics-based simulation platform for space-based discrimination of reentry vehicles (RV) against decoys during the ballistic-missile midcourse phase. It models the full engagement chain: boost plume → ballistic trajectory → satellite orbit → relative geometry → target cluster deployment → passive IR imaging → active RRDI (Range-Resolved Doppler Imaging) → multi-dimensional discrimination matrix → layered dL-independent discriminants. Built over 4 progressive stages with rigorous VV&A.

The platform serves as both a **replayable interactive dashboard** (double-click HTML) and a **research workbench** (via `serve.py` for browser-driven compute).

## Code Organization

```
Root (active workspace)
├── serve.py                        # Local compute service (HTTP + API)
├── sync_status.py                  # Atomic JSON write + async status handshake
├── dss_portal.html                 # Unified portal (entry point for all dashboards)
├── dss_slice_dashboard.html        # Single-target end-to-end dashboard
├── dss_cluster_dashboard.html      # Multi-target cluster engagement dashboard
├── dss_rrdi_dashboard.html         # RRDI cueing chain + dL-independent matrix
├── dss_full_engagement_dashboard.html  # Boost→midcourse two-satellite engagement
├── dss_constellation_designer.html # Interactive Walker constellation designer
├── dss_geometry_lab.html           # Truth-vs-observed geometry comparison
├── *_timeline.json                 # Pre-computed simulation data for dashboards
├── stage4_dss_disc/source/         # ALL active Python modules (~30+ files)
│   ├── trajectory.py / vva_trajectory.py            # M0: ballistic trajectory
│   ├── boost_trajectory.py / vva_boost.py           # Boost phase (gravity turn)
│   ├── plume_model.py                               # Boost plume IR model
│   ├── satellite_orbit.py                           # M7: satellite orbit + overpass
│   ├── geometry_engine.py / vva_geometry.py         # Geometry engine
│   ├── objects.py / objects_ext.py                  # M1: object library (RV + 4-tier decoys)
│   ├── thermal_model.py / thermal_model_ext.py      # M3: transient thermal model
│   ├── attitude_dynamics.py                         # M4: rigid-body attitude dynamics
│   ├── release_dynamics.py                          # M2: cluster release dynamics
│   ├── passive_sensor.py                            # M5a: passive IR channel
│   ├── active_sensor.py                             # M5b: active RRDI channel
│   ├── two_color.py                                 # D7: MW/LW dual-color discriminant
│   ├── focal_plane.py                               # PSF focal-plane imaging
│   ├── cluster.py                                   # Target cluster deployment
│   ├── discrimination.py                            # M6: discrimination matrix
│   ├── rrdi_cueing.py                               # RRDI cueing chain
│   ├── constellation.py / vva_constellation.py      # M8: Walker constellation
│   ├── adaptive_step.py                             # Adaptive time-stepping
│   ├── multi_snapshot.py                            # Multi-snapshot inertia (diagnosed invalid)
│   ├── dispersion_fusion.py                         # Kinematic dispersion fusion
│   ├── multicolor.py                                # 4-band spectral shape
│   ├── inertia_asymmetry.py / vva_inertia_asymmetry.py  # dL-independent envelope
│   ├── multi_los.py / vva_multi_los.py              # Multi-LOS stereo |ω| reconstruction
│   ├── stereo_coverage.py                           # M8↔stereo connection
│   ├── region_optimize.py                           # Regional coverage optimization
│   ├── vva_deepening.py                             # Deepening direction VV&A
│   ├── run_slice.py                                 # Single-target end-to-end driver
│   ├── run_cluster_slice.py                         # Multi-target cluster driver
│   ├── run_cluster_rrdi.py                          # RRDI chain integration driver
│   └── run_full_engagement.py                       # Full two-satellite engagement driver
├── stage1_dss_disc/              # Stage 1 archive (physics solvers)
├── stage2_dss_disc/              # Stage 2 archive (sensor channels)
├── stage3_dss_disc/              # Stage 3 archive (discrimination matrix)
├── VVA_report_v1.0/              # Stage 1+2 VV&A report
└── FINAL_report_v1.0/            # Stage 3 final discrimination report
```

## Key Architecture

**Simulation flow** (end-to-end):
```
Boost Plume → Trajectory (M0) → Satellite Orbit (M7) → Geometry Engine
    → Cluster Release (M2) → Thermal Model (M3) → Attitude Dynamics (M4)
    → Passive Sensor (M5a) + RRDI Sensor (M5b) → Discrimination Matrix (M6)
    → Layered dL-independent discriminants
```

**Discrimination dimensions** (D1-D7):
| Dim | Physics | Channel | Source |
|-----|---------|---------|--------|
| D1 | Equilibrium temperature | Passive | Surface α/ε ratio |
| D2 | Thermal time constant | Passive | Thermal mass |
| D3 | Geometric modulation depth | Passive | Shape + attitude |
| D7 | MW/LW dual-color ratio | Passive | Spectral emissivity |
| D4 | Range extent | Active | Longitudinal size |
| D5 | Tumble rate → inertia | Active | Mass (hard to forge) |
| D6 | Micro-Doppler spectrum | Active | Scattering-center distribution |

**Dashboard data flow**: run_*.py → atomic JSON write (`sync_status.publish`) → status.json signal → dashboards poll and fetch via serve.py (or use embedded fallback for file:// double-click mode).

## Commands

### Run simulations (generate data)
```bash
python run_slice.py                # Single-target end-to-end
python run_cluster_slice.py        # Multi-target cluster engagement
python run_cluster_rrdi.py         # RRDI cueing chain discrimination
python run_full_engagement.py      # Full two-satellite engagement
python run_constellation.py        # Walker constellation coverage analysis
```

All run scripts produce JSON output consumed by the corresponding HTML dashboard.

### Start the interactive web service
```bash
python serve.py                    # Starts at http://localhost:8000
```
Opens the unified portal automatically. From there you can launch simulations, monitor progress, and view results — all from the browser. Supports all dashboards with real-time data sync.

### Run VV&A checks
```bash
python vva_trajectory.py           # Trajectory VV&A (5 checks)
python vva_geometry.py             # Geometry engine VV&A (5 checks)
python vva_deepening.py            # Deepening VV&A
python vva_inertia_asymmetry.py    # Inertia asymmetry VV&A
python vva_multi_los.py            # Multi-LOS VV&A
```

### Stage-level runs (archived, not actively developed)
```bash
python stage1_dss_disc/run_stage1.py   # Stage 1: physics solvers + VV&A
python stage2_dss_disc/run_stage2.py   # Stage 2: sensor channels + VV&A
python stage3_dss_disc/run_stage3.py   # Stage 3: discrimination matrix
```

### Dependencies
- Python 3.9+ with numpy, scipy, matplotlib
- No external data downloads — everything is self-contained
- HTML dashboards are standalone (no server needed for basic use)

## VV&A Culture

Every module has a corresponding `vva_*.py` file that validates its physics against known limits, conservation laws, and edge cases. Over 20 checks across all stages pass. Key patterns:
- **Conservation checks**: angular momentum and rotational energy drift verified to ~10^-16
- **Degradation tests**: decoy→RV discriminant converges monotonically to zero as decoy mass/thermal properties approach RV
- **Limit behavior**: isotropic body precession vanishes, spin-axis-aligned transverse rate zero
- **Honest failure documentation**: multi-snapshot averaging found ineffective (dL/I degeneracy), properly documented rather than hidden

When adding or modifying physics modules, follow existing VV&A patterns — add corresponding vva_ tests and verify known limits.

## Key Design Decisions

- **Atomic writes**: `sync_status.py` uses temp-file + os.replace so browsers never read half-written data
- **Async compute/display**: Python computes in background thread; HTML plays cached data smoothly, shows "new data" chip when done
- **Adaptive stepping**: 1s fine timestep inside detection windows, 20s coarse elsewhere (controlled by `adaptive_step.py`)
- **Dual-mode dashboards**: HTML files have both embedded fallback data (for double-click) and live fetch (via serve.py)
- **dL-independent discriminants**: Four discriminants (envelope, stereo |ω|, dispersion mass, multicolor) specifically designed to defeat the dL/I degeneracy that breaks D5
