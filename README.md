# CFD OpenFOAM TBNN (`cfd-openfoam-tbnn`)

[![OpenFOAM-11 CI](https://github.com/will-theodoro/cfd-openfoam-tbnn/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-openfoam-tbnn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Dual-lineage OpenFOAM C++17 turbulence closures (`tbnnNonlinearSST`, `tbnnNonlinearKE`) and *a priori* utility (`tbnnFoam`) consuming PyTorch-trained Tensor Basis Neural Network (TBNN) models exported from [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs) with `< 1e-11` `float64` inference parity.**

Supports both **OpenFOAM Foundation (v11+)** (Docker / CI) and **OpenFOAM ESI / OpenCFD (v2406–v2606+)** (native Linux / WSL2) from a single codebase via [`tbnnCompat.H`](src/tbnnTurbulenceModels/tbnnCore/tbnnCompat.H) and automatic `WM_PROJECT_VERSION` detection in [`Allwmake`](Allwmake).

---

## Ecosystem Architecture

This repository is part of a decoupled 3-repository CFD + SciML ecosystem:

1. **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch training, mathematical V&V (`float64`), Pope (1975) / Wu (2018) 47 invariants, UQ ensembles, and model export (`tbnn_weights.json` ABI v1.1 & TorchScript `.pt`).
2. **`cfd-openfoam-tbnn` (this repo)** — Coupled OpenFOAM `RASModel` closures (`tbnnNonlinearSST`, `tbnnNonlinearKE`), *a priori* `tbnnFoam` utility, wall-resolved 3D `full-coupled-RANS` validation benchmarks, and Docker/CI pipeline.
3. **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** — High-performance Rust (`PyO3` + C-ABI) OpenFOAM field parser, tensor algebra, and zero-LibTorch TBNN inference core.

---

## Implemented Components

- **`src/tbnnTurbulenceModels/tbnnCore/`** — OpenMP-parallelized, zero-allocation C++17 `TbnnEngine`:
  - **Default zero-dependency C++17 JSON ABI v1.1 engine** (`boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, `ensemble_tbnn`), exact `float64` Pope (1975) 5 invariants / 10 basis tensors, Wu (2018) 47 invariants, `fvc::grad(U)` transpose convention, degenerate-std sanitization (`std <= 1e-6 -> 1.0`), per-member isotropic Lumley realizability projection, Bessel-corrected epistemic std (`sigmaEpiTBNN`), and bounded sigmoid aleatoric std (`sigmaAleaTBNN`).
  - **Verified `< 1e-11` `float64` parity** against PyTorch across all 4 `protocol-v1.1` models (max $|b_{\text{C++}} - b_{\text{PyTorch}}| \in [6.6\times 10^{-16}, 3.0\times 10^{-15}]$).
  - **Optional Rust C-ABI backend (`-DUSE_RUST_KERNELS`)** linking `libcfd_kernels_rs.a` + `cfd_kernels.h` from `cfd-kernels-rs`.
  - **Optional LibTorch backend (`-DUSE_LIBTORCH`)** loading TorchScript `tbnn_openfoam.pt`.
- **`src/tbnnTurbulenceModels/tbnnNonlinearSST/`** — Coupled Menter (2003) $k$-$\omega$ SST `RASModel` inheriting from `nonlinearEddyViscosity<incompressible::RASModel>` with smooth iteration ramping (`startIter`, `rampIters`), fixed-point stress under-relaxation (`stressRelax`), ParaView UQ fields (`bTBNN`, `sigmaTBNN`, `sigmaEpiTBNN`, `sigmaAleaTBNN`), and selectable coupling modes:
  - `sstOrthogonal` (**default**): calibrated SST eddy viscosity $\nu_{t,\text{SST}}$ + Wu (2019) strain-orthogonal anisotropy $b^\perp = b_{\text{TBNN}} - \frac{b_{\text{TBNN}}:S}{S:S} S$ ($b^\perp : S \equiv 0$, preventing TKE relaminarization in the absence of $R_k$).
  - `optimalNut`: Wu, Xiao & Paterson (2019) optimal implicit $\nu_t^*$ + exact stress-conserving $\tau^{\text{nl}} = 2k\,b_{\text{TBNN}} + 2\nu_t^* S$.
  - `sstDefect`: exact SST-implicit $\nu_{t,\text{SST}}$ + full Boussinesq-defect $\tau^{\text{nl}} = 2k\,b_{\text{TBNN}} + 2\nu_{t,\text{SST}} S$.
- **`src/tbnnTurbulenceModels/tbnnNonlinearKE/`** — Coupled nonlinear $k$-$\varepsilon$ `RASModel` (Wu 2018 implicit/explicit split).
- **`applications/solvers/tbnnFoam/`** — *A priori* post-processing utility reading `U`, `k`, `epsilon` (or `omega`), and optional `p`, writing `bTBNN`, `RTBNN`, `nutTBNN`, `sigmaTBNN`, `sigmaEpiTBNN`, and `sigmaAleaTBNN`.
- **Validation & CI Cases:**
  - `cases/squareDuct_Re2000/` — Fast 3D `tbnnNonlinearKE` smoke test used by OpenFOAM-11 CI (`cpp-json-abi-v1` and `rust-c-abi`).
  - `cases/squareDuct_Re2000_SST/` — Wall-resolved 96×96 (9,216 cells, $y^+ < 1$) streamwise-periodic square duct matching Pinelli et al. (2010) / McConkey et al. (2021) `duct_Re2000`.
  - `cases/periodicHills_Re5600_SST/` — Wall-resolved 99×149 (14,751 cells, $y^+ < 1$) streamwise-periodic hills matching Breuer (2009) / Xiao et al. (2020) / McConkey et al. (2021) `case_1p0` ($Re_H = 5600$).

---

## Verified 3D `full-coupled-RANS` Validation (OpenFOAM v2606)

All runs below are **`full-coupled-RANS`** (`simpleFoam` + `tbnnNonlinearSST`, `stressRelax = 0.2`, `rampIters = 200`, `enforceRealizability = true`, `0.00%` realizability violations, $\max|\operatorname{tr}(b)| \le 10^{-8}$) using frozen `protocol-v1.1` weights exported from `cfd-torch-labs`:

### 1. Square Duct ($Re_b = 2000$, Pinelli 2010 / McConkey `duct_Re2000`, 9,216 cells)

<p align="center">
  <img src="docs/figures/openfoam_3d_square_duct_validation.png" alt="OpenFOAM v2606 3D full-coupled-RANS Square Duct Re_b=2000 validation" width="100%">
</p>

| Case (`full-coupled-RANS`) | $U_x$ rel-$L_2$ vs DNS | $(V, W)$ rel-$L_2$ vs DNS | $r(V, W)$ vs DNS | $k$ rel-$L_2$ vs DNS | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `kOmegaSST` baseline (`tbnnBlend=0`) | `0.1137` | `1.0000` | `+0.0000` | `0.3862` | Matches McConkey SST within `0.94%`; zero secondary flow |
| `DeepEnsembleTBNN (Wu-47)` (`sstOrthogonal`) | `0.0942` (-17.1%) | `0.7862` (-21.4%) | **`+0.8065`** | `0.3860` | Recovers 8 corner vortices & sharpens axial isovels; TKE preserved |
| **`SpaRTA Symbolic + R_k` (`sstOrthogonal`, `injectRk=true`)** | **`0.0811` (-28.7%)** | **`0.6445` (-35.5%)** | `+0.7973` | **`0.3630`** | Breaks the ~40% TKE ceiling via implicit $R_k$; `74.3%` DNS peak $|U_{yz}|$; `147×` faster single-thread |
| `SpaRTA Symbolic b-only` (`injectRk=false`) | `0.1010` | `1.0500` | `+0.6483` | `0.4775` | Overshoots secondary peak (`148%` DNS) without $R_k$ |
| `DeepEnsembleTBNN (Wu-47)` (`optimalNut`) | `0.2483` | `0.9742` | `+0.5610` | `0.9965` | TKE relaminarization from ~40% $k_{\text{SST}}$ deficit without $R_k$ |
| `DeepEnsembleTBNN (Wu-47)` (`sstDefect`) | `0.2372` | `0.9721` | `+0.6130` | `0.9956` | TKE relaminarization from ~40% $k_{\text{SST}}$ deficit without $R_k$ |

### 2. Periodic Hills ($Re_H = 5600$, Xiao 2020 / McConkey `case_1p0`, 14,751 cells, **100% Unseen Leave-Geometry-Out**)

<p align="center">
  <img src="docs/figures/openfoam_3d_periodic_hills_validation.png" alt="OpenFOAM v2606 full-coupled-RANS 100% unseen Periodic Hills Re_H=5600 validation" width="100%">
</p>

| Case (`full-coupled-RANS`) | $x_{\text{sep}}/H$ | $x_r/H$ (err vs DNS `4.684`) | $U_{xy}$ rel-$L_2$ vs DNS | $k$ rel-$L_2$ vs DNS | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| DNS reference (Xiao 2020) | `0.209` | `4.684` (`0.000H`) | `0.0000` | `0.0000` | Target |
| `kOmegaSST` baseline (`tbnnBlend=0`) | `0.286` | `6.676` (`+1.991H`) | `0.1350` | `0.4411` | Overpredicts recirculation bubble |
| **`SpaRTA Symbolic 6-term` (`sstOrthogonal`, `injectRk=false`)** | `0.294` | **`5.271` (`+0.586H`, -70.6% err)** | `0.1318` (-2.4%) | `0.4576` | 6-term analytical law (`4.97 ms/iter`); best unseen reattachment |
| **`LingTBNN (Pope-5)` (`sstOrthogonal`)** | `0.285` | `6.145` (`+1.460H`, -26.7% err) | **`0.1258` (-6.8%)** | `0.4540` | Best unseen LGO full-field velocity RMSE |
| `LingTBNN (Wu-47)` (`sstOrthogonal`) | `0.279` | `6.645` (`+1.960H`) | `0.1291` (-4.4%) | `0.4540` | Beats baseline; mild Wu-47 OOD damping |
| `DeepEnsembleTBNN (Wu-47)` (`sstOrthogonal`) | `0.276` | `6.646` (`+1.962H`) | `0.1328` (-1.6%) | `0.4498` | Beats baseline; highlights *a priori* vs *a posteriori* gap |
| `SpaRTA Symbolic + R_k` (`injectRk=true`) | `0.288` | `6.659` (`+1.975H`) | `0.1446` | `0.5237` | OOD $R_k$ ($R^2 < 0$) extrapolates negative $r_k$ in free shear layer |
| `LingTBNN (Pope-5)` (`optimalNut`) | `0.285` | `1.650` (`-3.034H`) | `0.2828` | `0.8218` | TKE collapse without $R_k$ |
| `DeepEnsembleTBNN (Wu-47)` (`optimalNut`) | `0.286` | `3.815` (`-0.870H`) | `0.4038` | `0.9527` | TKE collapse without $R_k$ |

### 3. Inference Throughput Benchmark (WSL2, 20 Logical CPUs)

| Model | Mesh Size | C++17 (1 thr) | C++17 OpenMP (20 thr) | Rust C-ABI Rayon (20 thr) |
| :--- | :---: | :---: | :---: | :---: |
| **`SpaRTA` (6-term symbolic)** | 14,751 cells | **`4.97 ms/iter`** | **`4.97 ms/iter`** *(single-thread fast path)* | — |
| `LingTBNN` (Pope-5, 7k params) | 14,751 cells | `26.63 ms/iter` | `15.71 ms/iter` | **`8.50 ms/iter`** (`1.85×`) |
| `DeepEnsembleTBNN` (Wu-47, M=5, 188k params) | 9,216 cells | `454.11 ms/iter` | `120.79 ms/iter` | **`72.13 ms/iter`** (`1.67×`) |
| `DeepEnsembleTBNN` (Wu-47, M=5, 188k params) | 14,751 cells | `732.95 ms/iter` | `140.46 ms/iter` | **`115.80 ms/iter`** (`1.21×`) |

---

## Quick Start

### Option A: Native OpenFOAM ESI (v2406–v2606+) or Foundation (v11+)

```bash
# Source either OpenFOAM ESI (e.g. /usr/lib/openfoam/openfoam2606/etc/bashrc)
# or OpenFOAM Foundation (/opt/openfoam11/etc/bashrc):
source /usr/lib/openfoam/openfoam2606/etc/bashrc
./Allwmake

cd cases/squareDuct_Re2000_SST
# Copy exported tbnn_weights.json from cfd-torch-labs into constant/tbnn_weights.json
./Allrun
```

### Option B: Inside OpenFOAM-11 Docker Container (Linux / Windows / macOS)

```bash
# Default zero-dependency C++17 backend (no Rust or LibTorch required):
docker build -t cfd-openfoam-tbnn:of11 .

# Optional: enable prebuilt Rust C-ABI backend from cfd-kernels-rs GitHub Releases:
docker build \
  --build-arg USE_RUST_KERNELS=1 \
  --build-arg CFD_KERNELS_RS_VERSION=v0.1.0 \
  -t cfd-openfoam-tbnn:of11-rust .

docker run --rm -it cfd-openfoam-tbnn:of11 \
  /bin/bash -lc "set +e; source /opt/openfoam11/etc/bashrc; set -eo pipefail; cd cases/squareDuct_Re2000 && ./Allrun && cat log.tbnnFoam"
```

### Opt-In Inference Backends (Developer-Parameterized)

By default, `./Allwmake` builds the **zero-dependency C++17 JSON ABI backend** (`USE_RUST_KERNELS=0`, `USE_LIBTORCH=0`). Developers can opt in to alternative backends without editing any source files:

| Backend | Activation Command | Requirements |
| :--- | :--- | :--- |
| **C++17 JSON ABI + OpenMP (Default)** | `./Allwmake` | OpenFOAM only |
| **Rust C-ABI (GitHub Release)** | `USE_RUST_KERNELS=1 CFD_KERNELS_RS_VERSION=v0.1.0 ./Allwmake` | `curl`, `tar` (no Rust toolchain needed!) |
| **Rust C-ABI (Local checkout)** | `USE_RUST_KERNELS=1 CFD_KERNELS_RS_DIR=/path/to/cfd-kernels-rs ./Allwmake` | Local `cargo build --release` |
| **LibTorch (TorchScript `.pt`)** | `USE_LIBTORCH=1 LIBTORCH_DIR=/path/to/libtorch ./Allwmake` | LibTorch C++ SDK |

Optional SHA-256 verification for release tarballs: pass `CFD_KERNELS_RS_SHA256=<sha256>` alongside `USE_RUST_KERNELS=1`.

---

## Git Workflow

`feature/*` / `fix/*` → Pull Request → `develop` → Pull Request → `main`.

Released under the [MIT License](LICENSE).
