# CFD OpenFOAM TBNN (`cfd-openfoam-tbnn`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OpenFOAM C++ turbulence closures and coupled *a posteriori* solvers (`tbnnFoam`, `RASModel`) consuming PyTorch-trained TBNN models from [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs).**

---

## Ecosystem Role

This repository is part of a decoupled 3-repository CFD + SciML ecosystem designed to keep heavy C++/OpenFOAM toolchains (`wmake`, Linux/WSL2, LibTorch) isolated from the cross-platform PyTorch research lab:

1. **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch training, mathematical V&V (`float64`), Wu (2018) 47 invariants, UQ ensembles, and model export.
2. **`cfd-openfoam-tbnn` (this repo)** — OpenFOAM C++ `RASModel` & `tbnnFoam` solvers for 3D coupled *a posteriori* RANS validation.
3. **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** — High-performance Rust (`PyO3` + C-ABI) OpenFOAM field parser and zero-LibTorch TBNN inference core.

---

## Supported Model Contracts (from `cfd-torch-labs`)

Models are exported via `scripts/export_tbnn_openfoam.py` in `cfd-torch-labs`:

| Artifact | Backend | Description |
| :--- | :--- | :--- |
| `tbnn_openfoam.pt` | **LibTorch C++** | Self-contained TorchScript module wrapping `fvc::grad(U)` transpose, Pope/Wu invariants, scaling, and realizability projection → `(b_total, b_linear, b_nonlinear)`. |
| `tbnn_weights.json` | **C-ABI / `cfd-kernels-rs`** | Portable JSON ABI v1.0 for lightweight HPC/MPI deployment without LibTorch. |

### Stabilized Implicit/Explicit RANS Coupling (Wu, Xiao & Paterson, 2018)
- **Linear term ($b^{\text{lin}} = g^{(1)}\hat{S}$):** treated implicitly via effective eddy viscosity $\nu_t^{\text{eff}} = \max(-g^{(1)}, 0)\frac{k^2}{\varepsilon}$.
- **Nonlinear term ($b^{\perp} = \sum_{n=2}^{10} g^{(n)} T^{(n)}$):** injected explicitly via `fvc::div(2*k*b_nonlinear)` with consistent turbulence production $P_k = -2k\,b_{ij}\partial_j\bar{U}_i$.

---

## Roadmap

- [ ] OpenFOAM-11 (Foundation) & OpenFOAM v2406 (ESI) `wmake` build setup + Dockerfile
- [ ] `tbnnFoam` *a priori* utility (reads `U, k, epsilon/omega`, transposes `fvc::grad(U)`, writes `bTBNN`, `RTBNN`)
- [ ] Coupled `tbnnKOmegaSST` / `tbnnLaunderSharmaKE` `RASModel` with LibTorch & `cfd-kernels-rs` C-ABI backends
- [ ] 3D square-duct (`Re = 2000, 3500`) and periodic-hills *a posteriori* benchmark cases

---

## Git Workflow
`feature/*` / `fix/*` → PR → `develop` → PR → `main`.

Released under the [MIT License](LICENSE).
