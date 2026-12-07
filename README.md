# CFD OpenFOAM TBNN (`cfd-openfoam-tbnn`)

[![OpenFOAM-11 CI](https://github.com/will-theodoro/cfd-openfoam-tbnn/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-openfoam-tbnn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OpenFOAM-11 C++ turbulence closures (`tbnnNonlinearKE` `RASModel`) and *a priori* utility (`tbnnFoam`) consuming PyTorch-trained Tensor Basis Neural Network (TBNN) models exported from [`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs).**

---

## Ecosystem Architecture

This repository is part of a decoupled 3-repository CFD + SciML ecosystem:

1. **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** — PyTorch training, mathematical V&V (`float64`), Pope (1975) / Wu (2018) 47 invariants, UQ ensembles, and model export (`tbnn_weights.json` ABI v1.0 & TorchScript `.pt`).
2. **`cfd-openfoam-tbnn` (this repo)** — OpenFOAM-11 C++ `RASModel` (`tbnnNonlinearKE`), *a priori* `tbnnFoam` utility, 3D square-duct benchmark case, and Docker/CI pipeline.
3. **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** — High-performance Rust (`PyO3` + C-ABI) OpenFOAM field parser, tensor algebra, and zero-LibTorch TBNN inference core.

---

## Implemented Components

- **`src/tbnnTurbulenceModels/tbnnCore/`** — C++17 `TbnnEngine` supporting:
  - **Default zero-dependency C++17 JSON ABI v1.0 engine** (`boussinesq`, `ling_tbnn`, `residual_tbnn`, `heteroscedastic_tbnn`, `ensemble_tbnn`), exact `double` Pope (1975) 5 invariants / 10 basis tensors, Wu (2018) 47 invariants, `fvc::grad(U)` transpose convention, Smith (1961) closed-form eigenvalues, and Lumley realizability projection.
  - **Optional Rust C-ABI backend (`-DUSE_RUST_KERNELS`)** linking `libcfd_kernels_rs.a` + `cfd_kernels.h` from `cfd-kernels-rs`.
  - **Optional LibTorch backend (`-DUSE_LIBTORCH`)** loading TorchScript `tbnn_openfoam.pt`.
- **`src/tbnnTurbulenceModels/tbnnNonlinearKE/`** — Coupled OpenFOAM-11 `RASModel` inheriting from `nonlinearEddyViscosity<incompressible::RASModel>` implementing the Wu, Xiao & Paterson (2018) stabilized implicit/explicit decomposition:
  - Implicit linear eddy viscosity: $`\nu_t^{\mathrm{eff}} = \left[(1-\alpha)C_\mu + \alpha\,\mathrm{clamp}(-g^{(1)}, C_{\mu,\min}, C_{\mu,\max})\right]\frac{k^2}{\varepsilon}`$
  - Explicit nonlinear stress: $`\tau^{\mathrm{nl}}_{ij} = \alpha\,2k\,b^{\perp}_{ij}`$ injected via `nonlinearStress_` with consistent turbulence production $`G = (\nu_t\,\mathrm{twoSymm}(\nabla U) - \tau^{\mathrm{nl}}) : \nabla U`$.
- **`applications/solvers/tbnnFoam/`** — *A priori* OpenFOAM-11 post-processing utility reading `U`, `k`, `epsilon` (or `omega`), and optional `p`, then writing `bTBNN`, `RTBNN`, and `nutTBNN`.
- **`cases/squareDuct_Re2000/`** — Complete, runnable 3D square-duct case ($Re_b = 2000$) using `blockMesh`, `foamRun -solver incompressibleFluid` with `tbnnNonlinearKE`, and `tbnnFoam -latestTime`.

---

## Quick Start

### Option A: Inside OpenFOAM-11 Docker Container (Linux / Windows / macOS)

```bash
docker build -t cfd-openfoam-tbnn:of11 .
docker run --rm -it cfd-openfoam-tbnn:of11 \
  /bin/bash -lc "source /opt/openfoam11/etc/bashrc && cd cases/squareDuct_Re2000 && ./Allrun && cat log.tbnnFoam"
```

### Option B: Native OpenFOAM-11 Installation (`wmake`)

```bash
source /opt/openfoam11/etc/bashrc
./Allwmake

cd cases/squareDuct_Re2000
./Allrun
```

### Optional Backends

- **Link `cfd-kernels-rs` C-ABI static library:**
  ```bash
  TBNN_EXTRA_INC="-DUSE_RUST_KERNELS -I/path/to/cfd-kernels-rs/include" \
  TBNN_EXTRA_LIBS="/path/to/cfd-kernels-rs/target/release/libcfd_kernels_rs.a -lpthread -ldl" \
  ./Allwmake
  ```
- **Link LibTorch (TorchScript `.pt`):**
  ```bash
  TBNN_EXTRA_INC="-DUSE_LIBTORCH -I/path/to/libtorch/include -I/path/to/libtorch/include/torch/csrc/api/include" \
  TBNN_EXTRA_LIBS="-L/path/to/libtorch/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,/path/to/libtorch/lib" \
  ./Allwmake
  ```

---

## Git Workflow

`feature/*` / `fix/*` → Pull Request → `develop` → Pull Request → `main`.

Released under the [MIT License](LICENSE).
