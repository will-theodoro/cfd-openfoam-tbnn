/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Tensor Basis Neural Network inference engine (C++17)
  Supports:
    - Default: zero-dependency C++17 ABI v1.0 JSON engine (Pope 5 / Wu 47)
    - Optional (-DUSE_RUST_KERNELS): cfd-kernels-rs C-ABI backend
    - Optional (-DUSE_LIBTORCH): LibTorch TorchScript (.pt) backend
\*---------------------------------------------------------------------------*/

#ifndef tbnnEngine_H
#define tbnnEngine_H

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace Foam
{
namespace tbnn
{

using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

struct CellPrediction
{
    Mat3 bTotal;
    Mat3 bLinear;
    Mat3 bNonlinear;
    double g1;
    double nutEff;
    double sigmaEpi;
    double sigmaAlea;
    double rkDimless;
};

struct BatchStats
{
    std::size_t nCells;
    std::size_t nProjected;
    double minEig;
    double maxEig;
    double maxAbsTrace;
};

class TbnnEngine
{
public:
    TbnnEngine();
    ~TbnnEngine();

    TbnnEngine(const TbnnEngine&) = delete;
    TbnnEngine& operator=(const TbnnEngine&) = delete;
    TbnnEngine(TbnnEngine&&) noexcept;
    TbnnEngine& operator=(TbnnEngine&&) noexcept;

    //- Load model from tbnn_weights.json (ABI v1.0) or TorchScript .pt
    void load(const std::string& modelPath);

    //- Whether a model is loaded
    bool loaded() const noexcept;

    //- Active backend name ("cpp-json-abi-v1", "rust-c-abi", or "libtorch")
    std::string backendName() const;

    //- Model metadata
    const std::string& modelName() const noexcept;
    const std::string& invariantSet() const noexcept;
    const std::string& scaling() const noexcept;
    bool needsPressureAndKGradients() const noexcept;
    bool hasRkCorrection() const noexcept;
    double cMu() const noexcept;

    //- Compute scaling-consistent effective eddy viscosity nu_t^eff from g^(1):
    //  ling2016: max(-g1, 0) * cap * k^2 / eps
    //  wu2018:   max(-g1, 0) * k / (||S||_F + eps/k)
    //  safely clamped to [cMuMin * k^2/eps, cMuMax * k^2/eps].
    double computeEffectiveNuT
    (
        double g1,
        const Mat3& gradU,
        double k,
        double epsilon,
        double cMuMin,
        double cMuMax
    ) const noexcept;

    //- Batch inference over N cells (row-major 3x3 gradU in OpenFOAM layout)
    BatchStats predictBatch
    (
        const std::vector<Mat3>& gradU,
        const std::vector<double>& k,
        const std::vector<double>& epsilon,
        const std::vector<Vec3>* gradP,
        const std::vector<Vec3>* gradK,
        bool enforceRealizability,
        std::vector<CellPrediction>& out,
        const std::vector<Vec3>* uMean = nullptr
    ) const;

    //- Closed-form Smith (1961) sorted eigenvalues (l1 >= l2 >= l3)
    static Vec3 symmetricEigenvalues3x3(const Mat3& a) noexcept;

    //- Project symmetric tensor into Lumley realizable triangle
    static Mat3 projectRealizable(const Mat3& b, bool* wasProjected = nullptr) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // End namespace tbnn
} // End namespace Foam

#endif
