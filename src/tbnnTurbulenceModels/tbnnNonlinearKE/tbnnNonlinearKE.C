/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Coupled TBNN Nonlinear k-epsilon RASModel (OpenFOAM-11)
\*---------------------------------------------------------------------------*/

#include "tbnnNonlinearKE.H"
#include "bound.H"
#if TBNN_FOAM_ESI
    #include "addToRunTimeSelectionTable.H"
#else
    #include "makeMomentumTransportModel.H"
#endif

#include <algorithm>
#include <cmath>
#include <vector>

#if !TBNN_FOAM_ESI
makeMomentumTransportModelTypes
(
    geometricOneField,
    geometricOneField,
    incompressibleMomentumTransportModel
)
#endif

namespace Foam
{
namespace incompressible
{
namespace RASModels
{

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

defineTypeNameAndDebug(tbnnNonlinearKE, 0);
#if TBNN_FOAM_ESI
addToRunTimeSelectionTable
(
    RASModel,
    tbnnNonlinearKE,
    dictionary
);
#else
addToRunTimeSelectionTable
(
    RASincompressibleMomentumTransportModel,
    tbnnNonlinearKE,
    dictionary
);
#endif

// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

fileName tbnnNonlinearKE::resolveWeightsPath(const fileName& path) const
{
    fileName expanded(path);
    expanded.expand();
    if (expanded.isAbsolute())
    {
        return expanded;
    }
    return runTime_.path()/expanded;
}


void tbnnNonlinearKE::correctNut()
{
    correctNonlinearStress(fvc::grad(U_));
}


void tbnnNonlinearKE::correctNonlinearStress(const volTensorField& gradU)
{
    const label nCells = mesh_.nCells();
    if (nCells == 0)
    {
        return;
    }

    std::vector<tbnn::Mat3> gradUVec(static_cast<std::size_t>(nCells));
    std::vector<double> kVec(static_cast<std::size_t>(nCells));
    std::vector<double> epsVec(static_cast<std::size_t>(nCells));

    for (label i = 0; i < nCells; ++i)
    {
        const tensor& g = gradU[i];
        gradUVec[static_cast<std::size_t>(i)] = {
            g.xx(), g.xy(), g.xz(),
            g.yx(), g.yy(), g.yz(),
            g.zx(), g.zy(), g.zz()
        };
        kVec[static_cast<std::size_t>(i)] = std::max(double(k_[i]), double(kMin_.value()));
        epsVec[static_cast<std::size_t>(i)] = std::max(double(epsilon_[i]), double(epsilonMin_.value()));
    }

    std::vector<tbnn::Vec3> gradPVec;
    std::vector<tbnn::Vec3> gradKVec;
    const std::vector<tbnn::Vec3>* gradPPtr = nullptr;
    const std::vector<tbnn::Vec3>* gradKPtr = nullptr;

    if (engine_.needsPressureAndKGradients())
    {
        tmp<volVectorField> tGradK = fvc::grad(k_);
        const volVectorField& gk = tGradK();
        gradKVec.resize(static_cast<std::size_t>(nCells));
        for (label i = 0; i < nCells; ++i)
        {
            gradKVec[static_cast<std::size_t>(i)] = {gk[i].x(), gk[i].y(), gk[i].z()};
        }
        gradKPtr = &gradKVec;

        if (mesh_.foundObject<volScalarField>("p"))
        {
            const volScalarField& pField = mesh_.lookupObject<volScalarField>("p");
            tmp<volVectorField> tGradP = fvc::grad(pField);
            const volVectorField& gp = tGradP();
            gradPVec.resize(static_cast<std::size_t>(nCells));
            for (label i = 0; i < nCells; ++i)
            {
                gradPVec[static_cast<std::size_t>(i)] = {gp[i].x(), gp[i].y(), gp[i].z()};
            }
            gradPPtr = &gradPVec;
        }
    }

    std::vector<tbnn::Vec3> uMeanVec(static_cast<std::size_t>(nCells));
    for (label i = 0; i < nCells; ++i)
    {
        uMeanVec[static_cast<std::size_t>(i)] = {U_[i].x(), U_[i].y(), U_[i].z()};
    }

    std::vector<tbnn::CellPrediction> preds;
    engine_.predictBatch
    (
        gradUVec,
        kVec,
        epsVec,
        gradPPtr,
        gradKPtr,
        bool(enforceRealizability_),
        preds,
        &uMeanVec
    );

    const double alpha = std::clamp(double(tbnnBlend_.value()), 0.0, 1.0);
    const double cMuBase = double(Cmu_.value());
    const double cMin = double(cMuMin_.value());
    const double cMax = double(cMuMax_.value());

    for (label i = 0; i < nCells; ++i)
    {
        const auto& pred = preds[static_cast<std::size_t>(i)];
        const double ki = kVec[static_cast<std::size_t>(i)];
        const double ei = epsVec[static_cast<std::size_t>(i)];

        // Scaling-consistent Wu, Xiao & Paterson (2018) implicit linear eddy viscosity:
        //   ling2016: clamp(max(-g1, 0) * cap * k^2/eps, [cMin, cMax]*k^2/eps)
        //   wu2018:   clamp(max(-g1, 0) * k/(||S||_F + eps/k), [cMin, cMax]*k^2/eps)
        const double nuTBase = cMuBase*ki*ki/ei;
        const double nuTTbnn = engine_.computeEffectiveNuT
        (
            pred.g1, gradUVec[static_cast<std::size_t>(i)], ki, ei, cMin, cMax
        );
        nut_[i] = (1.0 - alpha)*nuTBase + alpha*nuTTbnn;

        // Explicit nonlinear Reynolds-stress term: tau_nl = alpha * 2 * k * b_perp
        const double scaleNL = 2.0*ki*alpha;
        const auto& bn = pred.bNonlinear;
        nonlinearStress_[i] = symmTensor
        (
            scaleNL*bn[0],
            scaleNL*0.5*(bn[1] + bn[3]),
            scaleNL*0.5*(bn[2] + bn[6]),
            scaleNL*bn[4],
            scaleNL*0.5*(bn[5] + bn[7]),
            scaleNL*bn[8]
        );

        const auto& bt = pred.bTotal;
        bTBNN_[i] = symmTensor
        (
            bt[0],
            0.5*(bt[1] + bt[3]),
            0.5*(bt[2] + bt[6]),
            bt[4],
            0.5*(bt[5] + bt[7]),
            bt[8]
        );
        sigmaTBNN_[i] = std::hypot(pred.sigmaEpi, pred.sigmaAlea);
    }

    nut_.correctBoundaryConditions();
    nonlinearStress_.correctBoundaryConditions();
    bTBNN_.correctBoundaryConditions();
    sigmaTBNN_.correctBoundaryConditions();
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

tbnnNonlinearKE::tbnnNonlinearKE
(
    const geometricOneField& alpha,
    const geometricOneField& rho,
    const volVectorField& U,
    const surfaceScalarField& alphaRhoPhi,
    const surfaceScalarField& phi,
#if TBNN_FOAM_ESI
    const transportModel& transport,
    const word& propertiesName,
    const word& type
#else
    const viscosity& viscosity,
    const word& type
#endif
)
:
    nonlinearEddyViscosity<incompressible::RASModel>
    (
        type,
        alpha,
        rho,
        U,
        alphaRhoPhi,
        phi,
#if TBNN_FOAM_ESI
        transport,
        propertiesName
#else
        viscosity
#endif
    ),

    Ceps1_
    (
        dimensioned<scalar>::lookupOrAddToDict("Ceps1", coeffDict_, 1.44)
    ),
    Ceps2_
    (
        dimensioned<scalar>::lookupOrAddToDict("Ceps2", coeffDict_, 1.92)
    ),
    sigmak_
    (
        dimensioned<scalar>::lookupOrAddToDict("sigmak", coeffDict_, 1.0)
    ),
    sigmaEps_
    (
        dimensioned<scalar>::lookupOrAddToDict("sigmaEps", coeffDict_, 1.3)
    ),
    Cmu_
    (
        dimensioned<scalar>::lookupOrAddToDict("Cmu", coeffDict_, 0.09)
    ),

    weightsFile_
    (
        coeffDict_.lookupOrDefault<fileName>("weightsFile", "constant/tbnn_weights.json")
    ),
    tbnnBlend_
    (
        dimensioned<scalar>::lookupOrAddToDict("tbnnBlend", coeffDict_, 1.0)
    ),
    cMuMin_
    (
        dimensioned<scalar>::lookupOrAddToDict("cMuMin", coeffDict_, 0.01)
    ),
    cMuMax_
    (
        dimensioned<scalar>::lookupOrAddToDict("cMuMax", coeffDict_, 0.30)
    ),
    enforceRealizability_
    (
        coeffDict_.lookupOrDefault<Switch>("enforceRealizability", true)
    ),
    clipNegativeProduction_
    (
        coeffDict_.lookupOrDefault<Switch>("clipNegativeProduction", true)
    ),

    engine_(),

    k_
    (
        IOobject
        (
            TBNN_GROUP_NAME("k", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_
    ),

    epsilon_
    (
        IOobject
        (
            TBNN_GROUP_NAME("epsilon", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_
    ),

    bTBNN_
    (
        IOobject
        (
            TBNN_GROUP_NAME("bTBNN", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedSymmTensor("bTBNN", dimless, Zero)
    ),

    sigmaTBNN_
    (
        IOobject
        (
            TBNN_GROUP_NAME("sigmaTBNN", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("sigmaTBNN", dimless, 0.0)
    )
{
    bound(k_, kMin_);
    bound(epsilon_, epsilonMin_);

    const fileName resolved = resolveWeightsPath(weightsFile_);
    Info<< "tbnnNonlinearKE: loading TBNN model from " << resolved << endl;
    engine_.load(resolved);
    Info<< "tbnnNonlinearKE: backend=" << engine_.backendName()
        << " model=" << engine_.modelName()
        << " invariants=" << engine_.invariantSet()
        << " blend=" << tbnnBlend_.value() << endl;

    if (type == typeName)
    {
        printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

bool tbnnNonlinearKE::read()
{
    if (nonlinearEddyViscosity<incompressible::RASModel>::read())
    {
        Ceps1_.readIfPresent(coeffDict());
        Ceps2_.readIfPresent(coeffDict());
        sigmak_.readIfPresent(coeffDict());
        sigmaEps_.readIfPresent(coeffDict());
        Cmu_.readIfPresent(coeffDict());
        tbnnBlend_.readIfPresent(coeffDict());
        cMuMin_.readIfPresent(coeffDict());
        cMuMax_.readIfPresent(coeffDict());
        enforceRealizability_ =
            coeffDict().lookupOrDefault<Switch>("enforceRealizability", enforceRealizability_);
        clipNegativeProduction_ =
            coeffDict().lookupOrDefault<Switch>("clipNegativeProduction", clipNegativeProduction_);
        return true;
    }
    return false;
}


void tbnnNonlinearKE::correct()
{
    if (!turbulence_)
    {
        return;
    }

    nonlinearEddyViscosity<incompressible::RASModel>::correct();

    tmp<volTensorField> tgradU = fvc::grad(U_);
    const volTensorField& gradU = tgradU();

    volScalarField G
    (
        GName(),
        (nut_*twoSymm(gradU) - nonlinearStress_) && gradU
    );

    if (clipNegativeProduction_)
    {
        G = max(G, dimensionedScalar(G.dimensions(), 0.0));
    }

    // Update epsilon and G at the wall
    epsilon_.boundaryFieldRef().updateCoeffs();

    // Dissipation equation
    tmp<fvScalarMatrix> epsEqn
    (
        fvm::ddt(epsilon_)
      + fvm::div(phi_, epsilon_)
      - fvm::laplacian(DepsilonEff(), epsilon_)
      ==
        Ceps1_*G*epsilon_/k_
      - fvm::Sp(Ceps2_*epsilon_/k_, epsilon_)
    );

    epsEqn.ref().relax();
    epsEqn.ref().boundaryManipulate(epsilon_.boundaryFieldRef());
    solve(epsEqn);
    bound(epsilon_, epsilonMin_);

    // Turbulent kinetic energy equation
    tmp<fvScalarMatrix> kEqn
    (
        fvm::ddt(k_)
      + fvm::div(phi_, k_)
      - fvm::laplacian(DkEff(), k_)
      ==
        G
      - fvm::Sp(epsilon_/k_, k_)
    );

    kEqn.ref().relax();
    solve(kEqn);
    bound(k_, kMin_);

    // Update implicit viscosity and explicit nonlinear stress from TBNN
    correctNonlinearStress(gradU);
}

} // End namespace RASModels
} // End namespace incompressible
} // End namespace Foam
