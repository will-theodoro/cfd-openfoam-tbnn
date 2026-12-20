/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Coupled TBNN Nonlinear k-omega SST RASModel
\*---------------------------------------------------------------------------*/

#include "tbnnNonlinearSST.H"
#include "bound.H"
#include "wallDist.H"
#if TBNN_FOAM_ESI
    #include "addToRunTimeSelectionTable.H"
#else
    #include "makeMomentumTransportModel.H"
#endif

#include <algorithm>
#include <cmath>
#include <vector>

namespace Foam
{
namespace incompressible
{
namespace RASModels
{

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

defineTypeNameAndDebug(tbnnNonlinearSST, 0);
#if TBNN_FOAM_ESI
addToRunTimeSelectionTable
(
    RASModel,
    tbnnNonlinearSST,
    dictionary
);
#else
using RASincompressibleMomentumTransportModel = Foam::incompressible::RASModel;
addToRunTimeSelectionTable
(
    RASincompressibleMomentumTransportModel,
    tbnnNonlinearSST,
    dictionary
);
#endif

// * * * * * * * * * * * * Protected Member Functions  * * * * * * * * * * * //

fileName tbnnNonlinearSST::resolveWeightsPath(const fileName& path) const
{
    fileName expanded(path);
    expanded.expand();
    if (expanded.isAbsolute())
    {
        return expanded;
    }
    return runTime_.path()/expanded;
}


tmp<volScalarField> tbnnNonlinearSST::F1
(
    const volScalarField& CDkOmega
) const
{
    tmp<volScalarField> CDkOmegaPlus = max
    (
        CDkOmega,
        dimensionedScalar("CDkOmegaMin", dimless/sqr(dimTime), 1.0e-10)
    );

    tmp<volScalarField> arg1 = min
    (
        min
        (
            max
            (
                (scalar(1)/betaStar_)*sqrt(k_)/(omega_*y_),
                scalar(500)*nu()/(sqr(y_)*omega_)
            ),
            (4.0*alphaOmega2_)*k_/(CDkOmegaPlus*sqr(y_))
        ),
        scalar(10)
    );

    return tanh(pow4(arg1));
}


tmp<volScalarField> tbnnNonlinearSST::F2() const
{
    tmp<volScalarField> arg2 = min
    (
        max
        (
            (scalar(2)/betaStar_)*sqrt(k_)/(omega_*y_),
            scalar(500)*nu()/(sqr(y_)*omega_)
        ),
        scalar(100)
    );

    return tanh(sqr(arg2));
}


tmp<volScalarField> tbnnNonlinearSST::F3() const
{
    tmp<volScalarField> arg3 = min
    (
        scalar(150)*nu()/(omega_*sqr(y_)),
        scalar(10)
    );

    return 1.0 - tanh(pow4(arg3));
}


tmp<volScalarField> tbnnNonlinearSST::F23() const
{
    tmp<volScalarField> f23(F2());

    if (F3_)
    {
        f23.ref() *= F3();
    }

    return f23;
}


double tbnnNonlinearSST::effectiveBlend() const
{
    const double target = std::clamp(double(tbnnBlend_.value()), 0.0, 1.0);
    if (target <= 0.0)
    {
        return 0.0;
    }
    if (iterCount_ <= startIter_)
    {
        return 0.0;
    }
    if (rampIters_ <= 0)
    {
        return target;
    }
    const double frac =
        static_cast<double>(iterCount_ - startIter_)
        / static_cast<double>(rampIters_);
    return target*std::clamp(frac, 0.0, 1.0);
}


void tbnnNonlinearSST::correctNut()
{
    correctNonlinearStress(fvc::grad(U_));
}


void tbnnNonlinearSST::correctNonlinearStress(const volTensorField& gradU)
{
    const label nCells = mesh_.nCells();
    if (nCells == 0)
    {
        return;
    }

    // Standard Menter (2003) SST eddy viscosity baseline
    const volScalarField S2(2.0*magSqr(symm(gradU)));
    const volScalarField f23(F23());
    const volScalarField nutSST
    (
        a1_*k_/max(a1_*omega_, b1_*f23*sqrt(S2))
    );

    const double alphaEff = effectiveBlend();
    if (alphaEff <= 0.0)
    {
        nut_ = nutSST;
        nonlinearStress_ = dimensionedSymmTensor("zeroNL", sqr(dimVelocity), Zero);
        nut_.correctBoundaryConditions();
        nonlinearStress_.correctBoundaryConditions();
        return;
    }

    const double betaStarVal = double(betaStar_.value());
    const double kMinVal = double(kMin_.value());
    const double omegaMinVal = double(omegaMin_.value());
    const double epsMinVal = std::max(double(epsilonMin_.value()), betaStarVal*kMinVal*omegaMinVal);

    std::vector<tbnn::Mat3> gradUVec(static_cast<std::size_t>(nCells));
    std::vector<double> kVec(static_cast<std::size_t>(nCells));
    std::vector<double> epsVec(static_cast<std::size_t>(nCells));
    std::vector<tbnn::Vec3> uMeanVec(static_cast<std::size_t>(nCells));

    for (label i = 0; i < nCells; ++i)
    {
        const tensor& g = gradU[i];
        gradUVec[static_cast<std::size_t>(i)] = {
            g.xx(), g.xy(), g.xz(),
            g.yx(), g.yy(), g.yz(),
            g.zx(), g.zy(), g.zz()
        };
        const double ki = std::max(double(k_[i]), kMinVal);
        const double oi = std::max(double(omega_[i]), omegaMinVal);
        kVec[static_cast<std::size_t>(i)] = ki;
        epsVec[static_cast<std::size_t>(i)] = std::max(betaStarVal*ki*oi, epsMinVal);
        uMeanVec[static_cast<std::size_t>(i)] = {U_[i].x(), U_[i].y(), U_[i].z()};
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

    const double cMin = double(cMuMin_.value());
    const double cMax = double(cMuMax_.value());
    const double omegaRel = std::clamp(double(stressRelax_.value()), 0.01, 1.0);
    const bool isOptimalNut = (couplingMode_ == "optimalNut");
    const bool isSSTDefect = (couplingMode_ == "sstDefect");
    const bool isSSTOrtho = (couplingMode_ == "sstOrthogonal");

    for (label i = 0; i < nCells; ++i)
    {
        const auto& pred = preds[static_cast<std::size_t>(i)];
        const double ki = kVec[static_cast<std::size_t>(i)];
        const double ei = epsVec[static_cast<std::size_t>(i)];
        const double nutSSTi = double(nutSST[i]);

        const auto& bt = pred.bTotal;
        const symmTensor bTot
        (
            bt[0],
            0.5*(bt[1] + bt[3]),
            0.5*(bt[2] + bt[6]),
            bt[4],
            0.5*(bt[5] + bt[7]),
            bt[8]
        );

        // Traceless symmetric strain-rate tensor S (invariant under transpose)
        const symmTensor S = dev(symm(gradU[i]));
        const double sNorm2 = double(S && S);
        const double bDotS = double(bTot && S);

        double nutTarget = nutSSTi;
        symmTensor tauNlTarget(Zero);

        if (isOptimalNut)
        {
            // Wu, Xiao & Paterson (2019) optimal eddy viscosity nu_t* with exact stress conservation:
            //   R = 2/3 k I - 2 nu_t* S + (2 k b_TBNN + 2 nu_t* S) = 2/3 k I + 2 k b_TBNN
            const double nuTMin = (cMin/betaStarVal)*nutSSTi;
            const double nuTMax = std::max((cMax/betaStarVal)*nutSSTi, cMax*ki*ki/ei);
            const double nuTStar = (sNorm2 > 1e-24)
                ? std::clamp(-ki*bDotS/sNorm2, nuTMin, nuTMax)
                : nutSSTi;
            nutTarget = (1.0 - alphaEff)*nutSSTi + alphaEff*nuTStar;
            tauNlTarget = alphaEff*(2.0*ki*bTot + 2.0*nuTStar*S);
        }
        else if (isSSTDefect)
        {
            // Exact SST implicit eddy viscosity + full Boussinesq defect explicit stress:
            //   R = 2/3 k I - 2 nu_t,SST S + (2 k b_TBNN + 2 nu_t,SST S) = 2/3 k I + 2 k b_TBNN
            nutTarget = nutSSTi;
            tauNlTarget = alphaEff*(2.0*ki*bTot + 2.0*nutSSTi*S);
        }
        else if (isSSTOrtho)
        {
            // SST eddy viscosity + pure orthogonal non-Boussinesq stress b_perp (b_perp : S == 0)
            nutTarget = nutSSTi;
            const symmTensor bPerp = (sNorm2 > 1e-24)
                ? (bTot - (bDotS/sNorm2)*S)
                : bTot;
            tauNlTarget = (2.0*ki*alphaEff)*bPerp;
        }
        else
        {
            // Legacy Wu (2018) g1-based linear/nonlinear split
            const double nuTTbnn = engine_.computeEffectiveNuT
            (
                pred.g1, gradUVec[static_cast<std::size_t>(i)], ki, ei, cMin, cMax
            );
            nutTarget = (1.0 - alphaEff)*nutSSTi + alphaEff*nuTTbnn;
            const double scaleNL = 2.0*ki*alphaEff;
            const auto& bn = pred.bNonlinear;
            tauNlTarget = symmTensor
            (
                scaleNL*bn[0],
                scaleNL*0.5*(bn[1] + bn[3]),
                scaleNL*0.5*(bn[2] + bn[6]),
                scaleNL*bn[4],
                scaleNL*0.5*(bn[5] + bn[7]),
                scaleNL*bn[8]
            );
        }

        nut_[i] = (1.0 - omegaRel)*double(nut_[i]) + omegaRel*nutTarget;
        nonlinearStress_[i] = (1.0 - omegaRel)*nonlinearStress_[i] + omegaRel*tauNlTarget;

        const double rkBlendVal = std::clamp(double(rkBlend_.value()), 0.0, 1.0);
        const double rkDimTarget =
            (bool(injectRk_) && engine_.hasRkCorrection())
            ? (alphaEff*rkBlendVal*pred.rkDimless)
            : 0.0;
        const double betaStarLim = 0.35*double(betaStar_.value());
        const double rkClamped = std::clamp(rkDimTarget, -0.5*double(betaStar_.value()), betaStarLim);
        rkDimless_[i] = (1.0 - omegaRel)*double(rkDimless_[i]) + omegaRel*rkClamped;
        const double oi = std::max(double(omega_[i]), omegaMinVal);
        rkTBNN_[i] = 2.0*ki*oi*double(rkDimless_[i]);

        bTBNN_[i] = bTot;
        sigmaEpiTBNN_[i] = pred.sigmaEpi;
        sigmaAleaTBNN_[i] = pred.sigmaAlea;
        sigmaTBNN_[i] = std::hypot(pred.sigmaEpi, pred.sigmaAlea);
    }

    nut_.correctBoundaryConditions();
    nonlinearStress_.correctBoundaryConditions();
    bTBNN_.correctBoundaryConditions();
    sigmaEpiTBNN_.correctBoundaryConditions();
    sigmaAleaTBNN_.correctBoundaryConditions();
    sigmaTBNN_.correctBoundaryConditions();
    rkDimless_.correctBoundaryConditions();
    rkTBNN_.correctBoundaryConditions();
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

tbnnNonlinearSST::tbnnNonlinearSST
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

    alphaK1_
    (
        dimensioned<scalar>::lookupOrAddToDict("alphaK1", coeffDict_, 0.85)
    ),
    alphaK2_
    (
        dimensioned<scalar>::lookupOrAddToDict("alphaK2", coeffDict_, 1.0)
    ),
    alphaOmega1_
    (
        dimensioned<scalar>::lookupOrAddToDict("alphaOmega1", coeffDict_, 0.5)
    ),
    alphaOmega2_
    (
        dimensioned<scalar>::lookupOrAddToDict("alphaOmega2", coeffDict_, 0.856)
    ),
    gamma1_
    (
        dimensioned<scalar>::lookupOrAddToDict("gamma1", coeffDict_, 5.0/9.0)
    ),
    gamma2_
    (
        dimensioned<scalar>::lookupOrAddToDict("gamma2", coeffDict_, 0.44)
    ),
    beta1_
    (
        dimensioned<scalar>::lookupOrAddToDict("beta1", coeffDict_, 0.075)
    ),
    beta2_
    (
        dimensioned<scalar>::lookupOrAddToDict("beta2", coeffDict_, 0.0828)
    ),
    betaStar_
    (
        dimensioned<scalar>::lookupOrAddToDict("betaStar", coeffDict_, 0.09)
    ),
    a1_
    (
        dimensioned<scalar>::lookupOrAddToDict("a1", coeffDict_, 0.31)
    ),
    b1_
    (
        dimensioned<scalar>::lookupOrAddToDict("b1", coeffDict_, 1.0)
    ),
    c1_
    (
        dimensioned<scalar>::lookupOrAddToDict("c1", coeffDict_, 10.0)
    ),
    F3_
    (
        coeffDict_.lookupOrDefault<Switch>("F3", false)
    ),

    weightsFile_
    (
        coeffDict_.lookupOrDefault<fileName>("weightsFile", "constant/tbnn_weights.json")
    ),
    couplingMode_
    (
        coeffDict_.lookupOrDefault<word>("couplingMode", "sstOrthogonal")
    ),
    tbnnBlend_
    (
        dimensioned<scalar>::lookupOrAddToDict("tbnnBlend", coeffDict_, 1.0)
    ),
    stressRelax_
    (
        dimensioned<scalar>::lookupOrAddToDict("stressRelax", coeffDict_, 0.25)
    ),
    injectRk_
    (
        coeffDict_.lookupOrDefault<Switch>("injectRk", true)
    ),
    rkBlend_
    (
        dimensioned<scalar>::lookupOrAddToDict("rkBlend", coeffDict_, 1.0)
    ),
    startIter_
    (
        coeffDict_.lookupOrDefault<label>("startIter", 0)
    ),
    rampIters_
    (
        coeffDict_.lookupOrDefault<label>("rampIters", 100)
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
    y_(wallDist::New(mesh_).y()),
    iterCount_(0),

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

    omega_
    (
        IOobject
        (
            TBNN_GROUP_NAME("omega", alphaRhoPhi.group()),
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
    ),

    sigmaEpiTBNN_
    (
        IOobject
        (
            TBNN_GROUP_NAME("sigmaEpiTBNN", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("sigmaEpiTBNN", dimless, 0.0)
    ),

    sigmaAleaTBNN_
    (
        IOobject
        (
            TBNN_GROUP_NAME("sigmaAleaTBNN", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("sigmaAleaTBNN", dimless, 0.0)
    ),

    rkDimless_
    (
        IOobject
        (
            TBNN_GROUP_NAME("rkDimless", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh_,
        dimensionedScalar("rkDimless", dimless, 0.0)
    ),

    rkTBNN_
    (
        IOobject
        (
            TBNN_GROUP_NAME("rkTBNN", alphaRhoPhi.group()),
            TBNN_TIME_NAME(runTime_),
            mesh_,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE
        ),
        mesh_,
        dimensionedScalar("rkTBNN", sqr(dimVelocity)/dimTime, 0.0)
    )
{
    bound(k_, kMin_);
    bound(omega_, omegaMin_);

    if (double(tbnnBlend_.value()) > 0.0)
    {
        const fileName resolved = resolveWeightsPath(weightsFile_);
        Info<< "tbnnNonlinearSST: loading TBNN model from " << resolved << endl;
        engine_.load(resolved);
        Info<< "tbnnNonlinearSST: backend=" << engine_.backendName()
            << " model=" << engine_.modelName()
            << " invariants=" << engine_.invariantSet()
            << " blend=" << tbnnBlend_.value()
            << " startIter=" << startIter_
            << " rampIters=" << rampIters_
            << " couplingMode=" << couplingMode_
            << " stressRelax=" << stressRelax_.value()
            << " injectRk=" << injectRk_
            << " hasRk=" << engine_.hasRkCorrection()
            << " rkBlend=" << rkBlend_.value() << endl;
    }
    else
    {
        Info<< "tbnnNonlinearSST: tbnnBlend=0 (pure kOmegaSST baseline mode)" << endl;
    }

    if (type == typeName)
    {
        printCoeffs(type);
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

bool tbnnNonlinearSST::read()
{
    if (nonlinearEddyViscosity<incompressible::RASModel>::read())
    {
        alphaK1_.readIfPresent(coeffDict());
        alphaK2_.readIfPresent(coeffDict());
        alphaOmega1_.readIfPresent(coeffDict());
        alphaOmega2_.readIfPresent(coeffDict());
        gamma1_.readIfPresent(coeffDict());
        gamma2_.readIfPresent(coeffDict());
        beta1_.readIfPresent(coeffDict());
        beta2_.readIfPresent(coeffDict());
        betaStar_.readIfPresent(coeffDict());
        a1_.readIfPresent(coeffDict());
        b1_.readIfPresent(coeffDict());
        c1_.readIfPresent(coeffDict());
        F3_ = coeffDict().lookupOrDefault<Switch>("F3", F3_);
        couplingMode_ = coeffDict().lookupOrDefault<word>("couplingMode", couplingMode_);
        tbnnBlend_.readIfPresent(coeffDict());
        stressRelax_.readIfPresent(coeffDict());
        injectRk_ = coeffDict().lookupOrDefault<Switch>("injectRk", injectRk_);
        rkBlend_.readIfPresent(coeffDict());
        startIter_ = coeffDict().lookupOrDefault<label>("startIter", startIter_);
        rampIters_ = coeffDict().lookupOrDefault<label>("rampIters", rampIters_);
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


void tbnnNonlinearSST::correct()
{
    if (!turbulence_)
    {
        return;
    }

    ++iterCount_;

    nonlinearEddyViscosity<incompressible::RASModel>::correct();

    tmp<volTensorField> tgradU = fvc::grad(U_);
    const volTensorField& gradU = tgradU();

    const volScalarField S2(2.0*magSqr(symm(gradU)));
    const volScalarField::Internal GbyNu0((gradU && dev(twoSymm(gradU)))());

    // Nonlinear TKE production: P_k = -R : gradU = (nut*2S - tau_nl) : gradU
    volScalarField G
    (
        GName(),
        (nut_*twoSymm(gradU) - nonlinearStress_) && gradU
    );

    if (clipNegativeProduction_)
    {
        G = max(G, dimensionedScalar("zeroG", G.dimensions(), 0.0));
    }

    // Update omega and G at the wall before computing blending functions
    omega_.boundaryFieldRef().updateCoeffs();

    const volScalarField CDkOmega
    (
        (2.0*alphaOmega2_)*(fvc::grad(k_) & fvc::grad(omega_))/omega_
    );

    const volScalarField F1(this->F1(CDkOmega));
    const volScalarField F23(this->F23());

    {
        const volScalarField::Internal gamma(this->gamma(F1()));
        const volScalarField::Internal beta(this->beta(F1()));

        const volScalarField::Internal GbyNu
        (
            min
            (
                GbyNu0,
                (c1_/a1_)*betaStar_*omega_()
               *max(a1_*omega_(), b1_*F23()*sqrt(S2()))
            )
        );

        // Turbulent frequency equation (Menter 2003 SST)
        tmp<fvScalarMatrix> omegaEqn
        (
            fvm::ddt(omega_)
          + fvm::div(phi_, omega_)
          - fvm::laplacian(DomegaEff(F1), omega_)
         ==
            gamma*GbyNu
          - fvm::Sp(beta*omega_(), omega_)
          - fvm::SuSp
            (
                (F1() - scalar(1))*CDkOmega()/omega_(),
                omega_
            )
        );

        omegaEqn.ref().relax();
        omegaEqn.ref().boundaryManipulate(omega_.boundaryFieldRef());
        solve(omegaEqn);
        bound(omega_, omegaMin_);
    }

    {
        // Menter SST production limiter applied to nonlinear TKE production
        const volScalarField::Internal Pk
        (
            min(G(), (c1_*betaStar_)*k_()*omega_())
        );

        // Turbulent kinetic energy equation with implicit k-corrective residual R_k = 2*k*omega*rkDimless:
        //   net dissipation coefficient betaStarEff = max(betaStar - 2*rkDimless, 0.3*betaStar) > 0
        // guarantees unconditional diagonal dominance and k-positivity.
        tmp<fvScalarMatrix> kEqn
        (
            fvm::ddt(k_)
          + fvm::div(phi_, k_)
          - fvm::laplacian(DkEff(F1), k_)
         ==
            Pk
          - fvm::Sp
            (
                max
                (
                    betaStar_ - scalar(2.0)*rkDimless_(),
                    scalar(0.3)*betaStar_
                )*omega_(),
                k_
            )
        );

        kEqn.ref().relax();
        solve(kEqn);
        bound(k_, kMin_);
    }

    // Update implicit eddy viscosity and explicit nonlinear stress from TBNN
    correctNonlinearStress(gradU);
}

} // End namespace RASModels
} // End namespace incompressible
} // End namespace Foam
