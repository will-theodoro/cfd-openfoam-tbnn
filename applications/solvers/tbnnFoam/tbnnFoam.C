/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: tbnnFoam (a priori TBNN Reynolds-stress inference utility)

  Reads OpenFOAM RANS fields (U, k, epsilon or omega, optional p), evaluates
  the Tensor Basis Neural Network via TbnnEngine (C++ JSON ABI v1.0 / optional
  cfd-kernels-rs C-ABI / optional LibTorch), enforces Lumley realizability,
  and writes:
    - bTBNN   (volSymmTensorField): anisotropy tensor b_ij
    - RTBNN   (volSymmTensorField): Reynolds stress 2*k*(b_ij + 1/3*delta_ij)
    - nutTBNN (volScalarField):     effective eddy viscosity clamp(-g1)*k^2/eps
\*---------------------------------------------------------------------------*/

#include "tbnnCompat.H"
#if TBNN_FOAM_ESI
    #include "fvCFD.H"
#else
    #include "argList.H"
    #include "Time.H"
    #include "fvMesh.H"
    #include "volFields.H"
    #include "fvcGrad.H"
    #include "IOdictionary.H"
#endif
#include "timeSelector.H"
#include "tbnnEngine.H"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace Foam;

int main(int argc, char *argv[])
{
    timeSelector::addOptions();
    #include "setRootCase.H"
    #include "createTime.H"

    instantList timeDirs = timeSelector::select0(runTime, args);
    #include "createMesh.H"

    IOdictionary tbnnDict
    (
        IOobject
        (
            "tbnnDict",
            runTime.constant(),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE
        )
    );

    fileName weightsFile(tbnnDict.lookupOrDefault<fileName>("weightsFile", "constant/tbnn_weights.json"));
    weightsFile.expand();
    if (!weightsFile.isAbsolute())
    {
        weightsFile = runTime.path()/weightsFile;
    }

    const Switch enforceRealizability
    (
        tbnnDict.lookupOrDefault<Switch>("enforceRealizability", true)
    );
    const scalar cMuMin(tbnnDict.lookupOrDefault<scalar>("cMuMin", 0.01));
    const scalar cMuMax(tbnnDict.lookupOrDefault<scalar>("cMuMax", 0.30));

    tbnn::TbnnEngine engine;
    Info<< "tbnnFoam: loading TBNN model from " << weightsFile << endl;
    engine.load(weightsFile);
    Info<< "tbnnFoam: backend=" << engine.backendName()
        << " model=" << engine.modelName()
        << " invariants=" << engine.invariantSet() << endl;

    forAll(timeDirs, timeI)
    {
        runTime.setTime(timeDirs[timeI], timeI);
        Info<< nl << "Time = " << TBNN_TIME_NAME(runTime) << endl;
        mesh.readUpdate();

        volVectorField U
        (
            IOobject
            (
                "U",
                TBNN_TIME_NAME(runTime),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            ),
            mesh
        );

        volScalarField k
        (
            IOobject
            (
                "k",
                TBNN_TIME_NAME(runTime),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            ),
            mesh
        );

        IOobject epsIO
        (
            "epsilon",
            TBNN_TIME_NAME(runTime),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE
        );

        autoPtr<volScalarField> epsPtr;
        if (TBNN_HEADER_OK(epsIO, volScalarField))
        {
            epsPtr.reset(new volScalarField(epsIO, mesh));
        }
        else
        {
            volScalarField omega
            (
                IOobject
                (
                    "omega",
                    TBNN_TIME_NAME(runTime),
                    mesh,
                    IOobject::MUST_READ,
                    IOobject::NO_WRITE
                ),
                mesh
            );
            epsPtr.reset
            (
                new volScalarField
                (
                    IOobject("epsilon", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                    engine.cMu()*k*omega
                )
            );
        }
        const volScalarField& epsilon = epsPtr();

        const volTensorField gradU(fvc::grad(U));
        const label nCells = mesh.nCells();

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
            kVec[static_cast<std::size_t>(i)] = std::max(double(k[i]), 1e-12);
            epsVec[static_cast<std::size_t>(i)] = std::max(double(epsilon[i]), 1e-12);
        }

        std::vector<tbnn::Vec3> gradPVec;
        std::vector<tbnn::Vec3> gradKVec;
        const std::vector<tbnn::Vec3>* gradPPtr = nullptr;
        const std::vector<tbnn::Vec3>* gradKPtr = nullptr;

        if (engine.needsPressureAndKGradients())
        {
            const volVectorField gradK(fvc::grad(k));
            gradKVec.resize(static_cast<std::size_t>(nCells));
            for (label i = 0; i < nCells; ++i)
            {
                gradKVec[static_cast<std::size_t>(i)] = {gradK[i].x(), gradK[i].y(), gradK[i].z()};
            }
            gradKPtr = &gradKVec;

            IOobject pIO
            (
                "p",
                TBNN_TIME_NAME(runTime),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            );
            if (TBNN_HEADER_OK(pIO, volScalarField))
            {
                volScalarField p(pIO, mesh);
                const volVectorField gradP(fvc::grad(p));
                gradPVec.resize(static_cast<std::size_t>(nCells));
                for (label i = 0; i < nCells; ++i)
                {
                    gradPVec[static_cast<std::size_t>(i)] = {gradP[i].x(), gradP[i].y(), gradP[i].z()};
                }
                gradPPtr = &gradPVec;
            }
        }

        std::vector<tbnn::Vec3> uMeanVec(static_cast<std::size_t>(nCells));
        for (label i = 0; i < nCells; ++i)
        {
            uMeanVec[static_cast<std::size_t>(i)] = {U[i].x(), U[i].y(), U[i].z()};
        }

        std::vector<tbnn::CellPrediction> preds;
        const tbnn::BatchStats stats = engine.predictBatch
        (
            gradUVec,
            kVec,
            epsVec,
            gradPPtr,
            gradKPtr,
            bool(enforceRealizability),
            preds,
            &uMeanVec
        );

        volSymmTensorField bTBNN
        (
            IOobject("bTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedSymmTensor("bTBNN", dimless, Zero)
        );

        volSymmTensorField RTBNN
        (
            IOobject("RTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedSymmTensor("RTBNN", sqr(dimVelocity), Zero)
        );

        volScalarField nutTBNN
        (
            IOobject("nutTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar("nutTBNN", sqr(dimLength)/dimTime, 0.0)
        );

        volScalarField sigmaTBNN
        (
            IOobject("sigmaTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar("sigmaTBNN", dimless, 0.0)
        );

        volScalarField sigmaEpiTBNN
        (
            IOobject("sigmaEpiTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar("sigmaEpiTBNN", dimless, 0.0)
        );

        volScalarField sigmaAleaTBNN
        (
            IOobject("sigmaAleaTBNN", TBNN_TIME_NAME(runTime), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar("sigmaAleaTBNN", dimless, 0.0)
        );

        for (label i = 0; i < nCells; ++i)
        {
            const auto& pred = preds[static_cast<std::size_t>(i)];
            const auto& bt = pred.bTotal;
            const double ki = kVec[static_cast<std::size_t>(i)];
            const double ei = epsVec[static_cast<std::size_t>(i)];

            bTBNN[i] = symmTensor
            (
                bt[0],
                0.5*(bt[1] + bt[3]),
                0.5*(bt[2] + bt[6]),
                bt[4],
                0.5*(bt[5] + bt[7]),
                bt[8]
            );

            const double twoK = 2.0*ki;
            RTBNN[i] = symmTensor
            (
                twoK*(bt[0] + 1.0/3.0),
                twoK*0.5*(bt[1] + bt[3]),
                twoK*0.5*(bt[2] + bt[6]),
                twoK*(bt[4] + 1.0/3.0),
                twoK*0.5*(bt[5] + bt[7]),
                twoK*(bt[8] + 1.0/3.0)
            );

            nutTBNN[i] = engine.computeEffectiveNuT
            (
                pred.g1,
                gradUVec[static_cast<std::size_t>(i)],
                ki,
                ei,
                double(cMuMin),
                double(cMuMax)
            );
            sigmaEpiTBNN[i] = pred.sigmaEpi;
            sigmaAleaTBNN[i] = pred.sigmaAlea;
            sigmaTBNN[i] = std::hypot(pred.sigmaEpi, pred.sigmaAlea);
        }

        bTBNN.correctBoundaryConditions();
        RTBNN.correctBoundaryConditions();
        nutTBNN.correctBoundaryConditions();
        sigmaTBNN.correctBoundaryConditions();
        sigmaEpiTBNN.correctBoundaryConditions();
        sigmaAleaTBNN.correctBoundaryConditions();

        bTBNN.write();
        RTBNN.write();
        nutTBNN.write();
        sigmaTBNN.write();
        sigmaEpiTBNN.write();
        sigmaAleaTBNN.write();

        Info<< "tbnnFoam: cells=" << stats.nCells
            << " projected=" << stats.nProjected
            << " eig=[" << stats.minEig << ", " << stats.maxEig << "]"
            << " max|tr(b)|=" << stats.maxAbsTrace << endl;
    }

    Info<< nl << "End" << nl << endl;
    return 0;
}
