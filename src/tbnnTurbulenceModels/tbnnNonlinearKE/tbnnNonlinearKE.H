/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Coupled TBNN Nonlinear k-epsilon RASModel (OpenFOAM-11)
  Implements Wu, Xiao & Paterson (2018) implicit/explicit Reynolds-stress
  anisotropy decomposition inside OpenFOAM's nonlinearEddyViscosity framework.
\*---------------------------------------------------------------------------*/

#ifndef tbnnNonlinearKE_H
#define tbnnNonlinearKE_H

#include "tbnnCompat.H"
#if TBNN_FOAM_ESI
    #include "turbulentTransportModel.H"
#else
    #include "incompressibleMomentumTransportModels.H"
#endif
#include "nonlinearEddyViscosity.H"
#include "tbnnEngine.H"

namespace Foam
{
namespace incompressible
{
namespace RASModels
{

class tbnnNonlinearKE
:
    public nonlinearEddyViscosity<incompressible::RASModel>
{
protected:

    // Protected data

        // Standard k-epsilon transport coefficients
        dimensionedScalar Ceps1_;
        dimensionedScalar Ceps2_;
        dimensionedScalar sigmak_;
        dimensionedScalar sigmaEps_;
        dimensionedScalar Cmu_;

        // TBNN coupling controls (Wu et al. 2018 implicit/explicit split)
        fileName weightsFile_;
        dimensionedScalar tbnnBlend_;
        dimensionedScalar cMuMin_;
        dimensionedScalar cMuMax_;
        Switch enforceRealizability_;
        Switch clipNegativeProduction_;

        // Inference engine (C++ JSON ABI v1.0 / optional Rust C-ABI / LibTorch)
        tbnn::TbnnEngine engine_;

        // Turbulence & diagnostic fields
        volScalarField k_;
        volScalarField epsilon_;
        volSymmTensorField bTBNN_;
        volScalarField sigmaTBNN_;

    // Protected Member Functions

        fileName resolveWeightsPath(const fileName& path) const;
        virtual void correctNut();
        virtual void correctNonlinearStress(const volTensorField& gradU);

public:

    //- Runtime type information
    TypeName("tbnnNonlinearKE");

    // Constructors

        tbnnNonlinearKE
        (
            const geometricOneField& alpha,
            const geometricOneField& rho,
            const volVectorField& U,
            const surfaceScalarField& alphaRhoPhi,
            const surfaceScalarField& phi,
#if TBNN_FOAM_ESI
            const transportModel& transport,
            const word& propertiesName = turbulenceModel::propertiesName,
            const word& type = typeName
#else
            const viscosity& viscosity,
            const word& type = typeName
#endif
        );

    //- Destructor
    virtual ~tbnnNonlinearKE() = default;

    // Member Functions

        virtual bool read();

        tmp<volScalarField> DkEff() const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("DkEff", nut_/sigmak_ + nu())
            );
#else
            return volScalarField::New
            (
                "DkEff",
                nut_/sigmak_ + nu()
            );
#endif
        }

        tmp<volScalarField> DepsilonEff() const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("DepsilonEff", nut_/sigmaEps_ + nu())
            );
#else
            return volScalarField::New
            (
                "DepsilonEff",
                nut_/sigmaEps_ + nu()
            );
#endif
        }

        virtual tmp<volScalarField> k() const
        {
            return k_;
        }

        virtual tmp<volScalarField> epsilon() const
        {
            return epsilon_;
        }

        virtual tmp<volScalarField> omega() const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("omega", epsilon_/(Cmu_*k_))
            );
#else
            return volScalarField::New
            (
                "omega",
                epsilon_/(Cmu_*k_)
            );
#endif
        }

        virtual void correct();
};

} // End namespace RASModels
} // End namespace incompressible
} // End namespace Foam

#endif
