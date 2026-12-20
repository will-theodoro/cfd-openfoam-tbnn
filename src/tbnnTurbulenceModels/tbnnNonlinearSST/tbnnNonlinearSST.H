/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Coupled TBNN Nonlinear k-omega SST RASModel
  Supports both OpenFOAM ESI (v2406..v2606+) and OpenFOAM Foundation (v11+).
  Implements Menter (2003) k-omega SST transport coupled with Wu, Xiao &
  Paterson (2018) implicit/explicit Reynolds-stress anisotropy decomposition
  and smooth iteration ramping for 3D full-coupled-RANS convergence.
\*---------------------------------------------------------------------------*/

#ifndef tbnnNonlinearSST_H
#define tbnnNonlinearSST_H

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

class tbnnNonlinearSST
:
    public nonlinearEddyViscosity<incompressible::RASModel>
{
protected:

    // Protected data

        // Menter (2003) k-omega SST model coefficients
        dimensionedScalar alphaK1_;
        dimensionedScalar alphaK2_;
        dimensionedScalar alphaOmega1_;
        dimensionedScalar alphaOmega2_;
        dimensionedScalar gamma1_;
        dimensionedScalar gamma2_;
        dimensionedScalar beta1_;
        dimensionedScalar beta2_;
        dimensionedScalar betaStar_;
        dimensionedScalar a1_;
        dimensionedScalar b1_;
        dimensionedScalar c1_;
        Switch F3_;

        // TBNN coupling controls (Wu et al. 2018/2019 implicit/explicit split)
        fileName weightsFile_;
        word couplingMode_;
        dimensionedScalar tbnnBlend_;
        dimensionedScalar stressRelax_;
        Switch injectRk_;
        dimensionedScalar rkBlend_;
        label startIter_;
        label rampIters_;
        dimensionedScalar cMuMin_;
        dimensionedScalar cMuMax_;
        Switch enforceRealizability_;
        Switch clipNegativeProduction_;

        // Inference engine (C++17 JSON ABI v1.1 / optional Rust C-ABI / LibTorch)
        tbnn::TbnnEngine engine_;

        // Wall distance field
        const volScalarField& y_;

        // Internal iteration counter for smooth TBNN ramp
        label iterCount_;

        // Turbulence & diagnostic fields
        volScalarField k_;
        volScalarField omega_;
        volSymmTensorField bTBNN_;
        volScalarField sigmaTBNN_;
        volScalarField sigmaEpiTBNN_;
        volScalarField sigmaAleaTBNN_;
        volScalarField rkDimless_;
        volScalarField rkTBNN_;

    // Protected Member Functions

        fileName resolveWeightsPath(const fileName& path) const;

        tmp<volScalarField> F1(const volScalarField& CDkOmega) const;
        tmp<volScalarField> F2() const;
        tmp<volScalarField> F3() const;
        tmp<volScalarField> F23() const;

        tmp<volScalarField> blend
        (
            const volScalarField& F1,
            const dimensionedScalar& psi1,
            const dimensionedScalar& psi2
        ) const
        {
            return F1*(psi1 - psi2) + psi2;
        }

        tmp<volScalarField::Internal> blend
        (
            const volScalarField::Internal& F1,
            const dimensionedScalar& psi1,
            const dimensionedScalar& psi2
        ) const
        {
            return F1*(psi1 - psi2) + psi2;
        }

        tmp<volScalarField> alphaK(const volScalarField& F1) const
        {
            return blend(F1, alphaK1_, alphaK2_);
        }

        tmp<volScalarField> alphaOmega(const volScalarField& F1) const
        {
            return blend(F1, alphaOmega1_, alphaOmega2_);
        }

        tmp<volScalarField::Internal> beta
        (
            const volScalarField::Internal& F1
        ) const
        {
            return blend(F1, beta1_, beta2_);
        }

        tmp<volScalarField::Internal> gamma
        (
            const volScalarField::Internal& F1
        ) const
        {
            return blend(F1, gamma1_, gamma2_);
        }

        double effectiveBlend() const;

        virtual void correctNut();
        virtual void correctNonlinearStress(const volTensorField& gradU);

public:

    //- Runtime type information
    TypeName("tbnnNonlinearSST");

    // Constructors

        tbnnNonlinearSST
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
    virtual ~tbnnNonlinearSST() = default;

    // Member Functions

        virtual bool read();

        tmp<volScalarField> DkEff(const volScalarField& F1) const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("DkEff", alphaK(F1)*nut_ + nu())
            );
#else
            return volScalarField::New
            (
                "DkEff",
                alphaK(F1)*nut_ + nu()
            );
#endif
        }

        tmp<volScalarField> DomegaEff(const volScalarField& F1) const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("DomegaEff", alphaOmega(F1)*nut_ + nu())
            );
#else
            return volScalarField::New
            (
                "DomegaEff",
                alphaOmega(F1)*nut_ + nu()
            );
#endif
        }

        virtual tmp<volScalarField> k() const
        {
            return k_;
        }

        virtual tmp<volScalarField> omega() const
        {
            return omega_;
        }

        virtual tmp<volScalarField> epsilon() const
        {
#if TBNN_FOAM_ESI
            return tmp<volScalarField>
            (
                new volScalarField("epsilon", betaStar_*k_*omega_)
            );
#else
            return volScalarField::New
            (
                "epsilon",
                betaStar_*k_*omega_
            );
#endif
        }

        virtual void correct();
};

} // End namespace RASModels
} // End namespace incompressible
} // End namespace Foam

#endif
