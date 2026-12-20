/*---------------------------------------------------------------------------*\
  cfd-openfoam-tbnn: Dual OpenFOAM Compatibility Layer
  Supports both:
    - OpenFOAM Foundation v11 (#ifndef OPENFOAM): CI / Docker
    - OpenFOAM ESI / OpenCFD v2406..v2606+ (#ifdef OPENFOAM): local WSL2
\*---------------------------------------------------------------------------*/

#ifndef tbnnCompat_H
#define tbnnCompat_H

#ifdef OPENFOAM
    // OpenCFD / ESI OpenFOAM (e.g., v2406, v2412, v2506, v2606)
    #define TBNN_FOAM_ESI 1
    #define TBNN_TIME_NAME(rt) ((rt).timeName())
    #define TBNN_GROUP_NAME(name, group) IOobject::groupName((name), (group))
    #define TBNN_HEADER_OK(ioObj, Type) ((ioObj).template typeHeaderOk<Type>(true))
#else
    // OpenFOAM Foundation (v11+)
    #define TBNN_FOAM_ESI 0
    #define TBNN_TIME_NAME(rt) ((rt).name())
    #define TBNN_GROUP_NAME(name, group) (this->groupName((name)))
    #define TBNN_HEADER_OK(ioObj, Type) ((ioObj).headerOk())
#endif

#endif
