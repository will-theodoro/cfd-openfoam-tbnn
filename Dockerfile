FROM openfoam/openfoam11-paraview510:latest

ARG USE_RUST_KERNELS=0
ARG CFD_KERNELS_RS_VERSION=latest
ARG CFD_KERNELS_RS_SHA256=""

USER root
WORKDIR /opt/cfd-openfoam-tbnn

COPY . /opt/cfd-openfoam-tbnn

RUN chmod +x Allwmake Allwclean cases/squareDuct_Re2000/Allrun cases/squareDuct_Re2000/Allclean && \
    /bin/bash -lc "set +e; source /opt/openfoam11/etc/bashrc; set -eo pipefail; \
    USE_RUST_KERNELS=${USE_RUST_KERNELS} \
    CFD_KERNELS_RS_VERSION=${CFD_KERNELS_RS_VERSION} \
    CFD_KERNELS_RS_SHA256=${CFD_KERNELS_RS_SHA256} \
    ./Allwmake"

CMD ["/bin/bash", "-lc", "set +e; source /opt/openfoam11/etc/bashrc; exec bash"]
