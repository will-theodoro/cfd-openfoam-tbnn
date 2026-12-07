FROM openfoam/openfoam11-paraview510:latest

USER root
WORKDIR /opt/cfd-openfoam-tbnn

COPY . /opt/cfd-openfoam-tbnn

RUN chmod +x Allwmake Allwclean cases/squareDuct_Re2000/Allrun cases/squareDuct_Re2000/Allclean && \
    /bin/bash -lc "set +e; source /opt/openfoam11/etc/bashrc; set -eo pipefail; ./Allwmake"

CMD ["/bin/bash", "-lc", "source /opt/openfoam11/etc/bashrc && exec bash"]
