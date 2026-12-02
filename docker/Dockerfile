# FHEON with OpenFHE, ready to run the examples.
#
#   docker build -f docker/Dockerfile -t fheon .            (from the repository root)
#   docker run --rm -it fheon
#   ./build/LeNet5 --test-size 10                           (inside the container, in /fheon)
#
# OpenFHE is built without -march=native so that the image runs on any x86-64 CPU; for the best performance on one
# machine, build OpenFHE and FHEON natively instead (README.md).

FROM ubuntu:24.04

ARG OPENFHE_VERSION=v1.6.1
ARG JOBS=4

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git libomp-dev ninja-build \
    && rm -rf /var/lib/apt/lists/*

# OpenFHE
RUN git clone --depth 1 --branch ${OPENFHE_VERSION} https://github.com/openfheorg/openfhe-development.git /tmp/openfhe \
    && cmake -S /tmp/openfhe -B /tmp/openfhe/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
             -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=ON \
    && cmake --build /tmp/openfhe/build --parallel ${JOBS} \
    && cmake --install /tmp/openfhe/build \
    && rm -rf /tmp/openfhe \
    && ldconfig

# FHEON: the library (installed system-wide) and the examples (in /fheon/build)
WORKDIR /fheon
COPY . /fheon
RUN rm -rf build \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --parallel ${JOBS} \
    && cmake --install build \
    && scripts/download_datasets.sh

CMD ["/bin/bash"]
