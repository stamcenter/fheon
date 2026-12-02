# Changelog

All notable changes to FHEON are listed here. FHEON follows [semantic versioning](https://semver.org).

## [1.0.0]

First stable release. The class and header names changed from 0.1: see "Upgrading from 0.1" below.

### Added
- FHEON is an installable library: `cmake --install` installs `libfheon`, its headers and a CMake package, used with
  `find_package(FHEON)` and `target_link_libraries(<target> PRIVATE FHEON::fheon)`; an `uninstall` target removes it.
- `#include <fheon.h>`: all of FHEON in one include, and `fheon/version.h` (`fheon::version()`, `FHEON_VERSION`).
- `examples/CMakeLists.txt`: every example built against the installed library, a template for new projects.
- Batch pipelines (`LeNet5Pipeline`, `ResNet20Pipeline`, `ResNet34Pipeline`, `VGG11Pipeline`, `VGG16Pipeline`) that
  evaluate any number of images in groups.
- `--root` and the `FHEON_ROOT` environment variable: the examples find `weights/`, `datasets/` and `runtime/` from
  any working folder.
- `scripts/download_datasets.sh` downloads CIFAR-10, CIFAR-100 and MNIST (the datasets are no longer in git).
- `-DFHEON_BUILD_EXAMPLES=OFF` builds and installs the library without the examples (they are built by default);
  `-DBUILD_SHARED_LIBS`, and the HEORG24 security levels and HYBRID_TERNARY secrets of OpenFHE
  releases after 1.6.1, used when available.

### Changed
- New layout: `include/fheon/{core,inference,training,utils}`, `src/`, `examples/{single,batch,training}`.
- Everything is in the `fheon` namespace, and the classes dropped their `FHEON` prefix (see below).
- One multithreaded `StandardBatchController` replaces the two batch controllers; `setWorkerThreads(n)` or
  `--threads n` caps its worker threads (`1`: sequential).
- The ReLU approximations use fixed scales per layer (`examples/ReluScales.h`).
- The encrypted fine-tuning example is `examples/training/ResNet20FineTune.cpp`, with
  `ValidateTrainingPrimitives.cpp` checking the training primitives against plaintext.
- Requires OpenFHE v1.6.1 and CMake 3.25.2. The Dockerfile builds OpenFHE v1.6.1 and FHEON in one image.

### Removed
- `images/`: the datasets are downloaded by `scripts/download_datasets.sh`.
- The `JoinedKeys` and fixed-size batch programs of `HEBatchModels/` (replaced by the batch pipelines).

### Upgrading from 0.1

| 0.1 | 1.0 |
| :--- | :--- |
| `#include "FHEONHEController.h"` (and the other headers) | `#include <fheon.h>`, or `#include "fheon/core/HEController.h"` |
| `FHEONHEController` | `fheon::HEController` |
| `FHEONANNController` | `fheon::ANNController` |
| `FHEONANNStandardController` | `fheon::StandardController` |
| `FHEONANNDiagonalController`, `ANNDiagonalController` | `fheon::DiagonalController` |
| `FHEONANNBatchController`, `FHEONANNStandardBatchController` | `fheon::StandardBatchController` |
| `FHEONTrain<...>Controller` | `fheon::Train<...>Controller` |
| `HESingleModels/`, `HEDiagonalSingleModels/`, `HEBatchModels/`, `HETrainingModels/` | `examples/single/standard`, `examples/single/diagonal`, `examples/batch/standard`, `examples/training` |

## [0.1.0]

Initial public version.
