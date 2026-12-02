# FHEON - Configurable Framework for Building Encrypted Neural Networks

FHEON is a C++ framework for building **privacy-preserving neural networks** with **homomorphic encryption (HE)**.
It evaluates convolutional neural networks directly on encrypted data, so the data owner's inputs, the intermediate values and the predictions stay encrypted for the whole inference.

FHEON is built on the **CKKS** scheme of the [OpenFHE](https://github.com/openfheorg/openfhe-development) library and gives researchers and developers ready-made encrypted layers to assemble their own networks, without writing the FHE boilerplate (packing, rotations, levels and bootstrapping) themselves.

### Key Features

- **Encrypted CNN layers**: convolution (strided, padded, 1x1 shortcuts), average and global average pooling, fully connected layers and polynomial ReLU, in several variants trading rotation keys, levels and memory.
- **Configurable**: every layer takes the usual parameters (input / output channels, kernel size, stride, padding).
- **Single-input and batch inference**: low-latency evaluation of one input, and high-throughput, multithreaded evaluation of batches of inputs packed in the same ciphertexts.
- **Encrypted training primitives**: forward and backward passes for fine-tuning on encrypted data.
- **Installable library**: `find_package(FHEON)` and `#include <fheon.h>` in your own CMake project.
- **Complete examples**: MLP, LeNet-5, ResNet-20, ResNet-34, VGG-11 and VGG-16 on MNIST, CIFAR-10 and CIFAR-100, with
  their trained weights.

## Documentation

The full documentation of FHEON is at [fheon.pqcsecure.org](https://fheon.pqcsecure.org).

---

## Requirements

* Linux (developed and tested on Ubuntu), CMake 3.25.2 or newer, and a C++17 compiler (GCC or Clang).
* [OpenFHE](https://github.com/openfheorg/openfhe-development) **v1.6.1**, built in `Release` with OpenMP (`WITH_OPENMP=ON`, its default). Building OpenFHE with `WITH_NATIVEOPT=ON` on the machine that runs FHEON makes the
  programs noticeably faster.
* About 1 GB of disk space for the datasets, and enough memory for the networks you run: a few GB for the MLP and LeNet-5, considerably more for the ResNet and VGG networks and for the batch programs.

```bash
git clone --branch v1.6.1 https://github.com/openfheorg/openfhe-development.git
cmake -S openfhe-development -B openfhe-development/build -DCMAKE_BUILD_TYPE=Release
cmake --build openfhe-development/build --parallel
sudo cmake --install openfhe-development/build
```

---

## Quick Start

```bash
git clone https://github.com/stamcenter/fheon.git
cd fheon
scripts/download_datasets.sh                 # CIFAR-10, CIFAR-100 and MNIST into datasets/
cmake -S . -B build
cmake --build build --parallel
./build/LeNet5 --test-size 10
```

The first run of a program generates its CKKS context and keys (in `runtime/keys/`); `--load-context true` reuses them.
To use FHEON from your own code, install the library with `sudo cmake --install build` (see [Installing](#installing)).

---

## Building FHEON

The build compiles the FHEON library (`libfheon`) first, then the examples that `MODE` selects, linked against it.
`-DFHEON_BUILD_EXAMPLES=OFF` builds the library only.

| `-DMODE=` | Builds |
| :--- | :--- |
| `ALL` (default), `LIBRARY` | The library and every example. |
| `STANDARD_SINGLE_INPUT` | `examples/single/standard`: one input at a time, `StandardController`. |
| `DIAGONAL_SINGLE_INPUT` | `examples/single/diagonal`: one input at a time, `DiagonalController` (diagonal convolutions, fewer levels). |
| `SINGLE_INPUTS` | Both single-input folders. |
| `STANDARD_BATCH_INPUTS` | `examples/batch/standard`: batches of inputs, multithreaded `StandardBatchController`. |
| `TRAINING` | `examples/training`: encrypted fine-tuning of ResNet-20 and the check of the training primitives. |

Other options:

| Option | Description | Default |
| :--- | :--- | :--- |
| `-DFHEON_BUILD_EXAMPLES=` | Build the examples (`OFF`: the library only). | `ON` |
| `-DMODEL=` | Only the examples of one network: `BasicMLP`, `LeNet5`, `ResNet20`, `ResNet34`, `VGG11`, `VGG16`. | `ALL` |
| `-DTEST_SIZE=` | Default number of test images of the single-input examples. | `10` |
| `-DSECURITY_LEVEL=` | `PERFORMANCE`, `128`, `192` or `256` (see [Security](#security)). | `PERFORMANCE` |
| `-DOPENFHE_PREFIX=` | Install prefix of OpenFHE, when it is not in a standard location. | |
| `-DBUILD_SHARED_LIBS=` | Build `libfheon` as a shared library. | `OFF` |
| `-DFHEON_NATIVE=` | Compile FHEON with `-march=native`. | `OFF` |
| `-DFHEON_LTO=` | Link-time optimization. | `OFF` |
| `-DFHEON_WERROR=` | Treat compiler warnings as errors. | `OFF` |

```bash
cmake -S . -B build -DMODE=DIAGONAL_SINGLE_INPUT -DMODEL=ResNet20
cmake --build build --parallel
./build/ResNet20Diagonal --test-size 5
```

### Installing

After any build, install the library (headers, `libfheon` and the CMake package files) with:

```bash
sudo cmake --install build                    # under /usr/local by default
```

Only the library is installed, never the examples. To install elsewhere, configure with
`-DCMAKE_INSTALL_PREFIX=<prefix>` (then `cmake --install build` needs no `sudo` if you own `<prefix>`).
`sudo cmake --build build --target uninstall` removes the installed files. See
[Using FHEON in Your Project](#using-fheon-in-your-project) to build against the installed library.

---

## Security

`SECURITY_LEVEL` is compiled into the library and sets the CKKS parameters of every network:

* `PERFORMANCE` (default) uses the parameters FHEON was tuned with: the ring dimension chosen for each network and a
  sparse ternary secret. **These parameters do not meet a standard security level** (`HEStd_NotSet`); use them for
  experiments and performance studies only.
* `128`, `192` and `256` follow the homomorphic encryption security standard: OpenFHE chooses the smallest ring
  dimension that gives the requested security for each network's modulus chain. Expect larger keys, more memory and
  longer run times than with `PERFORMANCE`.

```bash
cmake -S . -B build-128 -DSECURITY_LEVEL=128
cmake --build build-128 --parallel
```

Each security level needs its own build folder.

---

## Using FHEON in Your Project

Install the library (system-wide, under `/usr/local`, by default):

```bash
cmake -S . -B build-lib -DFHEON_BUILD_EXAMPLES=OFF
cmake --build build-lib --parallel
sudo cmake --install build-lib
```

Only the library is installed, never the examples, so a build with the examples on installs the same files.
Use `-DCMAKE_INSTALL_PREFIX=<prefix>` to install elsewhere, and then give the same prefix to your project with
`-DCMAKE_PREFIX_PATH=<prefix>`. `sudo cmake --build build-lib --target uninstall` removes the installed files.

In your project's `CMakeLists.txt`:

```cmake
find_package(FHEON 1.0 REQUIRED)
add_executable(my_network main.cpp)
target_link_libraries(my_network PRIVATE FHEON::fheon)
```

and in your sources:

```cpp
#include <fheon.h>   // or only the headers you need, e.g. "fheon/inference/StandardController.h"

int main() {
    std::cout << "FHEON " << fheon::version() << std::endl;
    // build the CKKS context with fheon::HEController, then evaluate your layers with
    // fheon::StandardController, fheon::DiagonalController or fheon::StandardBatchController
}
```

`FHEON::fheon` brings the FHEON headers and the OpenFHE that FHEON was built with (include directories, compile flags,
libraries). `examples/CMakeLists.txt` is a complete project of this kind: it builds every example against the
installed library.

```bash
cmake -S examples -B build-examples [-DMODEL=LeNet5]
cmake --build build-examples --parallel
```

Programs built against the installed library find `weights/`, `datasets/` and `runtime/` under the FHEON source folder
it was installed from; `--root <path>` or the `FHEON_ROOT` environment variable point them elsewhere.

---

## Examples

| Folder | Programs |
| :--- | :--- |
| `examples/single/standard` | `BasicMLP`, `LeNet5`, `ResNet20Basic`, `ResNet20DataPreprocessed`, `ResNet20MultiChannels`, `ResNet20MultiChannelsAndSlots`, `ResNet20Optimized`, `ResNet34`, `ResNet34Optimized`, `VGG11`, `VGG11Optimized`, `VGG16`, `VGG16Optimized` |
| `examples/single/diagonal` | `MLPDiagonal`, `LeNet5Diagonal`, `LeNet5KeyOptimizedDiagonal`, `ResNet20Diagonal`, `ResNet20OptimizedDiagonal`, `ResNet34Diagonal`, `VGG11Diagonal`, `VGG16Diagonal` |
| `examples/batch/standard` | `LeNet5N16` (one batch of 16 images), `LeNet5Pipeline`, `ResNet20Pipeline`, `ResNet34Pipeline`, `VGG11Pipeline`, `VGG16Pipeline` (any number of images) |
| `examples/training` | `ResNet20FineTune`, `ValidateTrainingPrimitives` |

The networks run on MNIST (MLP, LeNet-5), CIFAR-10 (ResNet-20, VGG-11, VGG-16) and CIFAR-100 (ResNet-34). Their
trained weights are in `weights/`; `python/` holds the PyTorch models they were trained with and the script that
exports the weights. `ResNet20FineTune` reads CIFAR-10 samples written by `python/training/cifar10samplying.py`.

### Runtime arguments

Every example accepts:

| Option | Description | Default |
| :--- | :--- | :--- |
| `--test-size <n>` | Number of inputs to evaluate. | Example specific |
| `--index-value <n>` | Index of the first test input. | `0` |
| `--threads <n>` | Worker threads of the batch and training programs (`0`: all); fewer threads use less memory. | All |
| `--verbose <n>` | `0` minimal output, `1` or `2` with the timing of every layer. | `2` |
| `--load-context [true\|false]` | Reuse the context and keys saved in `--keys-folder`. | `false` |
| `--keys-folder <path>` | Folder of the serialized context and keys. | `<root>/runtime/keys/` |
| `--weights-folder <path>` | Folder of the network weights. | `<root>/weights/<model>/` |
| `--root <path>` | Folder that `weights/`, `datasets/` and `runtime/` are found under (also `FHEON_ROOT`). | The FHEON source folder |
| `--images-path <path>` | Dataset file to read. | Example specific |
| `--cifar10-path`, `--cifar100-path`, `--mnist-path` | Dataset files. | Under `<root>/datasets/` |
| `--prediction-file <path>` | File the predictions are written to. | `<root>/runtime/results/<model>/` |
| `--peak-memory [true\|false]` | Report the peak memory of the run. | `true` |

---

## Repository Layout

```
include/fheon.h         all of FHEON in one include
include/fheon/          public headers
  core/                 HEController: CKKS context, keys, encryption, bootstrapping
  inference/            StandardController, DiagonalController, StandardBatchController (and their base ANNController)
  training/             encrypted training: forward, backward and support controllers
  utils/                data loading, images, runtime arguments, helpers
src/                    library sources (same layout as include/fheon)
examples/               example networks (built in-tree, or against the installed library with examples/CMakeLists.txt)
weights/                trained weights of the example networks (CSV)
python/                 PyTorch models of the examples and the weight export
scripts/                download_datasets.sh
docker/                 Dockerfile: OpenFHE and FHEON in one image
templates/              CMake templates: package config, uninstall script, version header
datasets/               downloaded datasets (not in git)
runtime/                keys and results written by the examples (not in git)
```

### Docker

```bash
docker build -f docker/Dockerfile -t fheon .
docker run --rm -it fheon
./build/LeNet5 --test-size 10
```

---

## Citation

If you use FHEON in your work, please cite:

```bibtex
@misc{njungle2025fheonconfigurableframeworkdeveloping,
      title={FHEON: A Configurable Framework for Developing Privacy-Preserving Neural Networks Using Homomorphic Encryption},
      author={Nges Brian Njungle and Eric Jahns and Michel A. Kinsy},
      year={2025},
      eprint={2510.03996},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2510.03996},
}
```

For the batch (high-throughput) inference and the encrypted training:

```bibtex
@misc{njungle2026deepencryptedtraininglowlatency,
      title={Towards Deep Encrypted Training: Low-Latency, Memory-Efficient, and High-Throughput Inference for Privacy-Preserving Neural Networks},
      author={Nges Brian Njungle and Eric Jahns and Michel A. Kinsy},
      year={2026},
      eprint={2604.16834},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2604.16834},
}
```

---

## License

FHEON is released under the MIT License (see [LICENSE](LICENSE)).

Developed at the Secure, Trusted and Assured Microelectronics (STAM) Center, Arizona State University.
