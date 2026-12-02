#!/usr/bin/env bash
#
# Downloads the datasets of the FHEON examples into <FHEON>/datasets (or the folder given with --dest):
#
#   cifar10      datasets/cifar-10-batches-bin/   CIFAR-10, binary version (the C++ examples)
#   cifar10-py   datasets/cifar-10-batches-py/    CIFAR-10, Python version (python/: training, ReLU scales)
#   cifar100     datasets/cifar-100-binary/       CIFAR-100, binary version
#   mnist        datasets/MNIST/raw/              MNIST (LeNet-5, MLP)
#
# Usage: scripts/download_datasets.sh [--dest <folder>] [all | cifar10 cifar10-py cifar100 mnist ...]
# Without a dataset name, the datasets of the C++ examples are downloaded (cifar10, cifar100, mnist).
# A dataset whose folder already exists is skipped. Every archive is checked against its MD5 checksum.
#
# The encrypted fine-tuning example (ResNet20FineTune) reads datasets/exported_samples, which
# python/training/cifar10samplying.py writes from CIFAR-10 (needs PyTorch, see python/requirements.txt).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/datasets"
DATASETS=()

usage() {
    sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) DEST="$2"; shift 2 ;;
        -h|--help) usage 0 ;;
        all) DATASETS+=(cifar10 cifar10-py cifar100 mnist); shift ;;
        cifar10|cifar10-py|cifar100|mnist) DATASETS+=("$1"); shift ;;
        *) echo "Unknown argument: $1" >&2; usage 1 ;;
    esac
done
[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=(cifar10 cifar100 mnist)

if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fL --retry 3 --progress-bar -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q --show-progress -O "$2" "$1"; }
else
    echo "Neither curl nor wget is installed." >&2
    exit 1
fi

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi
}

# download <url> <file> <md5>: into DEST, checked
download() {
    local url="$1" file="${DEST}/$2" sum="$3"
    if [[ ! -f "${file}" ]] || [[ "$(md5_of "${file}")" != "${sum}" ]]; then
        echo "Downloading ${url}"
        fetch "${url}" "${file}.part"
        mv "${file}.part" "${file}"
    fi
    if [[ "$(md5_of "${file}")" != "${sum}" ]]; then
        echo "Checksum mismatch for ${file} (expected ${sum}): delete it and run the script again." >&2
        exit 1
    fi
}

mkdir -p "${DEST}"
CIFAR="https://www.cs.toronto.edu/~kriz"
MNIST="https://ossci-datasets.s3.amazonaws.com/mnist"

for dataset in "${DATASETS[@]}"; do
    case "${dataset}" in
        cifar10)
            if [[ -d "${DEST}/cifar-10-batches-bin" ]]; then echo "cifar-10-batches-bin: present"; continue; fi
            download "${CIFAR}/cifar-10-binary.tar.gz" cifar-10-binary.tar.gz c32a1d4ab5d03f1284b67883e8d87530
            tar -xzf "${DEST}/cifar-10-binary.tar.gz" -C "${DEST}" && rm "${DEST}/cifar-10-binary.tar.gz"
            ;;
        cifar10-py)
            if [[ -d "${DEST}/cifar-10-batches-py" ]]; then echo "cifar-10-batches-py: present"; continue; fi
            download "${CIFAR}/cifar-10-python.tar.gz" cifar-10-python.tar.gz c58f30108f718f92721af3b95e74349a
            tar -xzf "${DEST}/cifar-10-python.tar.gz" -C "${DEST}"
            ;;
        cifar100)
            if [[ -d "${DEST}/cifar-100-binary" ]]; then echo "cifar-100-binary: present"; continue; fi
            download "${CIFAR}/cifar-100-binary.tar.gz" cifar-100-binary.tar.gz 03b5dce01913d631647c71ecec9e9cb8
            tar -xzf "${DEST}/cifar-100-binary.tar.gz" -C "${DEST}" && rm "${DEST}/cifar-100-binary.tar.gz"
            ;;
        mnist)
            if [[ -f "${DEST}/MNIST/raw/t10k-images-idx3-ubyte" ]]; then echo "MNIST: present"; continue; fi
            mkdir -p "${DEST}/MNIST/raw"
            while read -r name sum; do
                download "${MNIST}/${name}.gz" "MNIST/raw/${name}.gz" "${sum}"
                gunzip -kf "${DEST}/MNIST/raw/${name}.gz"
            done <<'EOF'
train-images-idx3-ubyte f68b3c2dcbeaaa9fbdd348bbdeb94873
train-labels-idx1-ubyte d53e105ee54ea40749a09fcbcd1e9432
t10k-images-idx3-ubyte 9fb629c4189551a2d022fa330f9573f3
t10k-labels-idx1-ubyte ec29112dd5afa0611ce80d1b7f02629c
EOF
            ;;
    esac
    echo "${dataset}: done"
done
echo "Datasets in ${DEST}"
