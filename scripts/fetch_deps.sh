#!/bin/bash
# Downloads the third-party code into third_party/ (not part of this repository):
#   cccl        NVIDIA CCCL v3.5.0 (CUB 3.5.0), the version used in the paper    Apache-2.0 with LLVM exception
#   koopman     in-place partition of Koopman et al., Euro-Par 2025 artifact      CC-BY-4.0  (Zenodo 15576891)
#   cudaBitonic cubit, in-place bitonic sort by I. Wald                          Apache-2.0
set -e
cd "$(dirname "$0")/../third_party"
[ -d cccl ] || git clone --depth 1 --branch v3.5.0 https://github.com/NVIDIA/cccl.git cccl
if [ ! -f koopman/partition.h ]; then
    curl -fL -o koopman.zip https://zenodo.org/api/records/15576891/files/artifact-in-place-partition.zip/content
    echo "6165ade309fa6c36bee73321cd30d17d  koopman.zip" | md5sum -c - || {
        echo "koopman.zip: checksum differs"; exit 1
    }
    mkdir -p koopman
    unzip -q -j -o koopman.zip 'artifact-in-place-partition/src/*.h' -d koopman
    rm koopman.zip
fi
if [ ! -d cudaBitonic ]; then
    git clone https://github.com/ingowald/cudaBitonic.git cudaBitonic
    git -C cudaBitonic checkout -q 2e94b1d80719c5023a3d1d18acb3cd445a88019f
fi
echo "third_party ready: $(ls)"
