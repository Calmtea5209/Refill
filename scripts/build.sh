#!/bin/bash
# Builds every program into build/ (or $OUT).  Usage: scripts/build.sh [program ...]
#   ARCH   GPU architectures, default "89 90 120" (RTX 4090, H100, RTX 5090)
#   TUNE   h100 = tile sizes used for the H100 in the paper (24 keys per thread for keys, 16 for pairs); default = RTX
#   4090 sizes
#   DEFS   extra -D flags, e.g. "-DIPT4=32" (keys per thread for 32-bit keys; IPTP for pairs, IPT8 for 64-bit keys)
#   NVCC   compiler, default nvcc;  J  parallel jobs, default 8
# Run scripts/fetch_deps.sh first.
cd "$(dirname "$0")/.."
N=${NVCC:-nvcc}
OUT=${OUT:-build}
J=${J:-8}
mkdir -p $OUT
G=""
for a in ${ARCH:-89 90 120}; do G="$G -gencode arch=compute_$a,code=sm_$a"; done
T="$DEFS"
[ "$TUNE" = h100 ] && T="$T -DIPT4=24 -DIPTP=16"
I="-I include/refill"
if [ -d third_party/cccl ]; then
    I="$I -I third_party/cccl/cub -I third_party/cccl/thrust -I third_party/cccl/libcudacxx/include"
else
    echo "warning: third_party/cccl missing (run scripts/fetch_deps.sh); using the CCCL of the CUDA toolkit"
fi
F="-O3 -std=c++17 --extended-lambda -w $G $T $I"
ok=0
bad=""
want=" $* "
c() {
    local o=$1; shift
    [ "$want" = "  " ] || [[ "$want" == *" $o "* ]] || return 0
    if "$@" >$OUT/$o.log 2>&1; then
        rm -f $OUT/$o.log
        echo "ok   $o"
    else echo "FAIL $o   (see $OUT/$o.log)"; fi
}
n() {
    local o=$1; shift
    c $o $N $F "$@" -o $OUT/$o
}
job() {
    "$@" &
    while [ $(jobs -rp | wc -l) -ge $J ]; do wait -n; done
}
# Refill and its tests
job n test tests/test.cu
job n test_nofence -DNO_FENCE tests/test.cu
job n test_onefence -DONEFENCE tests/test.cu
job n test_watchdog -DWDFLAG tests/test.cu
job n test_acqrel -DFENCE_AR tests/test.cu
job n sort_keys examples/sort_keys.cu
job n ptest tests/ptest.cu
job n trace tests/trace.cu
job n slack tests/slack.cu
job n slack_scat -DDELAY=8000000 tests/slack.cu
job n slack_onefence -DONEFENCE tests/slack.cu
job n ablate tests/ablate.cu
job n ablate_prof -DPROFILE tests/ablate.cu
job n ablate_nofence -DNO_FENCE tests/ablate.cu
job n ablate_early -DREL_POS=2 tests/ablate.cu
job n ablate_onefence -DONEFENCE tests/ablate.cu
job n ablate_kv tests/ablate_kv.cu
job n ablate_kv_prof -DPROFILE tests/ablate_kv.cu
job n ablate_kv_nofence -DNO_FENCE tests/ablate_kv.cu
job n ablate_kv_onefence -DONEFENCE tests/ablate_kv.cu
# baselines
for b in msd bmerge evac bitonic pool pool2 pool3; do job n $b baselines/$b.cu; done
job n base -Xcompiler -fopenmp baselines/base.cu -lgomp
job n kpart -I third_party/koopman baselines/kpart.cu
job n kpart64 -I third_party/koopman baselines/kpart64.cu
job n cubitb -I third_party/cudaBitonic baselines/cubitb.cu
# applications
for a in join groupby gbpart hash; do job n $a apps/$a.cu; done
job n csr -Xcompiler -fopenmp apps/csr.cu -lgomp
job c parse g++ -O3 apps/parse.cpp -o $OUT/parse
# model checkers and tools
job c mc g++ -O2 -std=c++17 model/mc.cpp -o $OUT/mc
job c mc2 g++ -O2 -std=c++17 model/mc2.cpp -o $OUT/mc2
job n remap tools/remap.cpp -lcuda
# additional experiments
job n vmm extra/vmm.cu -lcuda
job n twogpu extra/twogpu.cu
wait
echo "built: $(ls $OUT | grep -vc '\.log$'), failed: $(ls $OUT | grep -c '\.log$')"
