#!/bin/bash
# The H100 (80 GB) experiments of the paper, and three additional ones.  Usage: scripts/run_h100.sh [section ...]
# Sections: sort dists types ablation planned apps slack pool extra   (default: all).  About two hours; the two-GPU sort
# in "extra" needs two GPUs.
# Builds its own tuned programs: build/h100 (24 keys per thread, 64 KB chunks), build/h100_32 (32 keys per thread, for
# 256 KB chunks)
# build/h100_19 (19 per thread for 64/32 pairs) and build/h100_44 (the RTX 4090 tile size, for the breakdown).
cd "$(dirname "$0")/.."
G=${G:-h100}
unset SPARE
source scripts/common.sh
sysinfo
ALL="sort dists types ablation planned apps slack pool extra"
SECTIONS="$*"
for s in $SECTIONS; do
    [[ " $ALL " == *" $s "* ]] || {
        echo "unknown section: $s (sections: $ALL)"
        exit 1
    }
done
want() { [ -z "$SECTIONS" ] || [[ " $SECTIONS " == *" $1 "* ]]; }
[ -n "$DRY" ] || [ -x build/h100/test ] || ARCH=90 DEFS= TUNE=h100 OUT=build/h100 scripts/build.sh
[ -n "$DRY" ] || [ -x build/h100_32/test ] || ARCH=90 TUNE= DEFS="-DIPT4=32" OUT=build/h100_32 scripts/build.sh test ablate
[ -n "$DRY" ] || [ -x build/h100_44/ablate ] || ARCH=90 TUNE= DEFS= OUT=build/h100_44 scripts/build.sh ablate ablate_prof ablate_nofence
[ -n "$DRY" ] || [ -x build/h100_19/test ] || ARCH=90 TUNE= DEFS="-DIPT8=19" OUT=build/h100_19 scripts/build.sh test
H=build/h100
H32=build/h100_32
H19=build/h100_19
H44=build/h100_44
N=1000000000
export RAW=2047
# Section 5.3: uniform 32-bit keys up to 78 GB; S14 = 64 KB chunks, S16 = 256 KB chunks; CUB while it fits
if want sort; then
    for n in $N 2000000000 2147483648 4000000000 8000000000 10000000000 14000000000 18000000000 19500000000; do for w in ip ipraw; do
        r S14 sort.txt $H/test $w $n 0 0 511 5 14
        r S16 sort.txt $H32/test $w $n 0 0 511 5 16
    done; done
    for n in $N 2000000000 4000000000 8000000000; do r CUB sort.txt $H/test cubdb $n 0 0 511 5; done
    for p in 256 512 1024; do
        for m in 200 400; do
            r MSD sort.txt $H/msd 19500000000 0 $m $p
        done
    done
    for m in 200 400 700; do r KP sort.txt $H/kpart 19500000000 0 $m; done
fi
# other key distributions at 1e9 and 78 GB
if want dists; then for d in 1 2 3 4 5 6 7; do
    for w in ip ipraw; do r D dists.txt $H/test $w $N $d 0 511 5 14; done
    r B dists.txt $H/test ip 19500000000 $d 0 511 5 14
    for p in 256 512; do r B dists.txt $H/msd 19500000000 $d 400 $p; done
    r B dists.txt $H/kpart 19500000000 $d 700
done; fi
# key and value types (kind 1..3) against CUB
if want types; then
    for k in 1 2; do
        for w in ip ipraw cubdb; do
            r K types.txt $H/test $w 500000000 0 $k 511 7
        done
    done
    for w in ip ipraw cubdb; do r K types.txt $H19/test $w 500000000 0 3 511 7; done
fi
# cost of each part of a pass (keys and pairs), fences separated, one fence fewer; with the 4090 tiles (44 keys per
# thread), 32 and 24
if want ablation; then
    for d in 0 2; do
        r ABL44 ablation.txt $H44/ablate $d
        r ABL44N ablation.txt $H44/ablate_nofence $d
        r ABL32 ablation.txt $H32/ablate $d
    done
    r PROF44 ablation.txt $H44/ablate_prof 0
    for d in 0 2; do
        for p in ablate ablate_nofence ablate_onefence; do
            r ABL ablation.txt $H/$p $d
        done
    done
    r PROF ablation.txt $H/ablate_prof 0
    for p in ablate_kv ablate_kv_nofence ablate_kv_onefence; do r AKV ablation.txt $H/$p 0 29; done
    r PKV ablation.txt $H/ablate_kv_prof 0 29
    # fence.sc (default) against fence.acq_rel
    for w in ip ipraw; do
        r FSC ablation.txt $H/test $w $N 0 0 511 7
        r FAR ablation.txt $H/test_acqrel $w $N 0 0 511 7
    done
fi
# Refill-P
if want planned; then
    for n in $N 2147483648 4000000000 8000000000 19500000000; do
        r PLAN planned.txt $H/ptest $n 0
    done
fi
# group-by and join
if want apps; then
    for g in 1000 100000 10000000 250000000; do
        for w in ipp cub; do r GB apps.txt $H/groupby $w $N $g 0; done
        for w in refill cub; do r GBP apps.txt $H/gbpart $w $N $g; done
    done
    for q in "500000000 500000000" "2000000000 2000000000" "4200000000 4200000000" "8000000000 400000000"; do
        r J apps.txt $H/join refillpart $q
    done
    for q in "500000000 500000000" "2000000000 2000000000"; do r J apps.txt $H/join cubpart $q; done
fi
# spare chunks with up to 1024 blocks, stress sorts at exactly the predicted need, random sorts
if want slack; then
    TMO=3600 r SLACK slack.txt $H/slack
    TMO=3600 r SCAT slack.txt $H/slack_scat scat 2 16 64 128 256 512
    # 4 x 420 = 1680 stress sorts
    for i in 1 2 3 4; do
        TMO=3600 r STRESS$i slack.txt $H/slack stress 10
    done
    # 420 stress sorts with one fence fewer
    TMO=3600 r STRESS1F slack.txt $H/slack_onefence stress 10
    # 80 + 60 = 140 random sorts
    RANDOM=5
    for i in $(seq 1 40); do
        n=$(((RANDOM * 32768 + RANDOM) % 400000000 + 1))
        d=$((RANDOM % 8))
        r RND random.txt $H/test ip $n $d 0 511 2
        r RND random.txt $H/test ip $n $d 1 511 2
    done
    RANDOM=11
    for i in $(seq 1 60); do
        n=$(((RANDOM * 32768 + RANDOM) % 400000000 + 1))
        r RND random.txt $H/test ip $n $((RANDOM % 8)) $((RANDOM % 4)) 511 2
    done
fi
# Section 5.3: one pool per block on the H100
if want pool; then
    export SPARE=300
    for m in 128 256 512; do
        for kb in 1 2; do r POOL pool.txt $H/pool2 1073741824 $kb $m; done
        for d in 0 2 7; do
            for s in 0 8 16 24; do
                r POOL3 pool.txt $H/pool3 1073741824 1 $m $d $s
            done
        done
    done
    unset SPARE
fi
# additional experiments: report-only watchdog, VMM mapping of the 2.1% room, two-GPU split sort
if want extra; then
    for w in ip ipraw; do
        r WD extra.txt $H/test_watchdog $w $N 0 0 511 7
        r WD extra.txt $H/test $w $N 0 0 511 7
    done
    for x in 78000000000 23600000000; do r VMM extra.txt $H/vmm $x 0.021; done
    if [ -n "$DRY" ] || [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then
        for n in 11000000000 15000000000 19500000000; do
            r TWO extra.txt $H/twogpu $n 5 0 1
            r ONE extra.txt $H32/test ip $n 0 0 511 5 16
        done
        [ -n "$DRY" ] || nvidia-smi topo -m >>results/$G/system.txt 2>&1
    else echo "one GPU only: twogpu skipped"; fi
fi
[ -n "$DRY" ] || echo "finished; wrong results: $(cat results/$G/*.txt 2>/dev/null | grep -E 'FAIL|WRONG|differs' | grep -vc 'FAIL flag')   (pool2/pool3 'FAIL flag' = a pool ran out of slices, not counted)"
