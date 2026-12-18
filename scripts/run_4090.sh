#!/bin/bash
# Every RTX 4090 experiment of the paper (24 GB card, 25.3 GB usable).  Usage: scripts/run_4090.sh [section ...]
# Sections: sort types dists ablation pareto pool throughput planned slack trace apps remap checker   (default: all).
# Several hours in all.
# Build first with scripts/build.sh.  Results go to results/4090/.  FRIENDSTER=path to the edge file for "apps" (see
# README).
cd "$(dirname "$0")/.."
G=${G:-4090}
unset RAW SPARE
source scripts/common.sh
sysinfo
ALL="sort types dists ablation pareto pool throughput planned slack trace apps remap checker"
SECTIONS="$*"
for s in $SECTIONS; do
    [[ " $ALL " == *" $s "* ]] || {
        echo "unknown section: $s (sections: $ALL)"
        exit 1
    }
done
want() { [ -z "$SECTIONS" ] || [[ " $SECTIONS " == *" $1 "* ]]; }
# Figure 5 uses 4, 8, 12, 16, 20 and 23.6 GB
BIG="2000000000 2800000000 3000000000 3500000000 4000000000 4500000000 5000000000 5500000000 5900000000"
# Figure 5 and Section 5.3 (throughput vs input size): Refill (ip), Refill-C (ipraw), CUB (cubdb, two buffers), uniform
# 32-bit keys
if want sort; then
    for n in 16777216 67108864 268435456 1000000000 1500000000 $BIG; do
        for w in ip ipraw; do
            r E1 sort.txt $B/test $w $n 0 0 511 5
        done
    done
    # 3.1e9 keys do not fit CUB
    for n in 16777216 67108864 268435456 1000000000 1500000000 2000000000 2800000000 2900000000 3000000000; do
        r E1 sort.txt $B/test cubdb $n 0 0 511 5
    done
fi
# Table 3 (key and value types): kind 0 = 32-bit keys, 1 = 32/32 pairs, 2 = 64-bit keys, 3 = 64/32 pairs
if want types; then
    for k in 0 1 2 3; do
        for w in ip ipraw cubdb; do
            r T2 types.txt $B/test $w 500000000 0 $k 511 15
        done
    done
    for k in 1 2; do
        for n in 250000000 1000000000; do
            for w in ip ipraw; do
                r T2n types.txt $B/test $w $n 0 $k 511 15
            done
        done
    done
    for n in 250000000 800000000; do
        for w in ip ipraw; do
            r T2n types.txt $B/test $w $n 0 3 511 15
        done
    done
fi
# Section 5.3, key distributions 1..7 (AND2, AND4, sorted, reversed, constant, ten values, Pareto): 1e9 keys, 23.6 GB,
# and the
# fallback of Refill-P at 2e9 keys (PD) against Refill on the same keys (PDREF)
if want dists; then
    for d in 1 2 3 4 5 6 7; do
        for w in ipraw cubdb; do r D dists.txt $B/test $w 1000000000 $d 0 511 5; done
        r BIG dists.txt $B/test ip 5900000000 $d 0 511 5
        r PD dists.txt $B/ptest 2000000000 $d
        r PDREF dists.txt $B/test ip 2000000000 $d 0 511 5
    done
    for d in 1 2 3 4 7; do
        for m in 100 200 400 800; do r BIG dists.txt $B/msd 5900000000 $d $m; done
        for m in 100 200 400 700; do
            r BIG dists.txt $B/kpart 5900000000 $d $m
            r BIG dists.txt $B/kpart 5900000000 $d $m pivot
        done
    done
fi
# Table 4 and Section 5.4 (cost of each part of a pass), fence ablation
if want ablation; then
    for d in 0 2 7; do r ABL ablation.txt $B/ablate $d; done
    r PROF ablation.txt $B/ablate_prof 0
    for d in 0 2; do
        r ABLN ablation.txt $B/ablate_nofence $d
        r ABLE ablation.txt $B/ablate_early $d
        r ABL1 ablation.txt $B/ablate_onefence $d
    done
fi
# Figure 4 and Section 5.2 (time vs extra memory, 2^31 keys): Refill tile/chunk settings, CUB, MSD, Koopman, CUB-Merge,
# CUB-Host, bitonic
# (Refill-P's line in Figure 4 comes from section "planned", PL3)
if want pareto; then
    N=2147483648
    for c in "14 28" "14 26" "14 24" "13 26" "13 24" "12 24" "15 28" "16 28"; do
        for w in ip ipraw; do
            r PAR pareto.txt $B/test $w $N 0 0 511 5 $c
        done
    done
    r PAR pareto.txt $B/ptest $N 0
    r PAR pareto.txt $B/test cubdb $N 0 0 511 5
    r PAR pareto.txt $B/test cub $N 0 0 511 5
    r PAR pareto.txt $B/bitonic 31
    # MSD: for each total budget (100 MB ... 6.4 GB) and block count, the side buffer that makes the total fit the
    # budget
    for a in "37 64" "21 128" "134 64" "118 128" "85 256" "19 512" "328 64" "312 128" "279 256" "213 512" "716 64" "699 128" "666 256" "600 512" \
        "1499 64" "1482 128" "1448 256" "1380 512" "3099 64" "3082 128" "3048 256" "2980 512" "6299 64" "6282 128" "6248 256" "6180 512" "100 256"
    do
        r MSD pareto.txt $B/msd $N 0 $a
    done
    for m in 80 177 371 758 1549 3149 6349; do
        r KP pareto.txt $B/kpart $N 0 $m
        r KP pareto.txt $B/kpart $N 0 $m pivot
    done
    for b in 60 100 150 200 400 800 1600 3200 6400 9200; do
        r BM pareto.txt $B/bmerge $N $b
        r EV pareto.txt $B/evac $N $b
    done
fi
# Section 5.2 (private pools, one pass of 2^30 keys): per-block pools with 1-16 KB slices, then skewed keys (dist 0, 2,
# 7; digit shift 0-24);
# Refill on the same keys for reference (ABLP)
if want pool; then
    export SPARE=300
    for kb in 1 2 4 16; do
        for p in 64 96 128 160 192 256; do
            r PL2 pool.txt $B/pool2 1073741824 $kb $p
        done
    done
    for p in 128 256; do
        for d in 0 2 7; do
            for s in 0 8 16 24; do
                r PL3 pool.txt $B/pool3 1073741824 1 $p $d $s
            done
        done
    done
    unset SPARE
    for d in 0 2 7; do r ABLP pool.txt $B/ablate $d; done
fi
# Figure 5 (baselines across sizes): MSD and Koopman settings, CUB-Merge at 750 MB, CUB-Host, CUB with a host buffer,
# bitonic and cubit
if want throughput; then
    for n in 1000000000 $BIG; do
        for m in 100 200 400; do
            for p in 256 512; do
                r MSD4 throughput.txt $B/msd $n 0 $m $p
            done
        done
        for m in 100 200 400 700; do
            r KP4 throughput.txt $B/kpart $n 0 $m
            r KP4 throughput.txt $B/kpart $n 0 $m pivot
        done
        r BM4 throughput.txt $B/bmerge $n 750
    done
    for n in 3000000000 3200000000 3500000000 4000000000 4500000000 5000000000 5500000000 5900000000; do
        r EV throughput.txt $B/evac $n
    done
    for n in 2800000000 3500000000 4500000000 5500000000 5900000000; do
        r HOST throughput.txt $B/base hostalt $n
    done
    for l in 28 30 32; do r BIT throughput.txt $B/bitonic $l; done
    for n in 67108864 268435456 536870912 1073741824; do r BIT throughput.txt $B/cubitb $n 0; done
fi
# Refill-P (planned placement, Sections 3.5 and 5.3; PL3 is its line in Figure 4)
if want planned; then
    for n in 1000000000 1500000000 2000000000 2147483648 2800000000 3000000000 3500000000 4000000000 4500000000 5000000000 5500000000 5700000000 5900000000; do
        r PLAN planned.txt $B/ptest $n 0
    done
    for x in 226 1752 4804 10907 23114 47529; do
        r PL3 planned.txt $B/ptest 2147483648 0 1100 $x
    done
    # dist 8: keys with four equal random bytes
    r PD8 planned.txt $B/ptest 2000000000 8
    r PD8 planned.txt $B/test ip 2000000000 8 0 511 5
fi
# Figure 6 and Section 5.5 (spare chunks needed vs concurrent blocks), stress and random sorts at exactly the predicted
# need
if want slack; then
    for p in 1 4 16 64 256; do r SL slack.txt $B/slack one 0 $p; done
    for d in 1 2 3 4 5 6; do r SL slack.txt $B/slack one $d 1; done
    TMO=3600 r SCAT slack.txt $B/slack_scat scat 2 16 64 128 256
    TMO=3600 r SCAT slack.txt $B/slack scat 16 64 256
    for i in 1 2 3; do r STRESS$i slack.txt $B/slack stress 10; done
    r STRESS1F slack.txt $B/slack_onefence stress 10 # 420 stress sorts with one fence fewer
    RANDOM=17
    for i in $(seq 1 60); do
        n=$(((RANDOM * 32768 + RANDOM) % 400000000 + 1))
        r RND random.txt $B/test ip $n $((RANDOM % 8)) $((RANDOM % 4)) 511 2
    done
fi
# Figure 1 (memory contents during one sort of 1 GB); the events go to results/4090/trace_256M.txt
if want trace; then
    if [ -n "$DRY" ]; then
        echo "TRACE | $B/trace 268435456 > results/$G/trace_256M.txt"
    else
        timeout ${TMO:-1800} $B/trace 268435456 >results/$G/trace_256M.txt && echo "trace: $(wc -l <results/$G/trace_256M.txt) events"
    fi
fi
# Figure 7 and Section 5.6: group-by, join, Friendster CSR
if want apps; then
    for g in 1000 100000 10000000 250000000; do
        for w in ipp cub; do r GB apps.txt $B/groupby $w 1000000000 $g 0; done
        r GBH apps.txt $B/hash agg 1000000000 $g
        for w in refill cub; do r GBP apps.txt $B/gbpart $w 1000000000 $g; done
    done
    for g in 1000 100000 10000000 725000000; do
        r GB apps.txt $B/groupby ipp 2900000000 $g 0
        r GBH apps.txt $B/hash agg 2900000000 $g
    done
    r GBP apps.txt $B/gbpart refill 2900000000 100000
    for q in "500000000 500000000" "900000000 900000000" "1400000000 1400000000" "2000000000 100000000"; do
        for w in refillpart cubpart; do r J apps.txt $B/join $w $q; done
        for lf in .6 .9; do r JH apps.txt $B/hash join $q $lf; done
    done
    if [ -f "${FRIENDSTER:-data/friendster.bin}" ]; then
        F=${FRIENDSTER:-data/friendster.bin}
        for w in ip cub hostalt; do r CSR apps.txt $B/csr $w $F 0; done
        for m in "" p; do
            for d in 120 400 1600 6000; do
                r KP64 apps.txt $B/kpart64 $F $d $m
            done
        done
    else echo "apps: Friendster edge file not found, CSR skipped"; fi
fi
# Section 3.5: remapping 8 GB of 2 MB pages with cuMemMap instead of copying
if want remap; then r REMAP remap.txt $B/remap 8; fi
# Section 4.5: exhaustive model checking, CPU only: 9633 inputs of three settings with the fences, two settings without,
# and planned placement.
# The six-tile setting (about 45 minutes) runs in eight parts.  Sum the counts with: python3 model/mc2_sum.py
# results/4090/checker.txt
if want checker; then
    export TMO=7200
    for a in "4 2 3 3 8 1 99 0 6561" "5 2 3 2 10 1 99 0 1024" "4 2 3 3 8 0 99 0 6561" "5 2 3 2 10 0 99 0 1024"; do
        r MC checker.txt $B/mc2 $a
    done
    for i in 0 256 512 768 1024 1280 1536 1792; do
        r MC checker.txt $B/mc2 6 2 3 2 11 1 99 $i $((i + 256))
    done
    unset TMO
    r PMC checker.txt python3 model/plan_mc2.py
fi
[ -n "$DRY" ] || echo "finished; wrong results: $(cat results/$G/*.txt 2>/dev/null | grep -E 'FAIL|WRONG|differs' | grep -vc 'FAIL flag')   (pool2/pool3 'FAIL flag' = a pool ran out of slices, not counted)"
