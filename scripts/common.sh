# Shared helpers for the run scripts.  r TAG FILE CMD...: runs CMD once, appends "## TAG | CMD" and its output to
# results/$G/FILE.
# A run that finished (exit code 0, or 2/3 = does not fit) is recorded in results/$G/done.txt and skipped when the
# script is started again.
# DRY=1 only prints the commands.
# Runs should start on an idle GPU; the line after each run records how many other processes were on the GPUs.
B=${B:-build}
D=results/$G/done.txt
[ -n "$DRY" ] || {
    mkdir -p results/$G
    touch $D
}
r() {
    local t=$1 f=$2; shift 2
    local e=""
    [ -n "$SPARE" ] && e="SPARE=$SPARE "
    [ -n "$RAW" ] && e="${e}RAW=$RAW "
    local l="$t | $e$*"
    [ -n "$DRY" ] && {
        echo "$l"; return
    }
    grep -qxF "$l" $D && return
    local s=$SECONDS o rc
    o=$(timeout ${TMO:-1800} "$@" 2>&1 </dev/null)
    rc=$?
    {
        echo "## $l"
        echo "$o"
        echo "## rc $rc, $((SECONDS - s)) s, other GPU processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)"
    } >>results/$G/$f
    # 2, 3: input does not fit; other codes are retried on the next start
    case $rc in 0 | 2 | 3) echo "$l" >>$D ;; esac
    echo "$(date +%H:%M:%S) rc $rc  $l"
}
sysinfo() {
    [ -n "$DRY" ] && return
    {
        date -u
        nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit --format=csv
        nvcc --version | tail -1
        lscpu | grep "Model name"
    } >>results/$G/system.txt 2>&1
}
