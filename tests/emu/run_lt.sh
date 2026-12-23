#!/bin/sh
set -u

KATH=${KATH:-./kath}
LT=${LATIMER:-latimer}
OUT=${OUT:-build/lt}

case ${1:-} in
rdna)   TAGS="gfx1030 gfx1100 gfx1150 gfx1200" ;;
cdna)   TAGS="gfx90a gfx942" ;;
nvidia) TAGS="cubin" ;;
*)      echo "usage: run_lt.sh rdna|cdna|nvidia"; exit 2 ;;
esac

KERNS="bpad hpack hqual htid hvadd int_lit_sfx iss207 iss215 noretn ppcycle
ppvarg rv64_vadd rv_shared sass_shr templates test_11sgpr test_3arg_dispatch
test_3args test_branch test_coop_groups test_debug_add test_dispatch
test_include test_justN test_lds test_load test_loadonly test_loop
test_n_with_dispatch test_noload test_preproc test_sched test_scopy
test_sgpr_dump test_tier12 test_vadd tiny tinygrad_matmul tu_sta tu_stb
tu_t1 tu_t2 vector_add"

mkdir -p "$OUT"
bad=0
nk=0
nr=0

dig() {
    printf '%s\n' "$1" | awk '$1 == "scratch" {printf "%s ", $2}'
}

one() {
    k=$1 tag=$2 mode=$3
    o="$OUT/$k.$tag"
    if [ "$mode" = cpu ]; then r=$("$LT" run --host cpu "$o" 2>&1); rc=$?
    else r=$("$LT" emu "$o" 2>&1); rc=$?; fi
    nr=$((nr + 1))
    if [ $rc -ne 0 ]; then
        echo "FAIL $k.$tag on $mode"
        printf '%s\n' "$r" | grep -E '^why|problem|wrote|refused' | head -8
        bad=1
        return
    fi
    d=$(dig "$r")
    if [ -z "$d" ]; then echo "FAIL $k.$tag on $mode, no digest"; bad=1; return; fi
    if [ -z "$ref" ]; then ref=$d; return; fi
    if [ "$d" != "$ref" ]; then
        echo "FAIL $k.$tag on $mode, digest $d wanted $ref"
        bad=1
    fi
}

for k in $KERNS; do
    ref=
    nk=$((nk + 1))
    for tag in ptx $TAGS; do
        case $tag in
        ptx)   fl="--nvidia-ptx" ;;
        cubin) fl="--nvidia-cubin" ;;
        *)     fl="--amdgpu-bin --$tag" ;;
        esac
        if ! "$KATH" $fl "tests/$k.cu" -o "$OUT/$k.$tag" >/dev/null 2>&1; then
            echo "FAIL $k.$tag, kath refused it"
            bad=1
            continue
        fi
        one "$k" "$tag" cpu
        one "$k" "$tag" emu
    done
done

echo "latimer $1: $nk kernels, $nr runs"
[ $bad -eq 0 ] && echo "latimer $1: all agree"
exit $bad
