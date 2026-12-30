#!/bin/sh
set -u

KATH=${KATH:-./kath}
LT=${LATIMER:-latimer}
OUT=${OUT:-build/lt}
SKIP=${SKIP:-tests/emu/lt_skip.txt}
SECS=${SECS:-20}

SET=${1:-}
case $SET in
rdna)   TAGS="gfx1010 gfx1030 gfx1100 gfx1150 gfx1200" ;;
cdna)   TAGS="gfx90a gfx942" ;;
nvidia) TAGS="cubin" ;;
ampere) TAGS="sm80 sm86" ;;
turing) TAGS="sm75" ;;
blackhole|wormhole) TAGS=$SET ;;
*)      echo "usage: run_lt.sh rdna|cdna|nvidia|ampere|turing|blackhole|wormhole"; exit 2 ;;
esac

REFN=ptx
[ "$TAGS" = "$SET" ] && REFN="the translator"

mkdir -p "$OUT"
bad=0
nok=0
nskip=0
nnone=0
nr=0

dig() {
    printf '%s\n' "$1" | awk '$1 == "scratch" {printf "%s ", $2}'
}

said() {
    printf '%s\n' "$1" | awk '
        /^why: /                { sub(/^why: /, ""); sub(/ +\[at .*/, ""); print; exit }
        /emulated, [1-9]/       { sub(/^ltrun: /, ""); print "the emulator: " $0; exit }
        / faulted\. /           { print "the kernel faulted"; exit }
        / refused [a-zA-Z_]/    { sub(/^ltrun: /, ""); print; exit }'
}

note() {
    [ -z "$why" ] && why=$1
}

build() {
    k=$1 tag=$2
    case $tag in
    blackhole|wormhole)
        timeout "$SECS" "$KATH" --tensix --tt-chip "$tag" "tests/$k.cu" \
            -o "$OUT/$k.${tag}_compute.cpp" >/dev/null 2>&1 \
            && [ -s "$OUT/$k.${tag}_compute.bin" ] \
            && cp "$OUT/$k.${tag}_compute.bin" "$OUT/$k.$tag" && return 0
        note "kath refuses $tag"
        return 1 ;;
    ptx)   fl="--nvidia-ptx" ;;
    cubin) fl="--nvidia-cubin" ;;
    sm*)   fl="--nvidia-cubin --$tag" ;;
    *)     fl="--amdgpu-bin --$tag" ;;
    esac
    timeout "$SECS" "$KATH" $fl "tests/$k.cu" -o "$OUT/$k.$tag" >/dev/null 2>&1 && return 0
    note "kath refuses $tag"
    return 1
}

run() {
    k=$1 tag=$2 mode=$3
    st=
    case $tag in blackhole|wormhole) st="$tag sem0=1" ;; esac
    if [ "$mode" = cpu ]; then r=$(cd "$OUT" && timeout "$SECS" "$LT" run --host cpu "$k.$tag" $st 2>&1); rc=$?
    else r=$(cd "$OUT" && timeout "$SECS" "$LT" emu "$k.$tag" $st 2>&1); rc=$?; fi
    nr=$((nr + 1))
    if [ $rc -eq 124 ]; then note "$tag on $mode does not finish"; return; fi
    case $r in *"no kernel called"*) none=1; return ;; esac
    if [ $rc -ne 0 ]; then
        s=$(said "$r")
        note "$tag on $mode: ${s:-exit $rc}"
        return
    fi
    d=$(dig "$r")
    if [ -z "$d" ]; then note "$tag on $mode gave no digest"; return; fi
    if [ -z "$ref" ]; then ref=$d; return; fi
    [ "$d" = "$ref" ] || note "$tag on $mode disagrees with $REFN"
}

for src in tests/*.cu; do
    k=$(basename "$src" .cu)
    ref=
    why=
    none=
    if [ "$TAGS" = "$SET" ]; then
        if build "$k" "$SET"; then
            run "$k" "$SET" cpu
            run "$k" "$SET" emu
        fi
    elif build "$k" ptx; then
        run "$k" ptx cpu
        [ "$SET" = nvidia ] && run "$k" ptx emu
        for tag in $TAGS; do
            build "$k" "$tag" || continue
            run "$k" "$tag" cpu
            run "$k" "$tag" emu
        done
    fi
    if [ -n "$none" ] && [ -z "$why" ]; then nnone=$((nnone + 1)); continue; fi
    held=$(awk -v k="$k" -v s="$SET" '$1 == k && $2 == s { print "y"; exit }' "$SKIP")
    if [ -n "$held" ]; then
        if [ -z "$why" ]; then
            echo "STALE $k passes now, take its $SET line out of $SKIP"
            bad=1
        else
            nskip=$((nskip + 1))
        fi
    elif [ -n "$why" ]; then
        echo "FAIL $k, $why"
        bad=1
    else
        nok=$((nok + 1))
    fi
done

echo "latimer $SET: $nok agree, $nskip held out, $nnone with no kernel, $nr runs"
exit $bad
