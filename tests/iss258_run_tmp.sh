#!/bin/sh
# iss258: `kath run` must not build its object at a fixed temp name.
# A directory sitting at the old name (kath_run_1.o) stands in for another
# kath process that already holds it. The run must still succeed.
# Usage: sh tests/iss258_run_tmp.sh [path/to/kath]

kath=${1:-./kath}
d=$(mktemp -d) || exit 1
trap 'rm -rf "$d"' EXIT

mkdir "$d/kath_run_1.o" || exit 1
cat > "$d/k.cu" <<'EOF'
__global__ void nop(int n)
{
    if (n < 0) n = 0;
}
EOF

TEMP="$d" "$kath" run --cpu "$d/k.cu" nop i32:4
