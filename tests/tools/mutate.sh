#!/bin/sh
# mutate.sh -- mutation harness
#
# Bends one line of Booth, rebuilds, and checks the suite notices. A test suite
# that passes on code you have deliberately broken is not testing that code,
# and nothing short of breaking it on purpose tells you which.
#
# The mutants live in tests/tools/mutants.tbl, one row each, and this file holds no
# tests of its own. Adding a mutant is adding a row.
#
# Everything happens in a scratch copy. The working tree is never touched, so
# an interrupted run leaves nothing behind to clean up or explain.
#
#   sh tests/tools/mutate.sh              check every mutant against its table row
#   sh tests/tools/mutate.sh --discover   print what each mutant actually kills
#   sh tests/tools/mutate.sh --only mlr01 one row
#   sh tests/tools/mutate.sh --jobs 4     that many at once, or most of your cores
#   sh tests/tools/mutate.sh --shard 2/4  the second quarter of the table
#   sh tests/tools/mutate.sh --since REF  only rows REF..now could have changed
#   sh tests/tools/mutate.sh --proof REF  tests added since REF have to fail on
#                                   REF's source, or they prove nothing
#   sh tests/tools/mutate.sh --rows       check every row still matches one line
#   sh tests/tools/mutate.sh --last       say when make mutate last passed here
#
# Ported from Kahu's, which is the same harness. Four things differ, all of
# them because Booth is bigger: source paths are kept whole rather than
# basenamed, since src/ has five emit.c and three isel.c between the backends;
# objects live under build/<host>/ rather than beside their source; lang/ and
# runtime/ come along because the build and the tests want them; and kath is
# built as well as trunner, because most families shell out to the binary and
# rebuilding only the runner tests the compiler from the row before.

set -u

SCRATCH=".mutscratch"
TABLE="tests/tools/mutants.tbl"
MODE="verify"
ONLY=""
JOBS=""
SHARD=1
SHARDS=1
SINCE=""
PROOF=""
STAMP=".mutlast"
LIMIT=300

# Families asserting properties of the harness rather than of Booth. No
# mutation to src/ can reach them, so they are excluded from the never-killed
# report instead of sitting in it forever.
EXEMPT="smk ord"

usage() {
    echo "usage: mutate.sh [--discover] [--only ID] [--jobs N] [--shard K/N]" >&2
    echo "                 [--since REF] [--proof REF]" >&2
    echo "                 [--rows] [--last]" >&2
    exit 2
}

num() { case "$1" in ''|*[!0-9]*|0) usage ;; esac; }

# A fingerprint of everything a mutant's result depends on.
sum() {
    git ls-files -co --exclude-standard src tests runtime lang examples Makefile \
        2>/dev/null | LC_ALL=C sort | while IFS= read -r f; do
            [ -f "$f" ] && echo "$f"
        done | xargs cat | cksum | tr ' ' '-'
}

last() {
    git rev-parse --git-dir >/dev/null 2>&1 || return 0
    if [ ! -f "$STAMP" ] || ! read -r then was <"$STAMP"; then
        echo "mutants: never passed here, make mutate runs them"
        return 0
    fi
    d=$(( ($( date +%s ) - then) / 86400 ))
    case "$d" in 0) ago="today" ;; 1) ago="yesterday" ;; *) ago="$d days ago" ;; esac
    if [ "$was" = "$( sum )" ]; then
        echo "mutants: last passed $ago, nothing has changed since"
    else
        echo "mutants: last passed $ago, the code has changed since"
    fi
}

rows() {
    awk -F'|' '
        function t(s) { gsub(/^[ \t\r]+|[ \t\r]+$/, "", s); return s }
        /^[ \t]*(#|\r?$)/ { next }
        { n++; id[n] = t($1); file[n] = t($2); find[n] = t($3); seen[file[n]] = 1
          if (NF != 6) { print "  " id[n] " has " NF " columns, not 6"; bad = 1 }
          if (had[id[n]]++) { print "  " id[n] " is there twice"; bad = 1 } }
        END {
            for (f in seen) while ((getline s < f) > 0)
                for (i = 1; i <= n; i++) if (file[i] == f) {
                    r = s
                    while ((k = index(r, find[i])) > 0) {
                        hit[i]++
                        r = substr(r, k + length(find[i]))
                    }
                }
            for (i = 1; i <= n; i++) if (hit[i] != 1) {
                print "  " id[i] " matches " file[i] " " hit[i] + 0 " times, not once"
                bad = 1
            }
            exit bad
        }' "$TABLE"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --rows)     rows; exit ;;
        --last)     last; exit 0 ;;
        --sum)      sum; exit 0 ;;
        --discover) MODE="discover" ;;
        --only|--jobs|--shard|--since|--proof)
            [ $# -ge 2 ] || usage
            case "$1" in
                --only)  ONLY="$2" ;;
                --jobs)  JOBS="$2" ;;
                --shard) SHARD="${2%/*}"; SHARDS="${2#*/}" ;;
                --since) SINCE="$2" ;;
                --proof) PROOF="$2" ;;
            esac
            shift ;;
        *) usage ;;
    esac
    shift
done
if [ -z "$JOBS" ]; then
    JOBS=$( nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2 )
    [ "$JOBS" -le 2 ] || JOBS=$((JOBS * 3 / 4))
fi
num "$JOBS"; num "$SHARD"; num "$SHARDS"
[ "$SHARD" -le "$SHARDS" ] || usage

[ -f "$TABLE" ] || { echo "mutate: no $TABLE" >&2; exit 2; }
for ref in $SINCE $PROOF; do
    git rev-parse -q --verify "$ref^{commit}" >/dev/null || {
        echo "mutate: no commit $ref" >&2; exit 2; }
done

# ---- Scratch ----

cleanup() { rm -rf "$SCRATCH"; }
trap cleanup EXIT
trap 'exit 130' INT TERM

rm -rf "$SCRATCH"
mkdir -p "$SCRATCH/1" "$SCRATCH/out" "$SCRATCH/clean"
cp -r src tests runtime lang examples Makefile "$SCRATCH/1/" 2>/dev/null
cp -r src "$SCRATCH/clean/"

echo "mutation harness"
echo "===================="

build() { ( cd "$1" && make -j "$2" kath trunner ) >"$1/build.log" 2>&1; }

if command -v timeout >/dev/null 2>&1; then CAP="timeout $LIMIT"; else CAP=""; fi

# Prints which of these tests or families fail, comma separated. A crash is
# noticing too, but running out of time is not, and gets a ? to say so.
notice() {
    out=""
    for f in $2; do
        case "$f" in *[0-9]*) how=--test ;; *) how=--fam ;; esac
        ( cd "$1" && mkdir -p build/tmp && TMP=$PWD/build/tmp && TEMP=$TMP \
          && TMPDIR=$TMP && export TMP TEMP TMPDIR && $CAP ./trunner "$how" "$f" ) >>"${3:-/dev/null}" 2>&1
        case $? in
            0)   ;;
            124) out="$out,$f?" ;;
            *)   out="$out,$f" ;;
        esac
    done
    echo "${out#,}"
}

# ---- Proof ----

if [ -n "$PROOF" ]; then
    if git diff --quiet "$PROOF" -- src; then
        echo "src/ is the same as $PROOF, nothing to prove"
        exit 0
    fi
    new=$( git diff -U0 "$PROOF" -- tests \
           | sed -n 's/^+TH_REG("\([a-z0-9]*\)", *\([0-9]*\),.*/\1 \2/p' )
    if [ -z "$new" ]; then
        echo "no new tests since $PROOF"
        exit 0
    fi
    build "$SCRATCH/1" "$JOBS" || { echo "baseline: build failed" >&2; exit 1; }
    ( cd "$SCRATCH/1" && ./trunner --list ) >"$SCRATCH/list" || {
        echo "baseline: the runner refuses to start" >&2; exit 1; }
    rm -rf "$SCRATCH/1/src" "$SCRATCH/1/build" "$SCRATCH"/1/kath* "$SCRATCH"/1/trunner*
    git archive "$PROOF" src | tar -xf - -C "$SCRATCH/1"
    if ! build "$SCRATCH/1" "$JOBS"; then
        echo "the new tests do not build against $PROOF, so they cannot be judged"
        grep -m3 'error:' "$SCRATCH/1/build.log"
        exit 0
    fi
    n_new=0; n_red=0
    while read -r f n; do
        t=$( awk -v f="$f" -v n="$n" 'substr($1, 1, length(f)) == f &&
             substr($1, length(f) + 1) + 0 == n + 0 { print $1; exit }' "$SCRATCH/list" )
        [ -n "$t" ] || continue
        n_new=$((n_new + 1))
        if ( cd "$SCRATCH/1" && $CAP ./trunner --test "$t" ) >/dev/null 2>&1; then
            printf '  %-9s %s\n' "$t" "passes on the old source too"
        else
            printf '  %-9s %s\n' "$t" "fails on the old source"
            n_red=$((n_red + 1))
        fi
    done <<EOF
$new
EOF
    echo
    echo "$n_new new tests, $n_red of them fail without the change"
    [ "$n_red" -gt 0 ] || [ "$n_new" -eq 0 ]
    exit
fi

# ---- Rows ----
# The table pads its columns for reading, so the padding comes off here. find
# and repl keep their internal spacing, since C lines are full of deliberate
# runs of it.

awk -F'|' '
    function t(s) { gsub(/^[ \t\r]+|[ \t\r]+$/, "", s); return s }
    /^[ \t]*(#|\r?$)/ { next }
    { print t($1) "|" t($2) "|" t($3) "|" t($4) "|" t($5) "|" t($6) }
' "$TABLE" >"$SCRATCH/table"

if [ -n "$ONLY" ]; then
    awk -F'|' -v id="$ONLY" '$1 == id' "$SCRATCH/table" >"$SCRATCH/rows"
    [ -s "$SCRATCH/rows" ] || { echo "mutate: no row $ONLY" >&2; exit 2; }
else
    cp "$SCRATCH/table" "$SCRATCH/rows"
fi

# ---- Baseline ----
# A suite that is already red tells you nothing about what a mutation did.

build "$SCRATCH/1" "$JOBS" || { echo "baseline: build failed, refusing to run" >&2; exit 1; }
( cd "$SCRATCH/1" && ./trunner --families ) >"$SCRATCH/fams" || exit 1
FAMS=$( awk '{ print $1 }' "$SCRATCH/fams" )

# A row is worth running again if its source file moved, or a header beside
# it, or the tests meant to catch it, or the row itself.
if [ -n "$SINCE" ]; then
    git diff --name-only "$SINCE" -- src tests Makefile >"$SCRATCH/moved"
    git show "$SINCE:$TABLE" 2>/dev/null | tr -d ' \t\r' >"$SCRATCH/was"
    : >"$SCRATCH/keep"
    while IFS= read -r row; do
        file=$( printf '%s\n' "$row" | cut -d'|' -f2 )
        keep=0
        grep -Fqx "$file" "$SCRATCH/moved" && keep=1
        grep -Eq '^(Makefile|tests/(tools/mutate\.sh|harness/(tharns|tiss)\.h|harness/tmain\.c))$|^src/[^/]*\.h$' \
            "$SCRATCH/moved" && keep=1
        grep -Eq "^$(dirname "$file")/[^/]*\.h$" "$SCRATCH/moved" && keep=1
        flat=$( printf '%s\n' "$row" | tr -d ' \t' )
        grep -Fqx -e "$flat" "$SCRATCH/was" || keep=1
        for f in $( printf '%s\n' "$row" | cut -d'|' -f5 | tr ',' ' ' ); do
            f=${f%%[0-9]*}
            pat=$( awk -v f="$f" '$1 == f { print $2 }' "$SCRATCH/fams" )
            [ -n "$pat" ] || continue
            while IFS= read -r m; do
                case "${m##*/}" in $pat) keep=1 ;; esac
            done <"$SCRATCH/moved"
        done
        [ "$keep" = 1 ] && printf '%s\n' "$row" >>"$SCRATCH/keep"
    done <"$SCRATCH/rows"
    mv "$SCRATCH/keep" "$SCRATCH/rows"
fi

awk -v k="$SHARD" -v n="$SHARDS" 'NR % n == k % n' "$SCRATCH/rows" >"$SCRATCH/mine"
NROW=$( awk 'END { print NR }' "$SCRATCH/mine" )
if [ "$NROW" -eq 0 ]; then
    echo "no mutants to run"
    exit 0
fi
if [ "$MODE" = verify ]; then
    want=$( cut -d'|' -f5 "$SCRATCH/mine" | tr ',' '\n' | sort -u | grep . )
    ( cd "$SCRATCH/1" && ./trunner --list ) >"$SCRATCH/list"
    for f in $want; do
        awk -v f="$f" '$1 == f || $1 == "[" f "]" { n = 1 } END { exit !n }' \
            "$SCRATCH/list" && continue
        echo "mutate: the table names $f and there is no such test" >&2
        exit 1
    done
else
    want="$FAMS"
fi
nw=$( echo $want | wc -w )
[ "$nw" -ge "$NROW" ] || nw="$NROW"
[ "$JOBS" -le "$nw" ] || JOBS=$((nw))

j=2
while [ "$j" -le "$JOBS" ]; do
    cp -r "$SCRATCH/1" "$SCRATCH/$j"
    j=$((j + 1))
done

j=1
while [ "$j" -le "$JOBS" ]; do
    part=$( echo $want | tr ' ' '\n' | awk -v k="$j" -v n="$JOBS" 'NR % n == k % n' )
    notice "$SCRATCH/$j" "$part" "$SCRATCH/base.$j" >"$SCRATCH/red.$j" &
    j=$((j + 1))
done
wait
red=$( cat "$SCRATCH"/red.* | grep . | tr '\n' ' ' )
if [ -n "$red" ]; then
    echo "baseline: already failing in $red, refusing to run" >&2
    exit 1
fi
: >"$SCRATCH/skip"
for f in $want; do
    case "$f" in *[0-9]*) ;; *) continue ;; esac
    grep -q "^  $f .* SKIP" "$SCRATCH"/base.* && echo "$f" >>"$SCRATCH/skip"
done
echo "baseline green, $NROW mutants, $JOBS at once"
echo

# ---- Literal replacement ----
# awk with index/substr, so a pattern full of punctuation is matched as text
# rather than as a regex nobody meant to write. The strings go in through the
# environment because -v reads backslashes as escapes.

apply() {
    F="$2" R="$3" awk '
    BEGIN { f = ENVIRON["F"]; r = ENVIRON["R"] }
    {
        i = index($0, f)
        if (i > 0) $0 = substr($0, 1, i-1) r substr($0, i + length(f))
        print
    }' "$1" >"$1.mut" && mv "$1.mut" "$1"
}

# ---- Run ----

say() { printf '%s\n  %-6s %-9s %s\n' "$1" "$id" "$2" "$note"; }

# One row in one copy, with whatever the last row bent put back first. Leaving
# it bent would let the kill sets accumulate down the table until every mutant
# looks like it breaks everything.
#
# The object goes as well as the binaries. Copying the file and rewriting it
# both land inside the same filesystem second, so make sees nothing newer and
# skips it, and the row then quietly tests the binary the row before it built.
bend() {
    d="$1"
    if [ "$MODE" = verify ]; then
        expect=$( echo "$expect" | tr ',' '\n' | grep -Fvx -f "$SCRATCH/skip" \
                  | tr '\n' ',' )
        expect="${expect%,}"
        if [ -z "$expect" ]; then
            say skipped SKIP
            echo "         the tests for this one skip on this machine"
            return
        fi
    fi
    if [ -n "$PREV" ]; then
        cp "$SCRATCH/clean/$PREV" "$d/$PREV"
        rm -f "$d"/build/*/"${PREV%.c}.o"
        PREV=""
    fi

    hits=$( F="$find" awk 'BEGIN { f = ENVIRON["F"] }
        { s = $0; while ((i = index(s, f)) > 0) { n++; s = substr(s, i + length(f)) } }
        END { print n + 0 }' "$SCRATCH/clean/$file" 2>/dev/null )
    if [ "${hits:-0}" -ne 1 ]; then
        say broke NOMATCH
        echo "         the pattern is in $file ${hits:-0} times, not once"
        return
    fi
    PREV="$file"
    apply "$d/$file" "$find" "$repl"
    rm -f "$d"/build/*/"${file%.c}.o" "$d/kath" "$d/kath.exe" \
          "$d/trunner" "$d/trunner.exe"
    if ! build "$d" 1; then
        say broke NOBUILD
        grep -m1 'error:' "$d/build.log" | sed 's/^/         /'
        return
    fi

    if [ "$MODE" = "discover" ]; then
        killed=$( notice "$d" "$FAMS" )
        printf 'ok\n  %-6s %-28s %s\n' "$id" "${killed:-<nothing>}" "$note"
        return
    fi
    killed=$( notice "$d" "$( echo "$expect" | tr ',' ' ' )" )
    case "$killed" in
        "$expect") say ok ok ;;
        *\?*)      say slow TIMEOUT; echo "         out of time in $killed" ;;
        "")        say survived SURVIVED; echo "         $expect should have noticed" ;;
        *)         say survived SURVIVED; echo "         only $killed noticed, out of $expect" ;;
    esac
}

work() {
    PREV=""
    r=0
    while IFS='|' read -r id file find repl expect note; do
        r=$((r + 1))
        [ $((r % JOBS)) -eq $(($1 % JOBS)) ] || continue
        bend "$SCRATCH/$1" >"$SCRATCH/out/$r" </dev/null
        said=$( sed 1d "$SCRATCH/out/$r" )
        printf '%s\n' "$said"
    done <"$SCRATCH/mine"
}

j=1
while [ "$j" -le "$JOBS" ]; do
    work "$j" &
    j=$((j + 1))
done
wait

count() { cat "$SCRATCH"/out/* | grep -cx "$1"; }
n_ok=$( count ok ); n_survived=$( count survived )
n_slow=$( count slow ); n_broke=$( count broke ); n_skip=$( count skipped )
n_all=$((n_ok + n_survived + n_slow + n_broke + n_skip))

if [ "$MODE" = "discover" ]; then
    echo
    echo "discover only, nothing checked"
    exit 0
fi

# ---- Never killed ----
# Coverage inverted. A family no mutation can break is either testing nothing
# or testing something there is no mutant for, and both are worth knowing.

if [ -z "$ONLY$SINCE" ] && [ "$SHARDS" -eq 1 ]; then
    echo
    echo "families with no mutant:"
    none=1
    for f in $FAMS; do
        case " $EXEMPT " in *" $f "*) continue ;; esac
        cut -d'|' -f5 "$SCRATCH/mine" | tr ',' '\n' | grep -q "^$f" && continue
        echo "  $f"
        none=0
    done
    [ "$none" = 1 ] && echo "  (none)"
fi

echo
echo "===================="
echo "$n_all mutants: $n_ok ok, $n_survived survived, \
$n_slow timed out, $n_skip skipped, $n_broke unusable"

[ "$n_all" -eq "$NROW" ] || { echo "$((NROW - n_all)) mutants never reported" >&2; exit 1; }
[ $((n_survived + n_slow + n_broke)) -eq 0 ]
