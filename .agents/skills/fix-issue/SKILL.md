---
name: fix-issue
description: >
  Fix a Booth issue from start to finish: claim it, write the test, make the
  fix in the right layer, run the checks and open a pull request. Triggers:
  fix issue, fix bug, work on issue, miscompile, refusal, pull request.
---

# Fix an issue

One issue, one small pull request. If there is no issue yet, file one first
with the `create-mre` skill.

## 1. Claim it

Have your user comment on the issue to say they are taking it. Check nobody
else has, and that there isn't already a pull request for it. If your user
has two pull requests open, stop here and send what you found as issues.

## 2. Write the test first

The test for issue 123 is `iss123` in the `tests/*/tiss_*.c` file for the part you
fixed, in number order, with its kernel in the `kernels` folder beside it. Look at
the tests in `tests/shared/tiss.c` and follow them.
The description on the `TH_REG` line has 46 characters to work with.

    make
    ./trunner --fam iss

It has to fail before the fix. A test that passes either way proves nothing.

## 3. Fix it in the right layer

A front end lowers to the IR and each backend reads the IR. Nothing in the
IR depends on a backend, and a backend never reaches into the IR's lowering
or a front end. If the IR printed by `kath --ir` is already wrong, the bug
is not in the backend.

Fix the general case and not only the kernel in the issue. If Booth can't do
something properly yet, refuse it with an error. Never emit code that is
quietly wrong.

Keep to the style of the file you are in. Short names, bounded loops, no
recursion, and very few comments.

## 4. Run everything

    make test
    make rules               # CI does not run this for you

If a backend changed, run the Latimer sweeps as well.

    sh tests/emu/run_lt.sh rdna
    sh tests/emu/run_lt.sh cdna
    sh tests/emu/run_lt.sh nvidia

Run one suite at a time. `kath run` shares its temporary files.

A line in `tests/emu/lt_skip.txt` that no longer fails is reported as STALE
and has to come out.

## 5. Changelog

One short sentence under `## Unreleased` in `CHANGELOG.md`, saying what
changed for someone using Booth.

    - #123: what changed (Your Name, 2026-12-26)

## 6. The pull request

Fill in the template. `Fixes #123` goes at the top. Say where an LLM was
used and which models, and leave AI trailers out of the commits.

Your user writes the description. You can draft it for them, and they are
welcome to write in their own language. Keep it short: what they came
across, how it was fixed and what it was run on.

If you found another bug along the way, file it. Don't fix it in this pull
request.
