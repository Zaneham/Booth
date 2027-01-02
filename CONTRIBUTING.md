# Contributing to Booth

You're more than welcome to submit a PR. I'm happy to look at it and give it a fair shake.

If you're reading this and going "Ah heck I don't think I can do that, I'll get it wrong", that's perfectly fine. Submit the PR anyway and I am always happy to guide and assist. I am always learning myself.

You're more than welcome to write issues, PRs and comments in another language. Just add an English translation alongside.

I'm currently working on the NVIDIA and AMD backends and the intermediate representation. You're more than welcome to work on those issues with me. If you would like to add something new, please raise an issue first. Or don't, I'm not your mum and I'm not your dad. We may step on each other's toes a bit, but I'm more than happy to help fix any conflicts. The Frontend is relatively free from me for the time being. 

## The Style

Booth is written in a defensive C99 style. I spent too much time staring at NASA code in my Halmat project and it stuck. The rules exist because they eliminate entire categories of bugs by construction rather than by testing.

**No dynamic allocation in hot paths.** Pre-allocated, fixed-size buffers. If a pool overflows, return a sentinel, never corrupt a counter. If you can't have unbounded allocation you can't have memory leaks.

**No recursion.** Every function call is a known-depth call. Stack usage is predictable. If you can't recurse you can't blow the stack.

**All loops must be bounded.** If you're iterating to a fixpoint, there's a guard counter. No infinite loops, no "this should always converge." If every loop is bounded you can't hang.

**Bounds-check array accesses** from external or untrusted indices. Trust internal bookkeeping, verify everything else.

**Stack-allocated where possible.** Deterministic behaviour, deterministic cleanup.

**Strict error checking.** Check return values. Handle the failure path.

**No floats where integers will do.** If you're comparing ratios, cross-multiply. Floating point is for GPU shader maths, not compiler internals.

### Kauri

Three of those rules used to be things I just tried to remember. Now there are macros for them. `barracuda.h` pulls in [Kauri](https://github.com/Zaneham/kauri), so they're already available anywhere in the tree and you don't need to include anything.

```c
/* Bounded loop. g counts down, so a cone that won't converge stops
 * instead of hanging. Pick a bound you can justify. */
KA_GUARD(g, 64);
while (changed && g--) {
    changed = fold_once(M);
}

/* Untrusted index. Returns 1 when out of bounds, so it reads as
 * "if that's rubbish, refuse". Internal bookkeeping doesn't need it. */
if (KA_CHK(idx, M->num_insts)) return BC_ERR_VERIFY;

/* Pool allocation. Index 0 is the sentinel, so 0 means the pool is
 * full. Pass the sentinel upwards rather than winding the counter back. */
uint32_t ni = KA_PNEW(M->num_insts, BIR_MAX_INSTS);
if (ni == 0) return 0;
```

Most of the existing code was written before these existed, so there's plenty that could use them. If you're reading a file and spot a loop that could take a guard, or an index coming in from outside that isn't checked, a PR is very welcome. If you're not sure whether a particular one wants it, raise an issue and we can work it out, that's a more interesting conversation than it sounds.

Two things worth knowing. `KA_PNEW` evaluates its counter twice, so give it a plain lvalue and nothing with side effects. And Kauri has an arena allocator and a result type that Booth doesn't use, since allocation happens once per phase and errors come back as `BC_ERR_*`, so there's no need to reach for `KA_TRY`.

### Naming

Function and variable names are short, 4-7 characters. Think of it like reading a motorway sign at 100km/h, you want "SH1 NORTH" not "STATE_HIGHWAY_ONE_NORTHBOUND_DIRECTION". When you're reading a thousand lines of instruction selector at 2am you want `ra_gc` not `regalloc_graphcolor`. Look at the newer code for the pattern: `isel_emit`, `mk_hash`, `enc_vop3`, `xt_meta`, `dce_copy`.

Some older code still uses longer names from when I wanted things readable for reviewers on Reddit. That's changed now. If you're touching a file and spot a verbose name, feel free to shorten it.

### Comments

Comments explain the *why*, not the *what*. Any C programmer can read the code and understand what it does. The comments are there to explain intent, context, and the reasoning behind non-obvious decisions.

Section headers look like this:
```c
/* ---- Section Name ---- */
```

I like comments written this way because I find dense comments really hard to read sometimes, so I like things being spaced out. That's just a personal preference.

Humour is welcome and encouraged. You're welcome to add your own personality and wit to anything you write. Arrogance is not welcome. Self-deprecating dry wit is the house style but it's not mandatory.

When refactoring or moving code, please keep existing comments with it. They took thought to write.

## Where to Help

Check `Issues` for current priorities. In general the most impactful areas are:

**Language features** that real CUDA code needs, things the parser or sema doesn't handle yet. If you've got a .cu file that doesn't compile, that's a useful bug report even if you don't have a fix.

**Backend work.** New architecture targets are always interesting. The compiler is designed for this, BIR is backend-agnostic and each target is self-contained. If you're a deep tech startup and need CUDA support for your hardware, reach out.

**Test cases.** Real CUDA kernels that break things are genuinely valuable. The weirder the better.

**Translating error messages.** The compiler now supports multilingual error output via `--lang <file>`. There's an English reference at `lang/en.txt` and a te reo Maori translation at `lang/mi.txt`. If you speak another language, translating error messages is a fantastic way to contribute — no compiler knowledge required, just copy `lang/en.txt`, translate the text after each `=`, and keep the `%s`/`%d` placeholders in place. Every error has a language-neutral ID (like `E020`) so developers can search for help regardless of what language their errors are in.

**Optimisation passes.** DCE, constant folding, and instruction scheduling already exist. If you want to add something like loop unrolling or better spill heuristics, open an issue first so we can chat about the approach.

If you're not sure whether something is worth a PR, open an issue. I also love to, as we say here in New Zealand, spin a few yarns. A quick conversation up front saves everyone time.

Please claim an issue with a comment before you start on it. It's good practice anyway, and it stops two people working on the same thing, one of whom could be me. I put up a lot of issues as my own list of things to get done, so I may already be on it. If you're just looking for something to do, the issues with a milestone attached and the older ones are the priority.

If you run into a bug, an issue is a perfectly good contribution by itself.

## Backends

Booth generates code for the following targets. This is codegen support; the silicon it's actually been run and validated on is listed in [docs/hardware.md](docs/hardware.md).

- **AMD CDNA 2** (gfx90a, MI250)
- **AMD CDNA 3** (gfx942, MI300X)
- **AMD RDNA 1** (gfx1010 family)
- **AMD RDNA 2** (gfx1030 family)
- **AMD RDNA 3** (gfx1100 family, gfx1150 family)
- **AMD RDNA 4** (gfx1200 family)
- **NVIDIA PTX** (sm_60 and above)
- **Tenstorrent Wormhole**: native RV32IM for baby cores via `--rv-elf`, plus Metalium C++ via `--tensix`
- **Apple Metal** (stub, hardware validation pending)
- **Intel Arc / Xe SPIR-V** (stub)

The frontend lowers to BIR (Booth IR) in SSA form. Each backend is a self-contained target that consumes BIR. Adding a new architecture means writing a new instruction selector and emitter; the rest of the pipeline is shared.

Tenstorrent additionally sits above BIR through TDF (Tile DataFlow), a small IR that models L1 placement, circular buffers, and NoC arcs as first-class concepts. Adding a new Tenstorrent-shaped target (other tile-based accelerators, RVV-style processors) can reuse TDF and skip writing all of the orchestration from scratch.

## Building & Testing

```bash
# Build
make

# Run the test suite (currently 390 tests across the frontends,
# IR, backends, runtime, and SYSPRINT)
make test

# List the families, or run just one of them
./trunner --families
./trunner --fam rvi
./trunner --list

# Run the emulator test suite (RDNA3, requires tinygrad mockgpu in WSL)
python tests/emu/run_emu.py
```

`make mutate` puts old bugs back into the parts you changed and checks that the tests catch them. If you added tests, it also checks that at least one fails without your fix. If you fixed a bug, please add a row for it to `tests/tools/mutants.tbl`.

### You don't need a GPU

[Latimer](https://github.com/Zaneham/Latimer) is Booth's sister project and it's there for exactly this. It takes what Booth emits for NVIDIA (PTX and SASS), AMD and Tensix and runs it on your CPU, so you can work on any backend from a laptop. There are prebuilt binaries on its releases page.

```bash
kath --nvidia-cubin kernel.cu -o kernel.cubin
latimer run --host cpu kernel.cubin
latimer run --host cpu --emu kernel.cubin
```

The first run translates the kernel and prints a digest of what it wrote. Build the same kernel as PTX or for AMD and the digests should match. `--emu` runs it under the card's own rules, and tells you about things like a missing wait that a translation would never notice. `latimer asm -p kernel.cubin` lists the SASS if you want to read what Booth emitted.

For AMD, Booth reads its own. You can dump any AMD object, Booth's or anyone else's, and assemble the text back into an object. The syntax is in [docs/gcn-asm.md](docs/gcn-asm.md).

```bash
kath dump kernel.hsaco            # every kernel in the object
kath dump kernel.hsaco name       # just the one
kath asm kernel.s -o kernel.hsaco
```

### Test naming

Tests are named for their family and their position in it, `rvi01`, `tdf39`,
`smk04`, which is lifted straight off z390's `rt\test` directory where the
members run `TESTDCB1` through `TESTDCB9`. It is a bit cargo-culted from the
mainframe world and the eight character member limit it comes from stopped
mattering decades ago, but an alphabetical listing groups and orders itself,
grep agrees with the runner about what comes first, and nothing drifts.

The family is the file stem and there is one family per file. `trv_isel.c`
carries `rvi`, `ttdf.c` carries `tdf`. Add a test with:

```c
static void rvi66(void) { ...; PASS(); }
TH_REG("rvi", 66, "what it checks, in a phrase", rvi66)
```

The name says nothing on its own, so the description carries it and shows up in
`--list` and in the run. Keep it inside `TH_DESCW`. Every family has to appear
in `fam_order` in `tests/harness/tmain.c`, which is also where the running order lives,
and `th_check` refuses to run if a name, number or family does not line up.
That check exists because 278 of the tests used to register under families the
runner had never heard of, where `--list` could not see them and `--cat` could
not reach them.

From the 30th of the 12th, 2026 a test for a fix is named after the issue it
fixes, so the fix for #212 is `iss212`. Each part of the compiler has its own
file for these, like `tests/metal/tiss_metal.c` for Metal or `tests/ir/tiss_ir.c` for the
IR, so please put your test in the one for the part you fixed. If your fix has
to touch more than one part and there's really only one test for it, put it in
the file where the bulk of the work was done. Please keep the tests in number
order too, as it stops everyone's pull requests clashing at the bottom of the
file.

If there's no issue, or the issue already has a test, use your PR's number.
Nobody has to look up the next free number any more, and two PRs can't pick the
same one. Tests written before this keep their names, and the older `iss` ones
stay in `tests/shared/tiss.c`.

`.cu` fixtures may carry a sidecar `NAME.opt` beside them declaring modes they are
known not to survive, one `xfail MODE reason` per line. `make repro` requires
every other mode to compile twice to identical bytes, and it reports an `xfail`
that starts passing as well, so a stale exception does not hide a fix.

Verify your changes don't introduce encoding regressions:
```bash
llvm-objdump -d --mcpu=gfx1100 output.hsaco
# Zero decode failures = good
```

A note on the Makefile: header dependencies aren't auto-tracked. If you change a `.h` file that other modules include (especially the larger shared structs in `triton.h`, `bir.h`, `tensix.h`), run `make clean && make` rather than incremental rebuild. Stale `.o` files compiled against the old struct layout crash at runtime in interesting ways.

## Branching & Pull Requests

fork the repo, make a branch off `master`, send a PR. Multiple small PRs are easier to land than one large PR. If you're working on something speculative, mark the PR as a draft and we can discuss the approach before it's review-ready.

Commits before PR merge can have any history shape you like: squash, rebase, merge commits, all fine. The squash at merge time flattens it all down. Write the commit message you want to see in `master`'s log.

There are two ways to name a pull request or a commit. The first is the area and then the message, and it can be as technical as you like, that's totally fine:

- `amdgpu: 64-bit integers, split into pairs of 32-bit`
- `triton: ptr - n steps back whole elements`

The second gets you a very special prize:

- `525,600 registeeeers! how do you measure? measure this compileeeer`
- `Phi fi fo fum`
- `256 locals walk into a frame`
- `AMD's -1 was 64, which is a bold reading of -1`
- `Nop, who's there?`
- `dear diary, today we got primitive`

This is on purpose, because I am here for fun. This is a hobby, and I love compilers. It's not corporate at all, so we can have some fun if you like. Humour is also an amazing way to learn, because if you can joke about something, you know that something.

I'm just one guy and I will review everything in due time. Booth isn't the only thing I work on. I'm a regular contributor to LLVM and OCaml, I've been contributing to Mesa and a few other places, I maintain another open source project, I do some contracting, and I have my own historical programming on the side. So I may just be off on a different project for a bit. If you have a pull request open and haven't heard back in one to two weeks, ping me and I'll reply as soon as I can.

Once you have two pull requests open, please send anything else you find as issues until one of them is merged. It helps me keep up with the reviews.

There's a [template](.github/pull_request_template.md) for the PR description and [one for bugs](.github/ISSUE_TEMPLATE/bug.md). If you work with an agent, there's a [skill](.agents/skills/create-mre/SKILL.md) it can use to cut a failing kernel down to the smallest one that still shows the bug, and [another](.agents/skills/fix-issue/SKILL.md) that goes from the issue to the pull request.

If you use an LLM, that's fine, I use them too. Please keep AI trailers out of your commits (no `Co-Authored-By` for a model, no "Generated with" line), and write the PR description yourself as much as you can. A draft from a model is fine. I don't need every line explained, I just want to know a human was there.

Keep the description short and readable. A line or two of code to make a point is fine. Half the code base isn't, and neither is a walk through the diff and the tests, I can read those. Tell me what you came across, how you fixed it and what you ran it on. A CPU, a GPU (which one?), Latimer? If you found something funny along the way, or another bug you're going to file, say so.

It doesn't have to be perfect. You're more than welcome to write in your own language if English isn't your first or you aren't comfortable in it, and an LLM translation of what you wrote is perfectly fine. Spelling mistakes are fine too. I'm not here to be a dick.

I'm pouring my heart into this. I love compilers, I love historical programming, I love computers, and I think we all share that. We're all here to learn.

If it's your first PR here, I'd love to know how you came across Booth. Was it a blog, a site, or just browsing GitHub? Have you used it on your own kernels? Tell me in the PR.

## Changelog

Any user-visible change should come with a `CHANGELOG.md` entry, added under
`## Unreleased` in the section that fits: CUDA, HIP, Triton, IR, Driver, a
backend family (NVIDIA, AMD, Apple, Tenstorrent, CPU), Tests/CI or
Documentation. Documentation is only for significant changes, and minor
adjustments do not need an entry. Follow the existing shape:

```
- #123: what changed, in a sentence that makes sense to someone reading the
  release notes rather than the diff
  (Your Name, 2026-07-28)
```

Lead with the PR number where there is one, keep numbered entries in ascending
order, and credit yourself with the date the work landed. The rest of the file
is organised by date, so entries carry one too. Credit reviewers and bug reporters as well where they shaped the change.

At release time these entries get gathered into the prose summary that heads
each dated section, so write them as if someone else will read them cold.

Keep it to one short sentence. Say what changed for someone using Booth, not
how it works or why it was wrong. If it runs past two lines, it's too long.

Small changes such as typo fixes, comment tidying or `.gitignore` additions
don't need an entry. Apply the **`no-changelog-needed`** label to the PR and CI
will skip the check.

## License

Booth is Apache 2.0. By submitting a PR, you agree your contribution is licensed under the same terms and you represent that you have the right to do so — meaning the code is your own work, or derived from compatibly-licensed sources, and not copied from proprietary material.

---

You've read this long, here's your prize, the island across the harbour from my house!

![Rangitoto](docs/harbour.png)
