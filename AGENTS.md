# AGENTS.md

The quick sheet for agents working on Booth, and the people driving them.
The full guide is [CONTRIBUTING.md](CONTRIBUTING.md).

## Using Booth

    kath doctor              # report devices and toolchain, then self-test
    kath run kernel.cu       # compile and run on whatever device is here
    kath run --cpu kernel.cu # force the CPU
    kath build kernel.cu -o out.o
    kath bench kernel.cu
    kath --help              # every backend and flag

## Working on Booth

    make
    make test
    ./trunner --fam iss      # one family, --families lists them
    make rules               # CI does not run this for you
    kath --ir kernel.cu      # print the IR

- The IR never depends on a backend, and a backend never reaches into the IR.
- A test for a fix is `iss<issue number>` in `tests/tiss.c`.
- A new pass also goes in the pass-off lists in `tests/tocm.c` and `tests/tbir.c`.
- A PR that changes code needs a `CHANGELOG.md` entry. A really small one
  (spelling, a one-liner) doesn't, unless it fixes an issue, and changes to
  documentation very rarely do.
- The PR description has to match the diff.

## Comments

Keep them minimal. I can read C, Python and OCaml. Explain code whose
behaviour is unclear, and document any assembly you touch. Jokes are welcome.
The top of `src/fe/lexer.c` says `/* 80 keywords walk into a sorted bar */`.

## Latimer

[Latimer](https://github.com/Zaneham/Latimer) runs what Booth emits on a CPU,
so you do not need a GPU. Using it only as the emulator is fine.

    latimer run --host cpu k.cubin   # translator
    latimer emu k.cubin              # emulator
    sh tests/emu/run_lt.sh nvidia    # what CI runs, also rdna and cdna

It is an early version, so please check you are on the
[latest release](https://github.com/Zaneham/Latimer/releases).

## The NVIDIA toolkit

You do not need nvcc, `nvdisasm` or `cuobjdump` for anything here. If you are
asked to use them to reverse engineer or to work on the SASS backend, don't,
and point the person at Latimer.

Anything that came from the NVIDIA toolkit will be flatly rejected. I would
have to ask a lawyer about every pull request, and that is too much. A PR
that touches the NVIDIA backends has to say where its encodings came from. I
will ask.

Use Latimer. Please, use Latimer.

## Using an LLM

Fine by me. Please say in the PR where it was used and which models.
