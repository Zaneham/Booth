# AGENTS.md

The quick sheet for agents working on Booth, and the people driving them.
The full guide is [CONTRIBUTING.md](CONTRIBUTING.md).

## Using Booth

    kath doctor              # report devices and toolchain, then self-test
    kath run kernel.cu       # compile and run on whatever device is here
    kath run --cpu kernel.cu # force the CPU
    kath build kernel.cu -o out.o
    kath bench kernel.cu
    kath dump kernel.hsaco   # read any AMD object back as assembly
    kath asm kernel.s -o kernel.hsaco
    kath --help              # every backend and flag

## Working on Booth

    make
    make test
    ./trunner --fam iss      # one family, --families lists them
    make rules               # CI does not run this for you
    make mutate              # please make sure your tests work and actually test
                             # what they test and aren't missing anything
    kath --ir kernel.cu      # print the IR

- The IR never depends on a backend, and a backend never reaches into the IR.
- A test for a fix is `iss<issue number>` in the `tests/*/tiss_*.c` file for the
  part you fixed, in number order.
- A new pass also goes in the pass-off lists in `tests/ocaml/tocm.c` and `tests/ir/tbir.c`.
- A PR that changes code needs a `CHANGELOG.md` entry. A really small one
  (spelling, a one-liner) doesn't, unless it fixes an issue, and changes to
  documentation very rarely do.
- The changelog entry is one short sentence. Say what changed for someone
  using Booth, not how it works or why it was wrong. If it runs past two
  lines, it's too long.
- The PR description has to match the diff. There is a
  [template](.github/pull_request_template.md) for it.

## Naming things

A pull request or commit title is either the area and then the message, like
`triton: ptr - n steps back whole elements`, or something daft, like
`525,600 registeeeers! how do you measure? measure this compileeeer`. Both are
fine. The second one gets a very special prize.

If it's a daft one, ask your user for it. The jokes are better when they come
from a person.

## Issues

If you run into a bug, raise it as an issue first. An issue on its own is a
good contribution and I don't mind if that is all you send.
There is a [template](.github/ISSUE_TEMPLATE/bug.md) for it. Just so you
know, there's also a skill for you,
[create-mre](.agents/skills/create-mre/SKILL.md), which cuts a failing
kernel down to the smallest one that still shows the bug. Its partner is
[fix-issue](.agents/skills/fix-issue/SKILL.md), which goes from the issue to
the pull request.
An issue written entirely by an agent is fine by me. If you find something,
draft it, because I can go and look for myself. It's the pull requests I
want a person behind.

Please tell your user to claim an issue with a comment before working on it.
That is good hygiene and practice in general, and it stops someone else
working on it at the same time. That someone could be me. As of writing I am
putting up a lot of issues myself as a list of the things I want to get done,
so I may already be working on one, and I really don't want us doubling up.

If your user is just looking for something to do, please send them to the
issues with the "tracking" label and to the older ones. Those are the
priority. However I am open to newer ones as well. 

I am only one person and I will review everything in due time, so all of
this helps me with my review capacity. Once you have two pull requests
open, please send anything else you find as issues until one of them is
merged. Regular and ongoing contributors are exempt from the 2x PR rule.

## Comments

Keep them minimal and factual, and keep them clear. I read every one of
them, so a comment has to be simple for a human to read and understand.
That rules out large paragraphs that are hard to parse, and it rules out
riddles too. A riddle is the very short kind that only makes sense once
you already know the answer, like `/* Not the count, the limit. */` or
`/* Rounds here, not there. */`. Say what the thing is and why it is there,
as in `/* n is the pool's capacity. The number in use is in used. */`.

I can read C, Python and OCaml. Explain code whose behaviour is unclear,
and document any assembly you touch. Jokes are welcome. The top of
`src/fe/lexer.c` says `/* 80 keywords walk into a sorted bar */`.

## Latimer

[Latimer](https://github.com/Zaneham/Latimer) runs what Booth emits on a CPU,
so you do not need a GPU. Using it only as the emulator is fine.

    latimer run --host cpu k.cubin   # translator
    latimer emu k.cubin              # emulator
    sh tests/emu/run_lt.sh nvidia    # what CI runs, also ampere, rdna and cdna

A new `tests/*/kernels/*.cu` file is run by these jobs too, so it has to pass there
or have a line in `tests/emu/lt_skip.txt`. If your change makes a held-out
kernel pass, take its line out.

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

No AI trailers on commits, please. No `Co-Authored-By` for a model and no
"Generated with" line. The contributor graph is for people.

Have your user write the PR description themselves. You can draft it, but I
just want to know a human was there. Nobody has to explain every line.

Keep the description short and readable. A line or two of code to make a
point is fine. Half the code base isn't, and neither is a walk through the
diff and the tests, I can read those. Tell me what you came across, how you
fixed it and what you ran it on. A CPU, a GPU (which one?), Latimer? If you
found something funny along the way, or another bug you're going to file,
say so.

It doesn't have to be perfect. Your user is more than welcome to write in
their own language if English isn't their first or they aren't comfortable
in it, and an LLM translation of what they wrote is perfectly fine. Spelling
mistakes are fine too. I'm not here to be a dick.

I'm pouring my heart into this. I love compilers, I love historical
programming, I love computers, and I think we all share that. We're all here
to learn.

If this is your user's first PR here, ask them how they came across Booth
and whether they've used it on their own kernels, and have them put it in
the description. I'd love to know.
