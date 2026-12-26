---
name: create-mre
description: >
  Cut a kernel that Booth compiles wrongly, refuses or crashes on down to the
  smallest one that still shows it, ready to file as an issue. Triggers: MRE,
  minimal reproducible example, reduce, reproducer, miscompile, refusal.
---

# Create an MRE

The aim is the smallest kernel that still shows the bug, the command that
shows it, and a way of knowing what the right answer is.

## 1. Reproduce it

Run the original and keep the exact command and output.

    kath run kernel.cu KERNEL --cpu --grid 1 --block 8 out:o.bin:32 i32:8
    kath --nvidia-ptx kernel.cu -o k.ptx
    kath --amdgpu-bin --gfx1100 kernel.cu -o k.bin
    latimer run --host cpu -n 8 k.bin

Say which kind it is: a wrong answer, a refusal (an `error[E...]`), or a
crash.

## 2. Know the right answer

A wrong answer needs something to be wrong against. In order of preference:

- g++, with the kernel body as an ordinary C++ function called once per lane
- the C standard, quoted
- another Booth backend that gets it right, such as PTX against AMD

If you can't say what the right answer is, it isn't ready to file.

## 3. Cut it down

Remove about half of what is left that isn't near the problem, and run it
again. If the bug is still there, keep going. If it went away, put that half
back and remove a smaller piece. Stop when taking out anything else makes
the bug disappear.

Then tidy what remains. One kernel, the fewest parameters, small constants,
no includes it doesn't need, and the lowest `-O` level that still shows it.

Try the other backends and `-O0` against `-O2`. Which ones are affected is
half the diagnosis.

## 4. Check it

- the right answer still comes from the reference in step 2
- Booth still gives the same wrong answer or the same error as the original
- `kath --ir kernel.cu` on the small kernel, so you can say whether the IR
  is already wrong or only the backend's output

## 5. File it

Search the open issues first. Then use the bug template: the kernel, the
command, what you got, what you expected and how you know, the backend and
flags, the Booth commit, and which models you used.

Keep it short. The kernel and two lines of output say more than a page.
