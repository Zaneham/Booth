# GCN assembly

[← back to README](../README.md)

The syntax Booth prints with `--amdgpu`, reads with `kath asm` and writes with `kath dump`. It is a contract (a very fancy one at that). A line means one thing, and what it means is written here or in the references below, never decided on the day.

A man by the name of Wooddell wrote the assembler for the Voyager computer, and it had two instructions, MLD and MRD. I wrote MLD like a typical load instruction. It was not. MRD did the load. I only found out because someone emailed in a correction. So I'm writing this down now so we don't make the same mistake, and if I ever make some quirky decision, it deserves to be documented.

## The reference

Booth does a darn good job at following LLVM and AMD

- AMD's instruction set documents decide what an instruction is called.
- LLVM's AMDGPU assembler decides how a line is written.
- Where Booth differs from either, the difference is in the list below so no one is confused.

## Writing a line

    mnemonic operand, operand, ... modifier modifier ...

- Separate operands with commas and modifiers with spaces. Put the
  destination first.
- Name registers `v0` to `v255` and `s0` upwards. Write a pair as `s[4:5]`,
  and start it on an even register.
- A scalar load of four or more dwords must start its destination on a
  multiple of four, for example `s[8:11]` (MI300 §8.1, Table 38, `SDATA`).
- On a 32-lane target use `exec_lo` and `vcc_lo`. On a 64-lane one use `exec`
  and `vcc`.
- A mask kept anywhere else takes one register on a 32-lane target and a pair
  on a 64-lane one.
- Leave the destination off a compare if you want VCC.
- Write integers in decimal or `0x` hex, and floats as floats, such as `3.0`.
- Give an instruction one literal at most.
- Write an offset on a memory instruction as `offset:16`. A scalar load takes
  it as a plain number, `s_load_b64 s[4:5], s[0:1], 16`.
- Separate the counters of `s_waitcnt` with spaces, `s_waitcnt vmcnt(0)
  lgkmcnt(0)`.
- End a label with a colon, and name the label in a branch.
- Start a comment with `;` or `//`.

## A kernel's descriptor

Write it the way LLVM does, with LLVM's field names.

    .amdhsa_kernel k
        .amdhsa_next_free_vgpr 4
        .amdhsa_next_free_sgpr 9
        .amdhsa_kernarg_size 16
        .amdhsa_wavefront_size32 1
    .end_amdhsa_kernel

- Booth prints every field and leaves nothing to a default.
- Leave it off a routine that is not a kernel.

## A kernel's arguments

    .k_args k
        .k_arg offset:0 size:8 kind:global_buffer space:global
        .k_arg offset:8 size:4 kind:by_value
    .k_end

- Give each argument one `.k_arg` line and name every value.
- The `.k_` prefix marks a directive as Booth's own.
- Don't repeat the register counts, the wave size or the size of the argument
  block. They come from the descriptor.
- A line the assembler does not recognise is an error.

## An address not known yet

Use LLVM's relocation names.

    s_getpc_b64 s[2:3]
    s_add_u32 s2, s2, tbl@rel32@lo+4
    s_addc_u32 s3, s3, tbl@rel32@hi+12

## Names across chips

AMD renamed some instructions for gfx11, for example `s_load_dwordx2` became
`s_load_b64` and `global_load_dword` became `global_load_b32`.

- Use the older name on a newer chip if you like.
- Don't use the newer name on an older chip. It is refused.
- Booth prints the name AMD's document for that chip uses.

## An instruction with no name

Write it by its format and opcode. That says nothing about what it does.

    .insn sop1 0x4f, s4, s5

`kath dump` prints an unknown opcode in a known format this way, and `kath
asm` reads it back as the same bytes.

## Names Booth gives

Once someone works out what an undocumented instruction does, it gets a
mnemonic starting `k_`, a prefix AMD does not use. If AMD later names it,
Booth prints AMD's name and keeps the `k_` one as an alias.

| mnemonic | format | opcode | seen on | what it does | found |
|---|---|---|---|---|---|

There are none yet. Still workin on it, come back later

## Where Booth differs

| Booth | LLVM | why |
|---|---|---|
| prints `v_mov_b32` | prints `v_mov_b32_e32` | Booth accepts the encoding suffix and leaves it off what it prints, so hand-written code stays clean |
| `.k_args` and `.k_arg` | a block of YAML between `.amdgpu_metadata` and `.end_amdgpu_metadata` | I really don't like YAML |

## Checking a line against LLVM

Not sure how a line is read? Ask LLVM's assembler. You don't need it to build
Booth and it is not run in CI.

    echo "v_cmp_eq_u32 vcc_lo, v3, v1" | llvm-mc --triple=amdgcn-amd-amdhsa -mcpu=gfx1100 -show-encoding

The triple has to be `amdgcn-amd-amdhsa`, or LLVM refuses the
`.amdgcn_target` line Booth prints.

## Errata

These are to be put right, not kept. I'll mark off but won't remove any of the below too because it's handy to have

| Booth prints | on | LLVM | machine quirk or Booth's job |
|---|---|---|---|
| `scratch_load_dword v1, s4, off` | every target | refuses it | Booth's job |
| `scratch_store_dword v0, v1, s[4:5]` | every target | refuses it | Booth's job |
| `s_or_b64 exec, exec, s8` | gfx90a | wants the pair, `s[8:9]` | Booth's job |
| nothing for `__launch_bounds__`, so `kath asm` writes a limit of 1024 | every target | keeps the limit in its note | Booth's job. It needs a directive and hasn't got one |
| `.insn vop3 0x125, v1, v0, 0x40400000, s0` when `kath dump` reads back `v_add_nc_u32 v1, v0, 3.0` | gfx1030 and up | prints `v_add_nc_u32_e64 v1, v0, 0x40400000` | Booth's job. The bytes are right, the dump just hasn't caught up |
| `fp16_overflow 1`, `workgroup_processor_mode 0`, `memory_ordered 0` and `wavefront_size32 0` in a kernel's descriptor | gfx1030, gfx1100 and gfx1200 | sets the two modes and `wavefront_size32 1` | Booth's job, but a wait after a store has to go in first or two kernels fall over |
