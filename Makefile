CC      = gcc
CF_PROT := $(shell echo 'int main(void){return 0;}' | $(CC) -x c - -fcf-protection -c -o /dev/null >/dev/null 2>&1 && echo -fcf-protection)

# do you have a flag?
# Per-compiler flags. Clang has no -Wstack-usage or -Wredundant-decls, and it
# flags the va_list wrappers that GCC's -Wformat=2 lets through.
CLANG   := $(shell $(CC) --version 2>/dev/null | grep -i clang)
ifeq ($(CLANG),)
  CC_WARN = -Werror -Wstack-usage=4096 -Wno-error=stack-usage= -Wredundant-decls
else
  CC_WARN = -Werror -Wno-format-nonliteral -Wno-unused-command-line-argument
endif

# Empty for a normal build. `make coverage` sets it, last so its -O0 wins.
COVFLAGS =

CFLAGS  = -std=c99 -MMD -MP -Wall -Wextra -pedantic -O2 \
          -Wshadow -Wstrict-prototypes -Wmissing-prototypes \
          -Wformat=2 -Wundef -Wcast-align -Wnull-dereference \
          -Wconversion -Wold-style-definition \
          -Wdouble-promotion -Wswitch-enum -Wwrite-strings \
          -D_FORTIFY_SOURCE=2 -fstack-protector-strong -fPIE $(CF_PROT) \
          $(CC_WARN) \
          -Isrc -Isrc/fe -Isrc/ir -Isrc/tdf -Isrc/backend -Isrc/amdgpu -Isrc/tensix -Isrc/nvidia -Isrc/metal -Isrc/intel -Isrc/triton -Isrc/cpu -Isrc/build -Isrc/exec -Isrc/host -Iruntime/include \
          $(COVFLAGS)
LDFLAGS = -pie
LIBS    = -lm
# Linux/ELF only: -Wl,-z,relro,-z,now -Wl,-z,noexecstack

# Host-side launchers, linked into trunner and never into kath. -ldl is named
# for Linux only because macOS keeps dlopen in libSystem. lf_gpu is LFortran's
# GPU offload ABI over nv_rt, kept here so the strict build checks it.
UNAME_S := $(shell uname -s 2>/dev/null)

# One object dir per host, so a Git Bash build and a WSL build in the same
# checkout don't mix COFF and ELF.
OBJDIR  := build/$(UNAME_S)

HOSTRT   = $(OBJDIR)/runtime/host/cuda/nv_rt.o \
           $(OBJDIR)/runtime/host/cuda/lf_gpu.o
DL_LIB   =
ifeq ($(UNAME_S),Linux)
  HOSTRT += $(OBJDIR)/runtime/host/hsa/bc_runtime.o
  DL_LIB  = -ldl
endif

# lf_gpu_hsa is the AMD sibling of lf_gpu with the same symbols, so it is only
# compiled (Linux) and never put in HOSTRT.
ALT_RT =
ifeq ($(UNAME_S),Linux)
  ALT_RT = $(OBJDIR)/runtime/host/hsa/lf_gpu_hsa.o
endif

SOURCES = src/main.c src/kauri_impl.c \
          src/fe/bc_err.c src/fe/bc_render.c src/fe/preproc.c src/fe/lexer.c src/fe/parser.c src/fe/sema.c \
          src/ir/bir.c src/ir/bir_print.c src/ir/bir_lower.c src/ir/bir_mem2reg.c src/ir/bir_cfold.c src/ir/bir_dce.c src/ir/bir_cse.c src/ir/bir_licm.c src/ir/bir_struct.c src/ir/bir_insert.c src/ir/bir_sroa.c src/ir/bir_inline.c src/ir/bir_wide.c src/ir/bir_prim.c \
          src/tdf/tdf.c src/tdf/tdf_lower.c src/tdf/tdf_fission.c src/tdf/tdf_place.c src/tdf/tdf_noc.c \
          src/backend/backends.c \
          src/build/booth_build.c src/build/bir_parse.c \
          src/amdgpu/amd_rplan.c src/amdgpu/isel.c src/amdgpu/emit.c src/amdgpu/ra_ssa.c src/amdgpu/encode.c src/amdgpu/gdis.c src/amdgpu/gasm.c src/amdgpu/gcntab.c src/amdgpu/enc_tab.c src/amdgpu/sched.c src/amdgpu/verify.c src/amdgpu/amd_be.c \
          src/tensix/isel.c src/tensix/emit.c src/tensix/coarsen.c src/tensix/datamov.c src/tensix/noc.c \
          src/tensix/rv_enc.c src/tensix/rv_buf.c src/tensix/rv_elf.c src/tensix/rv_isel.c src/tensix/tensix_be.c src/cpu/cpu_emit.c src/cpu/cpu_ra.c src/cpu/cpu_elf.c src/cpu/rv64_emit.c src/cpu/rv64_elf.c src/cpu/cpu_be.c src/cpu/cx_feat.c src/cpu/cx_dot.c src/cpu/cx_loop.c \
          src/nvidia/isel.c src/nvidia/emit.c src/nvidia/nv_be.c src/nvidia/emit_sass.c src/nvidia/verify.c \
          src/nvidia/lt_nvi.c src/nvidia/lt_nv.c src/nvidia/lt_nvcf.c src/nvidia/nv_note.c src/nvidia/sastab.c \
          src/metal/emit.c src/metal/metal_be.c \
          src/intel/emit.c src/intel/intel_be.c \
          src/triton/lex.c src/triton/parse.c src/triton/sema.c src/triton/lower.c \
          src/exec/execs.c src/exec/cpu_exec.c src/exec/booth_run.c src/exec/verbs.c \
          src/host/hgen.c \
          runtime/host/cuda/nv_rt.c runtime/host/cuda/nv_exec.c

ASMSRC  = src/exec/ce_x64.S src/exec/ce_rv64.S src/cpu/cx_id.S src/cpu/cx_dotv.S
OBJECTS = $(SOURCES:%.c=$(OBJDIR)/%.o) $(ASMSRC:%.S=$(OBJDIR)/%.o)
TARGET  = kath

# The examples and the NVIDIA harness: compiled, never linked, so they meet the
# strict flags without libhsa or libcuda.
EXAMPLE_SRC = $(wildcard examples/*.c)
HOSTCHK     = $(OBJDIR)/tests/nvidia/tnv_rt.o $(OBJDIR)/tests/nvidia/tnv_sass.o $(OBJDIR)/tests/nvidia/tnv_i1.o $(OBJDIR)/tests/nvidia/tnv_bstr.o $(OBJDIR)/tests/nvidia/tnv_sret.o $(OBJDIR)/tests/nvidia/tnv_call.o $(OBJDIR)/tests/nvidia/tnv_grid.o $(OBJDIR)/tests/nvidia/gpu_tid.o $(OBJDIR)/tests/nvidia/gpu_mma.o $(OBJDIR)/tests/nvidia/gpu_wmma.o $(OBJDIR)/tests/nvidia/gpu_hcvt.o $(patsubst examples/%.c,$(OBJDIR)/examples/%.o,$(EXAMPLE_SRC))
all: $(TARGET) $(ALT_RT) $(HOSTCHK)

$(TARGET): $(OBJECTS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LIBS) $(DL_LIB)

$(OBJDIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) -c $< -o $@

# ---- Test Suite ----
TCFLAGS = -std=c99 -MMD -MP -D_POSIX_C_SOURCE=200809L -Wall -Wextra -O0 -g -Itests/harness \
          -Isrc -Isrc/fe -Isrc/ir -Isrc/tdf -Isrc/backend -Isrc/amdgpu -Isrc/tensix -Isrc/nvidia -Isrc/metal -Isrc/intel -Isrc/triton -Isrc/cpu -Isrc/build -Isrc/exec \
          -Iruntime/include $(COVFLAGS)
TSRC    = tests/harness/tmain.c tests/shared/tsmoke.c tests/shared/tcomp.c tests/amdgpu/tenc.c \
          tests/amdgpu/tasy.c \
          tests/fe/ttabs.c tests/fe/ttypes.c tests/fe/terrs.c tests/fe/tphase.c \
          tests/ir/tdce.c \
          tests/ir/tcfold.c \
          tests/ir/tcse.c \
          tests/ir/tstruct.c \
          tests/amdgpu/tinsert.c \
          tests/ir/tsroa.c \
          tests/ir/tinline.c \
          tests/amdgpu/tsched.c \
          tests/amdgpu/twarpsize.c \
          tests/exec/tabend.c \
          tests/amdgpu/tregalloc.c \
          tests/amdgpu/tra_ssa.c \
          tests/amdgpu/tguard.c \
          tests/triton/ttriton.c \
          tests/shared/tmma.c \
          tests/tdf/ttdf.c \
          tests/tensix/ttmc.c \
          tests/tensix/trv_enc.c tests/tensix/trv_buf.c tests/tensix/trv_elf.c tests/tensix/trv_isel.c \
          tests/nvidia/tcbsync.c \
          tests/exec/tsoft_fp.c \
          tests/exec/tsysprint.c \
          tests/shared/tbackend.c \
          tests/harness/tordr.c \
          tests/nvidia/trpi.c \
          tests/shared/tiss.c tests/fe/tiss_fe.c \
          tests/nvidia/tiss_ptx.c tests/nvidia/tiss_sass.c tests/amdgpu/tiss_amd.c tests/metal/tiss_metal.c \
          tests/tensix/tiss_tensix.c tests/cpu/tiss_cpu.c tests/ir/tiss_ir.c tests/triton/tiss_tri.c \
          tests/host/tiss_cuda.c tests/host/tiss_hip.c tests/ocaml/tiss_ocaml.c \
          tests/intel/tiss_intel.c \
          tests/cpu/tdif.c \
          tests/ir/tbir.c \
          tests/ocaml/tocm.c \
          tests/fe/tpack.c \
          tests/fe/tmtu.c \
          tests/nvidia/tcxp.c \
          tests/fe/ttpl.c \
          tests/fe/tvec.c \
          tests/fe/tref.c tests/fe/ttyc.c tests/fe/tcpp.c \
          tests/fe/tmof.c tests/fe/tasm.c tests/host/thost.c tests/cpu/tcpu.c

TOBJS   = $(TSRC:%.c=$(OBJDIR)/%.o)
COBJS   = $(OBJDIR)/src/kauri_impl.o $(OBJDIR)/src/ir/bir.o $(OBJDIR)/src/ir/bir_print.o $(OBJDIR)/src/ir/bir_lower.o $(OBJDIR)/src/ir/bir_mem2reg.o $(OBJDIR)/src/ir/bir_cfold.o $(OBJDIR)/src/ir/bir_dce.o $(OBJDIR)/src/ir/bir_cse.o $(OBJDIR)/src/ir/bir_licm.o $(OBJDIR)/src/ir/bir_struct.o $(OBJDIR)/src/ir/bir_insert.o $(OBJDIR)/src/ir/bir_sroa.o $(OBJDIR)/src/ir/bir_inline.o $(OBJDIR)/src/ir/bir_wide.o $(OBJDIR)/src/ir/bir_prim.o \
          $(OBJDIR)/src/tdf/tdf.o $(OBJDIR)/src/tdf/tdf_lower.o $(OBJDIR)/src/tdf/tdf_fission.o $(OBJDIR)/src/tdf/tdf_place.o $(OBJDIR)/src/tdf/tdf_noc.o \
          $(OBJDIR)/src/tensix/rv_enc.o $(OBJDIR)/src/tensix/rv_buf.o $(OBJDIR)/src/tensix/rv_elf.o $(OBJDIR)/src/tensix/rv_isel.o $(OBJDIR)/src/tensix/noc.o $(OBJDIR)/src/tensix/emit.o \
          $(OBJDIR)/runtime/device/soft_fp.o $(OBJDIR)/runtime/host/sysprint.o \
          $(OBJDIR)/src/amdgpu/amd_rplan.o $(OBJDIR)/src/amdgpu/encode.o $(OBJDIR)/src/amdgpu/gdis.o $(OBJDIR)/src/amdgpu/gasm.o $(OBJDIR)/src/amdgpu/gcntab.o $(OBJDIR)/src/amdgpu/enc_tab.o $(OBJDIR)/src/amdgpu/isel.o $(OBJDIR)/src/amdgpu/emit.o $(OBJDIR)/src/amdgpu/ra_ssa.o $(OBJDIR)/src/amdgpu/sched.o $(OBJDIR)/src/amdgpu/verify.o \
          $(OBJDIR)/src/fe/bc_err.o $(OBJDIR)/src/fe/lexer.o $(OBJDIR)/src/fe/parser.o $(OBJDIR)/src/fe/preproc.o $(OBJDIR)/src/fe/sema.o \
          $(OBJDIR)/runtime/host/bc_abend.o $(HOSTRT) \
          $(OBJDIR)/src/backend/backends.o \
          $(OBJDIR)/src/host/hgen.o \
          $(OBJDIR)/src/amdgpu/amd_be.o $(OBJDIR)/src/nvidia/nv_be.o \
          $(OBJDIR)/src/tensix/tensix_be.o $(OBJDIR)/src/cpu/cpu_be.o \
          $(OBJDIR)/src/metal/metal_be.o $(OBJDIR)/src/intel/intel_be.o \
          $(OBJDIR)/src/nvidia/isel.o $(OBJDIR)/src/nvidia/emit.o $(OBJDIR)/src/nvidia/emit_sass.o $(OBJDIR)/src/nvidia/verify.o \
          $(OBJDIR)/src/nvidia/lt_nvi.o $(OBJDIR)/src/nvidia/lt_nv.o $(OBJDIR)/src/nvidia/lt_nvcf.o $(OBJDIR)/src/nvidia/nv_note.o $(OBJDIR)/src/nvidia/sastab.o \
          $(OBJDIR)/src/cpu/cpu_emit.o $(OBJDIR)/src/cpu/cpu_ra.o $(OBJDIR)/src/cpu/cpu_elf.o \
          $(OBJDIR)/src/cpu/rv64_emit.o $(OBJDIR)/src/cpu/rv64_elf.o \
          $(OBJDIR)/src/cpu/cx_feat.o $(OBJDIR)/src/cpu/cx_dot.o $(OBJDIR)/src/cpu/cx_loop.o $(OBJDIR)/src/cpu/cx_id.o $(OBJDIR)/src/cpu/cx_dotv.o \
          $(OBJDIR)/src/tensix/isel.o $(OBJDIR)/src/tensix/coarsen.o $(OBJDIR)/src/tensix/datamov.o \
          $(OBJDIR)/src/metal/emit.o $(OBJDIR)/src/intel/emit.o

rules:
	@sh tests/tools/rules.sh ratchet

LTAS ?= ltas
SASRC = udiv32 urem32 sdiv32 srem32 fdiv32 frem32

sastab:
	@{ echo '/* Generated by make sastab from the .s files here. Do not edit.'; \
	echo " * If you edit this file you're a dingus, it's generated with Latimer. */"; \
	echo; echo '#include "lt_nv.h"'; \
	for f in $(SASRC); do \
	  $(LTAS) src/nvidia/$$f.s $$f.bin || exit 1; \
	  n=$${f%32}; \
	  printf '\nstatic const uint64_t W_%s[] = {\n' $$n; \
	  od -An -v -tx8 -w16 $$f.bin | awk '{print "    0x"$$1"u, 0x"$$2"u,"}'; \
	  printf '};\n\nconst lt_nvsr_t lt_nv%s = { W_%s, sizeof W_%s / 16u };\n' $$n $$n $$n; \
	  rm -f $$f.bin; \
	done; } > sastab.tmp && mv sastab.tmp src/nvidia/sastab.c

GCNSRC = udiv32 urem32 sdiv32 srem32 fdiv32 udiv64 urem64 sdiv64 srem64 frem32 tanh32 sin32 cos32 exp32 pow32 erf32 exm32 lgp32

gcntab:
	@{ echo '/* Generated by make gcntab from the .s files here. Do not edit. */'; \
	echo; echo '#include "encode.h"'; echo; echo 'const amd_rtn_t amd_rtns[] = {'; \
	for f in $(GCNSRC); do \
	  printf '    { "%s",\n' $$f; \
	  awk '{sub(/[ \t]*;.*/, ""); sub(/^[ \t]+/, "")} $$0 != "" {printf "      %c%s%cn%c%c", 34, $$0, 92, 34, 10}' src/amdgpu/$$f.s; \
	  echo '    },'; \
	done; echo '};'; echo; \
	echo 'const uint32_t amd_nrtn = sizeof amd_rtns / sizeof amd_rtns[0];'; } > gcntab.tmp && mv gcntab.tmp src/amdgpu/gcntab.c

test: $(TARGET) trunner
	@sh tests/tools/rules.sh
	./trunner --all
	@sh tests/tools/mutate.sh --last

# Bends one line at a time in a scratch copy and checks the suite notices.
# See tests/tools/mutants.tbl. mutate is only what changed since MUTBASE.
MUTBASE ?= $(shell git merge-base HEAD origin/master 2>/dev/null)

mutate:
	@test -n "$(MUTBASE)" || { echo "no origin/master here, try make mutate MUTBASE=<commit>"; exit 1; }
	@was=$$(sh tests/tools/mutate.sh --sum); \
	sh tests/tools/mutate.sh --proof $(MUTBASE) && \
	sh tests/tools/mutate.sh --since $(MUTBASE) && \
	echo "$$(date +%s) $$was" > .mutlast

mutate-all:
	@was=$$(sh tests/tools/mutate.sh --sum); \
	sh tests/tools/mutate.sh && echo "$$(date +%s) $$was" > .mutlast

mutate-discover:
	sh tests/tools/mutate.sh --discover

repro: $(TARGET)
	tests/tools/reprocheck.sh

trunner: $(TOBJS) $(COBJS)
	$(CC) $(TCFLAGS) -o $@ $^ $(LIBS) $(DL_LIB)

$(OBJDIR)/tests/%.o: tests/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TCFLAGS) -c $< -o $@

$(OBJDIR)/runtime/host/%.o: runtime/host/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TCFLAGS) -c $< -o $@

hostchk: $(HOSTCHK)

$(OBJDIR)/examples/%.o: examples/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TCFLAGS) -c $< -o $@

# Target-side runtime (soft-float etc), built with host gcc so the IEEE maths
# can be host-tested.
$(OBJDIR)/runtime/device/%.o: runtime/device/%.c
	@mkdir -p $(dir $@)
	$(CC) $(TCFLAGS) -c $< -o $@

# ---- Install ----
# An install is the binary, the message catalogues and a CMake package config.
# Version comes out of the header.
PREFIX  ?= /usr/local
BINDIR   = $(DESTDIR)$(PREFIX)/bin
SHAREDIR = $(DESTDIR)$(PREFIX)/share/booth
CMAKEDIR = $(DESTDIR)$(PREFIX)/lib/cmake/Booth

# Match on the macro name: make 3.81 (macOS) treats a # inside $(shell) as a
# comment.
VER_MAJOR := $(shell awk '$$2 == "BC_VERSION_MAJOR" {print $$3}' src/barracuda.h)
VER_MINOR := $(shell awk '$$2 == "BC_VERSION_MINOR" {print $$3}' src/barracuda.h)
VER_PATCH := $(shell awk '$$2 == "BC_VERSION_PATCH" {print $$3}' src/barracuda.h)
VERSION   := $(VER_MAJOR).$(VER_MINOR).$(VER_PATCH)

# MinGW gcc appends .exe when -o names no suffix.
EXE :=
ifneq (,$(findstring MINGW,$(UNAME_S)))
  EXE := .exe
endif

install: $(TARGET)
	install -d $(BINDIR) $(SHAREDIR)/lang $(CMAKEDIR)
	install -m 755 $(TARGET)$(EXE) $(BINDIR)/$(TARGET)$(EXE)
	install -m 644 lang/*.txt $(SHAREDIR)/lang/
	sed -e 's/@BOOTH_VERSION@/$(VERSION)/g' -e 's/@BOOTH_VERSION_MAJOR@/$(VER_MAJOR)/g' \
	    -e 's/@BOOTH_VERSION_MINOR@/$(VER_MINOR)/g' \
	    cmake/BoothConfig.cmake.in > $(CMAKEDIR)/BoothConfig.cmake
	sed -e 's/@BOOTH_VERSION@/$(VERSION)/g' -e 's/@BOOTH_VERSION_MAJOR@/$(VER_MAJOR)/g' \
	    -e 's/@BOOTH_VERSION_MINOR@/$(VER_MINOR)/g' \
	    cmake/BoothConfigVersion.cmake.in > $(CMAKEDIR)/BoothConfigVersion.cmake

uninstall:
	rm -f $(BINDIR)/$(TARGET)$(EXE)
	rm -rf $(SHAREDIR) $(CMAKEDIR)

# ---- Coverage ----
# Instrumented objects get their own tree, or a later `make test` links gcov
# objects and dies on __gcov symbols.
COVDIR  := build/cov-$(UNAME_S)

# kath is instrumented too, since several tests shell out to it.
# -U_FORTIFY_SOURCE: glibc #warnings at -O0 with it set. -w: the strict set
# misfires at -O0, and the normal build is the warnings gate.
COV_CF   = --coverage -O0 -U_FORTIFY_SOURCE -w

# Clear both binaries first to force an instrumented link, and again after so
# the next plain `make` doesn't keep the instrumented ones.
coverage:
	rm -f $(TARGET) $(TARGET).exe trunner trunner.exe
	find $(COVDIR) -name '*.gcda' -delete 2>/dev/null || true
	$(MAKE) OBJDIR=$(COVDIR) COVFLAGS="$(COV_CF)" $(TARGET) trunner
	-./trunner --all
	@command -v gcovr >/dev/null 2>&1 || { echo "gcovr not found. pip install gcovr"; exit 1; }
	@mkdir -p coverage-html
	gcovr --root . --object-directory $(COVDIR) \
	      --filter 'src/' --filter 'runtime/' \
	      --exclude-unreachable-branches \
	      --print-summary --txt coverage.txt --html-details coverage-html/index.html
	rm -f $(TARGET) $(TARGET).exe trunner trunner.exe
	@echo "report: coverage.txt and coverage-html/index.html"

clean:
	rm -rf $(OBJDIR) $(COVDIR)
	rm -f $(TARGET) $(TARGET).exe trunner trunner.exe tnv_rt tnv_rt.exe tnv_sass tnv_sass.exe
	rm -rf coverage.txt coverage-html
	rm -f *.hsaco *.ptx *.spv *.metal *.elf *.bin *.ttinsn *.o
	rm -f *_host.cpp *_reader.cpp *_writer.cpp *_compute.cpp
	rm -rf tests/ocean/out

# Header deps from -MMD, so a header edit rebuilds what includes it.
-include $(OBJECTS:.o=.d) $(TOBJS:.o=.d) $(HOSTRT:.o=.d)

.PHONY: all clean test rules sastab gcntab repro mutate mutate-all mutate-discover install uninstall coverage hostchk
