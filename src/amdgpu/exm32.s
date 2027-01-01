; exm32.s -- 32-bit float e to the x less one, v2 = expm1(v0)
; Under one it is the series, which keeps a small x whole. From one up it is e to the x by range
; reduction and series, less one.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__exm32:
    v_and_b32 v1, 0x7fffffff, v0    ; the size of x
    v_mov_b32 v2, 0x2f309231        ; under one it is the series x + x^2/2! + ..., 1/13! first
    v_mov_b32 v3, 0x310f76c7        ; 1/12!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x32d7322b        ; 1/11!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3493f27e        ; 1/10!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3638ef1d        ; 1/9!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x37d00d01        ; 1/8!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x39500d01        ; 1/7!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3ab60b61        ; 1/6!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3c088889        ; 1/5!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3d2aaaab        ; 1/4!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_mov_b32 v3, 0x3e2aaaab        ; 1/3!
    v_fma_f32 v2, v2, v0, v3        ; Horner
    v_fma_f32 v2, v2, v0, 0.5       ; 1/2!
    v_mul_f32 v2, v2, v0            ; times x
    v_fma_f32 v2, v2, v0, v0        ; x + x times that, so a tiny x comes back as itself
    v_min_f32 v3, 0x42c80000, v0    ; past 100 it is infinite anyway
    v_max_f32 v3, 0xc2200000, v3    ; and under -40 it is minus one
    v_mul_f32 v4, 0x3fb8aa3b, v3    ; from one up it is e to the x, less one, x in ln 2s first
    v_rndne_f32 v4, v4              ; n, the nearest whole one
    v_cvt_i32_f32 v5, v4            ; as an integer for the scaling
    v_mov_b32 v6, 0x3f317200        ; ln 2, the top bits, short enough that n times it is exact
    v_fma_f32 v3, -v4, v6, v3       ; x less n of those
    v_mov_b32 v6, 0x35bfbe8e        ; the rest of ln 2
    v_fma_f32 v3, -v4, v6, v3       ; r, within half a ln 2 of zero
    v_mov_b32 v4, 0x39500d01        ; 1/7!, the series for e to the r
    v_mov_b32 v6, 0x3ab60b61        ; 1/6!
    v_fma_f32 v4, v4, v3, v6        ; Horner
    v_mov_b32 v6, 0x3c088889        ; 1/5!
    v_fma_f32 v4, v4, v3, v6        ; Horner
    v_mov_b32 v6, 0x3d2aaaab        ; 1/4!
    v_fma_f32 v4, v4, v3, v6        ; Horner
    v_mov_b32 v6, 0x3e2aaaab        ; 1/3!
    v_fma_f32 v4, v4, v3, v6        ; Horner
    v_fma_f32 v4, v4, v3, 0.5       ; 1/2!
    v_fma_f32 v4, v4, v3, 1.0       ; the r term
    v_fma_f32 v3, v4, v3, 1.0       ; e to the r
    v_ashrrev_i32 v4, 1, v5         ; half of n
    v_xad_u32 v5, v4, -1, v5        ; the other half, less one
    v_mov_b32 v6, 0x0000007f        ; the exponent bias
    v_add3_u32 v5, v5, v6, 1        ; biased, with the one back
    v_xad_u32 v4, v4, 0, v6         ; the first half biased
    v_lshlrev_b32 v4, 23, v4        ; a power of two as a float
    v_lshlrev_b32 v5, 23, v5        ; and the other
    v_mul_f32 v3, v3, v4            ; exact
    v_mul_f32 v3, v3, v5            ; e to the x, or infinity
    v_add_f32 v3, -1.0, v3          ; less one
    v_mov_b32 v4, 0xc0800000        ; minus the bits of one
    v_xad_u32 v4, v1, 0, v4         ; negative when the size of x is under one
    v_ashrrev_i32 v4, 31, v4        ; as a mask
    v_bfi_b32 v2, v4, v2, v3        ; the series there, the other elsewhere
    v_and_b32 v3, 0x80000000, v0    ; the answer has x's sign
    v_or_b32 v2, v2, v3             ; which only a minus zero would have lost
    v_mov_b32 v3, 0x7f800001        ; one past infinity
    v_xad_u32 v1, v1, -1, v3        ; negative only for a NaN
    v_ashrrev_i32 v1, 31, v1        ; as a mask
    v_bfi_b32 v2, v1, v0, v2        ; a NaN goes back as it came
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
