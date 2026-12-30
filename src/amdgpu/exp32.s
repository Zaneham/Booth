; exp32.s -- 32-bit float e to the x, v2 = exp(v0)
; x is n ln 2 + r with r under half a ln 2, so the answer is the series for e^r times 2^n.
; ln 2 comes off in two pieces so r keeps its low bits, and 2^n goes on as two exact powers
; so an answer down among the denormals is rounded only the once.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__exp32:
    v_min_f32 v1, 0x42c80000, v0    ; past 100 it is infinite anyway
    v_max_f32 v1, 0xc2dc0000, v1    ; and under -110 it is zero, so n stays small
    v_mul_f32 v2, 0x3fb8aa3b, v1    ; x in ln 2s
    v_rndne_f32 v2, v2              ; n, the nearest whole one
    v_cvt_i32_f32 v6, v2            ; as an integer for the scaling
    v_mov_b32 v5, 0x3f317200        ; ln 2, the top bits, short enough that n times it is exact
    v_fma_f32 v7, -v2, v5, v1       ; x less n of those
    v_mov_b32 v5, 0x35bfbe8e        ; the rest of ln 2
    v_fma_f32 v7, -v2, v5, v7       ; r, within half a ln 2 of zero
    v_mov_b32 v4, 0x39500d01        ; 1/7!, the series top term first
    v_mov_b32 v5, 0x3ab60b61        ; 1/6!
    v_fma_f32 v4, v4, v7, v5        ; Horner
    v_mov_b32 v5, 0x3c088889        ; 1/5!
    v_fma_f32 v4, v4, v7, v5        ; Horner
    v_mov_b32 v5, 0x3d2aaaab        ; 1/4!
    v_fma_f32 v4, v4, v7, v5        ; Horner
    v_mov_b32 v5, 0x3e2aaaab        ; 1/3!
    v_fma_f32 v4, v4, v7, v5        ; Horner
    v_fma_f32 v4, v4, v7, 0.5       ; 1/2!
    v_fma_f32 v4, v4, v7, 1.0       ; the r term
    v_fma_f32 v4, v4, v7, 1.0       ; e^r, somewhere between 0.7 and 1.42
    v_ashrrev_i32 v8, 1, v6         ; half of n
    v_xad_u32 v9, v8, -1, v6        ; the other half, less one
    v_mov_b32 v5, 127               ; the exponent bias
    v_add3_u32 v9, v9, v5, 1        ; biased, with the one back
    v_xad_u32 v8, v8, 0, v5         ; the first half biased
    v_lshlrev_b32 v8, 23, v8        ; into the exponent field, a power of two as a float
    v_lshlrev_b32 v9, 23, v9        ; and the other
    v_mul_f32 v4, v4, v8            ; exact, nothing can underflow halfway
    v_mul_f32 v2, v4, v9            ; the one rounding, or infinity
    v_and_b32 v3, 0x7fffffff, v0    ; the size of x
    v_mov_b32 v5, 0x7f800001        ; one past infinity
    v_xad_u32 v3, v3, -1, v5        ; negative only for a NaN
    v_ashrrev_i32 v3, 31, v3        ; as a mask
    v_bfi_b32 v2, v3, v0, v2        ; a NaN goes back as it came
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
