; erf32.s -- 32-bit float error function, v2 = erf(v0)
; Under one it is x times a polynomial in x squared. From one up it is one less erfc, and erfc is
; e to the minus x squared times a polynomial in one over x. Both polynomials are least-squares fits.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__erf32:
    v_and_b32 v1, 0x7fffffff, v0    ; a is the size of x, erf is odd so the sign goes back on at the end
    v_mul_f32 v2, v1, v1            ; a squared
    v_mov_b32 v3, 0xb3e0e9f5        ; under one it is a times a polynomial in a squared, top term first
    v_mov_b32 v4, 0x35cd76d6        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0xb77839b2        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0x38fca110        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0xba60143a        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0x3bab2dd0        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0xbcdc1671        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0x3de71791        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0xbec093a3        ; next
    v_fma_f32 v3, v3, v2, v4        ; Horner
    v_mov_b32 v4, 0x3f906ebb        ; next
    v_fma_f32 v2, v3, v2, v4        ; Horner
    v_mul_f32 v2, v2, v1            ; the answer under one, and a tiny a comes back scaled not lost
    v_min_f32 v3, 4.0, v1           ; from four up the answer is one, and this keeps the sums tame
    v_mul_f32 v4, v3, v3            ; a squared again, fenced
    v_mul_f32 v4, 0xbfb8aa3b, v4    ; minus that in ln 2s
    v_exp_f32 v4, v4                ; e to the minus a squared, v_exp is good enough as it only scales something small
    v_rcp_f32 v3, v3                ; one over a
    v_add_f32 v5, 0xbf200000, v3    ; measured from the middle of its range so the polynomial behaves
    v_mov_b32 v6, 0xbd3a9579        ; erfc times e to the a squared times a, as a polynomial in that, top term first
    v_mov_b32 v7, 0x3c55ce1e        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0x3d27863e        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbd56ac46        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0x3d350dba        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbcc4e81c        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbc24c82f        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0x3d4b17a5        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbd9fd2fd        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0x3d93aa77        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbaa9ad50        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0xbe2fb426        ; next
    v_fma_f32 v6, v6, v5, v7        ; Horner
    v_mov_b32 v7, 0x3efaa2fe        ; next
    v_fma_f32 v5, v6, v5, v7        ; Horner
    v_mul_f32 v3, v5, v3            ; over a
    v_fma_f32 v3, -v3, v4, 1.0      ; one less erfc, the answer from one up
    v_mov_b32 v4, 0xc0800000        ; minus the bits of one
    v_xad_u32 v4, v1, 0, v4         ; negative when a is under one
    v_ashrrev_i32 v4, 31, v4        ; as a mask
    v_bfi_b32 v2, v4, v2, v3        ; pick the half that applies
    v_xor_b32 v3, v1, v0            ; x's sign
    v_or_b32 v2, v2, v3             ; back on
    v_mov_b32 v3, 0x7f800001        ; one past infinity
    v_xad_u32 v1, v1, -1, v3        ; negative only for a NaN
    v_ashrrev_i32 v1, 31, v1        ; as a mask
    v_bfi_b32 v2, v1, v0, v2        ; a NaN goes back as it came
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
