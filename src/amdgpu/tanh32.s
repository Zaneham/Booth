; tanh32.s -- 32-bit float tanh, v2 = tanh(v0)
; Below a half it is the series, x + x^3 (-1/3 + 2/15 x^2 - 17/315 x^4 ...), which keeps tiny values whole.
; From there up it is 1 - 2/(e^2x + 1), which runs out to 1 by itself and never divides infinities.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__tanh32:
    v_mov_b32 v6, 0x7fffffff        ; everything but the sign
    v_and_b32 v7, v6, v0            ; a is the size of x, tanh is odd so the sign goes back on at the end
    v_xor_b32 v9, v7, v0            ; x's sign
    v_mul_f32 v1, 0x4038aa3b, v7    ; 2a over ln 2, v_exp works in powers of two
    v_exp_f32 v1, v1                ; e^2a, infinite for a big a and that is fine below
    v_add_f32 v1, 1.0, v1           ; e^2a + 1
    v_rcp_f32 v1, v1                ; one over it, zero once the sum is infinite
    v_add_f32 v1, v1, v1            ; 2/(e^2a + 1)
    v_sub_f32 v1, 1.0, v1           ; the answer away from zero
    v_mul_f32 v3, v7, v7            ; a squared for the series
    v_mov_b32 v4, 0x397abebc        ; 443861162/1856156927625, the x^19 term
    v_mov_b32 v5, 0xba1aac12        ; -6404582/10854718875
    v_fma_f32 v4, v4, v3, v5        ; Horner, top term first
    v_mov_b32 v5, 0x3abed1b2        ; 929569/638512875
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0x3b6b69e8        ; 21844/6081075
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0xbc11371b        ; -1382/155925
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0x3cb327a4        ; 62/2835
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0xbd5d0dd1        ; -17/315
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0x3e088889        ; 2/15
    v_fma_f32 v4, v4, v3, v5        ; next
    v_mov_b32 v5, 0xbeaaaaab        ; -1/3
    v_fma_f32 v4, v4, v3, v5        ; the whole bracket
    v_mul_f32 v4, v4, v3            ; times a squared
    v_fma_f32 v4, v4, v7, v7        ; a + a times that, so a tiny a comes back as itself
    v_mov_b32 v5, 0x3f000000        ; a half
    v_xad_u32 v5, v5, -1, v7        ; floats that are not negative order like integers, so negative means a is at most a half
    v_ashrrev_i32 v5, 31, v5        ; as a mask
    v_bfi_b32 v2, v5, v4, v1        ; the series where a is small, the other one elsewhere
    v_or_b32 v2, v2, v9             ; x's sign back on
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
