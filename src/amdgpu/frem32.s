; frem32.s -- 32-bit float remainder, v2 = fmod(v0, v4), exact
; Long division a bit at a time, every subtract one a float keeps exactly.
; Clobbers v1 to v9, s86, s88, s89 and SCC. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__frem32:
    v_mov_b32 v6, 0x7fffffff        ; everything but the sign
    v_and_b32 v7, v6, v0            ; a is the size of x, and it becomes the remainder
    v_and_b32 v4, v6, v4            ; b is the size of y
    v_xor_b32 v9, v7, v0            ; x's sign, the answer wears it
    v_mov_b32 v6, 0x7f800000        ; infinity, and as a bit pattern every NaN sits above it
    v_xad_u32 v8, v7, -1, v6        ; negative when x is an infinity or a NaN
    v_xad_u32 v5, v4, -1, v6        ; the same sum for y
    v_add3_u32 v5, v5, 1, 0         ; one more, so an infinite y passes and only a NaN goes negative
    v_add3_u32 v1, v4, -1, 0        ; negative when y is zero
    v_or_b32 v8, v8, v5             ; any of the three
    v_or_b32 v8, v8, v1             ; means there is no remainder to give
    v_ashrrev_i32 v8, 31, v8        ; spread it into a mask for the end
    v_mov_b32 v5, v4                ; t starts at b
    s_mov_b32 s86, 276              ; 277 goes, the most doublings two floats can be apart

.Lup:
    v_add_f32 v6, v5, v5            ; twice t, exact or infinite
    v_xad_u32 v1, v7, -1, v6        ; floats that are not negative order like integers, so this is negative when it still fits under a
    v_ashrrev_i32 v1, 31, v1        ; as a mask
    v_bfi_b32 v5, v1, v6, v5        ; take the bigger t where it fits
    s_sub_u32 s86, s86, 1           ; every lane does the same count, so a scalar will do
    s_cbranch_scc0 .Lup             ; round again until the count borrows

    s_mov_b32 s86, 277              ; 278 goes, one for every place t can stand
.Ldn:
    v_xad_u32 v1, v7, -1, v5        ; negative when t fits under a
    v_ashrrev_i32 v1, 31, v1        ; as a mask
    v_sub_f32 v6, v7, v5            ; a less t, exact because t <= a < 2t
    v_bfi_b32 v7, v1, v6, v7        ; keep it where t fitted
    v_mul_f32 v6, 0.5, v5           ; t comes down a place
    v_max_f32 v5, v6, v4            ; and stops at b
    s_sub_u32 s86, s86, 1           ; the count again
    s_cbranch_scc0 .Ldn             ; round again until it borrows

    v_or_b32 v2, v7, v9             ; what is left, with x's sign
    v_mov_b32 v6, 0x7fc00000        ; a quiet NaN
    v_bfi_b32 v2, v8, v6, v2        ; for the cases that have no answer
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
