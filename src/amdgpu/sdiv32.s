; sdiv32.s -- signed 32-bit divide, v0 = v0 / v1
; Uses v2 to v18. No masks, so one file does for 32 and 64 lanes.
; Run make gcntab after a change.
sdiv32:
    v_ashrrev_i32 v14, 31, v0          ; -1 if a is negative, else 0
    v_ashrrev_i32 v15, 31, v1          ; the same for b
    v_xor_b32 v16, v0, v14             ; flip the bits of a negative a
    v_sub_u32 v16, v16, v14            ; and add 1, so this is |a|
    v_xor_b32 v17, v1, v15             ; the same for b
    v_sub_u32 v17, v17, v15            ; |b|
    v_xor_b32 v18, v14, v15            ; -1 if the answer is negative
    v_cvt_f32_u32 v2, v17              ; |b| as a float
    v_rcp_f32 v2, v2                   ; 1/|b|, near enough
    v_mul_f32 v2, 0x4f7ffffa, v2       ; times just under 2^32, so the guess is never too big
    v_cvt_u32_f32 v3, v2               ; 2^32/|b| as an integer
    v_sub_u32 v4, 0, v17               ; -|b|, for the error and for the check on 0
    v_mul_lo_u32 v5, v4, v3            ; how far off the guess is
    v_mul_hi_u32 v5, v3, v5            ; one Newton step
    v_add_u32 v3, v3, v5               ; the better 2^32/|b|
    v_mul_hi_u32 v6, v16, v3           ; quotient, at most two short
    v_mul_lo_u32 v7, v6, v17           ; quotient times |b|
    v_sub_u32 v7, v16, v7              ; what is left over
    v_sub_u32 v8, v7, v17              ; take |b| off, this wraps if |b| was too much
    v_min_u32 v8, v7, v8               ; a wrap is huge, so the smaller one is right
    v_sub_u32 v9, v8, v17              ; again
    v_min_u32 v9, v8, v9               ; and again
    v_sub_u32 v10, v7, v8              ; |b| if the first one counted, else 0
    v_min_u32 v10, 1, v10              ; so 1 or 0
    v_sub_u32 v11, v8, v9              ; |b| if the second one counted, else 0
    v_min_u32 v11, 1, v11              ; so 1 or 0
    v_add_u32 v12, v10, v11            ; how many the guess was short
    v_add_u32 v13, v6, v12             ; the quotient, no sign yet
    v_min_u32 v13, v13, v4             ; b of 0 gives 0, no real answer is over -|b|
    v_xor_b32 v13, v13, v18            ; put the sign back
    v_sub_u32 v0, v13, v18             ; and add 1 if it was negative
