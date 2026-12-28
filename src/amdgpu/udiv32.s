; udiv32.s -- unsigned 32-bit divide, v0 = v0 / v1
; Uses v2 to v13. No masks, so one file does for 32 and 64 lanes.
; Run make gcntab after a change.
udiv32:
    v_cvt_f32_u32 v2, v1               ; b as a float
    v_rcp_f32 v2, v2                   ; 1/b, near enough
    v_mul_f32 v2, 0x4f7ffffa, v2       ; times just under 2^32, so the guess is never too big
    v_cvt_u32_f32 v3, v2               ; 2^32/b as an integer
    v_sub_u32 v4, 0, v1                ; -b, for the error and for the last line
    v_mul_lo_u32 v5, v4, v3            ; how far off the guess is
    v_mul_hi_u32 v5, v3, v5            ; one Newton step
    v_add_u32 v3, v3, v5               ; the better 2^32/b
    v_mul_hi_u32 v6, v0, v3            ; quotient, at most two short
    v_mul_lo_u32 v7, v6, v1            ; quotient times b
    v_sub_u32 v7, v0, v7               ; what is left over
    v_sub_u32 v8, v7, v1               ; take b off, this wraps if b was too much
    v_min_u32 v8, v7, v8               ; a wrap is huge, so the smaller one is right
    v_sub_u32 v9, v8, v1               ; again
    v_min_u32 v9, v8, v9               ; and again
    v_sub_u32 v10, v7, v8              ; b if the first one counted, else 0
    v_min_u32 v10, 1, v10              ; so 1 or 0
    v_sub_u32 v11, v8, v9              ; b if the second one counted, else 0
    v_min_u32 v11, 1, v11              ; so 1 or 0
    v_add_u32 v12, v10, v11            ; how many the guess was short
    v_add_u32 v13, v6, v12             ; the quotient
    v_min_u32 v0, v13, v4              ; b of 0 gives 0, no real answer is over -b
