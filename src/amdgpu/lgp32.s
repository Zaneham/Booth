; lgp32.s -- 32-bit float ln(1 + x), v2 = log1p(v0)
; 1 + x rounds, so the part the rounding dropped is put back over u. v_log_f32 does the log.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__lgp32:
    v_and_b32 v1, 0x7fffffff, v0    ; the size of x
    v_add_f32 v2, 1.0, v0           ; u is 1 + x, rounded
    v_add_f32 v3, -1.0, v2          ; u - 1, exact
    v_sub_f32 v3, v0, v3            ; what the rounding of 1 + x dropped
    v_mov_b32 v4, 0xb4000000        ; minus the bits of 2^25
    v_xad_u32 v1, v1, 0, v4         ; negative when x is small enough for that to mean anything
    v_ashrrev_i32 v1, 31, v1        ; as a mask
    v_and_b32 v1, v3, v1            ; past 2^25, and for an infinity, there is nothing to put back
    v_max_f32 v3, 0x33800000, v2    ; u is zero at x = -1, keep the divide finite
    v_rcp_f32 v3, v3                ; one over u
    v_mul_f32 v1, v1, v3            ; ln(1 + x) is ln u plus the dropped part over u
    v_log_f32 v2, v2                ; log2 u, minus infinity at x = -1 and a NaN below it
    v_mov_b32 v3, 0x3f317200        ; ln 2, the top bits
    v_mov_b32 v4, 0x35bfbe8e        ; the rest of ln 2
    v_fma_f32 v1, v2, v4, v1        ; the small parts together
    v_fma_f32 v1, v2, v3, v1        ; ln u, with them
    v_and_b32 v0, 0x80000000, v0    ; the answer has x's sign
    v_or_b32 v2, v1, v0             ; which only a minus zero would have lost
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
