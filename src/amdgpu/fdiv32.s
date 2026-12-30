; fdiv32.s -- 32-bit float divide, v0 = v0 / v1, rounded to nearest
; AMD's own divide macro, the one v_div_scale, v_div_fmas and v_div_fixup were made for.
; Uses v2 to v6 and VCC. A routine says vcc, and that reads as vcc_lo on 32 lanes.
; Run make gcntab after a change.
fdiv32:
    v_div_scale_f32 v2, vcc, v1, v1, v0   ; b, moved up or down if the sums below would go subnormal
    v_div_scale_f32 v3, vcc, v0, v1, v0   ; a the same way, and VCC is set if the answer has to move back
    v_rcp_f32 v4, v2                      ; 1/b, good to one ulp
    v_fma_f32 v5, -v2, v4, 1.0            ; 1 - b/b, which is how far off that was
    v_fma_f32 v4, v5, v4, v4              ; one Newton step, now 1/b is as good as a float gets
    v_mul_f32 v5, v3, v4                  ; the quotient, give or take the last bit
    v_fma_f32 v6, -v2, v5, v3             ; a - b times that, which the fma keeps exactly
    v_div_fmas_f32 v5, v6, v4, v5         ; fold the leftover in, and move the answer back if VCC says so
    v_div_fixup_f32 v0, v5, v1, v0        ; zeros, infinities and NaNs get their proper answers
