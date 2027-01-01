; pow32.s -- 32-bit float power, v2 = pow(v0, v4)
; x to the y is 2 to the (y log2 x). The log is kept as two floats, a value and what its rounding
; dropped, because y can multiply an error in it by a hundred or so. The rest is exp2 by series.
; Clobbers v0 to v9, s88, s89. Leaves VCC and EXEC alone.
; Run make gcntab after a change.

__pow32:
    v_and_b32 v1, 0x7fffffff, v0    ; a is the size of x
    v_mov_b32 v2, 0xff800000        ; minus the smallest normal
    v_xad_u32 v2, v1, 0, v2         ; negative when a is a denormal or zero
    v_ashrrev_i32 v2, 31, v2        ; as a mask
    v_mul_f32 v3, 0x4b800000, v1    ; a denormal comes up 24 places so it has a proper exponent
    v_bfi_b32 v1, v2, v3, v1        ; only where it was one
    v_and_b32 v2, 0xffffffe8, v2    ; and owes 24 off the exponent
    v_mov_b32 v3, 0xc0cafb0d        ; minus the bits of root a half
    v_xad_u32 v1, v1, 0, v3         ; a's bits measured from root a half
    v_ashrrev_i32 v3, 23, v1        ; the exponent, chosen so the fraction m runs from root a half to root two
    v_xad_u32 v2, v3, 0, v2         ; less the 24 where owed
    v_cvt_f32_i32 v2, v2            ; as a float
    v_and_b32 v1, 0x007fffff, v1    ; the fraction bits
    v_mov_b32 v3, 0x3f3504f3        ; root a half again
    v_xad_u32 v1, v1, 0, v3         ; m, a float near one
    v_add_f32 v3, -1.0, v1          ; m - 1, exact
    v_add_f32 v5, 1.0, v1           ; m + 1, rounded
    v_add_f32 v6, -1.0, v5          ; and what the rounding dropped
    v_sub_f32 v1, v1, v6            ; kept as a second word
    v_rcp_f32 v6, v5                ; one over m + 1
    v_mul_f32 v7, v3, v6            ; s = (m - 1)/(m + 1), ln m is 2s(1 + s^2/3 + s^4/5 ...)
    v_fma_f32 v3, -v7, v5, v3       ; what the quotient missed
    v_fma_f32 v1, -v7, v1, v3       ; counting the dropped part of m + 1
    v_mul_f32 v1, v1, v6            ; s's second word
    v_mul_f32 v3, v7, v7            ; q = s squared
    v_fma_f32 v5, v7, v7, -v3       ; its rounding error, exactly
    v_add_f32 v6, v7, v7            ; 2s
    v_fma_f32 v5, v6, v1, v5        ; and the cross term, q's second word
    v_mov_b32 v6, 0x3eaaaaab        ; a third
    v_mul_f32 v8, v3, v6            ; q/3, the one series term big enough to need two words
    v_fma_f32 v9, v3, v6, -v8       ; its rounding error
    v_fma_f32 v5, v5, v6, v9        ; q's second word's share
    v_mov_b32 v6, 0xb22aaaab        ; what a float third is short of a third
    v_fma_f32 v5, v3, v6, v5        ; its share
    v_mov_b32 v6, 0x3d888889        ; the rest of the series, small enough for one word, 1/15 first
    v_mov_b32 v9, 0x3d9d89d9        ; 1/13
    v_fma_f32 v6, v6, v3, v9        ; Horner
    v_mov_b32 v9, 0x3dba2e8c        ; 1/11
    v_fma_f32 v6, v6, v3, v9        ; Horner
    v_mov_b32 v9, 0x3de38e39        ; 1/9
    v_fma_f32 v6, v6, v3, v9        ; Horner
    v_mov_b32 v9, 0x3e124925        ; 1/7
    v_fma_f32 v6, v6, v3, v9        ; Horner
    v_mov_b32 v9, 0x3e4ccccd        ; 1/5
    v_fma_f32 v6, v6, v3, v9        ; Horner
    v_mul_f32 v3, v3, v3            ; q squared
    v_fma_f32 v3, v6, v3, v5        ; the tail, in with the second word
    v_add_f32 v5, 1.0, v8           ; 1 + q/3, rounded
    v_sub_f32 v6, 1.0, v5           ; what that rounding dropped
    v_add_f32 v6, v6, v8            ; recovered
    v_add_f32 v3, v6, v3            ; the bracket's second word
    v_mul_f32 v6, v7, v5            ; s times the bracket
    v_fma_f32 v8, v7, v5, -v6       ; its rounding error
    v_fma_f32 v3, v7, v3, v8        ; the cross terms
    v_fma_f32 v1, v1, v5, v3        ; both of them
    v_mov_b32 v3, 0x4038aa3b        ; 2/ln 2, to turn it into a log base two
    v_mul_f32 v5, v6, v3            ; log2 m
    v_fma_f32 v7, v6, v3, -v5       ; its rounding error
    v_fma_f32 v1, v1, v3, v7        ; the second word's share
    v_mov_b32 v3, 0x33257060        ; what a float 2/ln 2 is short by
    v_fma_f32 v1, v6, v3, v1        ; its share
    v_add_f32 v3, v2, v5            ; log2 a, the exponent plus log2 m
    v_sub_f32 v2, v2, v3            ; what that sum dropped
    v_add_f32 v2, v2, v5            ; recovered
    v_add_f32 v1, v2, v1            ; log2 a's second word
    v_min_f32 v2, 0x4f800000, v4    ; past 2^32 either way the answer has long since saturated
    v_max_f32 v2, 0xcf800000, v2    ; and this keeps the product finite
    v_mul_f32 v5, v2, v3            ; y log2 a
    v_fma_f32 v3, v2, v3, -v5       ; its rounding error
    v_fma_f32 v1, v2, v1, v3        ; the second word's share
    v_min_f32 v2, 0x43480000, v5    ; 200 is already infinite
    v_max_f32 v2, 0xc3480000, v2    ; and -200 already zero
    v_rndne_f32 v3, v2              ; n, the whole part
    v_sub_f32 v2, v2, v3            ; the fraction, exact
    v_add_f32 v1, v2, v1            ; with the second word
    v_min_f32 v1, 1.0, v1           ; a saturated product leaves rubbish here
    v_max_f32 v1, -1.0, v1          ; so fence it
    v_cvt_i32_f32 v2, v3            ; n as an integer for the scaling
    v_mul_f32 v1, 0x3f317218, v1    ; the fraction in ln 2s, for e to the r
    v_mov_b32 v3, 0x39500d01        ; 1/7!, the series top term first
    v_mov_b32 v5, 0x3ab60b61        ; 1/6!
    v_fma_f32 v3, v3, v1, v5        ; Horner
    v_mov_b32 v5, 0x3c088889        ; 1/5!
    v_fma_f32 v3, v3, v1, v5        ; Horner
    v_mov_b32 v5, 0x3d2aaaab        ; 1/4!
    v_fma_f32 v3, v3, v1, v5        ; Horner
    v_mov_b32 v5, 0x3e2aaaab        ; 1/3!
    v_fma_f32 v3, v3, v1, v5        ; Horner
    v_fma_f32 v3, v3, v1, 0.5       ; 1/2!
    v_fma_f32 v3, v3, v1, 1.0       ; the r term
    v_fma_f32 v1, v3, v1, 1.0       ; 2 to the fraction
    v_ashrrev_i32 v3, 1, v2         ; half of n
    v_xad_u32 v2, v3, -1, v2        ; the other half, less one
    v_mov_b32 v5, 0x0000007f        ; the exponent bias
    v_add3_u32 v2, v2, v5, 1        ; biased, with the one back
    v_xad_u32 v3, v3, 0, v5         ; the first half biased
    v_lshlrev_b32 v3, 23, v3        ; into the exponent field, a power of two as a float
    v_lshlrev_b32 v2, 23, v2        ; and the other
    v_mul_f32 v1, v1, v3            ; exact, nothing can underflow halfway
    v_mul_f32 v1, v1, v2            ; the one rounding, or infinity
    v_and_b32 v2, 0x7fffffff, v0    ; the size of x again
    v_xad_u32 v3, v2, -1, 1         ; minus it
    v_or_b32 v3, v3, v2             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v3, 31, v3        ; all ones unless x is a zero
    v_xor_b32 v5, 0x7f800000, v2    ; a against infinity
    v_xad_u32 v6, v5, -1, 1         ; minus it
    v_or_b32 v5, v6, v5             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v5, 31, v5        ; all ones unless x is an infinity
    v_and_b32 v5, v3, v5            ; x is neither
    v_ashrrev_i32 v6, 31, v4        ; all ones for a negative y
    v_xor_b32 v3, v3, v6            ; a zero to a positive power, or an infinity to a negative one, is zero
    v_and_b32 v3, 0x7f800000, v3    ; the other way about it is infinity
    v_bfi_b32 v1, v5, v1, v3        ; so those two skip the sums
    v_trunc_f32 v3, v4              ; y without its fraction
    v_xor_b32 v3, v3, v4            ; the same bits means y is whole
    v_xad_u32 v6, v3, -1, 1         ; minus it
    v_or_b32 v3, v6, v3             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v3, 31, v3        ; all ones when y has a fraction
    v_mul_f32 v6, 0.5, v4           ; half of y
    v_trunc_f32 v7, v6              ; without its fraction
    v_xor_b32 v6, v7, v6            ; differs when y is odd, or not whole
    v_xad_u32 v7, v6, -1, 1         ; minus it
    v_or_b32 v6, v7, v6             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v6, 31, v6        ; as a mask
    v_bfi_b32 v6, v3, 0, v6         ; odd and whole
    v_ashrrev_i32 v7, 31, v0        ; all ones for a negative x
    v_and_b32 v6, v7, v6            ; a negative x to an odd power
    v_and_b32 v6, 0x80000000, v6    ; is negative
    v_or_b32 v1, v1, v6             ; so the sign goes on
    v_and_b32 v3, v7, v3            ; a negative x to a power that is not whole
    v_and_b32 v3, v3, v5            ; has no answer, the zeros and infinities aside
    v_mov_b32 v5, 0x7f800001        ; one past infinity
    v_xad_u32 v2, v2, -1, v5        ; negative when x is a NaN
    v_ashrrev_i32 v2, 31, v2        ; as a mask
    v_or_b32 v2, v3, v2             ; that has no answer either
    v_and_b32 v3, 0x7fffffff, v4    ; the size of y
    v_xad_u32 v4, v3, -1, v5        ; negative when y is a NaN
    v_ashrrev_i32 v4, 31, v4        ; as a mask
    v_or_b32 v2, v2, v4             ; nor that
    v_mov_b32 v4, 0x7fc00000        ; a quiet NaN
    v_bfi_b32 v1, v2, v4, v1        ; for all three
    v_xad_u32 v2, v3, -1, 1         ; minus it
    v_or_b32 v2, v2, v3             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v2, 31, v2        ; all ones unless y is a zero
    v_xor_b32 v0, 0x3f800000, v0    ; x against one
    v_xad_u32 v3, v0, -1, 1         ; minus it
    v_or_b32 v0, v3, v0             ; one or the other has the top bit unless it is zero
    v_ashrrev_i32 v0, 31, v0        ; all ones unless x is one
    v_and_b32 v0, v2, v0            ; anything to the zero, and one to anything, is one
    v_mov_b32 v2, 0x3f800000        ; one
    v_bfi_b32 v2, v0, v1, v2        ; whatever came before
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
