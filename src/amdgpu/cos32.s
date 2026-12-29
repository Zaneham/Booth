; cos32.s -- 32-bit float cosine, v2 = cos(v0), v0 in radians
; Takes off whole quarter turns, then a short series each for sine and cosine on what is left,
; and the quarter says which one and which sign. Under 2^22 the quarter turns come off with pi/2 in
; three pieces. From there up a float is a whole number times a power of two, so the 96 bits of 2/pi
; that matter for its exponent are multiplied out as integers and nothing is lost.
; Clobbers v1 to v9, s88, s89. Leaves v0, VCC and EXEC alone.
; Run make gcntab after a change.

__cos32:
    v_and_b32 v1, 0x7fffffff, v0    ; the size of x
    v_lshrrev_b32 v2, 23, v1        ; its exponent field
    v_mov_b32 v3, 0xffffff6b        ; -149
    v_xad_u32 v2, v2, 0, v3         ; the place 2/pi is read from, x is m times 2^(this - 1)
    v_and_b32 v1, 0x007fffff, v1    ; the fraction bits
    v_or_b32 v1, 0x00800000, v1     ; with the hidden one, m as a 24-bit integer
    v_and_b32 v3, 31, v2            ; the bit within a word
    v_lshlrev_b32 v4, 26, v2        ; bit 5 of the place to the top
    v_ashrrev_i32 v4, 31, v4        ; spread into a mask
    v_lshlrev_b32 v5, 25, v2        ; bit 6 the same way
    v_ashrrev_i32 v5, 31, v5        ; spread into a mask
    v_and_b32 v2, 0xdd97b2c8, v4      ; pick word 0 or 1 of 2/pi by bit 5 of the place
    v_xor_b32 v2, 0x145f306d, v2      ; an and and an xor make a select that takes a literal
    v_and_b32 v6, 0x01227142, v4      ; the same for word 2 or 3
    v_xor_b32 v6, 0x3f84eafa, v6      ; one of those two
    v_xor_b32 v6, v2, v6             ; then between the pairs
    v_and_b32 v6, v6, v5              ; by bit 6
    v_xor_b32 v2, v2, v6             ; the word this lane starts at
    v_and_b32 v6, 0xf64c685f, v4      ; pick word 1 or 2 of 2/pi by bit 5 of the place
    v_xor_b32 v6, 0xc9c882a5, v6      ; an and and an xor make a select that takes a literal
    v_and_b32 v7, 0x25cac90b, v4      ; the same for word 3 or 4
    v_xor_b32 v7, 0x3ea69bb8, v7      ; one of those two
    v_xor_b32 v7, v6, v7             ; then between the pairs
    v_and_b32 v7, v7, v5              ; by bit 6
    v_xor_b32 v6, v6, v7             ; the word this lane starts plus 1
    v_lshlrev_b32 v2, v3, v2        ; line the first word up on the bit
    v_xad_u32 v7, v3, 31, 0         ; 31 less the bit, a shift by 32 is no shift at all so it goes in two
    v_lshrrev_b32 v8, 1, v6         ; one place
    v_lshrrev_b32 v8, v7, v8        ; and the rest, the bits that come up from the next word
    v_or_b32 v2, v2, v8             ; top word of the window
    v_mul_lo_u32 v2, v1, v2         ; m times it, whatever overflows is whole turns and can go
    v_and_b32 v8, 0x01227142, v4      ; pick word 2 or 3 of 2/pi by bit 5 of the place
    v_xor_b32 v8, 0x3f84eafa, v8      ; an and and an xor make a select that takes a literal
    v_and_b32 v9, 0x3ce420bb, v4      ; the same for word 4 or 5
    v_xor_b32 v9, 0x1b6c52b3, v9      ; one of those two
    v_xor_b32 v9, v8, v9             ; then between the pairs
    v_and_b32 v9, v9, v5              ; by bit 6
    v_xor_b32 v8, v8, v9             ; the word this lane starts plus 2
    v_lshlrev_b32 v6, v3, v6        ; the second word lined up
    v_lshrrev_b32 v9, 1, v8         ; one place
    v_xad_u32 v7, v3, 31, 0         ; 31 less the bit again
    v_lshrrev_b32 v9, v7, v9        ; the bits from the third word
    v_or_b32 v6, v6, v9             ; middle word of the window
    v_mul_hi_u32 v9, v1, v6         ; its product's top half
    v_xad_u32 v2, v2, 0, v9         ; belongs with the top word
    v_mul_lo_u32 v6, v1, v6         ; and the bottom half starts the next word down
    v_and_b32 v9, 0x25cac90b, v4      ; pick word 3 or 4 of 2/pi by bit 5 of the place
    v_xor_b32 v9, 0x3ea69bb8, v9      ; an and and an xor make a select that takes a literal
    v_and_b32 v7, 0x18425e7d, v4      ; the same for word 5 or 6
    v_xor_b32 v7, 0x27887208, v7      ; one of those two
    v_xor_b32 v7, v9, v7             ; then between the pairs
    v_and_b32 v7, v7, v5              ; by bit 6
    v_xor_b32 v9, v9, v7             ; the word this lane starts plus 3
    v_lshlrev_b32 v8, v3, v8        ; the third word lined up
    v_lshrrev_b32 v9, 1, v9         ; one place
    v_xad_u32 v7, v3, 31, 0         ; 31 less the bit again
    v_lshrrev_b32 v9, v7, v9        ; the bits from the fourth word
    v_or_b32 v8, v8, v9             ; bottom word of the window
    v_mul_hi_u32 v8, v1, v8         ; only its top half reaches the bits that are kept
    v_xad_u32 v9, v6, 0, v8         ; add it in
    v_and_b32 v7, v6, v8            ; a carry came out if both had the top bit
    v_or_b32 v6, v6, v8             ; or if either had
    v_xor_b32 v8, -1, v9            ; and the sum does not
    v_and_b32 v6, v6, v8            ; that second case
    v_or_b32 v7, v7, v6             ; either way
    v_lshrrev_b32 v7, 31, v7        ; as a one
    v_xad_u32 v2, v2, 0, v7         ; into the top word, which is now quarter turns with 30 bits of fraction
    v_mov_b32 v4, 0x20000000        ; half a quarter turn
    v_xad_u32 v3, v2, 0, v4         ; so the shift below rounds to the nearest
    v_lshrrev_b32 v5, 30, v3        ; the quadrant
    v_and_b32 v3, 0x3fffffff, v3    ; what is left of the fraction
    v_mov_b32 v4, 0xe0000000        ; less the half
    v_xad_u32 v3, v3, 0, v4         ; signed, within half a quarter turn of zero
    v_cvt_f32_i32 v3, v3            ; as a float
    v_cvt_f32_u32 v6, v9            ; and the 32 bits below it, they matter when the top comes out near nothing
    v_mul_f32 v3, 0x30800000, v3    ; 2^-30
    v_mul_f32 v6, 0x20800000, v6    ; 2^-62
    v_add_f32 v3, v3, v6            ; the fraction of a quarter turn
    v_mul_f32 v3, 0x3fc90fdb, v3    ; in radians
    v_ashrrev_i32 v4, 31, v0        ; all ones for a negative x
    v_and_b32 v6, 0x80000000, v4    ; its sign bit
    v_xor_b32 v3, v3, v6            ; a negative x turns the other way
    v_xor_b32 v5, v5, v4            ; and so does the quadrant
    v_lshrrev_b32 v6, 31, v4        ; minus is not and add one
    v_xad_u32 v5, v5, 0, v6         ; the quadrant for a big x
    v_mul_f32 v1, 0x3f22f983, v0    ; the small way, x in quarter turns
    v_rndne_f32 v1, v1              ; the nearest whole one
    v_cvt_i32_f32 v6, v1            ; as an integer, its low two bits are the quadrant
    v_mov_b32 v8, 0x3fc90fdb        ; pi/2, the top 24 bits
    v_fma_f32 v7, -v1, v8, v0       ; x less that many, the fma keeps the product whole
    v_mov_b32 v8, 0xb33bbd2e        ; the next 24 bits of pi/2
    v_fma_f32 v7, -v1, v8, v7       ; less those
    v_mov_b32 v8, 0xa6f72ced        ; and the 24 after that
    v_fma_f32 v7, -v1, v8, v7       ; r, within pi/4 of zero
    v_and_b32 v8, 0x7fffffff, v0    ; the size of x again
    v_mov_b32 v9, 0x4a800000        ; 2^22
    v_xad_u32 v8, v8, -1, v9        ; negative from 2^22 up
    v_ashrrev_i32 v8, 31, v8        ; as a mask
    v_bfi_b32 v7, v8, v3, v7        ; the big way's r for those
    v_bfi_b32 v6, v8, v5, v6        ; and its quadrant
    v_sub_f32 v8, v0, v0            ; zero, or a NaN when x is an infinity or a NaN
    v_sub_f32 v7, v7, v8            ; which is then the answer, and a minus zero stays minus
    v_add3_u32 v6, v6, 1, 0         ; a cosine is a sine a quarter turn on
    v_mul_f32 v3, v7, v7            ; r squared
    v_mov_b32 v4, 0x36366c3c        ; sine series, top term
    v_mov_b32 v5, 0xb95007cf        ; next
    v_fma_f32 v4, v4, v3, v5        ; Horner
    v_mov_b32 v5, 0x3c088884        ; next
    v_fma_f32 v4, v4, v3, v5        ; Horner
    v_mov_b32 v5, 0xbe2aaaab        ; near -1/6
    v_fma_f32 v4, v4, v3, v5        ; the bracket
    v_mul_f32 v4, v4, v3            ; times r squared
    v_fma_f32 v4, v4, v7, v7        ; r + r times that is sin r
    v_mov_b32 v8, 0x37cc9a17        ; cosine series, top term
    v_mov_b32 v5, 0xbab6043f        ; next
    v_fma_f32 v8, v8, v3, v5        ; Horner
    v_mov_b32 v5, 0x3d2aaa9f        ; near 1/24
    v_fma_f32 v8, v8, v3, v5        ; Horner
    v_mov_b32 v5, 0xbf000000        ; near -1/2
    v_fma_f32 v8, v8, v3, v5        ; the bracket
    v_fma_f32 v8, v8, v3, 1.0       ; 1 + r squared times that is cos r
    v_lshlrev_b32 v5, 31, v6        ; bit 0 of the quadrant up to the top
    v_ashrrev_i32 v5, 31, v5        ; and spread, all ones on an odd quadrant
    v_bfi_b32 v2, v5, v8, v4        ; odd quadrants take the cosine
    v_lshlrev_b32 v5, 30, v6        ; bit 1 of the quadrant is now the sign bit
    v_and_b32 v5, 0x80000000, v5    ; keep only that
    v_xor_b32 v2, v2, v5            ; the back half of the circle is the front half negated
    v_mov_b32 v3, 0                 ; the caller reads a pair, the top half is nothing
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
