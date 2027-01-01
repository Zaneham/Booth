; srem64.s -- signed 64-bit remainder, which takes the dividend's sign
; v2:v3 = v0:v1 % v4:v5, low word first. Anything over zero leaves zero.
; Clobbers v0 to v9, s86, s88, s89 and SCC. Leaves VCC and EXEC alone.
; Run make gcntab after a change.

__srem64:
    v_ashrrev_i32 v9, 31, v1        ; all ones for a negative dividend, kept for the end
    v_ashrrev_i32 v7, 31, v5        ; and for a negative divisor

    v_lshrrev_b32 v8, 31, v1        ; drop the dividend's sign, flip and add one
    v_xad_u32 v0, v0, v9, v8        ; the low word, no longer negative
    v_min_u32 v2, v8, v0            ; the one carries only if the low word came out zero
    v_xor_b32 v2, v8, v2            ; 1 if it did, else 0
    v_xad_u32 v1, v1, v9, v2        ; the top word takes the carry

    v_lshrrev_b32 v8, 31, v5        ; the same for the divisor
    v_xad_u32 v4, v4, v7, v8        ; its low word
    v_min_u32 v2, v8, v4            ; its carry, found the same way
    v_xor_b32 v2, v8, v2            ; 1 or 0 again
    v_xad_u32 v5, v5, v7, v2        ; its top word

    v_mov_b32 v2, 0                 ; the remainder starts empty
    v_mov_b32 v3, 0                 ; both halves of it
    v_xad_u32 v4, v4, -1, 1         ; minus the low word, no subtract goes by one name on every chip
    v_xad_u32 v5, v5, -1, 2         ; minus the top word, plus one that v8 takes off again
    s_mov_b32 s86, 63               ; 64 goes, the last one borrows

.Lbit:
    v_alignbit_b32 v3, v3, v2, 31   ; bring the next bit down into the remainder
    v_alignbit_b32 v2, v2, v1, 31   ; which came off the top of the dividend
    v_alignbit_b32 v1, v1, v0, 31   ; the dividend moves up behind it
    v_lshlrev_b32 v0, 1, v0         ; nobody wants the quotient, so zeros will do
    v_add3_u32 v6, v2, v4, 0        ; try the low words
    v_min_u32 v8, v2, v6            ; it only got bigger if it borrowed
    v_xad_u32 v8, v6, -1, v8        ; so this is -1 for no borrow and less for one
    v_max_u32 v8, -2, v8            ; now -1 or -2, and VCC never came into it
    v_add3_u32 v7, v3, v5, v8       ; try the top words, negative when it did not fit
    v_ashrrev_i32 v8, 31, v7        ; spread the sign into a mask
    v_bfi_b32 v2, v8, v2, v6        ; didn't fit, keep the old remainder
    v_bfi_b32 v3, v8, v3, v7        ; the top half goes the same way
    s_sub_u32 s86, s86, 1           ; every lane does the same count, so a scalar will do
    s_cbranch_scc0 .Lbit            ; round again until the count borrows

    v_xor_b32 v8, 1, v5             ; v5 is one over, so this is zero for a zero top word
    v_or_b32 v8, v4, v8             ; zero only if the divisor was
    v_min_u32 v8, 1, v8             ; so 1, or 0 for a zero divisor
    v_xad_u32 v8, v8, -1, 1         ; all ones for a divisor that is worth having
    v_and_b32 v2, v2, v8            ; and nothing left over for one that isn't
    v_and_b32 v3, v3, v8            ; the top half as well

    v_lshrrev_b32 v6, 31, v9        ; put the sign back, flip and add one
    v_xad_u32 v2, v2, v9, v6        ; the low word, signed
    v_min_u32 v7, v6, v2            ; carries the way it did on the way in
    v_xor_b32 v7, v6, v7            ; 1 if it carried, else 0
    v_xad_u32 v3, v3, v9, v7        ; the top word, signed
    s_setpc_b64 s[88:89]            ; home, the call left the way back in here
