    .amdgcn_target "amdgcn-amd-amdhsa--gfx942"
    .text

    .globl mf16
    .p2align 8
    .type mf16,@function
mf16:
    ; 1 SGPRs, 248 VGPRs, 0 LDS bytes, 0 scratch bytes
.LBB0:
    v_mov_b32 v8, v0
    s_load_dwordx4 s[4:7], s[0:1], 0
    s_load_dwordx2 s[8:9], s[0:1], 16
    v_mov_b32 v7, 0
    v_mov_b32 v6, 0
    v_mov_b32 v5, 0
    v_add_u32 v4, 4, v6
    v_add_u32 v3, 4, v5
    v_add_u32 v2, 4, v7
    v_add_u32 v1, 8, v7
    v_add_u32 v0, 12, v7
    s_waitcnt lgkmcnt(0)
    global_load_dword v245, v4, s[6:7]
    global_load_dword v227, v0, s[8:9]
    global_load_dword v240, v5, s[4:5]
    global_load_dword v244, v6, s[6:7]
    global_load_dword v224, v7, s[8:9]
    global_load_dword v241, v3, s[4:5]
    global_load_dword v226, v1, s[8:9]
    global_load_dword v225, v2, s[8:9]
    s_waitcnt vmcnt(0)
    v_mfma_f32_16x16x16f16 v[208:211], v[240:241], v[244:245], v[224:227]
    v_add_u32 v1, 4, v7
    global_store_dword v7, v208, s[8:9]
    v_add_u32 v0, 8, v7
    global_store_dword v1, v209, s[8:9]
    v_add_u32 v1, 12, v7
    global_store_dword v0, v210, s[8:9]
    v_and_b32 v0, 0x3ff, v8
    global_store_dword v1, v211, s[8:9]
    s_endpgm
    .section .rodata,"a",@progbits
    .p2align 6
    .amdhsa_kernel mf16
        .amdhsa_group_segment_fixed_size 0
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_kernarg_size 24
        .amdhsa_user_sgpr_count 2
        .amdhsa_user_sgpr_dispatch_ptr 0
        .amdhsa_user_sgpr_queue_ptr 0
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_user_sgpr_dispatch_id 0
        .amdhsa_user_sgpr_private_segment_size 0
        .amdhsa_user_sgpr_kernarg_preload_length 0
        .amdhsa_user_sgpr_kernarg_preload_offset 0
        .amdhsa_uses_dynamic_stack 0
        .amdhsa_enable_private_segment 0
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_system_sgpr_workgroup_id_y 0
        .amdhsa_system_sgpr_workgroup_id_z 0
        .amdhsa_system_sgpr_workgroup_info 0
        .amdhsa_system_vgpr_workitem_id 0
        .amdhsa_next_free_vgpr 248
        .amdhsa_next_free_sgpr 1
        .amdhsa_accum_offset 124
        .amdhsa_reserve_vcc 1
        .amdhsa_reserve_xnack_mask 1
        .amdhsa_float_round_mode_32 0
        .amdhsa_float_round_mode_16_64 0
        .amdhsa_float_denorm_mode_32 3
        .amdhsa_float_denorm_mode_16_64 3
        .amdhsa_dx10_clamp 1
        .amdhsa_ieee_mode 1
        .amdhsa_fp16_overflow 0
        .amdhsa_tg_split 0
        .amdhsa_exception_fp_ieee_invalid_op 0
        .amdhsa_exception_fp_denorm_src 0
        .amdhsa_exception_fp_ieee_div_zero 0
        .amdhsa_exception_fp_ieee_overflow 0
        .amdhsa_exception_fp_ieee_underflow 0
        .amdhsa_exception_fp_ieee_inexact 0
        .amdhsa_exception_int_div_zero 0
    .end_amdhsa_kernel
    .k_args mf16
        .k_arg offset:0 size:8 kind:global_buffer space:global
        .k_arg offset:8 size:8 kind:global_buffer space:global
        .k_arg offset:16 size:8 kind:global_buffer space:global
    .k_end
    .text

