#include "encode.h"
#include <string.h>

/*
 * AMDGCN opcode encoding tables.
 * Maps amd_op_t -> (format, hw_opcode, mnemonic) for each target generation.
 * GFX11 (gfx1100, RDNA 3) and GFX10 (gfx1030, RDNA 2) opcodes extracted
 * by assembling with llvm-mc and reading the bones.
 * Two manuals, twice the fun.
 */

/* ---- GFX11 Encoding Table (gfx1100, RDNA 3) ---- */

const amd_enc_entry_t amd_enc_table[AMD_OP_COUNT] = {
    /* SOP2 */
    [AMD_S_ADD_U32]         = { AMD_FMT_SOP2, 0x00, "s_add_u32"         },
    /* per CDNA3 12.1, RDNA2 t.66, RDNA3 t.66: SOP2 S_ADDC_U32 = 4 */
    [AMD_S_ADDC_U32]        = { AMD_FMT_SOP2, 0x04, "s_addc_u32"        },
    [AMD_S_ADD_I32]         = { AMD_FMT_SOP2, 0x02, "s_add_i32"         },
    [AMD_S_SUB_U32]         = { AMD_FMT_SOP2, 0x01, "s_sub_u32"         },
    [AMD_S_MUL_I32]         = { AMD_FMT_SOP2, 0x2C, "s_mul_i32"         },
    [AMD_S_AND_B32]         = { AMD_FMT_SOP2, 0x16, "s_and_b32"         },
    [AMD_S_OR_B32]          = { AMD_FMT_SOP2, 0x18, "s_or_b32"          },
    [AMD_S_XOR_B32]         = { AMD_FMT_SOP2, 0x1A, "s_xor_b32"         },
    [AMD_S_LSHL_B32]        = { AMD_FMT_SOP2, 0x08, "s_lshl_b32"        },
    [AMD_S_LSHR_B32]        = { AMD_FMT_SOP2, 0x0A, "s_lshr_b32"        },
    [AMD_S_ASHR_I32]        = { AMD_FMT_SOP2, 0x0C, "s_ashr_i32"        },
    [AMD_S_ANDN2_B32]       = { AMD_FMT_SOP2, 0x22, "s_and_not1_b32"    },
    [AMD_S_ORN2_B32]        = { AMD_FMT_SOP2, 0x24, "s_or_not1_b32"     },
    [AMD_S_BFE_I32]         = { AMD_FMT_SOP2, 0x27, "s_bfe_i32"         },
    [AMD_S_CSELECT_B32]     = { AMD_FMT_SOP2, 0x30, "s_cselect_b32"     },

    /* SOP1 */
    [AMD_S_MOV_B32]         = { AMD_FMT_SOP1, 0x00, "s_mov_b32"         },
    [AMD_S_NOT_B32]         = { AMD_FMT_SOP1, 0x1E, "s_not_b32"         },
    [AMD_S_AND_SAVEEXEC_B32]= { AMD_FMT_SOP1, 0x20, "s_and_saveexec_b32"},
    [AMD_S_SETPC_B64]       = { AMD_FMT_SOP1, 0x48, "s_setpc_b64"       },
    [AMD_S_SWAPPC_B64]      = { AMD_FMT_SOP1, 0x49, "s_swappc_b64"      },
    [AMD_S_GETPC_B64]       = { AMD_FMT_SOP1, 0x47, "s_getpc_b64"       },
    [AMD_GADDR]             = { AMD_FMT_GADDR, 0x00, "s_getpc_b64"       },
    [AMD_MCALL]             = { AMD_FMT_PSEUDO, 0x00, "PSEUDO_CALL"     },

    /* SOPC */
    [AMD_S_CMP_EQ_U32]      = { AMD_FMT_SOPC, 0x06, "s_cmp_eq_u32"      },
    [AMD_S_CMP_NE_U32]      = { AMD_FMT_SOPC, 0x07, "s_cmp_lg_u32"      },
    [AMD_S_CMP_LT_U32]      = { AMD_FMT_SOPC, 0x0A, "s_cmp_lt_u32"      },
    [AMD_S_CMP_LE_U32]      = { AMD_FMT_SOPC, 0x0B, "s_cmp_le_u32"      },
    [AMD_S_CMP_GT_U32]      = { AMD_FMT_SOPC, 0x08, "s_cmp_gt_u32"      },
    [AMD_S_CMP_GE_U32]      = { AMD_FMT_SOPC, 0x09, "s_cmp_ge_u32"      },
    [AMD_S_CMP_LT_I32]      = { AMD_FMT_SOPC, 0x04, "s_cmp_lt_i32"      },
    [AMD_S_CMP_LE_I32]      = { AMD_FMT_SOPC, 0x05, "s_cmp_le_i32"      },
    [AMD_S_CMP_GT_I32]      = { AMD_FMT_SOPC, 0x02, "s_cmp_gt_i32"      },
    [AMD_S_CMP_GE_I32]      = { AMD_FMT_SOPC, 0x03, "s_cmp_ge_i32"      },
    [AMD_S_CMP_EQ_I32]      = { AMD_FMT_SOPC, 0x00, "s_cmp_eq_i32"      },
    [AMD_S_CMP_NE_I32]      = { AMD_FMT_SOPC, 0x01, "s_cmp_lg_i32"      },

    /* SOPP */
    [AMD_S_BRANCH]           = { AMD_FMT_SOPP, 0x20, "s_branch"           },
    [AMD_S_CBRANCH_SCC0]     = { AMD_FMT_SOPP, 0x21, "s_cbranch_scc0"     },
    [AMD_S_CBRANCH_SCC1]     = { AMD_FMT_SOPP, 0x22, "s_cbranch_scc1"     },
    [AMD_S_CBRANCH_EXECZ]    = { AMD_FMT_SOPP, 0x25, "s_cbranch_execz"    },
    [AMD_S_CBRANCH_EXECNZ]   = { AMD_FMT_SOPP, 0x26, "s_cbranch_execnz"   },
    [AMD_S_ENDPGM]           = { AMD_FMT_SOPP, 0x30, "s_endpgm"           },
    [AMD_S_BARRIER]          = { AMD_FMT_SOPP, 0x3D, "s_barrier"          },
    [AMD_S_TRAP]             = { AMD_FMT_SOPP, 0x10, "s_trap"             },
    [AMD_S_WAITCNT]          = { AMD_FMT_SOPP, 0x09, "s_waitcnt"          },
    [AMD_S_NOP]              = { AMD_FMT_SOPP, 0x00, "s_nop"              },
    [AMD_S_WAIT_LOADCNT]     = { AMD_FMT_SOPP, 0x40, "s_wait_loadcnt"    },
    [AMD_S_WAIT_STORECNT]    = { AMD_FMT_SOPP, 0x41, "s_wait_storecnt"   },
    [AMD_S_WAIT_DSCNT]       = { AMD_FMT_SOPP, 0x46, "s_wait_dscnt"     },
    [AMD_S_WAIT_KMCNT]       = { AMD_FMT_SOPP, 0x47, "s_wait_kmcnt"     },

    /* SMEM — GFX11: prefix=0x3D, OP at [25:18] */
    [AMD_S_LOAD_DWORD]       = { AMD_FMT_SMEM, 0x00, "s_load_b32"         },
    [AMD_S_LOAD_DWORDX2]     = { AMD_FMT_SMEM, 0x01, "s_load_b64"         },
    [AMD_S_LOAD_DWORDX4]     = { AMD_FMT_SMEM, 0x02, "s_load_b128"        },

    /* VOP2 */
    [AMD_V_ADD_U32]          = { AMD_FMT_VOP2, 0x25, "v_add_nc_u32"       },
    [AMD_V_SUB_U32]          = { AMD_FMT_VOP2, 0x26, "v_sub_nc_u32"       },
    [AMD_V_MUL_LO_U32]      = { AMD_FMT_VOP3, 0x32C,"v_mul_lo_u32"       },
    [AMD_V_MUL_HI_U32]      = { AMD_FMT_VOP3, 0x32D,"v_mul_hi_u32"       },
    [AMD_V_AND_B32]          = { AMD_FMT_VOP2, 0x1B, "v_and_b32"          },
    [AMD_V_OR_B32]           = { AMD_FMT_VOP2, 0x1C, "v_or_b32"           },
    [AMD_V_XOR_B32]          = { AMD_FMT_VOP2, 0x1D, "v_xor_b32"          },
    [AMD_V_LSHLREV_B32]      = { AMD_FMT_VOP2, 0x18, "v_lshlrev_b32"      },
    [AMD_V_LSHRREV_B32]      = { AMD_FMT_VOP2, 0x19, "v_lshrrev_b32"      },
    [AMD_V_ASHRREV_I32]      = { AMD_FMT_VOP2, 0x1A, "v_ashrrev_i32"      },
    [AMD_V_ADD_F32]          = { AMD_FMT_VOP2, 0x03, "v_add_f32"          },
    [AMD_V_SUB_F32]          = { AMD_FMT_VOP2, 0x04, "v_sub_f32"          },
    [AMD_V_MUL_F32]          = { AMD_FMT_VOP2, 0x08, "v_mul_f32"          },
    [AMD_V_CNDMASK_B32]      = { AMD_FMT_VOP2, 0x01, "v_cndmask_b32"      },
    [AMD_V_MIN_F32]          = { AMD_FMT_VOP2, 0x0F, "v_min_f32"          },
    [AMD_V_MAX_F32]          = { AMD_FMT_VOP2, 0x10, "v_max_f32"          },
    [AMD_V_MIN_U32]          = { AMD_FMT_VOP2, 0x13, "v_min_u32"          },
    [AMD_V_MAX_U32]          = { AMD_FMT_VOP2, 0x14, "v_max_u32"          },

    /* VOP1 */
    [AMD_V_MOV_B32]          = { AMD_FMT_VOP1, 0x01, "v_mov_b32"          },
    [AMD_V_CVT_F32_I32]      = { AMD_FMT_VOP1, 0x05, "v_cvt_f32_i32"      },
    [AMD_V_CVT_F32_U32]      = { AMD_FMT_VOP1, 0x06, "v_cvt_f32_u32"      },
    [AMD_V_CVT_I32_F32]      = { AMD_FMT_VOP1, 0x08, "v_cvt_i32_f32"      },
    [AMD_V_CVT_U32_F32]      = { AMD_FMT_VOP1, 0x07, "v_cvt_u32_f32"      },
    [AMD_V_CVT_F32_F16]      = { AMD_FMT_VOP1, 0x0B, "v_cvt_f32_f16"      },
    [AMD_V_CVT_F16_F32]      = { AMD_FMT_VOP1, 0x0A, "v_cvt_f16_f32"      },
    [AMD_V_CVT_F64_F32]      = { AMD_FMT_VOP1, 0x10, "v_cvt_f64_f32"      },
    [AMD_V_CVT_F32_F64]      = { AMD_FMT_VOP1, 0x0F, "v_cvt_f32_f64"      },
    [AMD_V_RCP_F32]          = { AMD_FMT_VOP1, 0x2A, "v_rcp_f32"          },
    [AMD_V_SQRT_F32]         = { AMD_FMT_VOP1, 0x33, "v_sqrt_f32"         },
    [AMD_V_RSQ_F32]          = { AMD_FMT_VOP1, 0x2E, "v_rsq_f32"          },
    [AMD_V_EXP_F32]          = { AMD_FMT_VOP1, 0x25, "v_exp_f32"          },
    [AMD_V_LOG_F32]          = { AMD_FMT_VOP1, 0x27, "v_log_f32"          },
    [AMD_V_SIN_F32]          = { AMD_FMT_VOP1, 0x35, "v_sin_f32"          },
    [AMD_V_COS_F32]          = { AMD_FMT_VOP1, 0x36, "v_cos_f32"          },
    [AMD_V_FLOOR_F32]        = { AMD_FMT_VOP1, 0x24, "v_floor_f32"        },
    [AMD_V_CEIL_F32]         = { AMD_FMT_VOP1, 0x22, "v_ceil_f32"         },
    [AMD_V_TRUNC_F32]        = { AMD_FMT_VOP1, 0x21, "v_trunc_f32"        },
    [AMD_V_RNDNE_F32]        = { AMD_FMT_VOP1, 0x23, "v_rndne_f32"        },
    [AMD_V_FRACT_F32]        = { AMD_FMT_VOP1, 0x20, "v_fract_f32"        },
    [AMD_V_NOT_B32]          = { AMD_FMT_VOP1, 0x37, "v_not_b32"          },
    [AMD_V_READFIRSTLANE_B32]= { AMD_FMT_VOP1, 0x02, "v_readfirstlane_b32"},
    [AMD_V_BFREV_B32]        = { AMD_FMT_VOP1, 0x38, "v_bfrev_b32"        },
    [AMD_V_FFBH_U32]         = { AMD_FMT_VOP1, 0x39, "v_clz_i32_u32"      },
    [AMD_V_FFBL_B32]         = { AMD_FMT_VOP1, 0x3A, "v_ctz_i32_b32"      },

    /* VOP3 — GFX11: prefix=0x35, 10-bit opcodes */
    [AMD_V_BCNT_U32_B32]     = { AMD_FMT_VOP3, 0x31E,"v_bcnt_u32_b32"     },
    [AMD_V_MBCNT_LO_U32_B32] = { AMD_FMT_VOP3, 0x31F,"v_mbcnt_lo_u32_b32" },
    [AMD_V_MBCNT_HI_U32_B32] = { AMD_FMT_VOP3, 0x320,"v_mbcnt_hi_u32_b32" },
    [AMD_V_MAD_U32_U24]      = { AMD_FMT_VOP3, 0x20B,"v_mad_u32_u24"      },
    [AMD_V_BFE_I32]          = { AMD_FMT_VOP3, 0x211,"v_bfe_i32"          },
    [AMD_V_BFE_U32]          = { AMD_FMT_VOP3, 0x210,"v_bfe_u32"          },
    [AMD_V_LSHL_ADD_U32]     = { AMD_FMT_VOP3, 0x246,"v_lshl_add_u32"     },
    [AMD_V_ADD3_U32]         = { AMD_FMT_VOP3, 0x255,"v_add3_u32"         },
    [AMD_V_ALIGNBIT_B32]     = { AMD_FMT_VOP3, 0x216,"v_alignbit_b32"     },
    [AMD_V_BFI_B32]          = { AMD_FMT_VOP3, 0x212,"v_bfi_b32"          },
    [AMD_V_XAD_U32]          = { AMD_FMT_VOP3, 0x245,"v_xad_u32"          },
    /* per RDNA3 t.85: VOP3 V_FMA_F32 = 531, V_DIV_FIXUP_F32 = 551, V_DIV_FMAS_F32 = 567. t.87: VOP3SD V_DIV_SCALE_F32 = 764 */
    [AMD_V_FMA_F32]          = { AMD_FMT_VOP3, 0x213,"v_fma_f32"          },
    [AMD_V_DIV_SCALE_F32]    = { AMD_FMT_VOP3, 0x2FC,"v_div_scale_f32"    },
    [AMD_V_DIV_FMAS_F32]     = { AMD_FMT_VOP3, 0x237,"v_div_fmas_f32"     },
    [AMD_V_DIV_FIXUP_F32]    = { AMD_FMT_VOP3, 0x227,"v_div_fixup_f32"    },

    /* VOPC — GFX11: OP at [24:17], 8-bit field */
    [AMD_V_CMP_EQ_U32]       = { AMD_FMT_VOPC, 0x4A, "v_cmp_eq_u32"       },
    [AMD_V_CMP_NE_U32]       = { AMD_FMT_VOPC, 0x4D, "v_cmp_ne_u32"       },
    [AMD_V_CMP_LT_U32]       = { AMD_FMT_VOPC, 0x49, "v_cmp_lt_u32"       },
    [AMD_V_CMP_LE_U32]       = { AMD_FMT_VOPC, 0x4B, "v_cmp_le_u32"       },
    [AMD_V_CMP_GT_U32]       = { AMD_FMT_VOPC, 0x4C, "v_cmp_gt_u32"       },
    [AMD_V_CMP_GE_U32]       = { AMD_FMT_VOPC, 0x4E, "v_cmp_ge_u32"       },
    [AMD_V_CMP_LT_I32]       = { AMD_FMT_VOPC, 0x41, "v_cmp_lt_i32"       },
    [AMD_V_CMP_LE_I32]       = { AMD_FMT_VOPC, 0x43, "v_cmp_le_i32"       },
    [AMD_V_CMP_GT_I32]       = { AMD_FMT_VOPC, 0x44, "v_cmp_gt_i32"       },
    [AMD_V_CMP_GE_I32]       = { AMD_FMT_VOPC, 0x46, "v_cmp_ge_i32"       },
    [AMD_V_CMP_EQ_I32]       = { AMD_FMT_VOPC, 0x42, "v_cmp_eq_i32"       },
    [AMD_V_CMP_NE_I32]       = { AMD_FMT_VOPC, 0x45, "v_cmp_ne_i32"       },
    [AMD_V_CMP_EQ_F32]       = { AMD_FMT_VOPC, 0x12, "v_cmp_eq_f32"       },
    [AMD_V_CMP_NE_F32]       = { AMD_FMT_VOPC, 0x1D, "v_cmp_neq_f32"      },
    [AMD_V_CMP_LT_F32]       = { AMD_FMT_VOPC, 0x11, "v_cmp_lt_f32"       },
    [AMD_V_CMP_LE_F32]       = { AMD_FMT_VOPC, 0x13, "v_cmp_le_f32"       },
    [AMD_V_CMP_GT_F32]       = { AMD_FMT_VOPC, 0x14, "v_cmp_gt_f32"       },
    [AMD_V_CMP_GE_F32]       = { AMD_FMT_VOPC, 0x16, "v_cmp_ge_f32"       },
    [AMD_V_CMP_O_F32]        = { AMD_FMT_VOPC, 0x17, "v_cmp_o_f32"        },
    [AMD_V_CMP_U_F32]        = { AMD_FMT_VOPC, 0x18, "v_cmp_u_f32"        },
    [AMD_V_CMP_NLT_F32]      = { AMD_FMT_VOPC, 0x1E, "v_cmp_nlt_f32"      },
    [AMD_V_CMP_NLE_F32]      = { AMD_FMT_VOPC, 0x1C, "v_cmp_nle_f32"      },
    [AMD_V_CMP_NGT_F32]      = { AMD_FMT_VOPC, 0x1B, "v_cmp_ngt_f32"      },
    [AMD_V_CMP_NGE_F32]      = { AMD_FMT_VOPC, 0x19, "v_cmp_nge_f32"      },
    [AMD_V_CMP_NEQ_F32]      = { AMD_FMT_VOPC, 0x1D, "v_cmp_neq_f32"      },

    /* DS */
    [AMD_DS_READ_B32]         = { AMD_FMT_DS, 0x36, "ds_load_b32"         },
    [AMD_DS_WRITE_B32]        = { AMD_FMT_DS, 0x0D, "ds_store_b32"        },
    [AMD_DS_READ_U8] = { AMD_FMT_DS, 0x3A, "ds_load_u8" },
    [AMD_DS_READ_I8] = { AMD_FMT_DS, 0x39, "ds_load_i8" },
    [AMD_DS_READ_U16] = { AMD_FMT_DS, 0x3C, "ds_load_u16" },
    [AMD_DS_READ_I16] = { AMD_FMT_DS, 0x3B, "ds_load_i16" },
    [AMD_DS_WRITE_B8] = { AMD_FMT_DS, 0x1E, "ds_store_b8" },
    [AMD_DS_WRITE_B16] = { AMD_FMT_DS, 0x1F, "ds_store_b16" },
    [AMD_DS_ADD_RTN_U32]      = { AMD_FMT_DS, 0x20, "ds_add_rtn_u32"      },
    [AMD_DS_SUB_RTN_U32]      = { AMD_FMT_DS, 0x21, "ds_sub_rtn_u32"      },
    [AMD_DS_AND_RTN_B32]      = { AMD_FMT_DS, 0x29, "ds_and_rtn_b32"      },
    [AMD_DS_OR_RTN_B32]       = { AMD_FMT_DS, 0x2A, "ds_or_rtn_b32"       },
    [AMD_DS_XOR_RTN_B32]      = { AMD_FMT_DS, 0x2B, "ds_xor_rtn_b32"      },
    [AMD_DS_MIN_RTN_I32]      = { AMD_FMT_DS, 0x25, "ds_min_rtn_i32"      },
    [AMD_DS_MAX_RTN_I32]      = { AMD_FMT_DS, 0x26, "ds_max_rtn_i32"      },
    [AMD_DS_SWIZZLE_B32]      = { AMD_FMT_DS, 0x35, "ds_swizzle_b32"      },
    [AMD_DS_BPERMUTE_B32]     = { AMD_FMT_DS, 0xB3, "ds_bpermute_b32"     },

    /* FLAT_GBL — GFX11: OP at [25:18], seg at [17:16] (global=2) */
    [AMD_GLOBAL_LOAD_DWORD]      = { AMD_FMT_FLAT_GBL, 0x14, "global_load_b32"        },
    [AMD_GLOBAL_STORE_DWORD]     = { AMD_FMT_FLAT_GBL, 0x1A, "global_store_b32"       },
    [AMD_GLOBAL_LOAD_UBYTE] = { AMD_FMT_FLAT_GBL, 0x10, "global_load_u8" },
    [AMD_GLOBAL_LOAD_SBYTE] = { AMD_FMT_FLAT_GBL, 0x11, "global_load_i8" },
    [AMD_GLOBAL_LOAD_USHORT] = { AMD_FMT_FLAT_GBL, 0x12, "global_load_u16" },
    [AMD_GLOBAL_LOAD_SSHORT] = { AMD_FMT_FLAT_GBL, 0x13, "global_load_i16" },
    [AMD_GLOBAL_STORE_BYTE] = { AMD_FMT_FLAT_GBL, 0x18, "global_store_b8" },
    [AMD_GLOBAL_STORE_SHORT] = { AMD_FMT_FLAT_GBL, 0x19, "global_store_b16" },
    [AMD_GLOBAL_LOAD_DWORDX2]    = { AMD_FMT_FLAT_GBL, 0x15, "global_load_b64"        },
    [AMD_GLOBAL_STORE_DWORDX2]   = { AMD_FMT_FLAT_GBL, 0x1B, "global_store_b64"       },
    [AMD_GLOBAL_ATOMIC_ADD]      = { AMD_FMT_FLAT_GBL, 0x35, "global_atomic_add_u32"  },
    [AMD_GLOBAL_ATOMIC_SUB]      = { AMD_FMT_FLAT_GBL, 0x36, "global_atomic_sub_u32"  },
    [AMD_GLOBAL_ATOMIC_AND]      = { AMD_FMT_FLAT_GBL, 0x3C, "global_atomic_and_b32"  },
    [AMD_GLOBAL_ATOMIC_OR]       = { AMD_FMT_FLAT_GBL, 0x3D, "global_atomic_or_b32"   },
    [AMD_GLOBAL_ATOMIC_XOR]      = { AMD_FMT_FLAT_GBL, 0x3E, "global_atomic_xor_b32"  },
    [AMD_GLOBAL_ATOMIC_SMIN]     = { AMD_FMT_FLAT_GBL, 0x38, "global_atomic_min_i32"  },
    [AMD_GLOBAL_ATOMIC_SMAX]     = { AMD_FMT_FLAT_GBL, 0x3A, "global_atomic_max_i32"  },
    [AMD_GLOBAL_ATOMIC_SWAP]     = { AMD_FMT_FLAT_GBL, 0x33, "global_atomic_swap_b32" },
    [AMD_GLOBAL_ATOMIC_CMPSWAP]  = { AMD_FMT_FLAT_GBL, 0x34, "global_atomic_cmpswap_b32"},

    /* FLAT_SCR — GFX11: seg=1 (scratch) */
    [AMD_SCRATCH_LOAD_DWORD]     = { AMD_FMT_FLAT_SCR, 0x14, "scratch_load_b32"       },
    [AMD_SCRATCH_STORE_DWORD]    = { AMD_FMT_FLAT_SCR, 0x1A, "scratch_store_b32"      },
    [AMD_SCRATCH_LOAD_UBYTE] = { AMD_FMT_FLAT_SCR, 0x10, "scratch_load_u8" },
    [AMD_SCRATCH_LOAD_SBYTE] = { AMD_FMT_FLAT_SCR, 0x11, "scratch_load_i8" },
    [AMD_SCRATCH_LOAD_USHORT] = { AMD_FMT_FLAT_SCR, 0x12, "scratch_load_u16" },
    [AMD_SCRATCH_LOAD_SSHORT] = { AMD_FMT_FLAT_SCR, 0x13, "scratch_load_i16" },
    [AMD_SCRATCH_STORE_BYTE] = { AMD_FMT_FLAT_SCR, 0x18, "scratch_store_b8" },
    [AMD_SCRATCH_STORE_SHORT] = { AMD_FMT_FLAT_SCR, 0x19, "scratch_store_b16" },

    /* FLAT — not used on RDNA, CDNA only */
    [AMD_FLAT_LOAD_DWORD]        = { AMD_FMT_FLAT, 0x00, NULL },
    [AMD_FLAT_STORE_DWORD]       = { AMD_FMT_FLAT, 0x00, NULL },

    /* Pseudo */
    [AMD_PSEUDO_PHI]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_PHI"  },
    [AMD_PSEUDO_COPY]            = { AMD_FMT_PSEUDO, 0, "PSEUDO_COPY" },
    [AMD_PSEUDO_DEF]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_DEF"  },

    /* Doubles */
    [AMD_V_CVT_F64_I32]        = { AMD_FMT_VOP1, 0x04, "v_cvt_f64_i32"       },
    [AMD_V_CVT_F64_U32]        = { AMD_FMT_VOP1, 0x16, "v_cvt_f64_u32"       },
    [AMD_V_CVT_I32_F64]        = { AMD_FMT_VOP1, 0x03, "v_cvt_i32_f64"       },
    [AMD_V_CVT_U32_F64]        = { AMD_FMT_VOP1, 0x15, "v_cvt_u32_f64"       },
    [AMD_V_RCP_F64]            = { AMD_FMT_VOP1, 0x2F, "v_rcp_f64"           },
    [AMD_V_SQRT_F64]           = { AMD_FMT_VOP1, 0x34, "v_sqrt_f64"          },
    [AMD_V_RSQ_F64]            = { AMD_FMT_VOP1, 0x31, "v_rsq_f64"           },
    [AMD_V_FLOOR_F64]          = { AMD_FMT_VOP1, 0x1A, "v_floor_f64"         },
    [AMD_V_CEIL_F64]           = { AMD_FMT_VOP1, 0x18, "v_ceil_f64"          },
    [AMD_V_TRUNC_F64]          = { AMD_FMT_VOP1, 0x17, "v_trunc_f64"         },
    [AMD_V_RNDNE_F64]          = { AMD_FMT_VOP1, 0x19, "v_rndne_f64"         },
    [AMD_V_FRACT_F64]          = { AMD_FMT_VOP1, 0x3E, "v_fract_f64"         },
    [AMD_V_ADD_F64]            = { AMD_FMT_VOP3, 0x327, "v_add_f64"           },
    [AMD_V_MUL_F64]            = { AMD_FMT_VOP3, 0x328, "v_mul_f64"           },
    [AMD_V_MIN_F64]            = { AMD_FMT_VOP3, 0x329, "v_min_f64"           },
    [AMD_V_MAX_F64]            = { AMD_FMT_VOP3, 0x32A, "v_max_f64"           },
    [AMD_V_LDEXP_F64]          = { AMD_FMT_VOP3, 0x32B, "v_ldexp_f64"         },
    [AMD_V_FMA_F64]            = { AMD_FMT_VOP3, 0x214, "v_fma_f64"           },
    [AMD_V_DIV_SCALE_F64]      = { AMD_FMT_VOP3, 0x2FD, "v_div_scale_f64"     },
    [AMD_V_DIV_FMAS_F64]       = { AMD_FMT_VOP3, 0x238, "v_div_fmas_f64"      },
    [AMD_V_DIV_FIXUP_F64]      = { AMD_FMT_VOP3, 0x228, "v_div_fixup_f64"     },
    [AMD_V_CMP_EQ_F64]         = { AMD_FMT_VOPC, 0x22, "v_cmp_eq_f64"        },
    [AMD_V_CMP_LG_F64]         = { AMD_FMT_VOPC, 0x25, "v_cmp_lg_f64"        },
    [AMD_V_CMP_LT_F64]         = { AMD_FMT_VOPC, 0x21, "v_cmp_lt_f64"        },
    [AMD_V_CMP_LE_F64]         = { AMD_FMT_VOPC, 0x23, "v_cmp_le_f64"        },
    [AMD_V_CMP_GT_F64]         = { AMD_FMT_VOPC, 0x24, "v_cmp_gt_f64"        },
    [AMD_V_CMP_GE_F64]         = { AMD_FMT_VOPC, 0x26, "v_cmp_ge_f64"        },
    [AMD_V_CMP_O_F64]          = { AMD_FMT_VOPC, 0x27, "v_cmp_o_f64"         },
    [AMD_V_CMP_U_F64]          = { AMD_FMT_VOPC, 0x28, "v_cmp_u_f64"         },
    [AMD_V_CMP_NLT_F64]        = { AMD_FMT_VOPC, 0x2E, "v_cmp_nlt_f64"       },
    [AMD_V_CMP_NLE_F64]        = { AMD_FMT_VOPC, 0x2C, "v_cmp_nle_f64"       },
    [AMD_V_CMP_NGT_F64]        = { AMD_FMT_VOPC, 0x2B, "v_cmp_ngt_f64"       },
    [AMD_V_CMP_NGE_F64]        = { AMD_FMT_VOPC, 0x29, "v_cmp_nge_f64"       },
    [AMD_V_CMP_NEQ_F64]        = { AMD_FMT_VOPC, 0x2D, "v_cmp_neq_f64"       },
    [AMD_V_CMP_NLG_F64]        = { AMD_FMT_VOPC, 0x2A, "v_cmp_nlg_f64"       },
    [AMD_V_CMP_CLASS_F64]      = { AMD_FMT_VOPC, 0x7F, "v_cmp_class_f64"     },
};

/* ---- GFX12 Opcode Overrides (gfx1200/gfx1201, RDNA 4) ---- */

const amd_enc_entry_t amd_enc_ovr_gfx12[AMD_OP_COUNT] = {
    /* per RDNA4 t.87: VOP2 V_MIN_NUM_F32 = 21 */
    [AMD_V_MIN_F32]          = { AMD_FMT_VOP2, 0x15, "v_min_num_f32"      },
    /* per RDNA4 t.87: VOP2 V_MAX_NUM_F32 = 22 */
    [AMD_V_MAX_F32]          = { AMD_FMT_VOP2, 0x16, "v_max_num_f32"      },
    /* per RDNA4 16.3: SOP1 S_BARRIER_SIGNAL = 78 */
    [AMD_S_BARRIER_SIGNAL]   = { AMD_FMT_SOP1, 0x4E, "s_barrier_signal"   },
    /* per RDNA4 16.5: SOPP S_BARRIER_WAIT = 20 */
    [AMD_S_BARRIER_WAIT]     = { AMD_FMT_SOPP, 0x14, "s_barrier_wait"     },
    [AMD_V_ADD_F64]            = { AMD_FMT_VOP2, 0x02, "v_add_f64"           },
    [AMD_V_MUL_F64]            = { AMD_FMT_VOP2, 0x06, "v_mul_f64"           },
    [AMD_V_MIN_F64]            = { AMD_FMT_VOP2, 0x0D, "v_min_num_f64"       },
    [AMD_V_MAX_F64]            = { AMD_FMT_VOP2, 0x0E, "v_max_num_f64"       },
};

/* ---- GFX10 Encoding Table (gfx1030, RDNA 2) ---- */

const amd_enc_entry_t amd_enc_table_gfx10[AMD_OP_COUNT] = {
    /* SOP2 — extensively renumbered from GFX11 */
    [AMD_S_ADD_U32]         = { AMD_FMT_SOP2, 0x00, "s_add_u32"         },
    /* per CDNA3 12.1, RDNA2 t.66, RDNA3 t.66: SOP2 S_ADDC_U32 = 4 */
    [AMD_S_ADDC_U32]        = { AMD_FMT_SOP2, 0x04, "s_addc_u32"        },
    [AMD_S_ADD_I32]         = { AMD_FMT_SOP2, 0x02, "s_add_i32"         },
    [AMD_S_SUB_U32]         = { AMD_FMT_SOP2, 0x01, "s_sub_u32"         },
    /* per RDNA2 t.64: SOP2 S_MUL_I32 = 38 */
    [AMD_S_MUL_I32]         = { AMD_FMT_SOP2, 0x26, "s_mul_i32"         },
    [AMD_S_AND_B32]         = { AMD_FMT_SOP2, 0x0E, "s_and_b32"         },
    /* per RDNA2 t.64: SOP2 S_OR_B32 = 16 */
    [AMD_S_OR_B32]          = { AMD_FMT_SOP2, 0x10, "s_or_b32"          },
    /* per RDNA2 t.64: SOP2 S_XOR_B32 = 18 */
    [AMD_S_XOR_B32]         = { AMD_FMT_SOP2, 0x12, "s_xor_b32"         },
    /* per RDNA2 t.64: SOP2 S_LSHL_B32 = 30 */
    [AMD_S_LSHL_B32]        = { AMD_FMT_SOP2, 0x1E, "s_lshl_b32"        },
    /* per RDNA2 t.64: SOP2 S_LSHR_B32 = 32 */
    [AMD_S_LSHR_B32]        = { AMD_FMT_SOP2, 0x20, "s_lshr_b32"        },
    /* per RDNA2 t.64: SOP2 S_ASHR_I32 = 34 */
    [AMD_S_ASHR_I32]        = { AMD_FMT_SOP2, 0x22, "s_ashr_i32"        },
    /* per RDNA2 t.64: SOP2 S_ANDN2_B32 = 20 */
    [AMD_S_ANDN2_B32]       = { AMD_FMT_SOP2, 0x14, "s_andn2_b32"       },
    /* per RDNA2 t.64: SOP2 S_ORN2_B32 = 22 */
    [AMD_S_ORN2_B32]        = { AMD_FMT_SOP2, 0x16, "s_orn2_b32"        },
    [AMD_S_BFE_I32]         = { AMD_FMT_SOP2, 0x28, "s_bfe_i32"         },
    [AMD_S_CSELECT_B32]     = { AMD_FMT_SOP2, 0x0A, "s_cselect_b32"     },

    /* SOP1 — all renumbered */
    [AMD_S_MOV_B32]         = { AMD_FMT_SOP1, 0x03, "s_mov_b32"         },
    [AMD_S_NOT_B32]         = { AMD_FMT_SOP1, 0x07, "s_not_b32"         },
    /* per RDNA2 t.68: SOP1 S_AND_SAVEEXEC_B32 = 60 */
    [AMD_S_AND_SAVEEXEC_B32]= { AMD_FMT_SOP1, 0x3C, "s_and_saveexec_b32"},
    /* per RDNA2 t.68: SOP1 S_SETPC_B64 = 32 */
    [AMD_S_SETPC_B64]       = { AMD_FMT_SOP1, 0x20, "s_setpc_b64"       },
    /* per RDNA2 t.68: SOP1 S_SWAPPC_B64 = 33 */
    [AMD_S_SWAPPC_B64]      = { AMD_FMT_SOP1, 0x21, "s_swappc_b64"      },
    /* per RDNA2 t.65: SOP1 S_GETPC_B64 = 31 */
    [AMD_S_GETPC_B64]       = { AMD_FMT_SOP1, 0x1F, "s_getpc_b64"       },
    [AMD_GADDR]             = { AMD_FMT_GADDR, 0x00, "s_getpc_b64"       },
    [AMD_MCALL]             = { AMD_FMT_PSEUDO, 0x00, "PSEUDO_CALL"     },

    /* SOPC — GFX9: NE is "lg" (less-or-greater) */
    [AMD_S_CMP_EQ_U32]      = { AMD_FMT_SOPC, 0x06, "s_cmp_eq_u32"      },
    [AMD_S_CMP_NE_U32]      = { AMD_FMT_SOPC, 0x07, "s_cmp_lg_u32"      },
    [AMD_S_CMP_LT_U32]      = { AMD_FMT_SOPC, 0x0A, "s_cmp_lt_u32"      },
    [AMD_S_CMP_LE_U32]      = { AMD_FMT_SOPC, 0x0B, "s_cmp_le_u32"      },
    [AMD_S_CMP_GT_U32]      = { AMD_FMT_SOPC, 0x08, "s_cmp_gt_u32"      },
    [AMD_S_CMP_GE_U32]      = { AMD_FMT_SOPC, 0x09, "s_cmp_ge_u32"      },
    [AMD_S_CMP_LT_I32]      = { AMD_FMT_SOPC, 0x04, "s_cmp_lt_i32"      },
    [AMD_S_CMP_LE_I32]      = { AMD_FMT_SOPC, 0x05, "s_cmp_le_i32"      },
    [AMD_S_CMP_GT_I32]      = { AMD_FMT_SOPC, 0x02, "s_cmp_gt_i32"      },
    [AMD_S_CMP_GE_I32]      = { AMD_FMT_SOPC, 0x03, "s_cmp_ge_i32"      },
    [AMD_S_CMP_EQ_I32]      = { AMD_FMT_SOPC, 0x00, "s_cmp_eq_i32"      },
    [AMD_S_CMP_NE_I32]      = { AMD_FMT_SOPC, 0x01, "s_cmp_lg_i32"      },

    /* SOPP — completely renumbered */
    [AMD_S_BRANCH]           = { AMD_FMT_SOPP, 0x02, "s_branch"           },
    [AMD_S_CBRANCH_SCC0]     = { AMD_FMT_SOPP, 0x04, "s_cbranch_scc0"     },
    [AMD_S_CBRANCH_SCC1]     = { AMD_FMT_SOPP, 0x05, "s_cbranch_scc1"     },
    [AMD_S_CBRANCH_EXECZ]    = { AMD_FMT_SOPP, 0x08, "s_cbranch_execz"    },
    [AMD_S_CBRANCH_EXECNZ]   = { AMD_FMT_SOPP, 0x09, "s_cbranch_execnz"   },
    [AMD_S_ENDPGM]           = { AMD_FMT_SOPP, 0x01, "s_endpgm"           },
    [AMD_S_BARRIER]          = { AMD_FMT_SOPP, 0x0A, "s_barrier"          },
    [AMD_S_TRAP]             = { AMD_FMT_SOPP, 0x12, "s_trap"             },
    [AMD_S_WAITCNT]          = { AMD_FMT_SOPP, 0x0C, "s_waitcnt"          },
    [AMD_S_NOP]              = { AMD_FMT_SOPP, 0x00, "s_nop"              },
    [AMD_S_WAIT_LOADCNT]     = { AMD_FMT_SOPP, 0x00, NULL                 },
    [AMD_S_WAIT_STORECNT]    = { AMD_FMT_SOPP, 0x00, NULL                 },
    [AMD_S_WAIT_DSCNT]       = { AMD_FMT_SOPP, 0x00, NULL                 },
    [AMD_S_WAIT_KMCNT]       = { AMD_FMT_SOPP, 0x00, NULL                 },

    /* SMEM — opcodes same, encoding structure differs (handled in encode.c) */
    [AMD_S_LOAD_DWORD]       = { AMD_FMT_SMEM, 0x00, "s_load_dword"       },
    [AMD_S_LOAD_DWORDX2]     = { AMD_FMT_SMEM, 0x01, "s_load_dwordx2"     },
    [AMD_S_LOAD_DWORDX4]     = { AMD_FMT_SMEM, 0x02, "s_load_dwordx4"     },

    /* VOP2 — float ops stable, int/logic shifted */
    [AMD_V_ADD_U32]          = { AMD_FMT_VOP2, 0x25, "v_add_nc_u32"       },
    [AMD_V_SUB_U32]          = { AMD_FMT_VOP2, 0x26, "v_sub_nc_u32"       },
    [AMD_V_MUL_LO_U32]      = { AMD_FMT_VOP3, 0x169,"v_mul_lo_u32"       },
    [AMD_V_MUL_HI_U32]      = { AMD_FMT_VOP3, 0x16A,"v_mul_hi_u32"       },
    /* per RDNA2 t.76: VOP2 V_AND_B32 = 27 */
    [AMD_V_AND_B32]          = { AMD_FMT_VOP2, 0x1B, "v_and_b32"          },
    /* per RDNA2 t.76: VOP2 V_OR_B32 = 28 */
    [AMD_V_OR_B32]           = { AMD_FMT_VOP2, 0x1C, "v_or_b32"           },
    /* per RDNA2 t.76: VOP2 V_XOR_B32 = 29 */
    [AMD_V_XOR_B32]          = { AMD_FMT_VOP2, 0x1D, "v_xor_b32"          },
    /* per RDNA2 t.76: VOP2 V_LSHLREV_B32 = 26 */
    [AMD_V_LSHLREV_B32]      = { AMD_FMT_VOP2, 0x1A, "v_lshlrev_b32"      },
    /* per RDNA2 t.76: VOP2 V_LSHRREV_B32 = 22 */
    [AMD_V_LSHRREV_B32]      = { AMD_FMT_VOP2, 0x16, "v_lshrrev_b32"      },
    /* per RDNA2 t.76: VOP2 V_ASHRREV_I32 = 24 */
    [AMD_V_ASHRREV_I32]      = { AMD_FMT_VOP2, 0x18, "v_ashrrev_i32"      },
    [AMD_V_ADD_F32]          = { AMD_FMT_VOP2, 0x03, "v_add_f32"          },
    [AMD_V_SUB_F32]          = { AMD_FMT_VOP2, 0x04, "v_sub_f32"          },
    [AMD_V_MUL_F32]          = { AMD_FMT_VOP2, 0x08, "v_mul_f32"          },
    /* per RDNA2 t.76: VOP2 V_CNDMASK_B32 = 1 */
    [AMD_V_CNDMASK_B32]      = { AMD_FMT_VOP2, 0x01, "v_cndmask_b32"      },
    [AMD_V_MIN_F32]          = { AMD_FMT_VOP2, 0x0F, "v_min_f32"          },
    [AMD_V_MAX_F32]          = { AMD_FMT_VOP2, 0x10, "v_max_f32"          },
    [AMD_V_MIN_U32]          = { AMD_FMT_VOP2, 0x13, "v_min_u32"          },
    [AMD_V_MAX_U32]          = { AMD_FMT_VOP2, 0x14, "v_max_u32"          },

    /* VOP1 — largely stable between GFX10 and GFX11 */
    [AMD_V_MOV_B32]          = { AMD_FMT_VOP1, 0x01, "v_mov_b32"          },
    [AMD_V_CVT_F32_I32]      = { AMD_FMT_VOP1, 0x05, "v_cvt_f32_i32"      },
    [AMD_V_CVT_F32_U32]      = { AMD_FMT_VOP1, 0x06, "v_cvt_f32_u32"      },
    [AMD_V_CVT_I32_F32]      = { AMD_FMT_VOP1, 0x08, "v_cvt_i32_f32"      },
    [AMD_V_CVT_U32_F32]      = { AMD_FMT_VOP1, 0x07, "v_cvt_u32_f32"      },
    [AMD_V_CVT_F32_F16]      = { AMD_FMT_VOP1, 0x0B, "v_cvt_f32_f16"      },
    [AMD_V_CVT_F16_F32]      = { AMD_FMT_VOP1, 0x0A, "v_cvt_f16_f32"      },
    [AMD_V_CVT_F64_F32]      = { AMD_FMT_VOP1, 0x10, "v_cvt_f64_f32"      },
    [AMD_V_CVT_F32_F64]      = { AMD_FMT_VOP1, 0x0F, "v_cvt_f32_f64"      },
    [AMD_V_RCP_F32]          = { AMD_FMT_VOP1, 0x2A, "v_rcp_f32"          },
    [AMD_V_SQRT_F32]         = { AMD_FMT_VOP1, 0x33, "v_sqrt_f32"         },
    [AMD_V_RSQ_F32]          = { AMD_FMT_VOP1, 0x2E, "v_rsq_f32"          },
    [AMD_V_EXP_F32]          = { AMD_FMT_VOP1, 0x25, "v_exp_f32"          },
    [AMD_V_LOG_F32]          = { AMD_FMT_VOP1, 0x27, "v_log_f32"          },
    [AMD_V_SIN_F32]          = { AMD_FMT_VOP1, 0x35, "v_sin_f32"          },
    [AMD_V_COS_F32]          = { AMD_FMT_VOP1, 0x36, "v_cos_f32"          },
    [AMD_V_FLOOR_F32]        = { AMD_FMT_VOP1, 0x24, "v_floor_f32"        },
    [AMD_V_CEIL_F32]         = { AMD_FMT_VOP1, 0x22, "v_ceil_f32"         },
    [AMD_V_TRUNC_F32]        = { AMD_FMT_VOP1, 0x21, "v_trunc_f32"        },
    [AMD_V_RNDNE_F32]        = { AMD_FMT_VOP1, 0x23, "v_rndne_f32"        },
    [AMD_V_FRACT_F32]        = { AMD_FMT_VOP1, 0x20, "v_fract_f32"        },
    [AMD_V_NOT_B32]          = { AMD_FMT_VOP1, 0x37, "v_not_b32"          },
    [AMD_V_READFIRSTLANE_B32]= { AMD_FMT_VOP1, 0x02, "v_readfirstlane_b32"},
    [AMD_V_BFREV_B32]        = { AMD_FMT_VOP1, 0x38, "v_bfrev_b32"        },
    [AMD_V_FFBH_U32]         = { AMD_FMT_VOP1, 0x39, "v_ffbh_u32"         },
    [AMD_V_FFBL_B32]         = { AMD_FMT_VOP1, 0x3A, "v_ffbl_b32"         },

    /* VOP3 — GFX10: prefix=0x34, 10-bit opcodes all renumbered */
    [AMD_V_BCNT_U32_B32]     = { AMD_FMT_VOP3, 0x364,"v_bcnt_u32_b32"     },
    [AMD_V_MBCNT_LO_U32_B32] = { AMD_FMT_VOP3, 0x365,"v_mbcnt_lo_u32_b32" },
    [AMD_V_MBCNT_HI_U32_B32] = { AMD_FMT_VOP3, 0x366,"v_mbcnt_hi_u32_b32" },
    /* per RDNA2 t.83: VOP3A V_MAD_U32_U24 = 323 */
    [AMD_V_MAD_U32_U24]      = { AMD_FMT_VOP3, 0x143,"v_mad_u32_u24"      },
    /* per RDNA2 t.83: VOP3A V_BFE_I32 = 329 */
    [AMD_V_BFE_I32]          = { AMD_FMT_VOP3, 0x149,"v_bfe_i32"          },
    /* per RDNA2 t.83: VOP3A V_BFE_U32 = 328 */
    [AMD_V_BFE_U32]          = { AMD_FMT_VOP3, 0x148,"v_bfe_u32"          },
    /* per RDNA2 t.83: VOP3A V_LSHL_ADD_U32 = 838 */
    [AMD_V_LSHL_ADD_U32]     = { AMD_FMT_VOP3, 0x346,"v_lshl_add_u32"     },
    /* per RDNA2 t.83: VOP3A V_ADD3_U32 = 877 */
    [AMD_V_ADD3_U32]         = { AMD_FMT_VOP3, 0x36D,"v_add3_u32"         },
    [AMD_V_ALIGNBIT_B32]     = { AMD_FMT_VOP3, 0x14E,"v_alignbit_b32"     },
    [AMD_V_BFI_B32]          = { AMD_FMT_VOP3, 0x14A,"v_bfi_b32"          },
    [AMD_V_XAD_U32]          = { AMD_FMT_VOP3, 0x345,"v_xad_u32"          },
    /* per RDNA2 t.83: VOP3A V_FMA_F32 = 331, V_DIV_FIXUP_F32 = 351, V_DIV_FMAS_F32 = 367. t.85: VOP3B V_DIV_SCALE_F32 = 365 */
    [AMD_V_FMA_F32]          = { AMD_FMT_VOP3, 0x14B,"v_fma_f32"          },
    [AMD_V_DIV_SCALE_F32]    = { AMD_FMT_VOP3, 0x16D,"v_div_scale_f32"    },
    [AMD_V_DIV_FMAS_F32]     = { AMD_FMT_VOP3, 0x16F,"v_div_fmas_f32"     },
    [AMD_V_DIV_FIXUP_F32]    = { AMD_FMT_VOP3, 0x15F,"v_div_fixup_f32"    },

    /* VOPC — GCN heritage: float=0x00+, int-signed=0x80+, int-unsigned=0xC0+ */
    [AMD_V_CMP_EQ_U32]       = { AMD_FMT_VOPC, 0xC2, "v_cmp_eq_u32"       },
    [AMD_V_CMP_NE_U32]       = { AMD_FMT_VOPC, 0xC5, "v_cmp_ne_u32"       },
    [AMD_V_CMP_LT_U32]       = { AMD_FMT_VOPC, 0xC1, "v_cmp_lt_u32"       },
    [AMD_V_CMP_LE_U32]       = { AMD_FMT_VOPC, 0xC3, "v_cmp_le_u32"       },
    [AMD_V_CMP_GT_U32]       = { AMD_FMT_VOPC, 0xC4, "v_cmp_gt_u32"       },
    [AMD_V_CMP_GE_U32]       = { AMD_FMT_VOPC, 0xC6, "v_cmp_ge_u32"       },
    [AMD_V_CMP_LT_I32]       = { AMD_FMT_VOPC, 0x81, "v_cmp_lt_i32"       },
    [AMD_V_CMP_LE_I32]       = { AMD_FMT_VOPC, 0x83, "v_cmp_le_i32"       },
    [AMD_V_CMP_GT_I32]       = { AMD_FMT_VOPC, 0x84, "v_cmp_gt_i32"       },
    [AMD_V_CMP_GE_I32]       = { AMD_FMT_VOPC, 0x86, "v_cmp_ge_i32"       },
    [AMD_V_CMP_EQ_I32]       = { AMD_FMT_VOPC, 0x82, "v_cmp_eq_i32"       },
    [AMD_V_CMP_NE_I32]       = { AMD_FMT_VOPC, 0x85, "v_cmp_ne_i32"       },
    [AMD_V_CMP_EQ_F32]       = { AMD_FMT_VOPC, 0x02, "v_cmp_eq_f32"       },
    [AMD_V_CMP_NE_F32]       = { AMD_FMT_VOPC, 0x0D, "v_cmp_neq_f32"      },
    [AMD_V_CMP_LT_F32]       = { AMD_FMT_VOPC, 0x01, "v_cmp_lt_f32"       },
    [AMD_V_CMP_LE_F32]       = { AMD_FMT_VOPC, 0x03, "v_cmp_le_f32"       },
    [AMD_V_CMP_GT_F32]       = { AMD_FMT_VOPC, 0x04, "v_cmp_gt_f32"       },
    [AMD_V_CMP_GE_F32]       = { AMD_FMT_VOPC, 0x06, "v_cmp_ge_f32"       },
    [AMD_V_CMP_O_F32]        = { AMD_FMT_VOPC, 0x07, "v_cmp_o_f32"        },
    [AMD_V_CMP_U_F32]        = { AMD_FMT_VOPC, 0x08, "v_cmp_u_f32"        },
    [AMD_V_CMP_NLT_F32]      = { AMD_FMT_VOPC, 0x0E, "v_cmp_nlt_f32"      },
    [AMD_V_CMP_NLE_F32]      = { AMD_FMT_VOPC, 0x0C, "v_cmp_nle_f32"      },
    [AMD_V_CMP_NGT_F32]      = { AMD_FMT_VOPC, 0x0B, "v_cmp_ngt_f32"      },
    [AMD_V_CMP_NGE_F32]      = { AMD_FMT_VOPC, 0x09, "v_cmp_nge_f32"      },
    [AMD_V_CMP_NEQ_F32]      = { AMD_FMT_VOPC, 0x0D, "v_cmp_neq_f32"      },

    /* DS — opcodes stable, mnemonics: read/write (not load/store) */
    [AMD_DS_READ_B32]         = { AMD_FMT_DS, 0x36, "ds_read_b32"         },
    [AMD_DS_WRITE_B32]        = { AMD_FMT_DS, 0x0D, "ds_write_b32"        },
    [AMD_DS_READ_U8] = { AMD_FMT_DS, 0x3A, "ds_read_u8" },
    [AMD_DS_READ_I8] = { AMD_FMT_DS, 0x39, "ds_read_i8" },
    [AMD_DS_READ_U16] = { AMD_FMT_DS, 0x3C, "ds_read_u16" },
    [AMD_DS_READ_I16] = { AMD_FMT_DS, 0x3B, "ds_read_i16" },
    [AMD_DS_WRITE_B8] = { AMD_FMT_DS, 0x1E, "ds_write_b8" },
    [AMD_DS_WRITE_B16] = { AMD_FMT_DS, 0x1F, "ds_write_b16" },
    [AMD_DS_ADD_RTN_U32]      = { AMD_FMT_DS, 0x20, "ds_add_rtn_u32"      },
    [AMD_DS_SUB_RTN_U32]      = { AMD_FMT_DS, 0x21, "ds_sub_rtn_u32"      },
    [AMD_DS_AND_RTN_B32]      = { AMD_FMT_DS, 0x29, "ds_and_rtn_b32"      },
    [AMD_DS_OR_RTN_B32]       = { AMD_FMT_DS, 0x2A, "ds_or_rtn_b32"       },
    [AMD_DS_XOR_RTN_B32]      = { AMD_FMT_DS, 0x2B, "ds_xor_rtn_b32"      },
    [AMD_DS_MIN_RTN_I32]      = { AMD_FMT_DS, 0x25, "ds_min_rtn_i32"      },
    [AMD_DS_MAX_RTN_I32]      = { AMD_FMT_DS, 0x26, "ds_max_rtn_i32"      },
    [AMD_DS_SWIZZLE_B32]      = { AMD_FMT_DS, 0x35, "ds_swizzle_b32"      },
    [AMD_DS_BPERMUTE_B32]     = { AMD_FMT_DS, 0xB3, "ds_bpermute_b32"     },

    /* FLAT_GBL — load opcodes renumbered (0x0C/0x0D), stores same as GFX11 */
    [AMD_GLOBAL_LOAD_DWORD]      = { AMD_FMT_FLAT_GBL, 0x0C, "global_load_dword"      },
    [AMD_GLOBAL_STORE_DWORD]     = { AMD_FMT_FLAT_GBL, 0x1C, "global_store_dword"     },
    [AMD_GLOBAL_LOAD_UBYTE] = { AMD_FMT_FLAT_GBL, 0x08, "global_load_ubyte" },
    [AMD_GLOBAL_LOAD_SBYTE] = { AMD_FMT_FLAT_GBL, 0x09, "global_load_sbyte" },
    [AMD_GLOBAL_LOAD_USHORT] = { AMD_FMT_FLAT_GBL, 0x0A, "global_load_ushort" },
    [AMD_GLOBAL_LOAD_SSHORT] = { AMD_FMT_FLAT_GBL, 0x0B, "global_load_sshort" },
    [AMD_GLOBAL_STORE_BYTE] = { AMD_FMT_FLAT_GBL, 0x18, "global_store_byte" },
    [AMD_GLOBAL_STORE_SHORT] = { AMD_FMT_FLAT_GBL, 0x1A, "global_store_short" },
    [AMD_GLOBAL_LOAD_DWORDX2]    = { AMD_FMT_FLAT_GBL, 0x0D, "global_load_dwordx2"    },
    [AMD_GLOBAL_STORE_DWORDX2]   = { AMD_FMT_FLAT_GBL, 0x1D, "global_store_dwordx2"   },
    [AMD_GLOBAL_ATOMIC_ADD]      = { AMD_FMT_FLAT_GBL, 0x32, "global_atomic_add"      },
    [AMD_GLOBAL_ATOMIC_SUB]      = { AMD_FMT_FLAT_GBL, 0x33, "global_atomic_sub"      },
    [AMD_GLOBAL_ATOMIC_AND]      = { AMD_FMT_FLAT_GBL, 0x39, "global_atomic_and"      },
    [AMD_GLOBAL_ATOMIC_OR]       = { AMD_FMT_FLAT_GBL, 0x3A, "global_atomic_or"       },
    [AMD_GLOBAL_ATOMIC_XOR]      = { AMD_FMT_FLAT_GBL, 0x3B, "global_atomic_xor"      },
    [AMD_GLOBAL_ATOMIC_SMIN]     = { AMD_FMT_FLAT_GBL, 0x35, "global_atomic_smin"     },
    [AMD_GLOBAL_ATOMIC_SMAX]     = { AMD_FMT_FLAT_GBL, 0x37, "global_atomic_smax"     },
    [AMD_GLOBAL_ATOMIC_SWAP]     = { AMD_FMT_FLAT_GBL, 0x30, "global_atomic_swap"     },
    [AMD_GLOBAL_ATOMIC_CMPSWAP]  = { AMD_FMT_FLAT_GBL, 0x31, "global_atomic_cmpswap"  },

    /* FLAT_SCR — load renumbered (0x0C), store same */
    [AMD_SCRATCH_LOAD_DWORD]     = { AMD_FMT_FLAT_SCR, 0x0C, "scratch_load_dword"     },
    [AMD_SCRATCH_STORE_DWORD]    = { AMD_FMT_FLAT_SCR, 0x1C, "scratch_store_dword"    },
    [AMD_SCRATCH_LOAD_UBYTE] = { AMD_FMT_FLAT_SCR, 0x08, "scratch_load_ubyte" },
    [AMD_SCRATCH_LOAD_SBYTE] = { AMD_FMT_FLAT_SCR, 0x09, "scratch_load_sbyte" },
    [AMD_SCRATCH_LOAD_USHORT] = { AMD_FMT_FLAT_SCR, 0x0A, "scratch_load_ushort" },
    [AMD_SCRATCH_LOAD_SSHORT] = { AMD_FMT_FLAT_SCR, 0x0B, "scratch_load_sshort" },
    [AMD_SCRATCH_STORE_BYTE] = { AMD_FMT_FLAT_SCR, 0x18, "scratch_store_byte" },
    [AMD_SCRATCH_STORE_SHORT] = { AMD_FMT_FLAT_SCR, 0x1A, "scratch_store_short" },

    /* FLAT — not used on RDNA, CDNA only */
    [AMD_FLAT_LOAD_DWORD]        = { AMD_FMT_FLAT, 0x00, NULL },
    [AMD_FLAT_STORE_DWORD]       = { AMD_FMT_FLAT, 0x00, NULL },

    /* Pseudo */
    [AMD_PSEUDO_PHI]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_PHI"  },
    [AMD_PSEUDO_COPY]            = { AMD_FMT_PSEUDO, 0, "PSEUDO_COPY" },
    [AMD_PSEUDO_DEF]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_DEF"  },

    /* Doubles */
    [AMD_V_CVT_F64_I32]        = { AMD_FMT_VOP1, 0x04, "v_cvt_f64_i32"       },
    [AMD_V_CVT_F64_U32]        = { AMD_FMT_VOP1, 0x16, "v_cvt_f64_u32"       },
    [AMD_V_CVT_I32_F64]        = { AMD_FMT_VOP1, 0x03, "v_cvt_i32_f64"       },
    [AMD_V_CVT_U32_F64]        = { AMD_FMT_VOP1, 0x15, "v_cvt_u32_f64"       },
    [AMD_V_RCP_F64]            = { AMD_FMT_VOP1, 0x2F, "v_rcp_f64"           },
    [AMD_V_SQRT_F64]           = { AMD_FMT_VOP1, 0x34, "v_sqrt_f64"          },
    [AMD_V_RSQ_F64]            = { AMD_FMT_VOP1, 0x31, "v_rsq_f64"           },
    [AMD_V_FLOOR_F64]          = { AMD_FMT_VOP1, 0x1A, "v_floor_f64"         },
    [AMD_V_CEIL_F64]           = { AMD_FMT_VOP1, 0x18, "v_ceil_f64"          },
    [AMD_V_TRUNC_F64]          = { AMD_FMT_VOP1, 0x17, "v_trunc_f64"         },
    [AMD_V_RNDNE_F64]          = { AMD_FMT_VOP1, 0x19, "v_rndne_f64"         },
    [AMD_V_FRACT_F64]          = { AMD_FMT_VOP1, 0x3E, "v_fract_f64"         },
    [AMD_V_ADD_F64]            = { AMD_FMT_VOP3, 0x164, "v_add_f64"           },
    [AMD_V_MUL_F64]            = { AMD_FMT_VOP3, 0x165, "v_mul_f64"           },
    [AMD_V_MIN_F64]            = { AMD_FMT_VOP3, 0x166, "v_min_f64"           },
    [AMD_V_MAX_F64]            = { AMD_FMT_VOP3, 0x167, "v_max_f64"           },
    [AMD_V_LDEXP_F64]          = { AMD_FMT_VOP3, 0x168, "v_ldexp_f64"         },
    [AMD_V_FMA_F64]            = { AMD_FMT_VOP3, 0x14C, "v_fma_f64"           },
    [AMD_V_DIV_SCALE_F64]      = { AMD_FMT_VOP3, 0x16E, "v_div_scale_f64"     },
    [AMD_V_DIV_FMAS_F64]       = { AMD_FMT_VOP3, 0x170, "v_div_fmas_f64"      },
    [AMD_V_DIV_FIXUP_F64]      = { AMD_FMT_VOP3, 0x160, "v_div_fixup_f64"     },
    [AMD_V_CMP_EQ_F64]         = { AMD_FMT_VOPC, 0x22, "v_cmp_eq_f64"        },
    [AMD_V_CMP_LG_F64]         = { AMD_FMT_VOPC, 0x25, "v_cmp_lg_f64"        },
    [AMD_V_CMP_LT_F64]         = { AMD_FMT_VOPC, 0x21, "v_cmp_lt_f64"        },
    [AMD_V_CMP_LE_F64]         = { AMD_FMT_VOPC, 0x23, "v_cmp_le_f64"        },
    [AMD_V_CMP_GT_F64]         = { AMD_FMT_VOPC, 0x24, "v_cmp_gt_f64"        },
    [AMD_V_CMP_GE_F64]         = { AMD_FMT_VOPC, 0x26, "v_cmp_ge_f64"        },
    [AMD_V_CMP_O_F64]          = { AMD_FMT_VOPC, 0x27, "v_cmp_o_f64"         },
    [AMD_V_CMP_U_F64]          = { AMD_FMT_VOPC, 0x28, "v_cmp_u_f64"         },
    [AMD_V_CMP_NLT_F64]        = { AMD_FMT_VOPC, 0x2E, "v_cmp_nlt_f64"       },
    [AMD_V_CMP_NLE_F64]        = { AMD_FMT_VOPC, 0x2C, "v_cmp_nle_f64"       },
    [AMD_V_CMP_NGT_F64]        = { AMD_FMT_VOPC, 0x2B, "v_cmp_ngt_f64"       },
    [AMD_V_CMP_NGE_F64]        = { AMD_FMT_VOPC, 0x29, "v_cmp_nge_f64"       },
    [AMD_V_CMP_NEQ_F64]        = { AMD_FMT_VOPC, 0x2D, "v_cmp_neq_f64"       },
    [AMD_V_CMP_NLG_F64]        = { AMD_FMT_VOPC, 0x2A, "v_cmp_nlg_f64"       },
    [AMD_V_CMP_CLASS_F64]      = { AMD_FMT_VOPC, 0xA8, "v_cmp_class_f64"     },
};

/* ---- GFX9 Encoding Table (gfx90a, CDNA 2, Wave64) ---- */
/*
 * Opcodes verified by assembling with llvm-mc --mcpu=gfx90a and
 * reading the entrails. The _b64 variants exist here because Wave64
 * EXEC is 64 bits wide and we need to manipulate it without shame.
 */

const amd_enc_entry_t amd_enc_table_gfx9[AMD_OP_COUNT] = {
    /* SOP2 — GFX9 interleaves _b32/_b64 as consecutive opcodes */
    [AMD_S_ADD_U32]         = { AMD_FMT_SOP2, 0x00, "s_add_u32"         },
    /* per CDNA3 12.1, RDNA2 t.66, RDNA3 t.66: SOP2 S_ADDC_U32 = 4 */
    [AMD_S_ADDC_U32]        = { AMD_FMT_SOP2, 0x04, "s_addc_u32"        },
    [AMD_S_ADD_I32]         = { AMD_FMT_SOP2, 0x02, "s_add_i32"         },
    [AMD_S_SUB_U32]         = { AMD_FMT_SOP2, 0x01, "s_sub_u32"         },
    [AMD_S_MUL_I32]         = { AMD_FMT_SOP2, 0x24, "s_mul_i32"         },
    [AMD_S_AND_B32]         = { AMD_FMT_SOP2, 0x0C, "s_and_b32"         },
    [AMD_S_OR_B32]          = { AMD_FMT_SOP2, 0x0E, "s_or_b32"          },
    [AMD_S_XOR_B32]         = { AMD_FMT_SOP2, 0x10, "s_xor_b32"         },
    [AMD_S_LSHL_B32]        = { AMD_FMT_SOP2, 0x1C, "s_lshl_b32"        },
    [AMD_S_LSHR_B32]        = { AMD_FMT_SOP2, 0x1E, "s_lshr_b32"        },
    [AMD_S_ASHR_I32]        = { AMD_FMT_SOP2, 0x20, "s_ashr_i32"        },
    [AMD_S_ANDN2_B32]       = { AMD_FMT_SOP2, 0x12, "s_andn2_b32"       },
    [AMD_S_ORN2_B32]        = { AMD_FMT_SOP2, 0x14, "s_orn2_b32"        },
    [AMD_S_BFE_I32]         = { AMD_FMT_SOP2, 0x26, "s_bfe_i32"         },
    [AMD_S_CSELECT_B32]     = { AMD_FMT_SOP2, 0x0A, "s_cselect_b32"     },
    /* _b64 SOP2 (Wave64 EXEC manipulation) */
    [AMD_S_AND_B64]         = { AMD_FMT_SOP2, 0x0D, "s_and_b64"         },
    [AMD_S_OR_B64]          = { AMD_FMT_SOP2, 0x0F, "s_or_b64"          },
    [AMD_S_XOR_B64]         = { AMD_FMT_SOP2, 0x11, "s_xor_b64"         },
    [AMD_S_ANDN2_B64]       = { AMD_FMT_SOP2, 0x13, "s_andn2_b64"       },
    [AMD_S_ORN2_B64]        = { AMD_FMT_SOP2, 0x15, "s_orn2_b64"        },

    /* SOP1 — s_mov_b32 back at 0x00 where it belongs */
    [AMD_S_MOV_B32]         = { AMD_FMT_SOP1, 0x00, "s_mov_b32"         },
    [AMD_S_NOT_B32]         = { AMD_FMT_SOP1, 0x04, "s_not_b32"         },
    [AMD_S_AND_SAVEEXEC_B32]= { AMD_FMT_SOP1, 0x00, NULL                }, /* Wave32 only */
    [AMD_S_MOV_B64]         = { AMD_FMT_SOP1, 0x01, "s_mov_b64"         },
    [AMD_S_NOT_B64]         = { AMD_FMT_SOP1, 0x05, "s_not_b64"         },
    [AMD_S_AND_SAVEEXEC_B64]= { AMD_FMT_SOP1, 0x20, "s_and_saveexec_b64"},
    [AMD_S_SETPC_B64]       = { AMD_FMT_SOP1, 0x1D, "s_setpc_b64"       },
    [AMD_S_SWAPPC_B64]      = { AMD_FMT_SOP1, 0x1E, "s_swappc_b64"      },
    [AMD_S_GETPC_B64]       = { AMD_FMT_SOP1, 0x1C, "s_getpc_b64"       },
    [AMD_GADDR]             = { AMD_FMT_GADDR, 0x00, "s_getpc_b64"       },
    [AMD_MCALL]             = { AMD_FMT_PSEUDO, 0x00, "PSEUDO_CALL"     },

    /* SOPC — GFX10: NE is "lg" (less-or-greater) */
    [AMD_S_CMP_EQ_U32]      = { AMD_FMT_SOPC, 0x06, "s_cmp_eq_u32"      },
    [AMD_S_CMP_NE_U32]      = { AMD_FMT_SOPC, 0x07, "s_cmp_lg_u32"      },
    [AMD_S_CMP_LT_U32]      = { AMD_FMT_SOPC, 0x0A, "s_cmp_lt_u32"      },
    [AMD_S_CMP_LE_U32]      = { AMD_FMT_SOPC, 0x0B, "s_cmp_le_u32"      },
    [AMD_S_CMP_GT_U32]      = { AMD_FMT_SOPC, 0x08, "s_cmp_gt_u32"      },
    [AMD_S_CMP_GE_U32]      = { AMD_FMT_SOPC, 0x09, "s_cmp_ge_u32"      },
    [AMD_S_CMP_LT_I32]      = { AMD_FMT_SOPC, 0x04, "s_cmp_lt_i32"      },
    [AMD_S_CMP_LE_I32]      = { AMD_FMT_SOPC, 0x05, "s_cmp_le_i32"      },
    [AMD_S_CMP_GT_I32]      = { AMD_FMT_SOPC, 0x02, "s_cmp_gt_i32"      },
    [AMD_S_CMP_GE_I32]      = { AMD_FMT_SOPC, 0x03, "s_cmp_ge_i32"      },
    [AMD_S_CMP_EQ_I32]      = { AMD_FMT_SOPC, 0x00, "s_cmp_eq_i32"      },
    [AMD_S_CMP_NE_I32]      = { AMD_FMT_SOPC, 0x01, "s_cmp_lg_i32"      },

    /* SOPP — same as GFX10. Stable from GFX9 through the heat death */
    [AMD_S_BRANCH]           = { AMD_FMT_SOPP, 0x02, "s_branch"           },
    [AMD_S_CBRANCH_SCC0]     = { AMD_FMT_SOPP, 0x04, "s_cbranch_scc0"     },
    [AMD_S_CBRANCH_SCC1]     = { AMD_FMT_SOPP, 0x05, "s_cbranch_scc1"     },
    [AMD_S_CBRANCH_EXECZ]    = { AMD_FMT_SOPP, 0x08, "s_cbranch_execz"    },
    [AMD_S_CBRANCH_EXECNZ]   = { AMD_FMT_SOPP, 0x09, "s_cbranch_execnz"   },
    [AMD_S_ENDPGM]           = { AMD_FMT_SOPP, 0x01, "s_endpgm"           },
    [AMD_S_BARRIER]          = { AMD_FMT_SOPP, 0x0A, "s_barrier"          },
    [AMD_S_TRAP]             = { AMD_FMT_SOPP, 0x12, "s_trap"             },
    [AMD_S_WAITCNT]          = { AMD_FMT_SOPP, 0x0C, "s_waitcnt"          },
    [AMD_S_NOP]              = { AMD_FMT_SOPP, 0x00, "s_nop"              },
    [AMD_S_WAIT_LOADCNT]     = { AMD_FMT_SOPP, 0x00, NULL                 }, /* GFX12 only */
    [AMD_S_WAIT_STORECNT]    = { AMD_FMT_SOPP, 0x00, NULL                 },
    [AMD_S_WAIT_DSCNT]       = { AMD_FMT_SOPP, 0x00, NULL                 },
    [AMD_S_WAIT_KMCNT]       = { AMD_FMT_SOPP, 0x00, NULL                 },

    /* SMEM — same opcodes, different prefix (0x30 not 0x3D, handled in encode.c) */
    [AMD_S_LOAD_DWORD]       = { AMD_FMT_SMEM, 0x00, "s_load_dword"       },
    [AMD_S_LOAD_DWORDX2]     = { AMD_FMT_SMEM, 0x01, "s_load_dwordx2"     },
    [AMD_S_LOAD_DWORDX4]     = { AMD_FMT_SMEM, 0x02, "s_load_dwordx4"     },

    /* VOP2 — GFX9 added v_add_u32 (0x34) / v_sub_u32 (0x35) without carry.
       0x19/0x1A are the carry variants (v_add_co_u32) that clobber VCC. */
    [AMD_V_ADD_U32]          = { AMD_FMT_VOP2, 0x34, "v_add_u32"          },
    [AMD_V_SUB_U32]          = { AMD_FMT_VOP2, 0x35, "v_sub_u32"          },
    [AMD_V_MUL_LO_U32]      = { AMD_FMT_VOP3, 0x285,"v_mul_lo_u32"       },
    [AMD_V_MUL_HI_U32]      = { AMD_FMT_VOP3, 0x286,"v_mul_hi_u32"       },
    [AMD_V_AND_B32]          = { AMD_FMT_VOP2, 0x13, "v_and_b32"          },
    [AMD_V_OR_B32]           = { AMD_FMT_VOP2, 0x14, "v_or_b32"           },
    [AMD_V_XOR_B32]          = { AMD_FMT_VOP2, 0x15, "v_xor_b32"          },
    [AMD_V_LSHLREV_B32]      = { AMD_FMT_VOP2, 0x12, "v_lshlrev_b32"      },
    [AMD_V_LSHRREV_B32]      = { AMD_FMT_VOP2, 0x10, "v_lshrrev_b32"      },
    [AMD_V_ASHRREV_I32]      = { AMD_FMT_VOP2, 0x11, "v_ashrrev_i32"      },
    [AMD_V_ADD_F32]          = { AMD_FMT_VOP2, 0x01, "v_add_f32"          },
    [AMD_V_SUB_F32]          = { AMD_FMT_VOP2, 0x02, "v_sub_f32"          },
    [AMD_V_MUL_F32]          = { AMD_FMT_VOP2, 0x05, "v_mul_f32"          },
    [AMD_V_CNDMASK_B32]      = { AMD_FMT_VOP2, 0x00, "v_cndmask_b32"      },
    [AMD_V_MIN_F32]          = { AMD_FMT_VOP2, 0x0A, "v_min_f32"          },
    [AMD_V_MAX_F32]          = { AMD_FMT_VOP2, 0x0B, "v_max_f32"          },
    [AMD_V_MIN_U32]          = { AMD_FMT_VOP2, 0x0E, "v_min_u32"          },
    [AMD_V_MAX_U32]          = { AMD_FMT_VOP2, 0x0F, "v_max_u32"          },

    /* VOP1 — conversions stable, transcendentals renumbered */
    [AMD_V_MOV_B32]          = { AMD_FMT_VOP1, 0x01, "v_mov_b32"          },
    [AMD_V_CVT_F32_I32]      = { AMD_FMT_VOP1, 0x05, "v_cvt_f32_i32"      },
    [AMD_V_CVT_F32_U32]      = { AMD_FMT_VOP1, 0x06, "v_cvt_f32_u32"      },
    [AMD_V_CVT_I32_F32]      = { AMD_FMT_VOP1, 0x08, "v_cvt_i32_f32"      },
    [AMD_V_CVT_U32_F32]      = { AMD_FMT_VOP1, 0x07, "v_cvt_u32_f32"      },
    [AMD_V_CVT_F32_F16]      = { AMD_FMT_VOP1, 0x0B, "v_cvt_f32_f16"      },
    [AMD_V_CVT_F16_F32]      = { AMD_FMT_VOP1, 0x0A, "v_cvt_f16_f32"      },
    [AMD_V_CVT_F64_F32]      = { AMD_FMT_VOP1, 0x10, "v_cvt_f64_f32"      },
    [AMD_V_CVT_F32_F64]      = { AMD_FMT_VOP1, 0x0F, "v_cvt_f32_f64"      },
    [AMD_V_RCP_F32]          = { AMD_FMT_VOP1, 0x22, "v_rcp_f32"          },
    [AMD_V_SQRT_F32]         = { AMD_FMT_VOP1, 0x27, "v_sqrt_f32"         },
    [AMD_V_RSQ_F32]          = { AMD_FMT_VOP1, 0x24, "v_rsq_f32"          },
    [AMD_V_EXP_F32]          = { AMD_FMT_VOP1, 0x20, "v_exp_f32"          },
    [AMD_V_LOG_F32]          = { AMD_FMT_VOP1, 0x21, "v_log_f32"          },
    [AMD_V_SIN_F32]          = { AMD_FMT_VOP1, 0x29, "v_sin_f32"          },
    [AMD_V_COS_F32]          = { AMD_FMT_VOP1, 0x2A, "v_cos_f32"          },
    [AMD_V_FLOOR_F32]        = { AMD_FMT_VOP1, 0x1F, "v_floor_f32"        },
    [AMD_V_CEIL_F32]         = { AMD_FMT_VOP1, 0x1D, "v_ceil_f32"         },
    [AMD_V_TRUNC_F32]        = { AMD_FMT_VOP1, 0x1C, "v_trunc_f32"        },
    [AMD_V_RNDNE_F32]        = { AMD_FMT_VOP1, 0x1E, "v_rndne_f32"        },
    [AMD_V_FRACT_F32]        = { AMD_FMT_VOP1, 0x1B, "v_fract_f32"        },
    [AMD_V_NOT_B32]          = { AMD_FMT_VOP1, 0x2B, "v_not_b32"          },
    [AMD_V_READFIRSTLANE_B32]= { AMD_FMT_VOP1, 0x02, "v_readfirstlane_b32"},
    [AMD_V_BFREV_B32]        = { AMD_FMT_VOP1, 0x2C, "v_bfrev_b32"        },
    [AMD_V_FFBH_U32]         = { AMD_FMT_VOP1, 0x2D, "v_ffbh_u32"         },
    [AMD_V_FFBL_B32]         = { AMD_FMT_VOP1, 0x2E, "v_ffbl_b32"         },

    /* VOP3 — prefix 0x34 (not 0x35), VDST at [15:8] (handled in encode.c) */
    [AMD_V_BCNT_U32_B32]     = { AMD_FMT_VOP3, 0x28B,"v_bcnt_u32_b32"     },
    [AMD_V_MBCNT_LO_U32_B32] = { AMD_FMT_VOP3, 0x28C,"v_mbcnt_lo_u32_b32" },
    [AMD_V_MBCNT_HI_U32_B32] = { AMD_FMT_VOP3, 0x28D,"v_mbcnt_hi_u32_b32" },
    [AMD_V_MAD_U32_U24]      = { AMD_FMT_VOP3, 0x1C3,"v_mad_u32_u24"      },
    [AMD_V_BFE_I32]          = { AMD_FMT_VOP3, 0x1C9,"v_bfe_i32"          },
    [AMD_V_BFE_U32]          = { AMD_FMT_VOP3, 0x1C8,"v_bfe_u32"          },
    [AMD_V_LSHL_ADD_U32]     = { AMD_FMT_VOP3, 0x1FD,"v_lshl_add_u32"     },
    [AMD_V_ADD3_U32]         = { AMD_FMT_VOP3, 0x1FF,"v_add3_u32"         },
    [AMD_V_ALIGNBIT_B32]     = { AMD_FMT_VOP3, 0x1CE,"v_alignbit_b32"     },
    [AMD_V_BFI_B32]          = { AMD_FMT_VOP3, 0x1CA,"v_bfi_b32"          },
    [AMD_V_XAD_U32]          = { AMD_FMT_VOP3, 0x1F3,"v_xad_u32"          },
    /* per CDNA3 12.11: V_FMA_F32 = 459, V_DIV_FIXUP_F32 = 478, V_DIV_SCALE_F32 = 480, V_DIV_FMAS_F32 = 482 */
    [AMD_V_FMA_F32]          = { AMD_FMT_VOP3, 0x1CB,"v_fma_f32"          },
    [AMD_V_DIV_SCALE_F32]    = { AMD_FMT_VOP3, 0x1E0,"v_div_scale_f32"    },
    [AMD_V_DIV_FMAS_F32]     = { AMD_FMT_VOP3, 0x1E2,"v_div_fmas_f32"     },
    [AMD_V_DIV_FIXUP_F32]    = { AMD_FMT_VOP3, 0x1DE,"v_div_fixup_f32"    },

    /* VOPC — GCN heritage: opcodes doubled to make room for v_cmpx_ */
    [AMD_V_CMP_EQ_U32]       = { AMD_FMT_VOPC, 0xCA, "v_cmp_eq_u32"       },
    [AMD_V_CMP_NE_U32]       = { AMD_FMT_VOPC, 0xCD, "v_cmp_ne_u32"       },
    [AMD_V_CMP_LT_U32]       = { AMD_FMT_VOPC, 0xC9, "v_cmp_lt_u32"       },
    [AMD_V_CMP_LE_U32]       = { AMD_FMT_VOPC, 0xCB, "v_cmp_le_u32"       },
    [AMD_V_CMP_GT_U32]       = { AMD_FMT_VOPC, 0xCC, "v_cmp_gt_u32"       },
    [AMD_V_CMP_GE_U32]       = { AMD_FMT_VOPC, 0xCE, "v_cmp_ge_u32"       },
    [AMD_V_CMP_LT_I32]       = { AMD_FMT_VOPC, 0xC1, "v_cmp_lt_i32"       },
    [AMD_V_CMP_LE_I32]       = { AMD_FMT_VOPC, 0xC3, "v_cmp_le_i32"       },
    [AMD_V_CMP_GT_I32]       = { AMD_FMT_VOPC, 0xC4, "v_cmp_gt_i32"       },
    [AMD_V_CMP_GE_I32]       = { AMD_FMT_VOPC, 0xC6, "v_cmp_ge_i32"       },
    [AMD_V_CMP_EQ_I32]       = { AMD_FMT_VOPC, 0xC2, "v_cmp_eq_i32"       },
    [AMD_V_CMP_NE_I32]       = { AMD_FMT_VOPC, 0xC5, "v_cmp_ne_i32"       },
    [AMD_V_CMP_EQ_F32]       = { AMD_FMT_VOPC, 0x42, "v_cmp_eq_f32"       },
    [AMD_V_CMP_NE_F32]       = { AMD_FMT_VOPC, 0x4D, "v_cmp_neq_f32"      },
    [AMD_V_CMP_LT_F32]       = { AMD_FMT_VOPC, 0x41, "v_cmp_lt_f32"       },
    [AMD_V_CMP_LE_F32]       = { AMD_FMT_VOPC, 0x43, "v_cmp_le_f32"       },
    [AMD_V_CMP_GT_F32]       = { AMD_FMT_VOPC, 0x44, "v_cmp_gt_f32"       },
    [AMD_V_CMP_GE_F32]       = { AMD_FMT_VOPC, 0x46, "v_cmp_ge_f32"       },
    [AMD_V_CMP_O_F32]        = { AMD_FMT_VOPC, 0x47, "v_cmp_o_f32"        },
    [AMD_V_CMP_U_F32]        = { AMD_FMT_VOPC, 0x48, "v_cmp_u_f32"        },
    [AMD_V_CMP_NLT_F32]      = { AMD_FMT_VOPC, 0x4E, "v_cmp_nlt_f32"      },
    [AMD_V_CMP_NLE_F32]      = { AMD_FMT_VOPC, 0x4C, "v_cmp_nle_f32"      },
    [AMD_V_CMP_NGT_F32]      = { AMD_FMT_VOPC, 0x4B, "v_cmp_ngt_f32"      },
    [AMD_V_CMP_NGE_F32]      = { AMD_FMT_VOPC, 0x49, "v_cmp_nge_f32"      },
    [AMD_V_CMP_NEQ_F32]      = { AMD_FMT_VOPC, 0x4D, "v_cmp_neq_f32"      },

    /* DS — read/write (not load/store). swizzle/bpermute renumbered */
    [AMD_DS_READ_B32]         = { AMD_FMT_DS, 0x36, "ds_read_b32"         },
    [AMD_DS_WRITE_B32]        = { AMD_FMT_DS, 0x0D, "ds_write_b32"        },
    [AMD_DS_READ_U8] = { AMD_FMT_DS, 0x3A, "ds_read_u8" },
    [AMD_DS_READ_I8] = { AMD_FMT_DS, 0x39, "ds_read_i8" },
    [AMD_DS_READ_U16] = { AMD_FMT_DS, 0x3C, "ds_read_u16" },
    [AMD_DS_READ_I16] = { AMD_FMT_DS, 0x3B, "ds_read_i16" },
    [AMD_DS_WRITE_B8] = { AMD_FMT_DS, 0x1E, "ds_write_b8" },
    [AMD_DS_WRITE_B16] = { AMD_FMT_DS, 0x1F, "ds_write_b16" },
    [AMD_DS_ADD_RTN_U32]      = { AMD_FMT_DS, 0x20, "ds_add_rtn_u32"      },
    [AMD_DS_SUB_RTN_U32]      = { AMD_FMT_DS, 0x21, "ds_sub_rtn_u32"      },
    [AMD_DS_AND_RTN_B32]      = { AMD_FMT_DS, 0x29, "ds_and_rtn_b32"      },
    [AMD_DS_OR_RTN_B32]       = { AMD_FMT_DS, 0x2A, "ds_or_rtn_b32"       },
    [AMD_DS_XOR_RTN_B32]      = { AMD_FMT_DS, 0x2B, "ds_xor_rtn_b32"      },
    [AMD_DS_MIN_RTN_I32]      = { AMD_FMT_DS, 0x25, "ds_min_rtn_i32"      },
    [AMD_DS_MAX_RTN_I32]      = { AMD_FMT_DS, 0x26, "ds_max_rtn_i32"      },
    [AMD_DS_SWIZZLE_B32]      = { AMD_FMT_DS, 0x3D, "ds_swizzle_b32"      },
    [AMD_DS_BPERMUTE_B32]     = { AMD_FMT_DS, 0x3F, "ds_bpermute_b32"     },

    /* FLAT_GBL — loads/stores renumbered, atomics in 0x40+ range */
    [AMD_GLOBAL_LOAD_DWORD]      = { AMD_FMT_FLAT_GBL, 0x14, "global_load_dword"      },
    [AMD_GLOBAL_STORE_DWORD]     = { AMD_FMT_FLAT_GBL, 0x1C, "global_store_dword"     },
    [AMD_GLOBAL_LOAD_UBYTE] = { AMD_FMT_FLAT_GBL, 0x10, "global_load_ubyte" },
    [AMD_GLOBAL_LOAD_SBYTE] = { AMD_FMT_FLAT_GBL, 0x11, "global_load_sbyte" },
    [AMD_GLOBAL_LOAD_USHORT] = { AMD_FMT_FLAT_GBL, 0x12, "global_load_ushort" },
    [AMD_GLOBAL_LOAD_SSHORT] = { AMD_FMT_FLAT_GBL, 0x13, "global_load_sshort" },
    [AMD_GLOBAL_STORE_BYTE] = { AMD_FMT_FLAT_GBL, 0x18, "global_store_byte" },
    [AMD_GLOBAL_STORE_SHORT] = { AMD_FMT_FLAT_GBL, 0x1A, "global_store_short" },
    [AMD_GLOBAL_LOAD_DWORDX2]    = { AMD_FMT_FLAT_GBL, 0x15, "global_load_dwordx2"    },
    [AMD_GLOBAL_STORE_DWORDX2]   = { AMD_FMT_FLAT_GBL, 0x1D, "global_store_dwordx2"   },
    [AMD_GLOBAL_ATOMIC_ADD]      = { AMD_FMT_FLAT_GBL, 0x42, "global_atomic_add"      },
    [AMD_GLOBAL_ATOMIC_SUB]      = { AMD_FMT_FLAT_GBL, 0x43, "global_atomic_sub"      },
    [AMD_GLOBAL_ATOMIC_AND]      = { AMD_FMT_FLAT_GBL, 0x48, "global_atomic_and"      },
    [AMD_GLOBAL_ATOMIC_OR]       = { AMD_FMT_FLAT_GBL, 0x49, "global_atomic_or"       },
    [AMD_GLOBAL_ATOMIC_XOR]      = { AMD_FMT_FLAT_GBL, 0x4A, "global_atomic_xor"      },
    [AMD_GLOBAL_ATOMIC_SMIN]     = { AMD_FMT_FLAT_GBL, 0x44, "global_atomic_smin"     },
    [AMD_GLOBAL_ATOMIC_SMAX]     = { AMD_FMT_FLAT_GBL, 0x46, "global_atomic_smax"     },
    [AMD_GLOBAL_ATOMIC_SWAP]     = { AMD_FMT_FLAT_GBL, 0x40, "global_atomic_swap"     },
    [AMD_GLOBAL_ATOMIC_CMPSWAP]  = { AMD_FMT_FLAT_GBL, 0x41, "global_atomic_cmpswap"  },

    /* FLAT_SCR — same opcodes as FLAT_GBL, differentiated by SEG field */
    [AMD_SCRATCH_LOAD_DWORD]     = { AMD_FMT_FLAT_SCR, 0x14, "scratch_load_dword"     },
    [AMD_SCRATCH_STORE_DWORD]    = { AMD_FMT_FLAT_SCR, 0x1C, "scratch_store_dword"    },
    [AMD_SCRATCH_LOAD_UBYTE] = { AMD_FMT_FLAT_SCR, 0x10, "scratch_load_ubyte" },
    [AMD_SCRATCH_LOAD_SBYTE] = { AMD_FMT_FLAT_SCR, 0x11, "scratch_load_sbyte" },
    [AMD_SCRATCH_LOAD_USHORT] = { AMD_FMT_FLAT_SCR, 0x12, "scratch_load_ushort" },
    [AMD_SCRATCH_LOAD_SSHORT] = { AMD_FMT_FLAT_SCR, 0x13, "scratch_load_sshort" },
    [AMD_SCRATCH_STORE_BYTE] = { AMD_FMT_FLAT_SCR, 0x18, "scratch_store_byte" },
    [AMD_SCRATCH_STORE_SHORT] = { AMD_FMT_FLAT_SCR, 0x1A, "scratch_store_short" },

    /* FLAT — true flat (SEG=0). CDNA uses private aperture for scratch. */
    [AMD_FLAT_LOAD_DWORD]        = { AMD_FMT_FLAT, 0x14, "flat_load_dword"        },
    [AMD_FLAT_STORE_DWORD]       = { AMD_FMT_FLAT, 0x1C, "flat_store_dword"       },

    /* VOP3P-MAI — MFMA matrix ops. Opcodes from llvm-mc, format from ISA PDF.
       These only exist on CDNA, which is why they're here and not upstairs
       with the RDNA tables. RDNA users can have matrix envy in silence. */
    [AMD_V_MFMA_F32_4X4X4_F16]      = { AMD_FMT_VOP3P_MAI, 0x4A, "v_mfma_f32_4x4x4f16"      },
    [AMD_V_MFMA_F32_16X16X16_F16]   = { AMD_FMT_VOP3P_MAI, 0x4D, "v_mfma_f32_16x16x16f16"    },
    [AMD_V_MFMA_F32_32X32X8_F16]    = { AMD_FMT_VOP3P_MAI, 0x4C, "v_mfma_f32_32x32x8f16"     },
    [AMD_V_MFMA_F32_4X4X4_BF16_1K]  = { AMD_FMT_VOP3P_MAI, 0x5F, "v_mfma_f32_4x4x4bf16_1k"  },
    [AMD_V_MFMA_F32_16X16X16_BF16_1K]={ AMD_FMT_VOP3P_MAI, 0x61, "v_mfma_f32_16x16x16bf16_1k"},
    [AMD_V_MFMA_F32_32X32X8_BF16_1K]= { AMD_FMT_VOP3P_MAI, 0x60, "v_mfma_f32_32x32x8bf16_1k" },
    [AMD_V_MFMA_F32_4X4X1_F32]      = { AMD_FMT_VOP3P_MAI, 0x42, "v_mfma_f32_4x4x1f32"      },
    [AMD_V_MFMA_F32_16X16X4_F32]    = { AMD_FMT_VOP3P_MAI, 0x45, "v_mfma_f32_16x16x4f32"     },
    [AMD_V_MFMA_F32_32X32X2_F32]    = { AMD_FMT_VOP3P_MAI, 0x44, "v_mfma_f32_32x32x2f32"     },
    [AMD_V_MFMA_I32_4X4X4_I8]       = { AMD_FMT_VOP3P_MAI, 0x52, "v_mfma_i32_4x4x4i8"       },
    [AMD_V_MFMA_I32_16X16X16_I8]    = { AMD_FMT_VOP3P_MAI, 0x55, "v_mfma_i32_16x16x16i8"     },
    [AMD_V_MFMA_I32_32X32X8_I8]     = { AMD_FMT_VOP3P_MAI, 0x54, "v_mfma_i32_32x32x8i8"      },
    /* FP8/BF8 — gfx942 CDNA3. Tastes like mixed-precision sushi. */
    [AMD_V_MFMA_F32_16X16X32_FP8_FP8] = { AMD_FMT_VOP3P_MAI, 0x73, "v_mfma_f32_16x16x32_fp8_fp8" },
    [AMD_V_MFMA_F32_16X16X32_FP8_BF8] = { AMD_FMT_VOP3P_MAI, 0x72, "v_mfma_f32_16x16x32_fp8_bf8" },
    [AMD_V_MFMA_F32_16X16X32_BF8_FP8] = { AMD_FMT_VOP3P_MAI, 0x71, "v_mfma_f32_16x16x32_bf8_fp8" },
    [AMD_V_MFMA_F32_16X16X32_BF8_BF8] = { AMD_FMT_VOP3P_MAI, 0x70, "v_mfma_f32_16x16x32_bf8_bf8" },
    [AMD_V_MFMA_F32_32X32X16_FP8_FP8] = { AMD_FMT_VOP3P_MAI, 0x77, "v_mfma_f32_32x32x16_fp8_fp8" },
    [AMD_V_MFMA_F32_32X32X16_FP8_BF8] = { AMD_FMT_VOP3P_MAI, 0x76, "v_mfma_f32_32x32x16_fp8_bf8" },
    [AMD_V_MFMA_F32_32X32X16_BF8_FP8] = { AMD_FMT_VOP3P_MAI, 0x75, "v_mfma_f32_32x32x16_bf8_fp8" },
    [AMD_V_MFMA_F32_32X32X16_BF8_BF8] = { AMD_FMT_VOP3P_MAI, 0x74, "v_mfma_f32_32x32x16_bf8_bf8" },
    [AMD_V_MFMA_I32_16X16X32_I8]      = { AMD_FMT_VOP3P_MAI, 0x57, "v_mfma_i32_16x16x32_i8" },
    [AMD_V_MFMA_I32_32X32X16_I8]      = { AMD_FMT_VOP3P_MAI, 0x56, "v_mfma_i32_32x32x16_i8" },
    /* F64 — for when your matrix really needs 52 bits of mantissa */
    [AMD_V_MFMA_F64_4X4X4_F64]        = { AMD_FMT_VOP3P_MAI, 0x6F, "v_mfma_f64_4x4x4f64"         },
    [AMD_V_MFMA_F64_16X16X4_F64]      = { AMD_FMT_VOP3P_MAI, 0x6E, "v_mfma_f64_16x16x4f64"       },

    /* Pseudo */
    [AMD_PSEUDO_PHI]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_PHI"  },
    [AMD_PSEUDO_COPY]            = { AMD_FMT_PSEUDO, 0, "PSEUDO_COPY" },
    [AMD_PSEUDO_DEF]             = { AMD_FMT_PSEUDO, 0, "PSEUDO_DEF"  },

    /* Doubles */
    [AMD_V_CVT_F64_I32]        = { AMD_FMT_VOP1, 0x04, "v_cvt_f64_i32"       },
    [AMD_V_CVT_F64_U32]        = { AMD_FMT_VOP1, 0x16, "v_cvt_f64_u32"       },
    [AMD_V_CVT_I32_F64]        = { AMD_FMT_VOP1, 0x03, "v_cvt_i32_f64"       },
    [AMD_V_CVT_U32_F64]        = { AMD_FMT_VOP1, 0x15, "v_cvt_u32_f64"       },
    [AMD_V_RCP_F64]            = { AMD_FMT_VOP1, 0x25, "v_rcp_f64"           },
    [AMD_V_SQRT_F64]           = { AMD_FMT_VOP1, 0x28, "v_sqrt_f64"          },
    [AMD_V_RSQ_F64]            = { AMD_FMT_VOP1, 0x26, "v_rsq_f64"           },
    [AMD_V_FLOOR_F64]          = { AMD_FMT_VOP1, 0x1A, "v_floor_f64"         },
    [AMD_V_CEIL_F64]           = { AMD_FMT_VOP1, 0x18, "v_ceil_f64"          },
    [AMD_V_TRUNC_F64]          = { AMD_FMT_VOP1, 0x17, "v_trunc_f64"         },
    [AMD_V_RNDNE_F64]          = { AMD_FMT_VOP1, 0x19, "v_rndne_f64"         },
    [AMD_V_FRACT_F64]          = { AMD_FMT_VOP1, 0x32, "v_fract_f64"         },
    [AMD_V_ADD_F64]            = { AMD_FMT_VOP3, 0x280, "v_add_f64"           },
    [AMD_V_MUL_F64]            = { AMD_FMT_VOP3, 0x281, "v_mul_f64"           },
    [AMD_V_MIN_F64]            = { AMD_FMT_VOP3, 0x282, "v_min_f64"           },
    [AMD_V_MAX_F64]            = { AMD_FMT_VOP3, 0x283, "v_max_f64"           },
    [AMD_V_LDEXP_F64]          = { AMD_FMT_VOP3, 0x284, "v_ldexp_f64"         },
    [AMD_V_FMA_F64]            = { AMD_FMT_VOP3, 0x1CC, "v_fma_f64"           },
    [AMD_V_DIV_SCALE_F64]      = { AMD_FMT_VOP3, 0x1E1, "v_div_scale_f64"     },
    [AMD_V_DIV_FMAS_F64]       = { AMD_FMT_VOP3, 0x1E3, "v_div_fmas_f64"      },
    [AMD_V_DIV_FIXUP_F64]      = { AMD_FMT_VOP3, 0x1DF, "v_div_fixup_f64"     },
    [AMD_V_CMP_EQ_F64]         = { AMD_FMT_VOPC, 0x62, "v_cmp_eq_f64"        },
    [AMD_V_CMP_LG_F64]         = { AMD_FMT_VOPC, 0x65, "v_cmp_lg_f64"        },
    [AMD_V_CMP_LT_F64]         = { AMD_FMT_VOPC, 0x61, "v_cmp_lt_f64"        },
    [AMD_V_CMP_LE_F64]         = { AMD_FMT_VOPC, 0x63, "v_cmp_le_f64"        },
    [AMD_V_CMP_GT_F64]         = { AMD_FMT_VOPC, 0x64, "v_cmp_gt_f64"        },
    [AMD_V_CMP_GE_F64]         = { AMD_FMT_VOPC, 0x66, "v_cmp_ge_f64"        },
    [AMD_V_CMP_O_F64]          = { AMD_FMT_VOPC, 0x67, "v_cmp_o_f64"         },
    [AMD_V_CMP_U_F64]          = { AMD_FMT_VOPC, 0x68, "v_cmp_u_f64"         },
    [AMD_V_CMP_NLT_F64]        = { AMD_FMT_VOPC, 0x6E, "v_cmp_nlt_f64"       },
    [AMD_V_CMP_NLE_F64]        = { AMD_FMT_VOPC, 0x6C, "v_cmp_nle_f64"       },
    [AMD_V_CMP_NGT_F64]        = { AMD_FMT_VOPC, 0x6B, "v_cmp_ngt_f64"       },
    [AMD_V_CMP_NGE_F64]        = { AMD_FMT_VOPC, 0x69, "v_cmp_nge_f64"       },
    [AMD_V_CMP_NEQ_F64]        = { AMD_FMT_VOPC, 0x6D, "v_cmp_neq_f64"       },
    [AMD_V_CMP_NLG_F64]        = { AMD_FMT_VOPC, 0x6A, "v_cmp_nlg_f64"       },
    [AMD_V_CMP_CLASS_F64]      = { AMD_FMT_VOPC, 0x12, "v_cmp_class_f64"     },
};

static const amd_mfma_t mfma_shapes[] = {
    { AMD_V_MFMA_F32_4X4X4_F16,           2, 2,  4, 0x4A, 0x4A },
    { AMD_V_MFMA_F32_16X16X16_F16,        2, 2,  4, 0x4D, 0x4D },
    { AMD_V_MFMA_F32_32X32X8_F16,         2, 2, 16, 0x4C, 0x4C },
    { AMD_V_MFMA_F32_4X4X4_BF16_1K,       2, 2,  4, 0x65, 0x5F },
    { AMD_V_MFMA_F32_16X16X16_BF16_1K,    2, 2,  4, 0x67, 0x61 },
    { AMD_V_MFMA_F32_32X32X8_BF16_1K,     2, 2, 16, 0x66, 0x60 },
    { AMD_V_MFMA_F32_4X4X1_F32,           1, 1,  4, 0x42, 0x42 },
    { AMD_V_MFMA_F32_16X16X4_F32,         1, 1,  4, 0x45, 0x45 },
    { AMD_V_MFMA_F32_32X32X2_F32,         1, 1, 16, 0x44, 0x44 },
    { AMD_V_MFMA_I32_4X4X4_I8,            1, 1,  4, 0x52, 0x52 },
    { AMD_V_MFMA_I32_16X16X16_I8,         1, 1,  4, 0x55, MFMA_NONE },
    { AMD_V_MFMA_I32_32X32X8_I8,          1, 1, 16, 0x54, MFMA_NONE },
    { AMD_V_MFMA_I32_16X16X32_I8,         2, 2,  4, MFMA_NONE, 0x57 },
    { AMD_V_MFMA_I32_32X32X16_I8,         2, 2, 16, MFMA_NONE, 0x56 },
    { AMD_V_MFMA_F32_16X16X32_FP8_FP8,    2, 2,  4, MFMA_NONE, 0x73 },
    { AMD_V_MFMA_F32_16X16X32_FP8_BF8,    2, 2,  4, MFMA_NONE, 0x72 },
    { AMD_V_MFMA_F32_16X16X32_BF8_FP8,    2, 2,  4, MFMA_NONE, 0x71 },
    { AMD_V_MFMA_F32_16X16X32_BF8_BF8,    2, 2,  4, MFMA_NONE, 0x70 },
    { AMD_V_MFMA_F32_32X32X16_FP8_FP8,    2, 2, 16, MFMA_NONE, 0x77 },
    { AMD_V_MFMA_F32_32X32X16_FP8_BF8,    2, 2, 16, MFMA_NONE, 0x76 },
    { AMD_V_MFMA_F32_32X32X16_BF8_FP8,    2, 2, 16, MFMA_NONE, 0x75 },
    { AMD_V_MFMA_F32_32X32X16_BF8_BF8,    2, 2, 16, MFMA_NONE, 0x74 },
    { AMD_V_MFMA_F64_4X4X4_F64,           2, 2,  2, 0x6F, 0x6F },
    { AMD_V_MFMA_F64_16X16X4_F64,         2, 2,  8, 0x6E, 0x6E },
};

const amd_mfma_t *amd_mfsh(uint16_t op)
{
    for (unsigned i = 0; i < sizeof mfma_shapes / sizeof mfma_shapes[0]; i++)
        if (mfma_shapes[i].op == op) return &mfma_shapes[i];
    return NULL;
}

uint8_t amd_mfop(const amd_mfma_t *sh, int target)
{
    if (!sh) return MFMA_NONE;
    if (target == AMD_TARGET_GFX90A) return sh->op90a;
    if (target == AMD_TARGET_GFX942) return sh->op942;
    return MFMA_NONE;
}

/* ---- Operand Widths ---- */

const uint32_t amd_flt[9] = {
    0x3F000000u, 0xBF000000u, 0x3F800000u, 0xBF800000u, 0x40000000u,
    0xC0000000u, 0x40800000u, 0xC0800000u, 0x3E22F983u
};

static int isb64(uint16_t op)
{
    return (op >= AMD_S_AND_B64 && op <= AMD_S_ORN2_B64)
        || (op >= AMD_S_MOV_B64 && op <= AMD_S_GETPC_B64);
}

const uint32_t amd_dfl[8] = {
    0x3FE00000u, 0xBFE00000u, 0x3FF00000u, 0xBFF00000u, 0x40000000u,
    0xC0000000u, 0x40100000u, 0xC0100000u
};

int amd_d64(uint16_t op)
{
    return op == AMD_V_CVT_F32_F64 || (op >= AMD_V_CVT_I32_F64 && op <= AMD_V_FRACT_F64)
        || (op >= AMD_V_ADD_F64 && op <= AMD_V_DIV_FIXUP_F64)
        || (op >= AMD_V_CMP_EQ_F64 && op <= AMD_V_CMP_CLASS_F64);
}

int amd_o32(uint16_t op)
{
    return !isb64(op) && op != AMD_V_CVT_F32_F16 && op != AMD_V_CVT_F32_BF16
        && !amd_d64(op) && amd_mfsh(op) == NULL;
}

int amd_cmp(uint16_t op) { return op >= AMD_V_CMP_EQ_U32 && op <= AMD_V_CMP_CLASS_F64; }

int amd_dscl(uint16_t op) { return op == AMD_V_DIV_SCALE_F32 || op == AMD_V_DIV_SCALE_F64; }

int amd_dfms(uint16_t op) { return op == AMD_V_DIV_FMAS_F32 || op == AMD_V_DIV_FMAS_F64; }

int amd_fmod(uint16_t op)
{
    return op >= AMD_V_FMA_F32 && op <= AMD_V_DIV_FIXUP_F64;
}

static uint8_t opwd(const amd_module_t *A, const minst_t *mi, uint32_t k)
{
    if (k < mi->num_defs && (k == 1 || amd_cmp(mi->op)))
        return A->target <= AMD_TARGET_GFX942 ? 2 : 1;
    if (k == 0 && (mi->op == AMD_V_CVT_I32_F64 || mi->op == AMD_V_CVT_U32_F64)) return 1;
    return k == mi->num_defs + 1u
        && (mi->op == AMD_V_LDEXP_F64 || mi->op == AMD_V_CMP_CLASS_F64) ? 1 : 2;
}

uint8_t amd_opw(const amd_module_t *A, const minst_t *mi, uint32_t k)
{
    if (isb64(mi->op)) return 2;
    if (mi->op == AMD_V_CVT_F64_I32 || mi->op == AMD_V_CVT_F64_U32) return k == 0 ? 2 : 1;
    if (amd_d64(mi->op) && mi->op != AMD_V_CVT_F32_F64) return opwd(A, mi, k);
    if (mi->op == AMD_V_CVT_F64_F32) return k == 0 ? 2 : 1;
    if (mi->op == AMD_V_CVT_F32_F64) return k == 1 ? 2 : 1;
    if (mi->op == AMD_V_CNDMASK_B32)
        return k == 3 && A->target <= AMD_TARGET_GFX942 ? 2 : 1;
    if (mi->op == AMD_V_DIV_SCALE_F32)
        return k == 1 && A->target <= AMD_TARGET_GFX942 ? 2 : 1;
    if (mi->op == AMD_S_LOAD_DWORDX4 && k == 0) return 4;
    if (mi->op == AMD_S_LOAD_DWORDX2 && k == 0) return 2;
    return mi->op >= AMD_S_LOAD_DWORD && mi->op <= AMD_S_LOAD_DWORDX4 && k == 1 ? 2 : 1;
}

/* ---- Names ---- */

const char *const amd_fmtn[AMD_FMT_COUNT] = {
    [AMD_FMT_SOP1] = "sop1", [AMD_FMT_SOP2] = "sop2", [AMD_FMT_SOPC] = "sopc",
    [AMD_FMT_SOPK] = "sopk", [AMD_FMT_SOPP] = "sopp", [AMD_FMT_SMEM] = "smem",
    [AMD_FMT_VOP1] = "vop1", [AMD_FMT_VOP2] = "vop2", [AMD_FMT_VOP3] = "vop3",
    [AMD_FMT_VOPC] = "vopc", [AMD_FMT_DS] = "ds", [AMD_FMT_FLAT_GBL] = "global",
    [AMD_FMT_FLAT_SCR] = "scratch", [AMD_FMT_FLAT] = "flat",
    [AMD_FMT_VOP3P_MAI] = "vop3p"
};

const char *amd_onam(uint32_t gen, uint16_t op)
{
    static const amd_enc_entry_t *const tab[AMD_NGEN] = {
        amd_enc_table_gfx9, amd_enc_table_gfx10, amd_enc_table, amd_enc_ovr_gfx12
    };
    const amd_enc_entry_t *e;

    if (gen >= AMD_NGEN || op >= AMD_OP_COUNT) return NULL;
    e = &tab[gen][op];
    return e->fmt == AMD_FMT_PSEUDO || e->fmt == AMD_FMT_GADDR ? NULL : e->mnemonic;
}

uint32_t amd_gen(amd_target_t t)
{
    if (t <= AMD_TARGET_GFX942) return 0;
    return t <= AMD_TARGET_GFX1030 ? 1u : (uint32_t)t - AMD_TARGET_GFX1030 + 1u;
}

const char *const amd_spcs[] = {
    "global", "local", "private", "constant", "generic", "region", NULL
};

const char *const amd_kinds[] = {
    "global_buffer", "by_value", "dynamic_shared_pointer", "sampler", "image",
    "pipe", "queue", "hidden_none", "hidden_block_count_x", "hidden_block_count_y",
    "hidden_block_count_z", "hidden_group_size_x", "hidden_group_size_y",
    "hidden_group_size_z", "hidden_remainder_x", "hidden_remainder_y",
    "hidden_remainder_z", "hidden_global_offset_x", "hidden_global_offset_y",
    "hidden_global_offset_z", "hidden_grid_dims", "hidden_printf_buffer",
    "hidden_hostcall_buffer", "hidden_multigrid_sync_arg", "hidden_heap_v1",
    "hidden_default_queue", "hidden_completion_action", "hidden_dynamic_lds_size",
    "hidden_private_base", "hidden_shared_base", "hidden_queue_ptr", NULL
};

const char *amd_pick(const char *const *l, const char *s, uint32_t n)
{
    for (; *l != NULL; l++)
        if (strlen(*l) == n && memcmp(*l, s, n) == 0) return *l;
    return NULL;
}

/* ---- Descriptor Fields ---- */

enum {
    G90 = 1, G94 = 2, G10 = 4, G11 = 8, G12 = 16,
    GCD = G90 | G94, GRD = G10 | G11 | G12, GAF = G94 | G11 | G12,
    GNF = G90 | G10, GAL = GCD | GRD, GOL = GAL & ~G12
};

const amd_kdf_t amd_kdf[] = {
    { "group_segment_fixed_size",       0,  0, 32, KF_BIT,  GAL, 0 },
    { "private_segment_fixed_size",     4,  0, 32, KF_BIT,  GAL, 0 },
    { "kernarg_size",                   8,  0, 32, KF_BIT,  GAL, 0 },
    { "user_sgpr_count",               52,  1,  5, KF_BIT,  GAL, 0 },
    { "user_sgpr_private_segment_buffer", 56, 0, 1, KF_BIT, GNF, 0 },
    { "user_sgpr_dispatch_ptr",        56,  1,  1, KF_BIT,  GAL, 0 },
    { "user_sgpr_queue_ptr",           56,  2,  1, KF_BIT,  GAL, 0 },
    { "user_sgpr_kernarg_segment_ptr", 56,  3,  1, KF_BIT,  GAL, 0 },
    { "user_sgpr_dispatch_id",         56,  4,  1, KF_BIT,  GAL, 0 },
    { "user_sgpr_flat_scratch_init",   56,  5,  1, KF_BIT,  GNF, 0 },
    { "user_sgpr_private_segment_size", 56, 6,  1, KF_BIT,  GAL, 0 },
    { "user_sgpr_kernarg_preload_length", 58, 0, 7, KF_BIT, GCD, 0 },
    { "user_sgpr_kernarg_preload_offset", 58, 7, 9, KF_BIT, GCD, 0 },
    { "wavefront_size32",              56, 10,  1, KF_BIT,  GRD, 1 },
    { "uses_dynamic_stack",            56, 11,  1, KF_BIT,  GAL, 0 },
    { "system_sgpr_private_segment_wavefront_offset", 52, 0, 1, KF_BIT, GNF, 0 },
    { "enable_private_segment",        52,  0,  1, KF_BIT,  GAF, 0 },
    { "system_sgpr_workgroup_id_x",    52,  7,  1, KF_BIT,  GAL, 1 },
    { "system_sgpr_workgroup_id_y",    52,  8,  1, KF_BIT,  GAL, 0 },
    { "system_sgpr_workgroup_id_z",    52,  9,  1, KF_BIT,  GAL, 0 },
    { "system_sgpr_workgroup_info",    52, 10,  1, KF_BIT,  GAL, 0 },
    { "system_vgpr_workitem_id",       52, 11,  2, KF_BIT,  GAL, 0 },
    { "next_free_vgpr",                 0,  0,  0, KF_VGPR, GAL, 0 },
    { "next_free_sgpr",                 0,  0,  0, KF_SGPR, GAL, 0 },
    { "accum_offset",                  44,  0,  6, KF_ACC,  GCD, 0 },
    { "reserve_vcc",                    0,  0,  1, KF_VCC,  GAL, 1 },
    { "reserve_flat_scratch",           0,  0,  1, KF_FSCR, GNF, 1 },
    { "reserve_xnack_mask",             0,  0,  1, KF_XNAK, GAL, 0 },
    { "float_round_mode_32",           48, 12,  2, KF_BIT,  GAL, 0 },
    { "float_round_mode_16_64",        48, 14,  2, KF_BIT,  GAL, 0 },
    { "float_denorm_mode_32",          48, 16,  2, KF_BIT,  GAL, 0 },
    { "float_denorm_mode_16_64",       48, 18,  2, KF_BIT,  GAL, 3 },
    { "dx10_clamp",                    48, 21,  1, KF_BIT,  GOL, 1 },
    { "ieee_mode",                     48, 23,  1, KF_BIT,  GOL, 1 },
    { "round_robin_scheduling",        48, 21,  1, KF_BIT,  G12, 0 },
    { "fp16_overflow",                 48, 26,  1, KF_BIT,  GAL, 0 },
    { "tg_split",                      44, 16,  1, KF_BIT,  GCD, 0 },
    { "workgroup_processor_mode",      48, 29,  1, KF_BIT,  GRD, 1 },
    { "memory_ordered",                48, 30,  1, KF_BIT,  GRD, 1 },
    { "forward_progress",              48, 31,  1, KF_BIT,  GRD, 0 },
    { "shared_vgpr_count",             44,  0,  4, KF_BIT,  G10 | G11, 0 },
    { "exception_fp_ieee_invalid_op",  52, 24,  1, KF_BIT,  GAL, 0 },
    { "exception_fp_denorm_src",       52, 25,  1, KF_BIT,  GAL, 0 },
    { "exception_fp_ieee_div_zero",    52, 26,  1, KF_BIT,  GAL, 0 },
    { "exception_fp_ieee_overflow",    52, 27,  1, KF_BIT,  GAL, 0 },
    { "exception_fp_ieee_underflow",   52, 28,  1, KF_BIT,  GAL, 0 },
    { "exception_fp_ieee_inexact",     52, 29,  1, KF_BIT,  GAL, 0 },
    { "exception_int_div_zero",        52, 30,  1, KF_BIT,  GAL, 0 },
};

const uint32_t amd_nkdf = sizeof amd_kdf / sizeof amd_kdf[0];

int amd_kdhas(amd_target_t t, uint32_t i)
{
    uint32_t b = t == AMD_TARGET_GFX90A ? 0u : amd_gen(t) + 1u;

    return i < amd_nkdf && ((amd_kdf[i].gen >> b) & 1u) != 0;
}

static uint32_t kdmsk(uint32_t i)
{
    return amd_kdf[i].wid >= 32 ? 0xFFFFFFFFu : (1u << amd_kdf[i].wid) - 1u;
}

uint32_t amd_kdget(const amd_kernel_descriptor_t *kd, uint32_t i)
{
    uint32_t v = 0;

    memcpy(&v, (const uint8_t *)kd + amd_kdf[i].off, amd_kdf[i].off >= 56 ? 2 : 4);
    return (v >> amd_kdf[i].shft) & kdmsk(i);
}

void amd_kdset(amd_kernel_descriptor_t *kd, uint32_t i, uint32_t v)
{
    uint32_t w = 0, nb = amd_kdf[i].off >= 56 ? 2 : 4;
    uint8_t *p = (uint8_t *)kd + amd_kdf[i].off;

    memcpy(&w, p, nb);
    w &= ~(kdmsk(i) << amd_kdf[i].shft);
    w |= (v & kdmsk(i)) << amd_kdf[i].shft;
    memcpy(p, &w, nb);
}

void amd_kdini(amd_target_t t, amd_kernel_descriptor_t *kd)
{
    memset(kd, 0, sizeof *kd);
    kd->compute_pgm_rsrc1 = amd_r1md(t);
    for (uint32_t i = 0; i < amd_nkdf; i++)
        if (amd_kdhas(t, i) && amd_kdf[i].kind == KF_BIT)
            amd_kdset(kd, i, amd_kdf[i].dflt);
}

uint32_t amd_sput(amd_module_t *A, const char *s, uint32_t n)
{
    uint32_t at = A->str_len;

    if (n >= AMD_STR_SIZE - at) return AMD_STR_SIZE;
    memcpy(A->strs + at, s, n);
    A->strs[at + n] = '\0';
    A->str_len = at + n + 1;
    return at;
}

int amd_nmok(const char *s, uint32_t n)
{
    if (n == 0 || n > AMD_NAMEN || (s[0] >= '0' && s[0] <= '9')) return 0;
    for (uint32_t i = 0; i < n; i++) {
        char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
              || c == '_' || c == '.' || c == '$')) return 0;
    }
    return 1;
}
