/* kfd_rt.h -- Booth's AMD KFD launcher, no ROCm or libhsa. */
#ifndef BOOTH_KFD_RT_H
#define BOOTH_KFD_RT_H
#include <stdint.h>
#include <stddef.h>
enum { KFD_RT_OK = 0, KFD_RT_ERR_IO = -1, KFD_RT_ERR_KERN = -2, KFD_RT_ERR_NODRV = -3, KFD_RT_ERR_DRV = -4, KFD_RT_ERR_MEM = -5, KFD_RT_ERR_ARG = -6, KFD_RT_ERR_TIMEOUT = -7 };
typedef struct kfd_dev { void *_ctx; uint8_t _pad[56]; } kfd_dev_t;
typedef struct kfd_kern { uint64_t kernel_object, image_va, image_handle; size_t image_size; uint32_t kernarg_size, group_size, private_size; } kfd_kern_t;
typedef struct kfd_img { uint64_t kd_value, image_size, image_align; uint32_t kernarg_size, group_size, private_size, nload; } kfd_img_t;
typedef struct kfd_scratch_plan {
    uint32_t tmpring_size;
    uint32_t srd[4];
    uint32_t wave64_lane_bytes;
    uint32_t per_item;
    uint32_t wave_bytes;
    uint64_t total_bytes;
} kfd_scratch_plan_t;
int kfd_img_parse(const uint8_t *buf, size_t len, const char *kernel, kfd_img_t *out);
int kfd_img_copy(uint8_t *image, size_t image_size, const uint8_t *buf, size_t len);
int kfd_pkt_build(uint8_t pkt[64], uint64_t ko, uint64_t ka, uint32_t ks, uint32_t gs, uint32_t ps, uint64_t sig, const uint32_t grid[3], const uint32_t block[3]);
int kfd_chip_name(uint32_t gfxv, char *out, size_t n);
int kfd_scratch_plan(kfd_scratch_plan_t *out, uint32_t gfxv, uint32_t priv_bytes,
                     uint32_t wave_size, uint32_t xcc, uint32_t total_cu,
                     uint32_t slots_cu, uint32_t engines, uint64_t scratch_va);
#endif
