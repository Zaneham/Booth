/* kfd_rt.h -- Booth's AMD KFD launcher, no ROCm or libhsa. */
#ifndef BOOTH_KFD_RT_H
#define BOOTH_KFD_RT_H
#include <stdint.h>
#include <stddef.h>
enum { KFD_RT_OK = 0, KFD_RT_ERR_IO = -1, KFD_RT_ERR_KERN = -2, KFD_RT_ERR_NODRV = -3, KFD_RT_ERR_DRV = -4, KFD_RT_ERR_MEM = -5, KFD_RT_ERR_ARG = -6, KFD_RT_ERR_TIMEOUT = -7 };
typedef struct kfd_dev { void *_ctx; uint8_t _pad[56]; } kfd_dev_t;
typedef struct kfd_kern { uint64_t kernel_object, image_va, image_handle; size_t image_size; uint32_t kernarg_size, group_size, private_size; } kfd_kern_t;
typedef struct kfd_img { uint64_t kd_value, image_size, image_align; uint32_t kernarg_size, group_size, private_size, nload; } kfd_img_t;
int kfd_img_parse(const uint8_t *buf, size_t len, const char *kernel, kfd_img_t *out);
int kfd_img_copy(uint8_t *image, size_t image_size, const uint8_t *buf, size_t len);
int kfd_pkt_build(uint8_t pkt[64], uint64_t ko, uint64_t ka, uint32_t ks, uint32_t gs, uint32_t ps, uint64_t sig, const uint32_t grid[3], const uint32_t block[3]);
#endif
