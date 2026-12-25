/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

/* Metal GPU backend entry points. pl_metal owns the MTLDevice and
 * MTLCommandQueue; MRC (no -fobjc-arc): explicit retain/release.
 */

#import <Metal/Metal.h>

// gpu.h defines PL_DEPRECATED_IN empty before the public header.
#include "gpu.h"

#include <libplacebo/metal.h>

pl_metal pl_metal_create(pl_log log, const struct pl_metal_params *params)
{
    @autoreleasepool {
        struct pl_metal_params defaults = {0};
        params = params ? params : &defaults;

        id<MTLDevice> dev;
        if (params->device) {
            dev = (__bridge id<MTLDevice>) params->device;
            [dev retain]; // wrapper owns +1
        } else {
            dev = MTLCreateSystemDefaultDevice(); // +1
        }
        if (!dev) {
            pl_err(log, "Metal: no device available");
            return NULL;
        }

        if (![dev supportsFamily:MTLGPUFamilyApple7]) {
            const char *name = dev.name ? [dev.name UTF8String] : "unknown";
            pl_err(log, "Metal device '%s' is not an Apple7 or newer GPU, which "
                   "is required", name);
            [dev release];
            return NULL;
        }

        id<MTLCommandQueue> queue;
        if (params->queue) {
            queue = (__bridge id<MTLCommandQueue>) params->queue;
            if ([queue device] != dev) {
                pl_err(log, "Metal: supplied command queue belongs to a "
                       "different device");
                [dev release];
                return NULL;
            }
            [queue retain]; // wrapper owns +1
        } else {
            queue = [dev newCommandQueue]; // +1
        }
        if (!queue) {
            pl_err(log, "Metal: failed creating command queue");
            [dev release];
            return NULL;
        }

        pl_gpu gpu = pl_gpu_create_metal(log, (__bridge void *) dev,
                                         (__bridge void *) queue);
        if (!gpu) {
            [queue release];
            [dev release];
            return NULL;
        }

        struct pl_metal_t *m = pl_zalloc_ptr(NULL, m);
        if (!m) {
            pl_gpu_destroy(gpu);
            [queue release];
            [dev release];
            return NULL;
        }

        m->gpu    = gpu;
        m->device = (__bridge void *) dev;   // wrapper owns the +1 above
        m->queue  = (__bridge void *) queue; // wrapper owns the +1 above

        struct pl_gpu_metal *gp = PL_PRIV(gpu);
        gp->metal = m;
        return m;
    }
}

void pl_metal_destroy(pl_metal *pmetal)
{
    if (!pmetal || !*pmetal)
        return;

    pl_metal metal = *pmetal;
    if (metal->gpu) {
        if (!pl_gpu_destroy(metal->gpu))
            return; // GPU/wrapper remain valid on rejected destruction
    }
    if (metal->queue)
        [(__bridge id<MTLCommandQueue>) metal->queue release];
    if (metal->device)
        [(__bridge id<MTLDevice>) metal->device release];
    pl_free((void *) metal);
    *pmetal = NULL;
}

bool pl_metal_recover(pl_metal metal)
{
    return pl_metal_recover_ex(metal, NULL);
}

bool pl_metal_recover_ex(pl_metal metal, bool *recovered)
{
    if (recovered)
        *recovered = false;
    if (!metal || !metal->gpu)
        return false;
    return mtl_gpu_recover_ex(metal->gpu, recovered);
}

enum pl_metal_recovery_status pl_metal_take_recovery(pl_metal metal)
{
    if (!metal || !metal->gpu)
        return PL_METAL_RECOVERY_FAILED;
    switch (mtl_gpu_take_recovery(metal->gpu)) {
    case MTL_RECOVERY_RECOVERED:
        return PL_METAL_RECOVERY_RECOVERED;
    case MTL_RECOVERY_FAILED:
        return PL_METAL_RECOVERY_FAILED;
    default:
        return PL_METAL_RECOVERY_NONE;
    }
}

pl_metal pl_metal_get(pl_gpu gpu)
{
    if (!gpu)
        return NULL;

    const struct pl_gpu_fns *impl = PL_PRIV(gpu);
    if (impl->destroy != mtl_gpu_destroy)
        return NULL;

    struct pl_gpu_metal *p = PL_PRIV(gpu);
    return p->metal;
}
