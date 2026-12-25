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

/* MetalFX spatial upscaler (MTLFXSpatialScaler), encoded into the pending
 * Metal command buffer. MRC (no -fobjc-arc): explicit retain/release.
 */

#import <MetalFX/MetalFX.h>

// gpu.h defines PL_DEPRECATED_IN empty before the public header.
#include "gpu.h"
#include <libplacebo/metal.h>

struct pl_metal_fx_t {
    pl_metal metal;
    pl_log log;
    void *scaler; // id<MTLFXSpatialScaler> (+1 retained)
    int input_w, input_h;
    int output_w, output_h;
    pl_fmt input_format;
    pl_fmt output_format;
    // Cached scaler properties (set once at creation).
    uint64_t color_usage;
    uint64_t output_usage;
    MTLFXSpatialScalerColorProcessingMode color_mode;
    // Last textures bound to the scaler, to avoid per-frame property churn.
    void *bound_color_tex;
    void *bound_output_tex;
};

static bool fmt_in_gpu(pl_gpu gpu, pl_fmt fmt)
{
    if (!fmt)
        return false;
    for (int i = 0; i < gpu->num_formats; i++) {
        if (gpu->formats[i] == fmt)
            return true;
    }
    return false;
}

// Map signal color space to MetalFX color processing: HDR for extended-range
// float output, linear for extended non-float or linear light, perceptual
// otherwise (SDR non-linear and [0,1] PQ/HLG).
static MTLFXSpatialScalerColorProcessingMode
fx_color_mode(const struct pl_color_space *color, MTLPixelFormat output_pf)
{
    if (!color)
        return MTLFXSpatialScalerColorProcessingModePerceptual;

    bool extended = color->transfer == PL_COLOR_TRC_SCRGB ||
                    (color->transfer == PL_COLOR_TRC_LINEAR &&
                     (color->hdr.max_luma > 0 || color->hdr.min_luma > 0));
    if (extended) {
        if (output_pf == MTLPixelFormatRGBA16Float)
            return MTLFXSpatialScalerColorProcessingModeHDR;
        return MTLFXSpatialScalerColorProcessingModeLinear;
    }

    if (color->transfer == PL_COLOR_TRC_LINEAR)
        return MTLFXSpatialScalerColorProcessingModeLinear;

    // SDR non-linear and [0,1] PQ/HLG: perceptual pass-through.
    return MTLFXSpatialScalerColorProcessingModePerceptual;
}

static const char *fx_mode_name(MTLFXSpatialScalerColorProcessingMode mode)
{
    switch (mode) {
    case MTLFXSpatialScalerColorProcessingModePerceptual:
        return "perceptual";
    case MTLFXSpatialScalerColorProcessingModeLinear:
        return "linear";
    case MTLFXSpatialScalerColorProcessingModeHDR:
        return "hdr";
    default:
        return "unknown";
    }
}

static pl_metal_fx mtl_metal_fx_create_impl(pl_metal metal,
                               const struct pl_metal_fx_params *params)
{
    if (!metal || !metal->gpu) {
        pl_err(NULL, "MetalFX: invalid Metal context");
        return NULL;
    }
    pl_gpu gpu = metal->gpu;
    pl_log log = gpu->log;

    if (!params) {
        pl_err(log, "MetalFX: missing params");
        return NULL;
    }
    if (params->input_w <= 0 || params->input_h <= 0 ||
        params->output_w <= 0 || params->output_h <= 0)
    {
        pl_err(log, "MetalFX: invalid dimensions %dx%d -> %dx%d",
               params->input_w, params->input_h,
               params->output_w, params->output_h);
        return NULL;
    }
    if (!fmt_in_gpu(gpu, params->input_format) ||
        !fmt_in_gpu(gpu, params->output_format))
    {
        pl_err(log, "MetalFX: input/output formats are not from this GPU");
        return NULL;
    }

    MTLPixelFormat input_pf = mtl_fmt(params->input_format);
    MTLPixelFormat output_pf = mtl_fmt(params->output_format);
    if (input_pf == MTLPixelFormatInvalid ||
        output_pf == MTLPixelFormatInvalid)
    {
        pl_err(log, "MetalFX: invalid pixel format (input %lu, output %lu)",
               (unsigned long) input_pf, (unsigned long) output_pf);
        return NULL;
    }

    MTLFXSpatialScalerColorProcessingMode mode =
        fx_color_mode(&params->color, output_pf);

    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    mtl_gpu_lock(gp);
    bool destroying = gp->destroying;
    id<MTLDevice> dev = mtl_device(gpu);
    mtl_gpu_unlock(gp);
    if (destroying) {
        pl_err(log, "MetalFX: GPU is being destroyed");
        return NULL;
    }

    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            if (!dev ||
                ![MTLFXSpatialScalerDescriptor supportsDevice:dev])
            {
                pl_err(log, "MetalFX: spatial scaling is not supported by "
                       "this device");
                return NULL;
            }

            MTLFXSpatialScalerDescriptor *desc =
                [[MTLFXSpatialScalerDescriptor alloc] init];
            desc.colorTextureFormat = input_pf;
            desc.outputTextureFormat = output_pf;
            desc.inputWidth = (NSUInteger) params->input_w;
            desc.inputHeight = (NSUInteger) params->input_h;
            desc.outputWidth = (NSUInteger) params->output_w;
            desc.outputHeight = (NSUInteger) params->output_h;
            desc.colorProcessingMode = mode;

            id<MTLFXSpatialScaler> scaler =
                [desc newSpatialScalerWithDevice:dev]; // +1
            [desc release];
            if (!scaler) {
                pl_err(log, "MetalFX: failed creating spatial scaler "
                       "(%dx%d -> %dx%d, formats %s (%lu) -> %s (%lu), "
                       "mode %s)", params->input_w, params->input_h,
                       params->output_w, params->output_h,
                       params->input_format->name, (unsigned long) input_pf,
                       params->output_format->name, (unsigned long) output_pf,
                       fx_mode_name(mode));
                return NULL;
            }

            pl_metal_fx fx = pl_zalloc_ptr(NULL, fx);
            if (!fx) {
                [scaler release];
                return NULL;
            }
            fx->metal = metal;
            fx->log = log;
            fx->scaler = (__bridge void *) scaler; // owns +1 from new*
            fx->input_w = params->input_w;
            fx->input_h = params->input_h;
            fx->output_w = params->output_w;
            fx->output_h = params->output_h;
            fx->input_format = params->input_format;
            fx->output_format = params->output_format;
            fx->color_mode = mode;
            fx->color_usage = (uint64_t) scaler.colorTextureUsage;
            fx->output_usage = (uint64_t) scaler.outputTextureUsage;
            scaler.inputContentWidth = (NSUInteger) params->input_w;
            scaler.inputContentHeight = (NSUInteger) params->input_h;

            mtl_gpu_lock(gp);
            if (gp->destroying) {
                mtl_gpu_unlock(gp);
                [scaler release];
                pl_free(fx);
                return NULL;
            }
            gp->num_fx++;
            mtl_gpu_unlock(gp);
            return fx;
        }

        pl_err(log, "MetalFX: requires macOS 13 or newer");
        return NULL;
    }
}

pl_metal_fx pl_metal_fx_create(pl_metal metal,
                               const struct pl_metal_fx_params *params)
{
    if (!metal || !metal->gpu) {
        pl_err(NULL, "MetalFX: invalid Metal context");
        return NULL;
    }
    pl_gpu gpu = metal->gpu;
    if (!mtl_gpu_op_begin(gpu)) {
        pl_err(gpu->log, "MetalFX: GPU is being destroyed");
        return NULL;
    }
    pl_metal_fx fx = mtl_metal_fx_create_impl(metal, params);
    mtl_gpu_op_end(gpu);
    return fx;
}

void pl_metal_fx_destroy(pl_metal_fx *pfx)
{
    if (!pfx || !*pfx)
        return;

    pl_metal_fx fx = *pfx;
    struct pl_gpu_metal *p = (fx->metal && fx->metal->gpu)
                             ? PL_PRIV(fx->metal->gpu) : NULL;
    pl_gpu gpu = fx->metal ? fx->metal->gpu : NULL;
    bool outer = false;
    if (p) {
        mtl_gpu_lock(p);
        outer = p->lock_depth == 1 && !p->destroying;
        pl_assert(p->num_fx > 0);
        p->num_fx--;
    }
    if (fx->scaler) {
        @autoreleasepool {
            id<MTLFXSpatialScaler> scaler =
                (__bridge id<MTLFXSpatialScaler>) fx->scaler;
            if (@available(macOS 13.0, *)) {
                scaler.colorTexture = nil;
                scaler.outputTexture = nil;
            }
            [scaler release];
        }
    }
    pl_free(fx);
    *pfx = NULL;
    if (p) {
        mtl_gpu_unlock(p);
        if (outer)
            mtl_callbacks_pump(gpu);
    }
}

static bool mtl_fx_upscale_locked(pl_metal_fx fx, pl_gpu gpu,
                                  pl_tex src, pl_tex dst)
{
    if (pl_metal_get(gpu) != fx->metal) {
        pl_err(fx->log, "MetalFX: gpu does not belong to the scaler's Metal "
               "context");
        return false;
    }

    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    if (metal_is_failed(p)) {
        pl_err(fx->log, "MetalFX: GPU is in a failed state");
        return false;
    }

    if (src->params.w != fx->input_w || src->params.h != fx->input_h ||
        src->params.format != fx->input_format ||
        dst->params.w != fx->output_w || dst->params.h != fx->output_h ||
        dst->params.format != fx->output_format)
    {
        pl_err(fx->log, "MetalFX: texture format/dimensions do not match "
               "scaler configuration (src %dx%d %s, dst %dx%d %s; expected "
               "%dx%d %s -> %dx%d %s)",
               src->params.w, src->params.h,
               src->params.format ? src->params.format->name : "(null)",
               dst->params.w, dst->params.h,
               dst->params.format ? dst->params.format->name : "(null)",
               fx->input_w, fx->input_h, fx->input_format->name,
               fx->output_w, fx->output_h, fx->output_format->name);
        return false;
    }

    struct pl_tex_metal *sp = PL_PRIV(src);
    struct pl_tex_metal *dp = PL_PRIV(dst);
    if (metal_gen_failed(p, sp->last_gen) ||
        metal_gen_failed(p, dp->last_gen))
    {
        pl_err(fx->log, "MetalFX: input/output texture generation failed "
               "or was discarded");
        return false;
    }
    id<MTLTexture> src_mtex = (__bridge id<MTLTexture>) sp->tex;
    id<MTLTexture> dst_mtex = (__bridge id<MTLTexture>) dp->tex;
    if (!src_mtex || !dst_mtex) {
        pl_err(fx->log, "MetalFX: missing Metal texture");
        return false;
    }

    if (dst_mtex.storageMode != MTLStorageModePrivate) {
        pl_err(fx->log, "MetalFX: output texture must use private storage "
               "(got storage mode %lu)",
               (unsigned long) dst_mtex.storageMode);
        return false;
    }

    if (!p->pending_cb) {
        pl_err(fx->log, "MetalFX: no pending command buffer");
        return false;
    }

    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            id<MTLFXSpatialScaler> scaler =
                (__bridge id<MTLFXSpatialScaler>) fx->scaler;
            MTLTextureUsage src_req = (MTLTextureUsage) fx->color_usage;
            MTLTextureUsage dst_req = (MTLTextureUsage) fx->output_usage;
            if ((src_mtex.usage & src_req) != src_req ||
                (dst_mtex.usage & dst_req) != dst_req)
            {
                pl_err(fx->log, "MetalFX: texture usage mismatch (src usage "
                       "%lu needs %lu, dst usage %lu needs %lu)",
                       (unsigned long) src_mtex.usage,
                       (unsigned long) src_req,
                       (unsigned long) dst_mtex.usage,
                       (unsigned long) dst_req);
                return false;
            }

            id<MTLCommandBuffer> cb =
                (__bridge id<MTLCommandBuffer>) p->pending_cb;
            if (fx->bound_color_tex != (__bridge void *) src_mtex) {
                scaler.colorTexture = src_mtex;
                fx->bound_color_tex = (__bridge void *) src_mtex;
            }
            if (fx->bound_output_tex != (__bridge void *) dst_mtex) {
                scaler.outputTexture = dst_mtex;
                fx->bound_output_tex = (__bridge void *) dst_mtex;
            }
            [scaler encodeToCommandBuffer:cb];
            p->pending_work = true;
        } else {
            pl_err(fx->log, "MetalFX: requires macOS 13 or newer");
            return false;
        }
    }

    metal_stamp_tex(p, src);
    metal_stamp_tex(p, dst);
    return true;
}

bool pl_metal_fx_upscale(pl_metal_fx fx, pl_gpu gpu, pl_tex src, pl_tex dst)
{
    if (!fx || !gpu || !src || !dst) {
        if (fx)
            pl_err(fx->log, "MetalFX: invalid upscale arguments");
        return false;
    }

    // Reject non-Metal backends before touching private data.
    if (pl_metal_get(gpu) != fx->metal) {
        pl_err(fx->log, "MetalFX: gpu does not belong to the scaler's Metal "
               "context");
        return false;
    }

    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_gpu_lock(p);
    bool outer = p->lock_depth == 1;
    bool ret = p->destroying ? false
                             : mtl_fx_upscale_locked(fx, gpu, src, dst);
    mtl_gpu_unlock(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return ret;
}
