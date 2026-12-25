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

/* Metal GPU backend — passes (shaders + pipelines).
 *
 * Pipeline: GLSL → SPIR-V (libplacebo's pl_spirv) → MSL (SPIRV-Cross)
 *           → MTLLibrary → MTLRenderPipelineState / MTLComputePipelineState.
 *
 * Binding model: libplacebo assigns globally unique descriptor bindings (all
 * descriptor types share one namespace, see mtl_desc_namespace). Textures and
 * samplers use the descriptor binding directly; uniform/storage buffers use
 * binding + METAL_DESC_BUF_BASE; push constants use a fixed slot and vertex
 * data uses buffer slot 0.
 *
 * MRC (no -fobjc-arc): objects are explicitly retained/released.
 */

#import <Metal/Metal.h>

#include <spirv_cross_c.h>

#include "gpu.h"
#include "../cache.h"
#include "../hash.h"

#define METAL_DESC_BUF_BASE       8
#define METAL_PUSH_CONST_SLOT     7
#define METAL_VERTEX_BUF_SLOT     0

// libplacebo numbers all descriptors in one shared space → unique bindings.
int mtl_desc_namespace(pl_gpu gpu, enum pl_desc_type type)
{
    (void) gpu; (void) type;
    return 0;
}

// ----------------------------------------------------------- small mappings

static MTLBlendFactor mtl_blend_factor(enum pl_blend_mode m)
{
    switch (m) {
    case PL_BLEND_ONE:                 return MTLBlendFactorOne;
    case PL_BLEND_SRC_ALPHA:           return MTLBlendFactorSourceAlpha;
    case PL_BLEND_ONE_MINUS_SRC_ALPHA: return MTLBlendFactorOneMinusSourceAlpha;
    case PL_BLEND_ZERO:
    default:                           return MTLBlendFactorZero;
    }
}

static MTLPrimitiveType mtl_primitive(enum pl_prim_type t)
{
    switch (t) {
    case PL_PRIM_TRIANGLE_STRIP: return MTLPrimitiveTypeTriangleStrip;
    case PL_PRIM_TRIANGLE_LIST:
    default:                     return MTLPrimitiveTypeTriangle;
    }
}

static id<MTLSamplerState> mtl_get_sampler(pl_gpu gpu,
                                           enum pl_tex_sample_mode sample,
                                           enum pl_tex_address_mode addr)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (sample < 0 || sample >= PL_TEX_SAMPLE_MODE_COUNT ||
        addr < 0 || addr >= PL_TEX_ADDRESS_MODE_COUNT)
    {
        return nil;
    }
    if (p->samplers[sample][addr])
        return (__bridge id<MTLSamplerState>) p->samplers[sample][addr];

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    MTLSamplerMinMagFilter mf =
        sample == PL_TEX_SAMPLE_LINEAR ? MTLSamplerMinMagFilterLinear
                                       : MTLSamplerMinMagFilterNearest;
    MTLSamplerAddressMode am =
        addr == PL_TEX_ADDRESS_REPEAT ? MTLSamplerAddressModeRepeat :
        addr == PL_TEX_ADDRESS_MIRROR ? MTLSamplerAddressModeMirrorRepeat :
                                        MTLSamplerAddressModeClampToEdge;
    sd.minFilter = mf;
    sd.magFilter = mf;
    sd.mipFilter = sample == PL_TEX_SAMPLE_LINEAR ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    sd.sAddressMode = am;
    sd.tAddressMode = am;
    sd.rAddressMode = am;
    id<MTLSamplerState> s = [mtl_device(gpu) newSamplerStateWithDescriptor:sd];
    [sd release];
    if (!s)
        return nil;
    p->samplers[sample][addr] = (__bridge void *) s; // gpu owns +1
    return s;
}

// ------------------------------------------------------- shader compilation

struct mtl_shader_stage {
    pl_str spv;      // allocated under the pass tmp allocator
    spvc_context sc_ctx;
    spvc_compiler sc_compiler;
    unsigned tg[3];
    void *library;   // id<MTLLibrary> (+1 retained)
    void *function;  // id<MTLFunction> (+1 retained)
    // Compile timing + cache status for the metal-compile diagnostic.
    double shaderc_ms;
    double cross_ms;
    double mtllib_ms;
    bool from_cache;
};

static void mtl_stage_uninit(struct mtl_shader_stage *st)
{
    if (st->function) {
        [(__bridge id<MTLFunction>) st->function release];
        st->function = NULL;
    }
    if (st->library) {
        [(__bridge id<MTLLibrary>) st->library release];
        st->library = NULL;
    }
    if (st->sc_ctx) {
        spvc_context_destroy(st->sc_ctx);
        st->sc_ctx = NULL;
        st->sc_compiler = NULL;
    }
}

static SpvExecutionModel mtl_spv_stage(enum glsl_shader_stage s)
{
    switch (s) {
    case GLSL_SHADER_VERTEX:   return SpvExecutionModelVertex;
    case GLSL_SHADER_FRAGMENT: return SpvExecutionModelFragment;
    case GLSL_SHADER_COMPUTE:  return SpvExecutionModelGLCompute;
    }
    return SpvExecutionModelMax;
}

static uint64_t hash_bytes(const void *ptr, size_t size)
{
    const uint8_t *p = (const uint8_t *) ptr;
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < size; i++) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static unsigned mtl_msl_version(void)
{
    if (@available(macOS 15.0, *)) return SPVC_MAKE_MSL_VERSION(3, 2, 0);
    if (@available(macOS 14.0, *)) return SPVC_MAKE_MSL_VERSION(3, 1, 0);
    if (@available(macOS 13.0, *)) return SPVC_MAKE_MSL_VERSION(3, 0, 0);
    if (@available(macOS 12.0, *)) return SPVC_MAKE_MSL_VERSION(2, 4, 0);
    if (@available(macOS 11.0, *)) return SPVC_MAKE_MSL_VERSION(2, 3, 0);
    return SPVC_MAKE_MSL_VERSION(2, 2, 0);
}

// Keep the Metal language version aligned with the MSL version emitted by
// SPIRV-Cross, instead of relying on the driver's default (newest) version.
static MTLLanguageVersion mtl_language_version(void)
{
    if (@available(macOS 15.0, *)) return MTLLanguageVersion3_2;
    if (@available(macOS 14.0, *)) return MTLLanguageVersion3_1;
    if (@available(macOS 13.0, *)) return MTLLanguageVersion3_0;
    if (@available(macOS 12.0, *)) return MTLLanguageVersion2_4;
    if (@available(macOS 11.0, *)) return MTLLanguageVersion2_3;
    return MTLLanguageVersion2_2;
}

static double mtl_ms_since(pl_clock_t start)
{
    return pl_clock_diff(pl_clock_now(), start) * 1000.0;
}

static bool mtl_make_library(pl_gpu gpu, const char *msl, const char *entry,
                             struct mtl_shader_stage *st)
{
    @autoreleasepool {
        id<MTLDevice> dev = mtl_device(gpu);
        NSString *src = [[NSString alloc] initWithUTF8String:msl];
        if (!src) {
            PL_ERR(gpu, "Metal: invalid MSL source string");
            return false;
        }
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        options.languageVersion = mtl_language_version();
        // Match the historical default of fast math, now explicit.
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError *err = nil;
        pl_clock_t t0 = pl_clock_now();
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                              options:options
                                                error:&err];
        [options release];
        [src release];
        if (!lib) {
            PL_ERR(gpu, "Metal: newLibraryWithSource failed: %s",
                   err.localizedDescription ? err.localizedDescription.UTF8String : "?");
            PL_ERR(gpu, "Metal: MSL was:\n%s", msl);
            return false;
        }
        NSString *fn_name = [[NSString alloc] initWithUTF8String:entry];
        if (!fn_name) {
            [lib release];
            PL_ERR(gpu, "Metal: invalid entry point name");
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        st->mtllib_ms = mtl_ms_since(t0);
        [fn_name release];
        if (!fn) {
            [lib release];
            PL_ERR(gpu, "Metal: no '%s' entry point", entry);
            return false;
        }
        st->library = (__bridge void *) lib;   // owns +1 from newLibrary
        st->function = (__bridge void *) fn;   // owns +1 from newFunction
        return true;
    }
}

static bool mtl_compile_stage(pl_gpu gpu, void *tmp,
                              enum glsl_shader_stage stage_type,
                              const struct pl_pass_params *params,
                              const char *glsl,
                              struct mtl_shader_stage *st)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    unsigned msl_version = mtl_msl_version();
    pl_cache cache = pl_gpu_cache(gpu);
    pl_cache_obj obj = {0};
    const char *msl = NULL;
    const char *entry = "main0";
    bool from_cache = false;
    bool have_obj = false;
    bool ok = false;

    uint64_t key = CACHE_KEY_METAL_MSL;
    pl_hash_merge(&key, p->spirv->signature);
    pl_hash_merge(&key, (uint64_t) stage_type);
    pl_hash_merge(&key, hash_bytes(glsl, strlen(glsl)));
    pl_hash_merge(&key, msl_version);
    pl_hash_merge(&key, (uint64_t) params->push_constants_size);
    for (int i = 0; i < params->num_descriptors; i++) {
        const struct pl_desc *desc = &params->descriptors[i];
        if (desc->name)
            pl_hash_merge(&key, hash_bytes(desc->name, strlen(desc->name)));
        pl_hash_merge(&key, (uint64_t) desc->type);
        pl_hash_merge(&key, (uint64_t) desc->binding);
        pl_hash_merge(&key, (uint64_t) desc->access);
    }

    if (cache) {
        obj.key = key;
        if (pl_cache_get(cache, &obj)) {
            have_obj = true;
            if (obj.size > sizeof(st->tg) && obj.data) {
                const uint8_t *data = obj.data;
                memcpy(st->tg, data, sizeof(st->tg));
                size_t remain = obj.size - sizeof(st->tg);
                const char *sdata = (const char *) data + sizeof(st->tg);
                const char *z1 = memchr(sdata, '\0', remain);
                if (z1) {
                    const char *msl_data = z1 + 1;
                    size_t mrem = remain - (size_t) (msl_data - sdata);
                    const char *z2 = mrem ? memchr(msl_data, '\0', mrem) : NULL;
                    if (z2) {
                        entry = sdata;
                        msl = msl_data;
                        from_cache = true;
                    }
                }
            }
        }
    }

    st->from_cache = from_cache;
    if (!msl) {
        pl_clock_t t_spv = pl_clock_now();
        st->spv = pl_spirv_compile_glsl(p->spirv, tmp, gpu->glsl, stage_type, glsl);
        st->shaderc_ms = mtl_ms_since(t_spv);
        if (!st->spv.len) {
            PL_ERR(gpu, "Metal: GLSL → SPIR-V failed");
            goto cleanup;
        }

        pl_clock_t t_cross = pl_clock_now();
        SpvExecutionModel model = mtl_spv_stage(stage_type);
        spvc_result res;

        res = spvc_context_create(&st->sc_ctx);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: spvc_context_create failed");
            goto cleanup;
        }

        spvc_parsed_ir ir = NULL;
        res = spvc_context_parse_spirv(st->sc_ctx,
                                       (const SpvId *) st->spv.buf,
                                       st->spv.len / sizeof(SpvId), &ir);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: parse_spirv: %s",
                   spvc_context_get_last_error_string(st->sc_ctx));
            goto cleanup;
        }

        res = spvc_context_create_compiler(st->sc_ctx, SPVC_BACKEND_MSL, ir,
                                           SPVC_CAPTURE_MODE_TAKE_OWNERSHIP,
                                           &st->sc_compiler);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: create_compiler: %s",
                   spvc_context_get_last_error_string(st->sc_ctx));
            goto cleanup;
        }

        spvc_compiler_options opts = NULL;
        res = spvc_compiler_create_compiler_options(st->sc_compiler, &opts);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: create_compiler_options failed");
            goto cleanup;
        }
        spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_MSL_VERSION,
                                       msl_version);
        spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_MSL_PLATFORM,
                                       SPVC_MSL_PLATFORM_MACOS);
        spvc_compiler_options_set_bool(opts,
            SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, SPVC_FALSE);
        spvc_compiler_options_set_bool(opts,
            SPVC_COMPILER_OPTION_MSL_TEXTURE_1D_AS_2D, SPVC_TRUE);
        spvc_compiler_options_set_bool(opts,
            SPVC_COMPILER_OPTION_MSL_ENABLE_DECORATION_BINDING, SPVC_TRUE);
        if (stage_type == GLSL_SHADER_VERTEX) {
            spvc_compiler_options_set_bool(opts,
                SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, SPVC_TRUE);
        }
        res = spvc_compiler_install_compiler_options(st->sc_compiler, opts);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: install compiler options failed");
            goto cleanup;
        }

        const spvc_entry_point *eps = NULL;
        size_t num_eps = 0;
        if (spvc_compiler_get_entry_points(st->sc_compiler, &eps,
                                           &num_eps) == SPVC_SUCCESS &&
            num_eps > 0)
        {
            entry = eps[0].name;
            for (size_t i = 0; i < num_eps; i++) {
                if (eps[i].execution_model == model) {
                    entry = eps[i].name;
                    break;
                }
            }
        } else {
            entry = "main";
        }
        spvc_compiler_set_entry_point(st->sc_compiler, entry, model);

        // Pin MSL slots to the same indices used by mtl_pass_run.
        for (int i = 0; i < params->num_descriptors; i++) {
            const struct pl_desc *desc = &params->descriptors[i];
            spvc_msl_resource_binding_2 rb;
            spvc_msl_resource_binding_init_2(&rb);
            rb.stage = model;
            rb.desc_set = 0;
            rb.binding = (unsigned) desc->binding;
            switch (desc->type) {
            case PL_DESC_SAMPLED_TEX:
                rb.msl_texture = (unsigned) desc->binding;
                rb.msl_sampler = (unsigned) desc->binding;
                break;
            case PL_DESC_STORAGE_IMG:
                rb.msl_texture = (unsigned) desc->binding;
                break;
            case PL_DESC_BUF_UNIFORM:
            case PL_DESC_BUF_STORAGE:
                rb.msl_buffer = METAL_DESC_BUF_BASE + (unsigned) desc->binding;
                break;
            case PL_DESC_BUF_TEXEL_UNIFORM:
            case PL_DESC_BUF_TEXEL_STORAGE:
                PL_ERR(gpu, "Metal: texel-buffer descriptors are not supported");
                goto cleanup;
            case PL_DESC_INVALID:
            case PL_DESC_TYPE_COUNT:
                pl_unreachable();
            }
            res = spvc_compiler_msl_add_resource_binding_2(st->sc_compiler, &rb);
            if (res != SPVC_SUCCESS) {
                PL_ERR(gpu, "Metal: add_resource_binding failed: %s",
                       spvc_context_get_last_error_string(st->sc_ctx));
                goto cleanup;
            }
        }

        if (params->push_constants_size) {
            spvc_msl_resource_binding_2 rb;
            spvc_msl_resource_binding_init_2(&rb);
            rb.stage = model;
            rb.desc_set = SPVC_MSL_PUSH_CONSTANT_DESC_SET;
            rb.binding = SPVC_MSL_PUSH_CONSTANT_BINDING;
            rb.msl_buffer = METAL_PUSH_CONST_SLOT;
            res = spvc_compiler_msl_add_resource_binding_2(st->sc_compiler, &rb);
            if (res != SPVC_SUCCESS) {
                PL_ERR(gpu, "Metal: add push-constant binding failed: %s",
                       spvc_context_get_last_error_string(st->sc_ctx));
                goto cleanup;
            }
        }

        const char *msl_source = NULL;
        res = spvc_compiler_compile(st->sc_compiler, &msl_source);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: MSL emit: %s",
                   spvc_context_get_last_error_string(st->sc_ctx));
            goto cleanup;
        }
        msl = msl_source;

        const char *cleansed = spvc_compiler_get_cleansed_entry_point_name(
            st->sc_compiler, entry, model);
        if (cleansed)
            entry = cleansed;

        for (int i = 0; i < 3; i++)
            st->tg[i] = stage_type == GLSL_SHADER_COMPUTE
                ? spvc_compiler_get_execution_mode_argument_by_index(
                      st->sc_compiler, SpvExecutionModeLocalSize, i)
                : 1;
        for (int i = 0; i < 3; i++) {
            if (!st->tg[i])
                st->tg[i] = 1;
        }
        st->cross_ms = mtl_ms_since(t_cross);
    }

    if (!mtl_make_library(gpu, msl, entry, st))
        goto cleanup;

    if (cache) {
        if (from_cache) {
            // Reinsert the cache entry we took ownership of on lookup.
            pl_cache_set(cache, &obj);
            have_obj = false;
        } else {
            size_t entry_len = strlen(entry) + 1;
            size_t msl_len = strlen(msl) + 1;
            size_t total = sizeof(st->tg) + entry_len + msl_len;
            uint8_t *cache_data = pl_alloc(NULL, total);
            if (cache_data) {
                memcpy(cache_data, st->tg, sizeof(st->tg));
                memcpy(cache_data + sizeof(st->tg), entry, entry_len);
                memcpy(cache_data + sizeof(st->tg) + entry_len, msl, msl_len);
                pl_cache_obj new_obj = {
                    .key = key,
                    .data = cache_data,
                    .size = total,
                    .free = pl_free,
                };
                pl_cache_set(cache, &new_obj);
            }
        }
    }
    ok = true;

cleanup:
    if (have_obj)
        pl_cache_obj_free(&obj);
    if (st->sc_ctx) {
        spvc_context_destroy(st->sc_ctx);
        st->sc_ctx = NULL;
        st->sc_compiler = NULL;
    }
    return ok;
}

static void mtl_log_compile(pl_gpu gpu, const char *stage,
                            const struct mtl_shader_stage *st, double pso_ms)
{
    PL_DEBUG(gpu, "metal-compile: stage=%s cache=%s shaderc=%.3fms cross=%.3fms mtllib=%.3fms pso=%.3fms",
             stage, st->from_cache ? "hit" : "miss", st->shaderc_ms,
             st->cross_ms, st->mtllib_ms, pso_ms);
}

// Validate a compiled compute pipeline's static local_size against the limit
// reported by that specific MTLComputePipelineState. The limit is cached in
// pl_pass_metal so dispatch does not need to query Metal again.
static bool mtl_validate_compute_threadgroup(pl_gpu gpu,
                                             const struct pl_pass_metal *pm)
{
    NSUInteger req_threads = (NSUInteger) pm->compute_threads[0] *
                             (NSUInteger) pm->compute_threads[1] *
                             (NSUInteger) pm->compute_threads[2];
    NSUInteger max_threads = pm->max_threads_per_threadgroup;
    if (max_threads && req_threads > max_threads) {
        PL_ERR(gpu, "Metal: compute shader threadgroup size %dx%dx%d "
               "(%lu threads) exceeds pipeline limit %lu",
               pm->compute_threads[0], pm->compute_threads[1],
               pm->compute_threads[2], (unsigned long) req_threads,
               (unsigned long) max_threads);
        return false;
    }
    return true;
}

// ------------------------------------------------------------ pass lifecycle

void mtl_pass_destroy(pl_gpu gpu, pl_pass pass)
{
    struct pl_pass_metal *pm = PL_PRIV(pass);
    if (pm->render_pso)
        [(__bridge id<MTLRenderPipelineState>) pm->render_pso release];
    if (pm->compute_pso)
        [(__bridge id<MTLComputePipelineState>) pm->compute_pso release];
    if (pm->vert_fn)
        [(__bridge id<MTLFunction>) pm->vert_fn release];
    if (pm->frag_fn)
        [(__bridge id<MTLFunction>) pm->frag_fn release];
    if (pm->comp_fn)
        [(__bridge id<MTLFunction>) pm->comp_fn release];
    if (pm->vert_lib)
        [(__bridge id<MTLLibrary>) pm->vert_lib release];
    if (pm->frag_lib)
        [(__bridge id<MTLLibrary>) pm->frag_lib release];
    if (pm->comp_lib)
        [(__bridge id<MTLLibrary>) pm->comp_lib release];
    pl_free((void *) pass);
    (void) gpu;
}

pl_pass mtl_pass_create(pl_gpu gpu, const struct pl_pass_params *params)
{
    struct pl_pass_t *pass = pl_zalloc_obj(NULL, pass, struct pl_pass_metal);
    pass->params = pl_pass_params_copy(pass, params);
    struct pl_pass_metal *pm = PL_PRIV(pass);
    pm->push_constant_slot = params->push_constants_size > 0
                           ? METAL_PUSH_CONST_SLOT : -1;
    pm->compute_threads[0] = pm->compute_threads[1] = pm->compute_threads[2] = 1;

    void *tmp = pl_tmp(NULL);
    struct mtl_shader_stage vert = {0}, frag = {0}, comp = {0};
    bool ok = false;

    @autoreleasepool {
        id<MTLDevice> dev = mtl_device(gpu);

        if (params->type == PL_PASS_RASTER) {
            if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_VERTEX, params,
                                   params->vertex_shader, &vert))
                goto error;
            if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_FRAGMENT, params,
                                   params->glsl_shader, &frag))
                goto error;

            MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
            for (int i = 0; i < params->num_vertex_attribs; i++) {
                const struct pl_vertex_attrib *va = &params->vertex_attribs[i];
                MTLVertexFormat vf = mtl_vertex_fmt(va->fmt);
                if (vf == MTLVertexFormatInvalid) {
                    PL_ERR(gpu, "Metal: unsupported vertex format '%s'",
                           va->fmt->name);
                    [vd release];
                    goto error;
                }
                vd.attributes[va->location].format = vf;
                vd.attributes[va->location].offset = (NSUInteger) va->offset;
                vd.attributes[va->location].bufferIndex = METAL_VERTEX_BUF_SLOT;
            }
            vd.layouts[METAL_VERTEX_BUF_SLOT].stride =
                (NSUInteger) params->vertex_stride;
            vd.layouts[METAL_VERTEX_BUF_SLOT].stepFunction =
                MTLVertexStepFunctionPerVertex;

            MTLRenderPipelineDescriptor *pd =
                [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = (__bridge id<MTLFunction>) vert.function;
            pd.fragmentFunction = (__bridge id<MTLFunction>) frag.function;
            pd.vertexDescriptor = vd;
            pd.colorAttachments[0].pixelFormat = mtl_fmt(params->target_format);
            if (params->blend_params) {
                const struct pl_blend_params *b = params->blend_params;
                MTLRenderPipelineColorAttachmentDescriptor *ca =
                    pd.colorAttachments[0];
                ca.blendingEnabled = YES;
                ca.sourceRGBBlendFactor = mtl_blend_factor(b->src_rgb);
                ca.destinationRGBBlendFactor = mtl_blend_factor(b->dst_rgb);
                ca.sourceAlphaBlendFactor = mtl_blend_factor(b->src_alpha);
                ca.destinationAlphaBlendFactor = mtl_blend_factor(b->dst_alpha);
                ca.rgbBlendOperation = MTLBlendOperationAdd;
                ca.alphaBlendOperation = MTLBlendOperationAdd;
            }

            NSError *err = nil;
            pl_clock_t t_pso = pl_clock_now();
            id<MTLRenderPipelineState> pso =
                [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            double pso_ms = mtl_ms_since(t_pso);
            [pd release];
            [vd release];
            if (!pso) {
                PL_ERR(gpu, "Metal: newRenderPipelineState failed: %s",
                       err.localizedDescription ?
                       err.localizedDescription.UTF8String : "?");
                goto error;
            }
            pm->render_pso = (__bridge void *) pso; // +1 from new
            // pso_ms is the shared raster pipeline cost, reported per stage.
            mtl_log_compile(gpu, "vertex", &vert, pso_ms);
            mtl_log_compile(gpu, "fragment", &frag, pso_ms);
        } else if (params->type == PL_PASS_COMPUTE) {
            if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_COMPUTE, params,
                                   params->glsl_shader, &comp))
                goto error;

            NSError *err = nil;
            pl_clock_t t_pso = pl_clock_now();
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:
                    (__bridge id<MTLFunction>) comp.function
                    error:&err];
            double pso_ms = mtl_ms_since(t_pso);
            if (!pso) {
                PL_ERR(gpu, "Metal: newComputePipelineState failed: %s",
                       err.localizedDescription ?
                       err.localizedDescription.UTF8String : "?");
                goto error;
            }
            pm->compute_pso = (__bridge void *) pso; // +1 from new
            for (int i = 0; i < 3; i++)
                pm->compute_threads[i] = comp.tg[i] ? (int) comp.tg[i] : 1;
            pm->max_threads_per_threadgroup = pso.maxTotalThreadsPerThreadgroup;
            if (!mtl_validate_compute_threadgroup(gpu, pm))
                goto error;
            mtl_log_compile(gpu, "compute", &comp, pso_ms);
        } else {
            PL_ERR(gpu, "Metal: invalid pass type %d", params->type);
            goto error;
        }

        // Transfer stage library/function ownership to the pass.
        if (params->type == PL_PASS_RASTER) {
            pm->vert_lib = vert.library;
            pm->vert_fn = vert.function;
            pm->frag_lib = frag.library;
            pm->frag_fn = frag.function;
            vert.library = vert.function = NULL;
            frag.library = frag.function = NULL;
        } else {
            pm->comp_lib = comp.library;
            pm->comp_fn = comp.function;
            comp.library = comp.function = NULL;
        }
        ok = true;
    }

error:
    mtl_stage_uninit(&vert);
    mtl_stage_uninit(&frag);
    mtl_stage_uninit(&comp);
    pl_free(tmp);
    if (!ok) {
        mtl_pass_destroy(gpu, pass);
        return NULL;
    }
    return pass;
}

// ------------------------------------------------------------------ pass run

static void pass_run_failed(pl_gpu gpu, const char *what)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    PL_ERR(gpu, "Metal: failed running pass: %s", what);
    mtl_mark_failed(p);
}

static bool mtl_bind_desc_raster(pl_gpu gpu, id<MTLRenderCommandEncoder> enc,
                                 const struct pl_desc *desc,
                                 const struct pl_desc_binding *db)
{
    unsigned slot = (unsigned) desc->binding;
    switch (desc->type) {
    case PL_DESC_SAMPLED_TEX: {
        pl_tex tex = (pl_tex) db->object;
        struct pl_tex_metal *tp = PL_PRIV(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>) tp->tex;
        id<MTLSamplerState> samp = mtl_get_sampler(gpu, db->sample_mode,
                                                   db->address_mode);
        if (!mt || !samp)
            return false;
        [enc setVertexTexture:mt atIndex:slot];
        [enc setFragmentTexture:mt atIndex:slot];
        [enc setVertexSamplerState:samp atIndex:slot];
        [enc setFragmentSamplerState:samp atIndex:slot];
        break;
    }
    case PL_DESC_STORAGE_IMG: {
        pl_tex tex = (pl_tex) db->object;
        struct pl_tex_metal *tp = PL_PRIV(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>) tp->tex;
        if (!mt)
            return false;
        [enc setVertexTexture:mt atIndex:slot];
        [enc setFragmentTexture:mt atIndex:slot];
        break;
    }
    case PL_DESC_BUF_UNIFORM:
    case PL_DESC_BUF_STORAGE: {
        pl_buf buf = (pl_buf) db->object;
        struct pl_buf_metal *bp = PL_PRIV(buf);
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>) bp->buf;
        if (!mb)
            return false;
        NSUInteger idx = METAL_DESC_BUF_BASE + slot;
        [enc setVertexBuffer:mb offset:0 atIndex:idx];
        [enc setFragmentBuffer:mb offset:0 atIndex:idx];
        break;
    }
    case PL_DESC_BUF_TEXEL_UNIFORM:
    case PL_DESC_BUF_TEXEL_STORAGE:
        PL_ERR(gpu, "Metal: texel-buffer descriptors are not supported");
        return false;
    case PL_DESC_INVALID:
    case PL_DESC_TYPE_COUNT:
        pl_unreachable();
    }
    return true;
}

static bool mtl_bind_desc_compute(pl_gpu gpu, id<MTLComputeCommandEncoder> enc,
                                  const struct pl_desc *desc,
                                  const struct pl_desc_binding *db)
{
    unsigned slot = (unsigned) desc->binding;
    switch (desc->type) {
    case PL_DESC_SAMPLED_TEX: {
        pl_tex tex = (pl_tex) db->object;
        struct pl_tex_metal *tp = PL_PRIV(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>) tp->tex;
        id<MTLSamplerState> samp = mtl_get_sampler(gpu, db->sample_mode,
                                                   db->address_mode);
        if (!mt || !samp)
            return false;
        [enc setTexture:mt atIndex:slot];
        [enc setSamplerState:samp atIndex:slot];
        break;
    }
    case PL_DESC_STORAGE_IMG: {
        pl_tex tex = (pl_tex) db->object;
        struct pl_tex_metal *tp = PL_PRIV(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>) tp->tex;
        if (!mt)
            return false;
        [enc setTexture:mt atIndex:slot];
        break;
    }
    case PL_DESC_BUF_UNIFORM:
    case PL_DESC_BUF_STORAGE: {
        pl_buf buf = (pl_buf) db->object;
        struct pl_buf_metal *bp = PL_PRIV(buf);
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>) bp->buf;
        if (!mb)
            return false;
        [enc setBuffer:mb
                offset:0
               atIndex:(NSUInteger) (METAL_DESC_BUF_BASE + slot)];
        break;
    }
    case PL_DESC_BUF_TEXEL_UNIFORM:
    case PL_DESC_BUF_TEXEL_STORAGE:
        PL_ERR(gpu, "Metal: texel-buffer descriptors are not supported");
        return false;
    case PL_DESC_INVALID:
    case PL_DESC_TYPE_COUNT:
        pl_unreachable();
    }
    return true;
}

static void mtl_stamp_pass_resources(pl_gpu gpu,
                                     const struct pl_pass_run_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    const struct pl_pass_params *pp = &params->pass->params;

    if (pp->type == PL_PASS_RASTER) {
        if (params->target)
            metal_stamp_tex(p, params->target);
        if (params->vertex_buf)
            metal_stamp_buf(p, params->vertex_buf);
        if (params->index_buf)
            metal_stamp_buf(p, params->index_buf);
    }

    for (int i = 0; i < pp->num_descriptors; i++) {
        const struct pl_desc *desc = &pp->descriptors[i];
        const struct pl_desc_binding *db = &params->desc_bindings[i];
        switch (desc->type) {
        case PL_DESC_SAMPLED_TEX:
        case PL_DESC_STORAGE_IMG:
            metal_stamp_tex(p, (pl_tex) db->object);
            break;
        case PL_DESC_BUF_UNIFORM:
        case PL_DESC_BUF_STORAGE:
            metal_stamp_buf(p, (pl_buf) db->object);
            break;
        case PL_DESC_BUF_TEXEL_UNIFORM:
        case PL_DESC_BUF_TEXEL_STORAGE:
        case PL_DESC_INVALID:
        case PL_DESC_TYPE_COUNT:
            break;
        }
    }
}

void mtl_pass_run(pl_gpu gpu, const struct pl_pass_run_params *params)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_pass pass = params->pass;
    struct pl_pass_metal *pm = PL_PRIV(pass);

    @autoreleasepool {
        if (!p->pending_cb) {
            pass_run_failed(gpu, "no command buffer");
            return;
        }
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;

        if (pass->params.type == PL_PASS_RASTER) {
            struct pl_tex_metal *tp = PL_PRIV(params->target);
            id<MTLTexture> target = (__bridge id<MTLTexture>) tp->tex;
            if (!target || !pm->render_pso) {
                pass_run_failed(gpu, "missing target or render pipeline");
                return;
            }

            struct mtl_timer_op top = mtl_timer_op_begin(gpu, params->timer,
                                                         MTL_TIMER_OP_RENDER);

            MTLRenderPassDescriptor *rpd =
                [MTLRenderPassDescriptor renderPassDescriptor];
            mtl_timer_op_attach_render(gpu, &top, rpd);
            MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[0];
            ca.texture = target;
            ca.loadAction = pass->params.load_target
                          ? MTLLoadActionLoad : MTLLoadActionDontCare;
            ca.storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> enc =
                [cb renderCommandEncoderWithDescriptor:rpd];
            if (!enc) {
                mtl_timer_op_cancel(gpu, &top);
                pass_run_failed(gpu, "render encoder creation");
                return;
            }

            [enc setRenderPipelineState:
                (__bridge id<MTLRenderPipelineState>) pm->render_pso];

            MTLViewport vp = {
                .originX = (double) params->viewport.x0,
                .originY = (double) params->viewport.y0,
                .width   = (double) pl_rect_w(params->viewport),
                .height  = (double) pl_rect_h(params->viewport),
                .znear   = 0.0,
                .zfar    = 1.0,
            };
            [enc setViewport:vp];

            MTLScissorRect sc = {
                .x      = (NSUInteger) params->scissors.x0,
                .y      = (NSUInteger) params->scissors.y0,
                .width  = (NSUInteger) pl_rect_w(params->scissors),
                .height = (NSUInteger) pl_rect_h(params->scissors),
            };
            [enc setScissorRect:sc];

            for (int i = 0; i < pass->params.num_descriptors; i++) {
                if (!mtl_bind_desc_raster(gpu, enc,
                                          &pass->params.descriptors[i],
                                          &params->desc_bindings[i]))
                {
                    [enc endEncoding];
                    mtl_timer_op_cancel(gpu, &top);
                    pass_run_failed(gpu, "binding descriptor");
                    return;
                }
            }

            if (pass->params.push_constants_size && params->push_constants) {
                [enc setVertexBytes:params->push_constants
                             length:pass->params.push_constants_size
                            atIndex:pm->push_constant_slot];
                [enc setFragmentBytes:params->push_constants
                               length:pass->params.push_constants_size
                              atIndex:pm->push_constant_slot];
            }

            if (params->vertex_buf) {
                struct pl_buf_metal *vb = PL_PRIV(params->vertex_buf);
                id<MTLBuffer> vbuf = (__bridge id<MTLBuffer>) vb->buf;
                if (!vbuf) {
                    [enc endEncoding];
                    mtl_timer_op_cancel(gpu, &top);
                    pass_run_failed(gpu, "missing vertex buffer");
                    return;
                }
                [enc setVertexBuffer:vbuf
                              offset:(NSUInteger) params->buf_offset
                             atIndex:METAL_VERTEX_BUF_SLOT];
            } else {
                size_t vsize = pl_vertex_buf_size(params);
                size_t voff = 0;
                id<MTLBuffer> vbuf = (__bridge id<MTLBuffer>)
                    mtl_stream_upload(gpu, &p->vbuf, params->vertex_data,
                                      vsize, &voff);
                if (!vbuf) {
                    [enc endEncoding];
                    mtl_timer_op_cancel(gpu, &top);
                    pass_run_failed(gpu, "vertex buffer allocation");
                    return;
                }
                [enc setVertexBuffer:vbuf
                              offset:(NSUInteger) voff
                             atIndex:METAL_VERTEX_BUF_SLOT];
            }

            MTLPrimitiveType prim = mtl_primitive(pass->params.vertex_type);
            bool indexed = params->index_data || params->index_buf;
            id<MTLBuffer> ibuf = nil;
            size_t ioff = 0;
            if (indexed) {
                if (params->index_buf) {
                    struct pl_buf_metal *ib = PL_PRIV(params->index_buf);
                    ibuf = (__bridge id<MTLBuffer>) ib->buf;
                    ioff = params->index_offset;
                } else {
                    size_t isize = pl_index_buf_size(params);
                    ibuf = (__bridge id<MTLBuffer>)
                        mtl_stream_upload(gpu, &p->ibuf, params->index_data,
                                          isize, &ioff);
                }
                if (!ibuf) {
                    [enc endEncoding];
                    mtl_timer_op_cancel(gpu, &top);
                    pass_run_failed(gpu, "index buffer allocation");
                    return;
                }
            }

            mtl_timer_op_sample_render(&top, enc, false);
            if (indexed) {
                MTLIndexType it = params->index_fmt == PL_INDEX_UINT16
                                ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                [enc drawIndexedPrimitives:prim
                                indexCount:(NSUInteger) params->vertex_count
                                 indexType:it
                               indexBuffer:ibuf
                         indexBufferOffset:(NSUInteger) ioff];
            } else {
                [enc drawPrimitives:prim
                         vertexStart:0
                         vertexCount:(NSUInteger) params->vertex_count];
            }
            mtl_timer_op_sample_render(&top, enc, true);

            [enc endEncoding];
            p->pending_work = true;
            mtl_stamp_pass_resources(gpu, params);
            return;
        }

        if (!pm->compute_pso) {
            pass_run_failed(gpu, "missing compute pipeline");
            return;
        }

        if (!mtl_validate_compute_threadgroup(gpu, pm)) {
            mtl_mark_failed(p);
            return;
        }

        struct mtl_timer_op top = mtl_timer_op_begin(gpu, params->timer,
                                                     MTL_TIMER_OP_COMPUTE);
        id<MTLComputeCommandEncoder> enc = nil;
        if (top.mode == MTL_TIMER_SAMPLE_STAGE) {
            MTLComputePassDescriptor *cpd =
                [MTLComputePassDescriptor computePassDescriptor];
            mtl_timer_op_attach_compute(gpu, &top, cpd);
            enc = [cb computeCommandEncoderWithDescriptor:cpd];
        } else {
            enc = [cb computeCommandEncoder];
        }
        if (!enc) {
            mtl_timer_op_cancel(gpu, &top);
            pass_run_failed(gpu, "compute encoder creation");
            return;
        }

        [enc setComputePipelineState:
            (__bridge id<MTLComputePipelineState>) pm->compute_pso];

        for (int i = 0; i < pass->params.num_descriptors; i++) {
            if (!mtl_bind_desc_compute(gpu, enc,
                                       &pass->params.descriptors[i],
                                       &params->desc_bindings[i]))
            {
                [enc endEncoding];
                mtl_timer_op_cancel(gpu, &top);
                pass_run_failed(gpu, "binding compute descriptor");
                return;
            }
        }

        if (pass->params.push_constants_size && params->push_constants) {
            [enc setBytes:params->push_constants
                   length:pass->params.push_constants_size
                  atIndex:pm->push_constant_slot];
        }

        MTLSize tg = MTLSizeMake((NSUInteger) pm->compute_threads[0],
                                 (NSUInteger) pm->compute_threads[1],
                                 (NSUInteger) pm->compute_threads[2]);
        MTLSize grid = MTLSizeMake((NSUInteger) params->compute_groups[0],
                                   (NSUInteger) params->compute_groups[1],
                                   (NSUInteger) params->compute_groups[2]);
        mtl_timer_op_sample_compute(&top, enc, false);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        mtl_timer_op_sample_compute(&top, enc, true);
        [enc endEncoding];
        p->pending_work = true;
        mtl_stamp_pass_resources(gpu, params);
    }
}
