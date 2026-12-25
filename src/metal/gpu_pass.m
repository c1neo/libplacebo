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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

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

struct mtl_stage_cache_entry {
    bool valid;
    uint64_t key;
    uint64_t stamp;
    unsigned tg[3];
    void *library;  // id<MTLLibrary> (+1 retained by cache)
    void *function; // id<MTLFunction> (+1 retained by cache)
};

struct mtl_pipeline_cache_entry {
    bool valid;
    uint64_t key;
    uint64_t stamp;
    void *pso;              // render or compute pipeline state (+1 retained)
    int compute_threads[3];
    NSUInteger max_threads_per_threadgroup;
};

struct mtl_archive_file_stamp {
    bool exists;
    off_t size;
    uint64_t hash;
};

#define MTL_STAGE_CACHE_CAPACITY    64
#define MTL_PIPELINE_CACHE_CAPACITY 64
#define MTL_SHADER_CACHE_KEY_VERSION UINT64_C(2)
#define MTL_ARCHIVE_FORMAT_VERSION   UINT64_C(2)
#define MTL_ARCHIVE_MAX_FILES        8
#define MTL_ARCHIVE_MAX_TOTAL_SIZE   (64u * 1024u * 1024u)
#define MTL_ARCHIVE_MAX_FILE_SIZE    (32u * 1024u * 1024u)

struct mtl_shader_cache {
    struct mtl_stage_cache_entry *stages;
    struct mtl_pipeline_cache_entry *pipelines;
    uint64_t stage_capacity;
    uint64_t pipeline_capacity;
    uint64_t clock;
    uint64_t key_version;
    struct mtl_shader_cache_stats stats;

    void *archive;       // id<MTLBinaryArchive> (+1 retained)
    void *archive_path;  // NSString * (+1 retained)
    char *archive_dir;   // configured directory, NULL if disabled via setter
    char *archive_name;  // basename used with archive_dir_fd
    int archive_dir_fd;  // validated O_DIRECTORY fd, -1 if closed
    bool archive_configured;
    bool archive_attempted;
    bool archive_disabled;
    bool archive_dirty;
    bool archive_tainted;
    bool test_fail_next_add;
    bool test_fail_next_rename;
    struct mtl_archive_file_stamp archive_stamp;
};

struct mtl_shader_stage {
    uint64_t key;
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

static void mtl_archive_serialize(pl_gpu gpu, struct mtl_shader_cache *sc);

static struct mtl_shader_cache *mtl_shader_cache_get(pl_gpu gpu, bool create)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (!p->shader_cache && create) {
        struct mtl_shader_cache *sc = pl_zalloc(NULL, sizeof(*sc));
        if (!sc)
            return NULL;
        sc->stages = pl_zalloc(NULL, MTL_STAGE_CACHE_CAPACITY *
                                    sizeof(*sc->stages));
        sc->pipelines = pl_zalloc(NULL, MTL_PIPELINE_CACHE_CAPACITY *
                                       sizeof(*sc->pipelines));
        if (!sc->stages || !sc->pipelines) {
            pl_free(sc->stages);
            pl_free(sc->pipelines);
            pl_free(sc);
            return NULL;
        }
        sc->stage_capacity = MTL_STAGE_CACHE_CAPACITY;
        sc->pipeline_capacity = MTL_PIPELINE_CACHE_CAPACITY;
        sc->key_version = MTL_SHADER_CACHE_KEY_VERSION;
        sc->archive_dir_fd = -1;
        sc->stats.stage_capacity = sc->stage_capacity;
        sc->stats.pipeline_capacity = sc->pipeline_capacity;
        sc->stats.key_version = sc->key_version;
        p->shader_cache = sc;
    }
    return p->shader_cache;
}

static void mtl_stage_cache_release(struct mtl_stage_cache_entry *e)
{
    if (e->function) {
        [(__bridge id<MTLFunction>) e->function release];
        e->function = NULL;
    }
    if (e->library) {
        [(__bridge id<MTLLibrary>) e->library release];
        e->library = NULL;
    }
    e->valid = false;
}

static void mtl_pipeline_cache_release(struct mtl_pipeline_cache_entry *e)
{
    if (e->pso) {
        [(__bridge id) e->pso release];
        e->pso = NULL;
    }
    e->valid = false;
}

static void mtl_shader_cache_clear_entries(struct mtl_shader_cache *sc)
{
    if (!sc)
        return;
    for (uint64_t i = 0; i < sc->stage_capacity; i++) {
        if (sc->stages[i].valid) {
            mtl_stage_cache_release(&sc->stages[i]);
            sc->stats.stage_entries--;
        }
    }
    for (uint64_t i = 0; i < sc->pipeline_capacity; i++) {
        if (sc->pipelines[i].valid) {
            mtl_pipeline_cache_release(&sc->pipelines[i]);
            sc->stats.pipeline_entries--;
        }
    }
    sc->stats.stage_entries = 0;
    sc->stats.pipeline_entries = 0;
}

static void mtl_archive_clear(struct mtl_shader_cache *sc, bool disable)
{
    if (sc->archive) {
        [(__bridge id<MTLBinaryArchive>) sc->archive release];
        sc->archive = NULL;
    }
    if (sc->archive_path) {
        [(__bridge NSString *) sc->archive_path release];
        sc->archive_path = NULL;
    }
    if (sc->archive_name) {
        pl_free(sc->archive_name);
        sc->archive_name = NULL;
    }
    if (sc->archive_dir_fd >= 0) {
        close(sc->archive_dir_fd);
        sc->archive_dir_fd = -1;
    }
    memset(&sc->archive_stamp, 0, sizeof(sc->archive_stamp));
    sc->archive_dirty = false;
    sc->archive_tainted = false;
    if (disable)
        sc->archive_disabled = true;
}

static void mtl_archive_taint(struct mtl_shader_cache *sc)
{
    // Drop the poisoned in-memory archive without touching any good file on
    // disk; keep archive_tainted set as a hard barrier for serialization.
    mtl_archive_clear(sc, true);
    sc->archive_attempted = true;
    sc->archive_tainted = true;
}

void mtl_pass_cache_invalidate_priv(struct pl_gpu_metal *p)
{
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return;
    mtl_shader_cache_clear_entries(sc);
    sc->stats.invalidations++;
}

void mtl_pass_cache_on_failure_priv(struct pl_gpu_metal *p)
{
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return;
    mtl_shader_cache_clear_entries(sc);
    // Never persist or delete the shared archive on GPU failure; just drop
    // our in-memory handle and stop using it for the rest of this session.
    mtl_archive_clear(sc, true);
    sc->stats.invalidations++;
}

void mtl_pass_cache_invalidate(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return;
    mtl_check_failed(p);
    if (metal_is_failed(p))
        return; // failure handling already cleared cache/archive
    mtl_pass_cache_invalidate_priv(p);
    mtl_archive_serialize(gpu, sc);
}

void mtl_pass_cache_get_stats(pl_gpu gpu, struct mtl_shader_cache_stats *out)
{
    *out = (struct mtl_shader_cache_stats) {0};
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return;
    *out = sc->stats;
    out->key_version = sc->key_version;
    out->archive_active = sc->archive != NULL;
}

void mtl_pass_cache_set_key_version(pl_gpu gpu, uint64_t version)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    if (!sc || sc->key_version == version)
        return;
    // Changing the key version changes the archive identity. Flush any dirty
    // archive under its old identity before switching to a new one.
    if (sc->archive && !metal_is_failed(p))
        mtl_archive_serialize(gpu, sc);
    mtl_archive_clear(sc, false);
    sc->archive_attempted = false;
    sc->archive_disabled = false;
    sc->key_version = version;
    sc->stats.key_version = version;
}

void mtl_pass_cache_set_archive_dir(pl_gpu gpu, const char *dir)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    if (!sc)
        return;
    if (sc->archive_dirty && !metal_is_failed(p))
        mtl_archive_serialize(gpu, sc);
    mtl_archive_clear(sc, false);
    sc->archive_attempted = false;
    sc->archive_disabled = false;
    if (sc->archive_dir) {
        pl_free(sc->archive_dir);
        sc->archive_dir = NULL;
    }
    sc->archive_configured = true;
    if (dir && dir[0])
        sc->archive_dir = pl_str0dup0(NULL, dir);
}

void mtl_pass_cache_set_capacity_for_test(pl_gpu gpu, uint64_t stage_cap,
                                          uint64_t pipe_cap)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    if (!sc)
        return;
    if (!stage_cap)
        stage_cap = 1;
    if (!pipe_cap)
        pipe_cap = 1;
    stage_cap = PL_MIN(stage_cap, (uint64_t) 512);
    pipe_cap = PL_MIN(pipe_cap, (uint64_t) 512);

    struct mtl_stage_cache_entry *stages =
        pl_zalloc(NULL, stage_cap * sizeof(*stages));
    struct mtl_pipeline_cache_entry *pipelines =
        pl_zalloc(NULL, pipe_cap * sizeof(*pipelines));
    if (!stages || !pipelines) {
        pl_free(stages);
        pl_free(pipelines);
        return;
    }
    mtl_shader_cache_clear_entries(sc);
    pl_free(sc->stages);
    pl_free(sc->pipelines);
    sc->stages = stages;
    sc->pipelines = pipelines;
    sc->stage_capacity = stage_cap;
    sc->pipeline_capacity = pipe_cap;
    sc->stats.stage_capacity = stage_cap;
    sc->stats.pipeline_capacity = pipe_cap;
}

const char *mtl_pass_cache_archive_path(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc || !sc->archive_path)
        return NULL;
    return [(__bridge NSString *) sc->archive_path fileSystemRepresentation];
}

void mtl_pass_cache_test_fail_next_archive_add(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    if (sc)
        sc->test_fail_next_add = true;
}

void mtl_pass_cache_test_fail_next_entry_rename(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    if (sc)
        sc->test_fail_next_rename = true;
}

bool mtl_pass_cache_test_peek_stage(pl_gpu gpu, void **library, void **function)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return false;
    for (uint64_t i = 0; i < sc->stage_capacity; i++) {
        if (!sc->stages[i].valid)
            continue;
        if (library)
            *library = sc->stages[i].library;
        if (function)
            *function = sc->stages[i].function;
        return true;
    }
    return false;
}

static bool mtl_stage_cache_lookup(struct mtl_shader_cache *sc, uint64_t key,
                                   struct mtl_shader_stage *st)
{
    if (!sc)
        return false;
    sc->stats.stage_lookups++;
    for (uint64_t i = 0; i < sc->stage_capacity; i++) {
        struct mtl_stage_cache_entry *e = &sc->stages[i];
        if (!e->valid || e->key != key)
            continue;
        e->stamp = ++sc->clock;
        st->library = (__bridge void *)
            [(__bridge id<MTLLibrary>) e->library retain];
        st->function = (__bridge void *)
            [(__bridge id<MTLFunction>) e->function retain];
        memcpy(st->tg, e->tg, sizeof(st->tg));
        st->mtllib_ms = 0.0;
        st->from_cache = true;
        sc->stats.stage_hits++;
        return true;
    }
    sc->stats.stage_misses++;
    return false;
}

static void mtl_stage_cache_insert(struct mtl_shader_cache *sc, uint64_t key,
                                   const struct mtl_shader_stage *st)
{
    if (!sc || !st->library || !st->function || !sc->stage_capacity)
        return;

    struct mtl_stage_cache_entry *slot = NULL;
    uint64_t oldest = UINT64_MAX;
    for (uint64_t i = 0; i < sc->stage_capacity; i++) {
        struct mtl_stage_cache_entry *e = &sc->stages[i];
        if (!e->valid) {
            slot = e;
            break;
        }
        if (e->key == key) {
            slot = e;
            break;
        }
        if (oldest == UINT64_MAX ||
            e->stamp < sc->stages[oldest].stamp)
        {
            oldest = i;
        }
    }
    if (!slot) {
        slot = &sc->stages[oldest];
        mtl_stage_cache_release(slot);
        sc->stats.stage_entries--;
        sc->stats.evictions++;
    } else if (slot->valid) {
        mtl_stage_cache_release(slot);
        sc->stats.stage_entries--;
    }

    slot->valid = true;
    slot->key = key;
    slot->stamp = ++sc->clock;
    memcpy(slot->tg, st->tg, sizeof(slot->tg));
    slot->library = (__bridge void *)
        [(__bridge id<MTLLibrary>) st->library retain];
    slot->function = (__bridge void *)
        [(__bridge id<MTLFunction>) st->function retain];
    sc->stats.stage_entries++;
}

static bool mtl_pipeline_cache_lookup(struct mtl_shader_cache *sc, uint64_t key,
                                      void **out_pso, int out_threads[3],
                                      NSUInteger *out_max_threads)
{
    if (!sc)
        return false;
    sc->stats.pipeline_lookups++;
    for (uint64_t i = 0; i < sc->pipeline_capacity; i++) {
        struct mtl_pipeline_cache_entry *e = &sc->pipelines[i];
        if (!e->valid || e->key != key)
            continue;
        e->stamp = ++sc->clock;
        *out_pso = (__bridge void *) [(__bridge id) e->pso retain];
        if (out_threads)
            memcpy(out_threads, e->compute_threads, 3 * sizeof(int));
        if (out_max_threads)
            *out_max_threads = e->max_threads_per_threadgroup;
        sc->stats.pipeline_hits++;
        return true;
    }
    sc->stats.pipeline_misses++;
    return false;
}

static void mtl_pipeline_cache_insert(struct mtl_shader_cache *sc,
                                      uint64_t key, void *pso,
                                      const int threads[3],
                                      NSUInteger max_threads)
{
    if (!sc || !pso || !sc->pipeline_capacity)
        return;

    struct mtl_pipeline_cache_entry *slot = NULL;
    uint64_t oldest = UINT64_MAX;
    for (uint64_t i = 0; i < sc->pipeline_capacity; i++) {
        struct mtl_pipeline_cache_entry *e = &sc->pipelines[i];
        if (!e->valid) {
            slot = e;
            break;
        }
        if (e->key == key) {
            slot = e;
            break;
        }
        if (oldest == UINT64_MAX ||
            e->stamp < sc->pipelines[oldest].stamp)
        {
            oldest = i;
        }
    }
    if (!slot) {
        slot = &sc->pipelines[oldest];
        mtl_pipeline_cache_release(slot);
        sc->stats.pipeline_entries--;
        sc->stats.evictions++;
    } else if (slot->valid) {
        mtl_pipeline_cache_release(slot);
        sc->stats.pipeline_entries--;
    }

    slot->valid = true;
    slot->key = key;
    slot->stamp = ++sc->clock;
    slot->pso = (__bridge void *) [(__bridge id) pso retain];
    if (threads)
        memcpy(slot->compute_threads, threads, 3 * sizeof(int));
    else
        memset(slot->compute_threads, 0, sizeof(slot->compute_threads));
    slot->max_threads_per_threadgroup = max_threads;
    sc->stats.pipeline_entries++;
}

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

static uint64_t mtl_stage_cache_key(pl_gpu gpu,
                                    struct mtl_shader_cache *sc,
                                    enum glsl_shader_stage stage_type,
                                    const struct pl_pass_params *params,
                                    const char *glsl)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    unsigned spvc_major, spvc_minor, spvc_patch;
    spvc_get_version(&spvc_major, &spvc_minor, &spvc_patch);

    uint64_t key = CACHE_KEY_METAL_MSL;
    uint64_t key_version = sc ? sc->key_version
                              : MTL_SHADER_CACHE_KEY_VERSION;
    pl_hash_merge(&key, p->spirv->signature);
    pl_hash_merge(&key, ((uint64_t) spvc_major << 42) |
                        ((uint64_t) spvc_minor << 21) |
                         (uint64_t) spvc_patch);
    // Only these pl_glsl_version fields affect SPIR-V compilation.
    for (int i = 0; i < 3; i++)
        pl_hash_merge(&key, (uint64_t) gpu->glsl.max_group_size[i]);
    pl_hash_merge(&key, (uint64_t) (int64_t) gpu->glsl.min_gather_offset);
    pl_hash_merge(&key, (uint64_t) (int64_t) gpu->glsl.max_gather_offset);
    pl_hash_merge(&key, (uint64_t) mtl_msl_version());
    pl_hash_merge(&key, (uint64_t) mtl_language_version());
    pl_hash_merge(&key, key_version);
    pl_hash_merge(&key, (uint64_t) stage_type);
    pl_hash_merge(&key, pl_str0_hash(glsl));
    pl_hash_merge(&key, (uint64_t) params->push_constants_size);
    pl_hash_merge(&key, (uint64_t) params->num_descriptors);
    for (int i = 0; i < params->num_descriptors; i++) {
        const struct pl_desc *desc = &params->descriptors[i];
        pl_hash_merge(&key, pl_str0_hash(desc->name));
        pl_hash_merge(&key, (uint64_t) desc->type);
        pl_hash_merge(&key, (uint64_t) desc->binding);
        pl_hash_merge(&key, (uint64_t) desc->access);
    }
    // Metal specialization constants are not wired up yet, but hash their
    // metadata and backing data so enabling them later cannot reuse stale MSL.
    pl_hash_merge(&key, (uint64_t) params->num_constants);
    for (int i = 0; i < params->num_constants; i++) {
        const struct pl_constant *c = &params->constants[i];
        pl_hash_merge(&key, (uint64_t) c->type);
        pl_hash_merge(&key, (uint64_t) c->id);
        pl_hash_merge(&key, (uint64_t) c->offset);
    }
    if (params->constant_data) {
        for (int i = 0; i < params->num_constants; i++) {
            const struct pl_constant *c = &params->constants[i];
            size_t csize = pl_var_type_size(c->type);
            pl_hash_merge(&key, pl_mem_hash(
                (const uint8_t *) params->constant_data + c->offset, csize));
        }
    }
    return key;
}

static uint64_t mtl_pipeline_cache_key(struct pl_gpu_metal *p,
                                       const struct pl_pass_params *params,
                                       uint64_t vert_key, uint64_t frag_key,
                                       uint64_t comp_key)
{
    struct mtl_shader_cache *sc = p->shader_cache;
    uint64_t key = CACHE_KEY_METAL_PIPE;
    uint64_t key_version = sc ? sc->key_version
                              : MTL_SHADER_CACHE_KEY_VERSION;
    pl_hash_merge(&key, key_version);
    pl_hash_merge(&key, (uint64_t) params->type);

    if (params->type == PL_PASS_RASTER) {
        pl_hash_merge(&key, vert_key);
        pl_hash_merge(&key, frag_key);
        pl_hash_merge(&key, (uint64_t) mtl_fmt(params->target_format));
        pl_hash_merge(&key, params->target_format->signature);
        pl_hash_merge(&key, (uint64_t) params->vertex_stride);
        pl_hash_merge(&key, (uint64_t) params->num_vertex_attribs);
        for (int i = 0; i < params->num_vertex_attribs; i++) {
            const struct pl_vertex_attrib *va = &params->vertex_attribs[i];
            pl_hash_merge(&key, (uint64_t) mtl_vertex_fmt(va->fmt));
            pl_hash_merge(&key, (uint64_t) va->offset);
            pl_hash_merge(&key, (uint64_t) va->location);
            pl_hash_merge(&key, (uint64_t) METAL_VERTEX_BUF_SLOT);
        }
        pl_hash_merge(&key, params->blend_params ? 1 : 0);
        if (params->blend_params) {
            const struct pl_blend_params *b = params->blend_params;
            pl_hash_merge(&key, (uint64_t) b->src_rgb);
            pl_hash_merge(&key, (uint64_t) b->dst_rgb);
            pl_hash_merge(&key, (uint64_t) b->src_alpha);
            pl_hash_merge(&key, (uint64_t) b->dst_alpha);
        }
    } else {
        pl_hash_merge(&key, comp_key);
    }
    return key;
}

// MTLBinaryArchive only supports URL serialization, so it cannot be stored
// as opaque bytes in pl_cache. Persistence is opt-in via PL_METAL_ARCHIVE_DIR
// (or the internal directory setter). Archives are versioned by identity and
// protected by a directory-wide advisory lock; conflicts are skipped instead
// of overwriting updates from another instance.
static bool mtl_ns_to_path(NSString *ns, char *buf, size_t size)
{
    return ns && [ns getFileSystemRepresentation:buf maxLength:size];
}

static bool mtl_archive_file_metadata_ok(const struct stat *st)
{
    return S_ISREG(st->st_mode) && st->st_uid == geteuid() &&
           (st->st_mode & 0077) == 0 && (st->st_mode & 0400) != 0 &&
           st->st_size >= 0 &&
           st->st_size <= (off_t) MTL_ARCHIVE_MAX_FILE_SIZE;
}

static int mtl_archive_dir_open(const char *dir, bool create)
{
    if (!dir || dir[0] != '/')
        return -1;
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = open(dir, flags);
    if (fd < 0 && create && errno == ENOENT) {
        if (mkdir(dir, 0700) != 0 && errno != EEXIST)
            return -1;
        fd = open(dir, flags);
    }
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != geteuid() || (st.st_mode & 07777) != 0700)
    {
        close(fd);
        return -1;
    }
    return fd;
}

static bool mtl_archive_dir_matches(int dir_fd, const char *dir)
{
    int fd = mtl_archive_dir_open(dir, false);
    if (fd < 0)
        return false;
    struct stat a, b;
    bool ok = fstat(dir_fd, &a) == 0 && fstat(fd, &b) == 0 &&
              a.st_dev == b.st_dev && a.st_ino == b.st_ino;
    close(fd);
    return ok;
}

static bool mtl_archive_stat(int dir_fd, const char *name,
                             struct mtl_archive_file_stamp *out)
{
    memset(out, 0, sizeof(*out));
    struct stat lst;
    if (fstatat(dir_fd, name, &lst, AT_SYMLINK_NOFOLLOW) != 0 ||
        !mtl_archive_file_metadata_ok(&lst))
        return false;

    int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = openat(dir_fd, name, flags);
    if (fd < 0)
        return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_dev != lst.st_dev ||
        st.st_ino != lst.st_ino || !mtl_archive_file_metadata_ok(&st))
    {
        close(fd);
        return false;
    }
    uint64_t hash = UINT64_C(1469598103934665603);
    uint8_t buf[65536];
    ssize_t n;
    for (;;) {
        n = read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        for (ssize_t i = 0; i < n; i++) {
            hash ^= buf[i];
            hash *= UINT64_C(1099511628211);
        }
    }
    close(fd);
    if (n < 0)
        return false;
    out->exists = true;
    out->size = st.st_size;
    out->hash = hash;
    return true;
}

static bool mtl_archive_stamp_equal(const struct mtl_archive_file_stamp *a,
                                    const struct mtl_archive_file_stamp *b)
{
    if (a->exists != b->exists)
        return false;
    if (!a->exists)
        return true;
    return a->size == b->size && a->hash == b->hash;
}

static bool mtl_archive_error_is_corrupt(NSError *err)
{
    if (!err)
        return false;
    if (@available(macOS 11.0, *)) {
        if (![err.domain isEqualToString:MTLBinaryArchiveDomain])
            return false;
        switch ((MTLBinaryArchiveError) err.code) {
        case MTLBinaryArchiveErrorInvalidFile:
        case MTLBinaryArchiveErrorUnexpectedElement:
        case MTLBinaryArchiveErrorCompilationFailure:
            return true;
        default:
            return false;
        }
    }
    return false;
}

static int mtl_archive_lock(int dir_fd)
{
    int flags = O_CREAT | O_RDWR | O_CLOEXEC | O_NONBLOCK;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    int fd = openat(dir_fd, ".libplacebo-metal.lock", flags, 0600);
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_uid != geteuid())
    {
        close(fd);
        return -1;
    }
    if (fchmod(fd, 0600) != 0 || fstat(fd, &st) != 0 ||
        !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        (st.st_mode & 0777) != 0600)
    {
        close(fd);
        return -1;
    }
    if (flock(fd, LOCK_EX) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void mtl_archive_unlock(int fd)
{
    if (fd >= 0) {
        (void) flock(fd, LOCK_UN);
        close(fd);
    }
}

static void mtl_archive_prune_dir(int dir_fd, const char *current_name)
{
    static const char prefix[] = "libplacebo-metal-";
    for (int guard = 0; guard < 64; guard++) {
        int dup_fd = openat(dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dup_fd < 0)
            return;
        DIR *d = fdopendir(dup_fd);
        if (!d) {
            close(dup_fd);
            return;
        }
        char oldest[512] = {0};
        struct stat oldest_st;
        bool have_oldest = false;
        int count = 0;
        uint64_t total = 0;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            size_t nlen = strlen(de->d_name);
            if (nlen <= strlen(prefix) ||
                strncmp(de->d_name, prefix, strlen(prefix)) != 0 ||
                nlen >= sizeof(oldest))
                continue;
            struct stat st;
            if (fstatat(dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0 ||
                !S_ISREG(st.st_mode) || st.st_uid != geteuid())
                continue;
            bool is_archive = nlen > 9 &&
                strcmp(de->d_name + nlen - 9, ".metallib") == 0;
            bool is_tmp = strstr(de->d_name, ".metallib.tmp.") != NULL;
            if (is_tmp) {
                time_t now = time(NULL);
                if (now - st.st_mtime > 3600)
                    (void) unlinkat(dir_fd, de->d_name, 0);
                continue;
            }
            if (!is_archive)
                continue;
            count++;
            if (st.st_size > 0)
                total += (uint64_t) st.st_size;
            bool is_current = current_name &&
                              strcmp(de->d_name, current_name) == 0;
            if (!is_current &&
                (!have_oldest ||
                 st.st_mtimespec.tv_sec < oldest_st.st_mtimespec.tv_sec ||
                 (st.st_mtimespec.tv_sec == oldest_st.st_mtimespec.tv_sec &&
                  st.st_mtimespec.tv_nsec < oldest_st.st_mtimespec.tv_nsec)))
            {
                have_oldest = true;
                oldest_st = st;
                memcpy(oldest, de->d_name, nlen + 1);
            }
        }
        closedir(d);
        if (count <= MTL_ARCHIVE_MAX_FILES &&
            total <= MTL_ARCHIVE_MAX_TOTAL_SIZE)
            break;
        if (!have_oldest || unlinkat(dir_fd, oldest, 0) != 0)
            break;
    }
}

static bool mtl_archive_ensure(pl_gpu gpu, struct mtl_shader_cache *sc)
{
    if (!sc)
        return false;
    if (sc->archive)
        return true;
    if (sc->archive_disabled || sc->archive_attempted)
        return false;
    if (!pl_gpu_cache(gpu))
        return false;

    const char *dir = NULL;
    if (sc->archive_configured) {
        dir = sc->archive_dir;
    } else {
        const char *env = getenv("PL_METAL_ARCHIVE_DIR");
        if (env && env[0])
            dir = env;
    }
    if (!dir || !dir[0])
        return false;

    if (@available(macOS 11.0, *)) {
        struct pl_gpu_metal *p = PL_PRIV(gpu);
        @autoreleasepool {
            sc->archive_attempted = true;
            bool ok = false;
            int dir_fd = -1;
            int lock_fd = -1;
            NSString *dir_str = nil;
            NSString *path = nil;
            id<MTLBinaryArchive> archive = nil;

            dir_fd = mtl_archive_dir_open(dir, true);
            if (dir_fd < 0) {
                PL_DEBUG(gpu, "Metal: unsafe/unusable binary archive "
                         "directory '%s'", dir);
                goto cleanup;
            }

            id<MTLDevice> dev = mtl_device(gpu);
            uint64_t dev_id = 0;
            if (@available(macOS 10.13, *))
                dev_id = dev.registryID;
            const char *dev_name = dev.name ? dev.name.UTF8String : "";
            uint64_t name_hash = pl_str0_hash(dev_name);
            unsigned spvc_major, spvc_minor, spvc_patch;
            spvc_get_version(&spvc_major, &spvc_minor, &spvc_patch);
            unsigned msl_version = mtl_msl_version();
            unsigned lang_version = (unsigned) mtl_language_version();
            NSOperatingSystemVersion os =
                [[NSProcessInfo processInfo] operatingSystemVersion];
            NSString *os_string =
                [[NSProcessInfo processInfo] operatingSystemVersionString];
            uint64_t identity = 0;
            pl_hash_merge(&identity, MTL_ARCHIVE_FORMAT_VERSION);
            pl_hash_merge(&identity, MTL_SHADER_CACHE_KEY_VERSION);
            pl_hash_merge(&identity, sc->key_version);
            pl_hash_merge(&identity, msl_version);
            pl_hash_merge(&identity, lang_version);
            pl_hash_merge(&identity, spvc_major);
            pl_hash_merge(&identity, spvc_minor);
            pl_hash_merge(&identity, spvc_patch);
            pl_hash_merge(&identity, p->spirv->signature);
            pl_hash_merge(&identity, dev_id);
            pl_hash_merge(&identity, name_hash);
            pl_hash_merge(&identity, (uint64_t) os.majorVersion);
            pl_hash_merge(&identity, (uint64_t) os.minorVersion);
            pl_hash_merge(&identity, (uint64_t) os.patchVersion);
            pl_hash_merge(&identity,
                pl_str0_hash(os_string ? os_string.UTF8String : ""));
            pl_hash_merge(&identity, (uint64_t) PL_API_VER);

            NSString *filename = [NSString stringWithFormat:
                @"libplacebo-metal-v%llu-k%llx-msl%x-lang%x-spvc%u.%u.%u-"
                 "os%ld.%ld.%ld-%016llx.metallib",
                (unsigned long long) MTL_ARCHIVE_FORMAT_VERSION,
                (unsigned long long) sc->key_version,
                msl_version, lang_version,
                spvc_major, spvc_minor, spvc_patch,
                (long) os.majorVersion, (long) os.minorVersion,
                (long) os.patchVersion,
                (unsigned long long) identity];
            char name_buf[512];
            if (!mtl_ns_to_path(filename, name_buf, sizeof(name_buf))) {
                PL_DEBUG(gpu, "Metal: invalid archive filename");
                goto cleanup;
            }
            dir_str = [[NSString stringWithUTF8String:dir] retain];
            if (!dir_str)
                goto cleanup;
            path = [[dir_str stringByAppendingPathComponent:filename] retain];
            if (!path)
                goto cleanup;
            if (!mtl_archive_dir_matches(dir_fd, dir)) {
                PL_DEBUG(gpu, "Metal: archive directory changed");
                goto cleanup;
            }

            lock_fd = mtl_archive_lock(dir_fd);
            if (lock_fd < 0) {
                PL_DEBUG(gpu, "Metal: failed locking binary archive "
                         "directory");
                goto cleanup;
            }

            struct mtl_archive_file_stamp stamp = {0};
            bool exists = mtl_archive_stat(dir_fd, name_buf, &stamp);
            if (!exists) {
                struct stat raw;
                if (fstatat(dir_fd, name_buf, &raw,
                            AT_SYMLINK_NOFOLLOW) == 0)
                {
                    PL_DEBUG(gpu, "Metal: ignoring unreadable/unsafe "
                             "binary archive");
                    goto cleanup;
                }
            }
            NSError *err = nil;
            if (exists) {
                MTLBinaryArchiveDescriptor *ad =
                    [[MTLBinaryArchiveDescriptor alloc] init];
                ad.url = [NSURL fileURLWithPath:path];
                archive = [dev newBinaryArchiveWithDescriptor:ad error:&err];
                [ad release];
                if (archive) {
                    struct mtl_archive_file_stamp verify = {0};
                    if (!mtl_archive_stat(dir_fd, name_buf, &verify) ||
                        !mtl_archive_stamp_equal(&verify, &stamp) ||
                        !mtl_archive_dir_matches(dir_fd, dir))
                    {
                        PL_DEBUG(gpu, "Metal: binary archive changed "
                                 "during load");
                        [archive release];
                        archive = nil;
                        goto cleanup;
                    }
                    sc->stats.archive_loads++;
                } else if (mtl_archive_error_is_corrupt(err)) {
                    sc->stats.archive_errors++;
                    PL_DEBUG(gpu, "Metal: discarding corrupt/incompatible "
                             "binary archive: %s",
                             err.localizedDescription ?
                             err.localizedDescription.UTF8String : "?");
                    if (unlinkat(dir_fd, name_buf, 0) != 0) {
                        PL_DEBUG(gpu, "Metal: failed removing corrupt "
                                 "binary archive: %s", strerror(errno));
                        goto cleanup;
                    }
                    memset(&stamp, 0, sizeof(stamp));
                } else {
                    sc->stats.archive_errors++;
                    PL_DEBUG(gpu, "Metal: ignoring binary archive: %s",
                             err.localizedDescription ?
                             err.localizedDescription.UTF8String : "?");
                    goto cleanup;
                }
            }
            if (!archive) {
                MTLBinaryArchiveDescriptor *ad =
                    [[MTLBinaryArchiveDescriptor alloc] init];
                err = nil;
                archive = [dev newBinaryArchiveWithDescriptor:ad error:&err];
                [ad release];
                if (!archive) {
                    PL_DEBUG(gpu, "Metal: binary archive unavailable: %s",
                             err.localizedDescription ?
                             err.localizedDescription.UTF8String : "?");
                    goto cleanup;
                }
            }

            sc->archive_name = pl_str0dup0(NULL, name_buf);
            if (!sc->archive_name) {
                [archive release];
                archive = nil;
                goto cleanup;
            }
            sc->archive_dir_fd = dir_fd;
            dir_fd = -1;
            sc->archive_path = (__bridge void *) path;
            path = nil;
            sc->archive = (__bridge void *) archive;
            archive = nil;
            sc->archive_stamp = stamp;
            sc->archive_dirty = false;
            sc->archive_tainted = false;
            ok = true;

cleanup:
            if (lock_fd >= 0)
                mtl_archive_unlock(lock_fd);
            if (archive)
                [archive release];
            if (path)
                [path release];
            if (dir_str)
                [dir_str release];
            if (dir_fd >= 0)
                close(dir_fd);
            if (!ok) {
                sc->stats.archive_errors++;
                sc->archive_disabled = true;
            }
        }
        return sc->archive != NULL;
    }

    sc->archive_disabled = true;
    return false;
}

static void mtl_archive_add_render(pl_gpu gpu, struct mtl_shader_cache *sc,
                                   MTLRenderPipelineDescriptor *pd)
{
    if (!sc || !sc->archive || sc->archive_tainted)
        return;
    bool injected = sc->test_fail_next_add;
    if (injected)
        sc->test_fail_next_add = false;
    NSError *err = nil;
    BOOL ok = injected ? NO :
        [(__bridge id<MTLBinaryArchive>) sc->archive
            addRenderPipelineFunctionsWithDescriptor:pd error:&err];
    if (!ok) {
        PL_DEBUG(gpu, "Metal: failed adding render pipeline to binary "
                 "archive: %s", injected ? "injected failure" :
                 err.localizedDescription ?
                 err.localizedDescription.UTF8String : "?");
        sc->stats.archive_errors++;
        mtl_archive_taint(sc);
        return;
    }
    sc->stats.archive_adds++;
    sc->archive_dirty = true;
}

static void mtl_archive_add_compute(pl_gpu gpu, struct mtl_shader_cache *sc,
                                    MTLComputePipelineDescriptor *cd)
{
    if (!sc || !sc->archive || sc->archive_tainted)
        return;
    bool injected = sc->test_fail_next_add;
    if (injected)
        sc->test_fail_next_add = false;
    NSError *err = nil;
    BOOL ok = injected ? NO :
        [(__bridge id<MTLBinaryArchive>) sc->archive
            addComputePipelineFunctionsWithDescriptor:cd error:&err];
    if (!ok) {
        PL_DEBUG(gpu, "Metal: failed adding compute pipeline to binary "
                 "archive: %s", injected ? "injected failure" :
                 err.localizedDescription ?
                 err.localizedDescription.UTF8String : "?");
        sc->stats.archive_errors++;
        mtl_archive_taint(sc);
        return;
    }
    sc->stats.archive_adds++;
    sc->archive_dirty = true;
}

static void mtl_archive_serialize(pl_gpu gpu, struct mtl_shader_cache *sc)
{
    if (!sc || sc->archive_tainted)
        return;
    if (!sc->archive || !sc->archive_dirty || !sc->archive_path ||
        !sc->archive_name || sc->archive_dir_fd < 0)
        return;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (metal_is_failed(p))
        return;
    if (!pl_gpu_cache(gpu))
        return;

    @autoreleasepool {
        int dir_fd = sc->archive_dir_fd;
        NSString *path = (__bridge NSString *) sc->archive_path;
        NSString *dir = [path stringByDeletingLastPathComponent];
        char dir_buf[PATH_MAX];
        if (!mtl_ns_to_path(dir, dir_buf, sizeof(dir_buf)) ||
            !mtl_archive_dir_matches(dir_fd, dir_buf))
        {
            PL_DEBUG(gpu, "Metal: archive directory changed before save");
            sc->stats.archive_errors++;
            return;
        }
        int lock_fd = mtl_archive_lock(dir_fd);
        if (lock_fd < 0) {
            PL_DEBUG(gpu, "Metal: failed locking binary archive directory");
            sc->stats.archive_errors++;
            return;
        }

        struct mtl_archive_file_stamp current = {0};
        mtl_archive_stat(dir_fd, sc->archive_name, &current);
        if (!mtl_archive_stamp_equal(&current, &sc->archive_stamp)) {
            PL_DEBUG(gpu, "Metal: binary archive changed by another "
                     "instance; not overwriting it");
            sc->stats.archive_conflicts++;
            mtl_archive_unlock(lock_fd);
            return;
        }

        char tmp_name[512] = {0};
        int tmp_fd = -1;
        for (int attempt = 0; attempt < 8; attempt++) {
            int n = snprintf(tmp_name, sizeof(tmp_name), "%s.tmp.%d.%08x",
                             sc->archive_name, (int) getpid(),
                             (unsigned) arc4random());
            if (n < 0 || (size_t) n >= sizeof(tmp_name))
                break;
            int flags = O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NONBLOCK;
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            tmp_fd = openat(dir_fd, tmp_name, flags, 0600);
            if (tmp_fd >= 0 || errno != EEXIST)
                break;
        }
        if (tmp_fd < 0) {
            PL_DEBUG(gpu, "Metal: failed creating binary archive temp file");
            sc->stats.archive_errors++;
            mtl_archive_unlock(lock_fd);
            return;
        }
        struct stat st;
        if (fstat(tmp_fd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 0077) != 0 ||
            fchmod(tmp_fd, 0600) != 0 || fstat(tmp_fd, &st) != 0 ||
            (st.st_mode & 0777) != 0600)
        {
            PL_DEBUG(gpu, "Metal: unsafe binary archive temp file");
            sc->stats.archive_errors++;
            close(tmp_fd);
            (void) unlinkat(dir_fd, tmp_name, 0);
            mtl_archive_unlock(lock_fd);
            return;
        }
        close(tmp_fd);

        NSString *tmp_path = [[path stringByDeletingLastPathComponent]
            stringByAppendingPathComponent:
                [NSString stringWithUTF8String:tmp_name]];
        NSError *err = nil;
        BOOL ok = tmp_path &&
            [(__bridge id<MTLBinaryArchive>) sc->archive
                serializeToURL:[NSURL fileURLWithPath:tmp_path] error:&err];
        if (!ok) {
            PL_DEBUG(gpu, "Metal: failed saving binary archive: %s",
                     err.localizedDescription ?
                     err.localizedDescription.UTF8String : "?");
            sc->stats.archive_errors++;
            (void) unlinkat(dir_fd, tmp_name, 0);
            mtl_archive_unlock(lock_fd);
            return;
        }

        int vfd = openat(dir_fd, tmp_name,
                         O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (vfd < 0 || fstat(vfd, &st) != 0 || !S_ISREG(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 0077) != 0 ||
            st.st_size < 0 || st.st_size > (off_t) MTL_ARCHIVE_MAX_FILE_SIZE ||
            fchmod(vfd, 0600) != 0 || fstat(vfd, &st) != 0 ||
            (st.st_mode & 0777) != 0600)
        {
            PL_DEBUG(gpu, "Metal: rejected binary archive file "
                     "(permissions or size limit)");
            sc->stats.archive_errors++;
            if (vfd >= 0)
                close(vfd);
            (void) unlinkat(dir_fd, tmp_name, 0);
            mtl_archive_unlock(lock_fd);
            return;
        }
        close(vfd);

        if (renameat(dir_fd, tmp_name, dir_fd, sc->archive_name) != 0) {
            PL_DEBUG(gpu, "Metal: failed replacing binary archive file");
            sc->stats.archive_errors++;
            (void) unlinkat(dir_fd, tmp_name, 0);
            mtl_archive_unlock(lock_fd);
            return;
        }
        struct mtl_archive_file_stamp new_stamp = {0};
        if (!mtl_archive_stat(dir_fd, sc->archive_name, &new_stamp)) {
            PL_DEBUG(gpu, "Metal: failed validating saved binary archive");
            sc->stats.archive_errors++;
            mtl_archive_unlock(lock_fd);
            return;
        }
        sc->archive_stamp = new_stamp;
        sc->archive_dirty = false;
        sc->stats.archive_saves++;
        mtl_archive_prune_dir(dir_fd, sc->archive_name);
        mtl_archive_unlock(lock_fd);
    }
}

void mtl_pass_cache_destroy(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_shader_cache *sc = p->shader_cache;
    if (!sc)
        return;
    mtl_check_failed(p);
    if (!metal_is_failed(p))
        mtl_archive_serialize(gpu, sc);
    mtl_shader_cache_clear_entries(sc);
    mtl_archive_clear(sc, true);
    pl_free(sc->archive_dir);
    pl_free(sc->stages);
    pl_free(sc->pipelines);
    p->shader_cache = NULL;
    pl_free(sc);
}

static bool mtl_make_library(pl_gpu gpu, const char *msl, const char *entry,
                             struct mtl_shader_stage *st)
{
    @autoreleasepool {
        struct pl_gpu_metal *p = PL_PRIV(gpu);
        if (p->shader_cache)
            p->shader_cache->stats.library_compiles++;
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
                              const char *glsl, uint64_t key,
                              struct mtl_shader_stage *st)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_shader_cache *sc = p->shader_cache;
    unsigned msl_version = mtl_msl_version();
    pl_cache cache = pl_gpu_cache(gpu);
    pl_cache_obj obj = {0};
    const char *msl = NULL;
    const char *entry = "main0";
    char entry_name[64];
    bool from_cache = false;
    bool have_obj = false;
    bool ok = false;

    st->key = key;
    if (mtl_stage_cache_lookup(sc, key, st))
        return true;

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
            SPVC_COMPILER_OPTION_MSL_TEXTURE_BUFFER_NATIVE, SPVC_TRUE);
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
        // Use a unique entry point name per shader stage cache key. Otherwise
        // separate source-compiled MTLLibraries all export "main0", which can
        // confuse MTLBinaryArchive when it persists multiple pipelines.
        snprintf(entry_name, sizeof(entry_name), "mtl_%016"PRIx64, key);
        if (sc && sc->test_fail_next_rename) {
            sc->test_fail_next_rename = false;
            PL_ERR(gpu, "Metal: MSL entry point rename failed (injected)");
            goto cleanup;
        }
        res = spvc_compiler_rename_entry_point(st->sc_compiler, entry,
                                               entry_name, model);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: MSL entry point rename failed: %s",
                   spvc_context_get_last_error_string(st->sc_ctx));
            goto cleanup;
        }
        entry = entry_name;
        res = spvc_compiler_set_entry_point(st->sc_compiler, entry, model);
        if (res != SPVC_SUCCESS) {
            PL_ERR(gpu, "Metal: MSL set entry point failed: %s",
                   spvc_context_get_last_error_string(st->sc_ctx));
            goto cleanup;
        }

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
                rb.msl_texture = (unsigned) desc->binding;
                rb.msl_sampler = (unsigned) desc->binding;
                break;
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

    mtl_stage_cache_insert(sc, key, st);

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
    pl_free((void *) pass);
    (void) gpu;
}

pl_pass mtl_pass_create(pl_gpu gpu, const struct pl_pass_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_shader_cache *sc = mtl_shader_cache_get(gpu, true);
    mtl_check_failed(p);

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
            for (int i = 0; i < params->num_vertex_attribs; i++) {
                const struct pl_vertex_attrib *va =
                    &params->vertex_attribs[i];
                if (mtl_vertex_fmt(va->fmt) == MTLVertexFormatInvalid) {
                    PL_ERR(gpu, "Metal: unsupported vertex format '%s'",
                           va->fmt->name);
                    goto error;
                }
            }

            uint64_t vkey = mtl_stage_cache_key(gpu, sc,
                GLSL_SHADER_VERTEX, params, params->vertex_shader);
            uint64_t fkey = mtl_stage_cache_key(gpu, sc,
                GLSL_SHADER_FRAGMENT, params, params->glsl_shader);
            uint64_t pkey = mtl_pipeline_cache_key(p, params, vkey, fkey, 0);

            void *cached = NULL;
            if (mtl_pipeline_cache_lookup(sc, pkey, &cached, NULL, NULL)) {
                pm->render_pso = cached;
                ok = true;
            } else {
                if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_VERTEX, params,
                                       params->vertex_shader, vkey, &vert))
                    goto error;
                if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_FRAGMENT, params,
                                       params->glsl_shader, fkey, &frag))
                    goto error;

                MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
                for (int i = 0; i < params->num_vertex_attribs; i++) {
                    const struct pl_vertex_attrib *va =
                        &params->vertex_attribs[i];
                    vd.attributes[va->location].format = mtl_vertex_fmt(va->fmt);
                    vd.attributes[va->location].offset =
                        (NSUInteger) va->offset;
                    vd.attributes[va->location].bufferIndex =
                        METAL_VERTEX_BUF_SLOT;
                }
                vd.layouts[METAL_VERTEX_BUF_SLOT].stride =
                    (NSUInteger) params->vertex_stride;
                vd.layouts[METAL_VERTEX_BUF_SLOT].stepFunction =
                    MTLVertexStepFunctionPerVertex;

                MTLRenderPipelineDescriptor *pd =
                    [[MTLRenderPipelineDescriptor alloc] init];
                pd.vertexFunction =
                    (__bridge id<MTLFunction>) vert.function;
                pd.fragmentFunction =
                    (__bridge id<MTLFunction>) frag.function;
                pd.vertexDescriptor = vd;
                pd.colorAttachments[0].pixelFormat =
                    mtl_fmt(params->target_format);
                if (params->blend_params) {
                    const struct pl_blend_params *b = params->blend_params;
                    MTLRenderPipelineColorAttachmentDescriptor *ca =
                        pd.colorAttachments[0];
                    ca.blendingEnabled = YES;
                    ca.sourceRGBBlendFactor = mtl_blend_factor(b->src_rgb);
                    ca.destinationRGBBlendFactor = mtl_blend_factor(b->dst_rgb);
                    ca.sourceAlphaBlendFactor = mtl_blend_factor(b->src_alpha);
                    ca.destinationAlphaBlendFactor =
                        mtl_blend_factor(b->dst_alpha);
                    ca.rgbBlendOperation = MTLBlendOperationAdd;
                    ca.alphaBlendOperation = MTLBlendOperationAdd;
                }

                bool used_archive = false;
                bool archive_fallback = false;
                if (mtl_archive_ensure(gpu, sc) &&
                    sc && !sc->archive_tainted)
                {
                    pd.binaryArchives = [NSArray arrayWithObject:
                        (__bridge id<MTLBinaryArchive>) sc->archive];
                    used_archive = true;
                }

                NSError *err = nil;
                pl_clock_t t_pso = pl_clock_now();
                if (sc)
                    sc->stats.pipeline_compiles++;
                id<MTLRenderPipelineState> pso =
                    [dev newRenderPipelineStateWithDescriptor:pd error:&err];
                if (!pso && used_archive) {
                    PL_DEBUG(gpu, "Metal: render pipeline failed with binary "
                             "archive: %s", err.localizedDescription ?
                             err.localizedDescription.UTF8String : "?");
                    archive_fallback = true;
                    pd.binaryArchives = nil;
                    sc->stats.archive_errors++;
                    mtl_archive_taint(sc);
                    err = nil;
                    sc->stats.pipeline_compiles++;
                    pso = [dev newRenderPipelineStateWithDescriptor:pd
                                                              error:&err];
                }
                double pso_ms = mtl_ms_since(t_pso);
                if (!pso) {
                    PL_ERR(gpu, "Metal: newRenderPipelineState failed: %s",
                           err.localizedDescription ?
                           err.localizedDescription.UTF8String : "?");
                    [pd release];
                    [vd release];
                    goto error;
                }
                if (sc && !archive_fallback) {
                    pd.binaryArchives = nil;
                    mtl_archive_add_render(gpu, sc, pd);
                }
                [pd release];
                [vd release];

                pm->render_pso = (__bridge void *) pso; // +1 from new
                mtl_pipeline_cache_insert(sc, pkey, pm->render_pso, NULL, 0);
                // pso_ms is the shared raster pipeline cost, reported per stage.
                mtl_log_compile(gpu, "vertex", &vert, pso_ms);
                mtl_log_compile(gpu, "fragment", &frag, pso_ms);
                ok = true;
            }
        } else if (params->type == PL_PASS_COMPUTE) {
            uint64_t ckey = mtl_stage_cache_key(gpu, sc,
                GLSL_SHADER_COMPUTE, params, params->glsl_shader);
            uint64_t pkey = mtl_pipeline_cache_key(p, params, 0, 0, ckey);

            void *cached = NULL;
            if (mtl_pipeline_cache_lookup(sc, pkey, &cached,
                                          pm->compute_threads,
                                          &pm->max_threads_per_threadgroup))
            {
                pm->compute_pso = cached;
                ok = true;
            } else {
                if (!mtl_compile_stage(gpu, tmp, GLSL_SHADER_COMPUTE, params,
                                       params->glsl_shader, ckey, &comp))
                    goto error;

                MTLComputePipelineDescriptor *cd =
                    [[MTLComputePipelineDescriptor alloc] init];
                cd.computeFunction =
                    (__bridge id<MTLFunction>) comp.function;
                bool used_archive = false;
                bool archive_fallback = false;
                if (mtl_archive_ensure(gpu, sc) &&
                    sc && !sc->archive_tainted)
                {
                    cd.binaryArchives = [NSArray arrayWithObject:
                        (__bridge id<MTLBinaryArchive>) sc->archive];
                    used_archive = true;
                }

                NSError *err = nil;
                pl_clock_t t_pso = pl_clock_now();
                if (sc)
                    sc->stats.pipeline_compiles++;
                id<MTLComputePipelineState> pso =
                    [dev newComputePipelineStateWithDescriptor:cd
                                                       options:MTLPipelineOptionNone
                                                    reflection:NULL
                                                         error:&err];
                if (!pso && used_archive) {
                    PL_DEBUG(gpu, "Metal: compute pipeline failed with binary "
                             "archive: %s", err.localizedDescription ?
                             err.localizedDescription.UTF8String : "?");
                    archive_fallback = true;
                    cd.binaryArchives = nil;
                    sc->stats.archive_errors++;
                    mtl_archive_taint(sc);
                    err = nil;
                    sc->stats.pipeline_compiles++;
                    pso = [dev newComputePipelineStateWithDescriptor:cd
                                                             options:MTLPipelineOptionNone
                                                          reflection:NULL
                                                               error:&err];
                }
                double pso_ms = mtl_ms_since(t_pso);
                if (!pso) {
                    PL_ERR(gpu, "Metal: newComputePipelineState failed: %s",
                           err.localizedDescription ?
                           err.localizedDescription.UTF8String : "?");
                    [cd release];
                    goto error;
                }
                if (sc && !archive_fallback) {
                    cd.binaryArchives = nil;
                    mtl_archive_add_compute(gpu, sc, cd);
                }
                [cd release];

                pm->compute_pso = (__bridge void *) pso; // +1 from new
                for (int i = 0; i < 3; i++)
                    pm->compute_threads[i] =
                        comp.tg[i] ? (int) comp.tg[i] : 1;
                pm->max_threads_per_threadgroup =
                    pso.maxTotalThreadsPerThreadgroup;
                if (!mtl_validate_compute_threadgroup(gpu, pm))
                    goto error;
                mtl_pipeline_cache_insert(sc, pkey, pm->compute_pso,
                                          pm->compute_threads,
                                          pm->max_threads_per_threadgroup);
                mtl_log_compile(gpu, "compute", &comp, pso_ms);
                ok = true;
            }
        } else {
            PL_ERR(gpu, "Metal: invalid pass type %d", params->type);
            goto error;
        }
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
    case PL_DESC_BUF_TEXEL_STORAGE: {
        pl_buf buf = (pl_buf) db->object;
        struct pl_buf_metal *bp = PL_PRIV(buf);
        id<MTLTexture> tb = (__bridge id<MTLTexture>) bp->texel_tex;
        if (!tb)
            return false;
        [enc setVertexTexture:tb atIndex:slot];
        [enc setFragmentTexture:tb atIndex:slot];
        break;
    }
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
    case PL_DESC_BUF_TEXEL_STORAGE: {
        pl_buf buf = (pl_buf) db->object;
        struct pl_buf_metal *bp = PL_PRIV(buf);
        id<MTLTexture> tb = (__bridge id<MTLTexture>) bp->texel_tex;
        if (!tb)
            return false;
        [enc setTexture:tb atIndex:slot];
        break;
    }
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
        case PL_DESC_BUF_TEXEL_UNIFORM:
        case PL_DESC_BUF_TEXEL_STORAGE:
            metal_stamp_buf(p, (pl_buf) db->object);
            break;
        case PL_DESC_INVALID:
        case PL_DESC_TYPE_COUNT:
            break;
        }
    }
}

// Metal validates buffer arguments against the padded MSL struct size, which
// can exceed the tight GLSL push-constant size.
static size_t mtl_pad_push_constants(const void *data, size_t size,
                                     uint8_t *buf, size_t buf_size)
{
    size_t padded = PL_ALIGN2(size, 16);
    if (!size || padded > buf_size)
        return 0;
    memcpy(buf, data, size);
    memset(buf + size, 0, padded - size);
    return padded;
}

void mtl_pass_run(pl_gpu gpu, const struct pl_pass_run_params *params)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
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
                uint8_t pc[4096 + 16];
                size_t padded = mtl_pad_push_constants(
                    params->push_constants,
                    pass->params.push_constants_size,
                    pc, sizeof(pc));
                if (!padded) {
                    [enc endEncoding];
                    mtl_timer_op_cancel(gpu, &top);
                    pass_run_failed(gpu, "push constants too large");
                    return;
                }
                [enc setVertexBytes:pc
                             length:padded
                            atIndex:pm->push_constant_slot];
                [enc setFragmentBytes:pc
                               length:padded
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
            uint8_t pc[4096 + 16];
            size_t padded = mtl_pad_push_constants(
                params->push_constants,
                pass->params.push_constants_size,
                pc, sizeof(pc));
            if (!padded) {
                [enc endEncoding];
                mtl_timer_op_cancel(gpu, &top);
                pass_run_failed(gpu, "push constants too large");
                return;
            }
            [enc setBytes:pc
                   length:padded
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
