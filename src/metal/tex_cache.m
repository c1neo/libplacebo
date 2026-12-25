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

/* Metal GPU backend — LRU cache of imported pl_tex wrappers for external
 * MTLTextures (e.g. CoreVideo frame plane textures). Entries are individually
 * reference-counted so clients can keep using an acquired wrapper after it is
 * evicted, cleared, or the cache itself is destroyed.
 * MRC (no -fobjc-arc): pl_tex import owns its +1 retain on the MTLTexture, and
 * CVMetalTextureRefs are retained only while the entry has acquired clients.
 */

#import <Metal/Metal.h>
#import <CoreVideo/CoreVideo.h>

#include <assert.h>
#include <limits.h>

// Internal header (common.h defines PL_DEPRECATED_IN empty) before public
// <libplacebo/metal.h>.
#include "gpu.h"
#include <libplacebo/metal.h>

#define MTL_TEX_CACHE_DEFAULT_MAX 64
#define MTL_TEX_CACHE_MAGIC 0x4d544c43u // "MTLC"

struct mtl_cv_pin {
    void *cv_texture; // retained CVMetalTextureRef
    struct mtl_cv_pin *next;
};

struct mtl_tex_cache_entry {
    uint32_t magic;
    void *mtl_texture; // non-owning key; the imported pl_tex retains the texture
    pl_fmt format;
    int w, h;
    pl_tex tex;
    pl_gpu gpu;        // NULL once the gpu has been torn down
    pl_metal_tex_cache owner; // NULL once the owning cache is destroyed
    struct mtl_cv_pin *cv_pins; // retained CV refs while client_refs > 0
    int client_refs;   // acquired references returned to callers
    bool linked;       // currently in owner->entries (active LRU array)
    uint64_t last_use;
    struct mtl_tex_cache_entry *gpu_prev, *gpu_next;   // gpu-owned entry list
    struct mtl_tex_cache_entry *owner_prev, *owner_next; // cache-owned all-entries list
};

struct pl_metal_tex_cache_t {
    pl_gpu gpu;        // NULL once the gpu has been torn down
    int max_entries;
    int num_entries;
    uint64_t tick;
    struct mtl_tex_cache_entry **entries;
    struct mtl_tex_cache_entry *all_entries; // includes detached pinned entries
    struct pl_metal_tex_cache_t *prev, *next; // gpu-owned cache list
};

static void cv_pins_release(struct mtl_tex_cache_entry *e)
{
    while (e->cv_pins) {
        struct mtl_cv_pin *pin = e->cv_pins;
        e->cv_pins = pin->next;
        CFRelease((CVMetalTextureRef) pin->cv_texture);
        pl_free(pin);
    }
}

// Retain a distinct CVMetalTextureRef for the current client lifetime. Multiple
// acquired clients with the same ref share one retain; distinct refs are all
// kept until the last acquired client releases.
static bool cv_pin_add(struct mtl_tex_cache_entry *e, void *cv_texture)
{
    if (!cv_texture)
        return true;
    for (struct mtl_cv_pin *pin = e->cv_pins; pin; pin = pin->next) {
        if (pin->cv_texture == cv_texture)
            return true;
    }
    struct mtl_cv_pin *pin = pl_calloc_ptr(NULL, 1, pin);
    if (!pin)
        return false;
    CFRetain((CVMetalTextureRef) cv_texture);
    pin->cv_texture = cv_texture;
    pin->next = e->cv_pins;
    e->cv_pins = pin;
    return true;
}

static void entry_unlink_gpu(struct mtl_tex_cache_entry *e)
{
    if (!e->gpu) {
        e->gpu_prev = e->gpu_next = NULL;
        return;
    }
    struct pl_gpu_metal *p = PL_PRIV(e->gpu);
    if (e->gpu_prev)
        e->gpu_prev->gpu_next = e->gpu_next;
    else
        p->tex_cache_entries = e->gpu_next;
    if (e->gpu_next)
        e->gpu_next->gpu_prev = e->gpu_prev;
    e->gpu_prev = e->gpu_next = NULL;
}

static void entry_unlink_owner(struct mtl_tex_cache_entry *e)
{
    pl_metal_tex_cache cache = e->owner;
    if (!cache) {
        e->owner_prev = e->owner_next = NULL;
        return;
    }
    if (e->owner_prev)
        e->owner_prev->owner_next = e->owner_next;
    else
        cache->all_entries = e->owner_next;
    if (e->owner_next)
        e->owner_next->owner_prev = e->owner_prev;
    e->owner_prev = e->owner_next = NULL;
}

static void entry_link_owner(struct mtl_tex_cache_entry *e)
{
    pl_metal_tex_cache cache = e->owner;
    e->owner_prev = NULL;
    e->owner_next = cache->all_entries;
    if (e->owner_next)
        e->owner_next->owner_prev = e;
    cache->all_entries = e;
}

static void entry_free(struct mtl_tex_cache_entry *e)
{
    assert(e->magic == MTL_TEX_CACHE_MAGIC);
    entry_unlink_gpu(e);
    entry_unlink_owner(e);
    cv_pins_release(e);
    if (e->tex) {
        pl_tex tex = e->tex;
        struct pl_tex_metal *tp = PL_PRIV(tex);
        tp->cache_entry = NULL;
        e->tex = NULL;
        mtl_tex_free_raw(tex);
    }
    e->magic = 0;
    pl_free(e);
}

// Destroy the entry only when neither the cache (linked) nor any client owns it.
static void entry_maybe_free(struct mtl_tex_cache_entry *e)
{
    if (!e->linked && e->client_refs == 0)
        entry_free(e);
}

// Remove an entry from the active cache array, keeping cache ownership (owner
// list) until the entry is actually freed or the cache is destroyed.
static struct mtl_tex_cache_entry *cache_detach_at(pl_metal_tex_cache cache,
                                                   int idx)
{
    struct mtl_tex_cache_entry *e = cache->entries[idx];
    cache->entries[idx] = cache->entries[--cache->num_entries];
    assert(e->linked);
    e->linked = false;
    return e;
}

static void entry_register_gpu(struct mtl_tex_cache_entry *e)
{
    struct pl_gpu_metal *p = PL_PRIV(e->gpu);
    e->gpu_prev = NULL;
    e->gpu_next = p->tex_cache_entries;
    if (e->gpu_next)
        e->gpu_next->gpu_prev = e;
    p->tex_cache_entries = e;
}

static void cache_register_gpu(pl_metal_tex_cache cache)
{
    struct pl_gpu_metal *p = PL_PRIV(cache->gpu);
    cache->prev = NULL;
    cache->next = p->tex_caches;
    if (cache->next)
        cache->next->prev = cache;
    p->tex_caches = cache;
}

static void cache_unregister_gpu(pl_metal_tex_cache cache)
{
    if (!cache->gpu)
        return;
    struct pl_gpu_metal *p = PL_PRIV(cache->gpu);
    if (cache->prev)
        cache->prev->next = cache->next;
    else
        p->tex_caches = cache->next;
    if (cache->next)
        cache->next->prev = cache->prev;
    cache->prev = cache->next = NULL;
}

static bool format_belongs_to_gpu(pl_gpu gpu, pl_fmt format)
{
    if (!format)
        return false;
    for (int i = 0; i < gpu->num_formats; i++) {
        if (gpu->formats[i] == format)
            return true;
    }
    return false;
}

// Prefer evicting an entry with no acquired references. Fall back to the LRU
// entry when every entry is pinned (detaching a pinned entry is safe).
static int cache_select_victim(pl_metal_tex_cache cache)
{
    int best_unpinned = -1, best_any = -1;
    for (int i = 0; i < cache->num_entries; i++) {
        struct mtl_tex_cache_entry *e = cache->entries[i];
        if (best_any < 0 ||
            e->last_use < cache->entries[best_any]->last_use)
            best_any = i;
        if (e->client_refs == 0 &&
            (best_unpinned < 0 ||
             e->last_use < cache->entries[best_unpinned]->last_use))
            best_unpinned = i;
    }
    return best_unpinned >= 0 ? best_unpinned : best_any;
}

pl_metal_tex_cache pl_metal_tex_cache_create(pl_metal metal,
    const struct pl_metal_tex_cache_params *params)
{
    if (!metal || !metal->gpu)
        return NULL;

    int max_entries = params ? params->max_entries : 0;
    if (max_entries <= 0)
        max_entries = MTL_TEX_CACHE_DEFAULT_MAX;

    pl_metal_tex_cache cache = pl_calloc_ptr(NULL, 1, cache);
    if (!cache)
        return NULL;
    cache->entries = pl_calloc(cache, max_entries, sizeof(*cache->entries));
    if (!cache->entries) {
        pl_free(cache);
        return NULL;
    }
    cache->gpu = metal->gpu;
    cache->max_entries = max_entries;
    cache_register_gpu(cache);
    return cache;
}

void pl_metal_tex_cache_destroy(pl_metal_tex_cache *pcache)
{
    if (!pcache || !*pcache)
        return;
    pl_metal_tex_cache cache = *pcache;
    cache_unregister_gpu(cache);

    for (int i = 0; i < cache->num_entries; i++)
        cache->entries[i]->linked = false;
    cache->num_entries = 0;

    struct mtl_tex_cache_entry *e = cache->all_entries;
    cache->all_entries = NULL;
    while (e) {
        struct mtl_tex_cache_entry *next = e->owner_next;
        e->owner = NULL;
        e->owner_prev = e->owner_next = NULL;
        entry_maybe_free(e);
        e = next;
    }

    pl_free(cache);
    *pcache = NULL;
}

void pl_metal_tex_cache_clear(pl_metal_tex_cache cache)
{
    if (!cache)
        return;
    while (cache->num_entries > 0) {
        struct mtl_tex_cache_entry *e =
            cache_detach_at(cache, cache->num_entries - 1);
        entry_maybe_free(e);
    }
}

static pl_tex tex_cache_get(pl_metal_tex_cache cache, void *mtl_texture,
                            void *cv_texture, pl_fmt format, int w, int h)
{
    if (!cache || !cache->gpu)
        return NULL;

    pl_gpu gpu = cache->gpu;
    id<MTLTexture> mtex = (__bridge id<MTLTexture>) mtl_texture;
    if (!mtex || w <= 0 || h <= 0) {
        PL_ERR(gpu, "pl_metal_tex_cache_get: invalid texture parameters");
        return NULL;
    }
    if (!format_belongs_to_gpu(gpu, format)) {
        PL_ERR(gpu, "pl_metal_tex_cache_get: format does not belong to this gpu");
        return NULL;
    }
    if (mtex.device != mtl_device(gpu)) {
        PL_ERR(gpu, "pl_metal_tex_cache_get: MTLTexture belongs to a "
               "different Metal device");
        return NULL;
    }
    if (mtex.textureType != MTLTextureType2D ||
        mtex.mipmapLevelCount != 1 ||
        mtex.sampleCount != 1 ||
        mtex.arrayLength != 1 ||
        mtex.depth != 1)
    {
        PL_ERR(gpu, "pl_metal_tex_cache_get: only single-mip, non-multisampled "
               "2D MTLTextures are supported");
        return NULL;
    }
    if (mtex.width != (NSUInteger) w || mtex.height != (NSUInteger) h) {
        PL_ERR(gpu, "pl_metal_tex_cache_get: requested %dx%d does not match "
               "MTLTexture %lux%lu", w, h,
               (unsigned long) mtex.width, (unsigned long) mtex.height);
        return NULL;
    }
    if (mtex.pixelFormat != mtl_fmt(format)) {
        PL_ERR(gpu, "pl_metal_tex_cache_get: format '%s' does not match "
               "MTLTexture pixel format %lu", format->name,
               (unsigned long) mtex.pixelFormat);
        return NULL;
    }

    for (int i = 0; i < cache->num_entries; i++) {
        struct mtl_tex_cache_entry *e = cache->entries[i];
        if (e->mtl_texture == mtl_texture && e->format == format &&
            e->w == w && e->h == h)
        {
            if (e->client_refs == INT_MAX) {
                PL_ERR(gpu, "pl_metal_tex_cache_get: reference count overflow");
                return NULL;
            }
            if (cv_texture && !cv_pin_add(e, cv_texture)) {
                PL_ERR(gpu, "pl_metal_tex_cache_get: failed retaining "
                       "CVMetalTextureRef");
                return NULL;
            }
            e->last_use = ++cache->tick;
            e->client_refs++;
            return e->tex;
        }
    }

    pl_tex tex = mtl_tex_wrap_external(gpu, mtl_texture, format, PL_DEBUG_TAG);
    if (!tex)
        return NULL;

    struct mtl_tex_cache_entry *e = pl_calloc_ptr(NULL, 1, e);
    if (!e) {
        mtl_tex_free_raw(tex);
        return NULL;
    }
    *e = (struct mtl_tex_cache_entry) {
        .magic = MTL_TEX_CACHE_MAGIC,
        .mtl_texture = mtl_texture,
        .format = format,
        .w = w,
        .h = h,
        .tex = tex,
        .gpu = gpu,
        .owner = cache,
        .client_refs = 1,
        .last_use = ++cache->tick,
    };
    if (cv_texture && !cv_pin_add(e, cv_texture)) {
        e->magic = 0;
        pl_free(e);
        mtl_tex_free_raw(tex);
        return NULL;
    }
    ((struct pl_tex_metal *) PL_PRIV(tex))->cache_entry = e;
    entry_register_gpu(e);
    entry_link_owner(e);

    if (cache->num_entries == cache->max_entries) {
        int victim = cache_select_victim(cache);
        struct mtl_tex_cache_entry *evicted =
            cache_detach_at(cache, victim);
        entry_maybe_free(evicted);
    }
    e->linked = true;
    cache->entries[cache->num_entries++] = e;
    return tex;
}

pl_tex pl_metal_tex_cache_get(pl_metal_tex_cache cache, void *mtl_texture,
                              pl_fmt format, int w, int h)
{
    return tex_cache_get(cache, mtl_texture, NULL, format, w, h);
}

pl_tex pl_metal_tex_cache_get_corevideo(pl_metal_tex_cache cache,
    void *cv_metal_texture, pl_fmt format, int w, int h)
{
    if (!cache || !cache->gpu)
        return NULL;
    CVMetalTextureRef cvtex = (CVMetalTextureRef) cv_metal_texture;
    if (!cvtex) {
        PL_ERR(cache->gpu, "pl_metal_tex_cache_get_corevideo: NULL texture");
        return NULL;
    }
    id<MTLTexture> mtex = CVMetalTextureGetTexture(cvtex);
    if (!mtex) {
        PL_ERR(cache->gpu, "pl_metal_tex_cache_get_corevideo: "
               "CVMetalTextureGetTexture failed");
        return NULL;
    }
    return tex_cache_get(cache, (__bridge void *) mtex, cv_metal_texture,
                         format, w, h);
}

// Called from mtl_tex_destroy() when the user destroys a cache-owned wrapper.
void mtl_tex_cache_destroy_tex(pl_tex tex)
{
    struct pl_tex_metal *tp = PL_PRIV(tex);
    struct mtl_tex_cache_entry *e = tp->cache_entry;
    if (!e || e->magic != MTL_TEX_CACHE_MAGIC || e->tex != tex) {
        if (e && e->gpu)
            PL_ERR(e->gpu, "pl_tex_destroy: invalid cached texture");
        tp->cache_entry = NULL;
        mtl_tex_free_raw(tex);
        return;
    }

    if (e->linked && e->owner) {
        pl_metal_tex_cache cache = e->owner;
        for (int i = 0; i < cache->num_entries; i++) {
            if (cache->entries[i] == e) {
                cache_detach_at(cache, i);
                break;
            }
        }
    }
    if (e->client_refs > 0)
        e->client_refs--;
    if (e->client_refs == 0)
        cv_pins_release(e);
    entry_maybe_free(e);
}

void pl_metal_tex_cache_release(pl_metal_tex_cache cache, pl_tex tex)
{
    if (!tex)
        return;

    // Read only the public pl_tex layout first so foreign backends can never
    // reach the Metal-private struct through PL_PRIV().
    if (tex->params.import_handle != PL_HANDLE_MTL_TEX)
        return;

    struct pl_tex_metal *tp = PL_PRIV(tex);
    struct mtl_tex_cache_entry *e = tp->cache_entry;
    if (!e)
        return; // foreign or non-cache Metal wrapper
    if (e->magic != MTL_TEX_CACHE_MAGIC || e->tex != tex) {
        if (e->gpu)
            PL_ERR(e->gpu, "pl_metal_tex_cache_release: invalid wrapper");
        return;
    }
    if (e->owner != cache) {
        if (e->gpu) {
            PL_ERR(e->gpu, "pl_metal_tex_cache_release: wrapper does not "
                   "belong to this cache");
        }
        return;
    }
    if (e->client_refs <= 0) {
        if (e->gpu) {
            PL_ERR(e->gpu, "pl_metal_tex_cache_release: wrapper has no "
                   "acquired reference");
        }
        return;
    }
    e->client_refs--;
    if (e->client_refs == 0)
        cv_pins_release(e);
    entry_maybe_free(e);
}

// Called from mtl_gpu_destroy(): invalidate caches and release unpinned
// wrappers. Pinned wrappers stay alive until release, then free without
// touching the gpu.
void mtl_tex_caches_gpu_destroy(struct pl_gpu_metal *p)
{
    pl_metal_tex_cache cache = p->tex_caches;
    p->tex_caches = NULL;
    while (cache) {
        pl_metal_tex_cache next = cache->next;
        cache->prev = cache->next = NULL;
        cache->gpu = NULL;
        for (int i = 0; i < cache->num_entries; i++)
            cache->entries[i]->linked = false;
        cache->num_entries = 0;
        cache = next;
    }

    struct mtl_tex_cache_entry *e = p->tex_cache_entries;
    p->tex_cache_entries = NULL;
    while (e) {
        struct mtl_tex_cache_entry *next = e->gpu_next;
        e->gpu_prev = e->gpu_next = NULL;
        e->gpu = NULL;
        if (e->client_refs == 0)
            entry_free(e);
        e = next;
    }
}
