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

/* Metal GPU backend — textures + buffers.
 * Synchronization is generation based: work is batched into a single pending
 * command buffer and each resource records the generation of its last GPU
 * touch. CPU access waits on the shared event before touching a resource.
 * MRC (no -fobjc-arc): objects are explicitly retained/released.
 */

#import <Metal/Metal.h>

#include <IOSurface/IOSurfaceRef.h>
#include <time.h>

#include "gpu.h"
#include "../shaders.h"

static MTLRegion mtl_region(pl_rect3d rc, int dims)
{
    MTLRegion region;
    region.origin = MTLOriginMake((NSUInteger) rc.x0,
                                  dims >= 2 ? (NSUInteger) rc.y0 : 0,
                                  dims >= 3 ? (NSUInteger) rc.z0 : 0);
    region.size = MTLSizeMake((NSUInteger) pl_rect_w(rc),
                              dims >= 2 ? (NSUInteger) pl_rect_h(rc) : 1,
                              dims >= 3 ? (NSUInteger) pl_rect_d(rc) : 1);
    return region;
}

void mtl_tex_link(struct pl_gpu_metal *p, struct pl_tex_metal *tp)
{
    tp->prev = NULL;
    tp->next = p->texs_head;
    if (p->texs_head)
        p->texs_head->prev = tp;
    p->texs_head = tp;
    tp->owner = p;
    tp->linked = true;
}

void mtl_tex_unlink(struct pl_gpu_metal *p, struct pl_tex_metal *tp)
{
    if (!tp->linked)
        return;
    if (tp->prev)
        tp->prev->next = tp->next;
    else
        p->texs_head = tp->next;
    if (tp->next)
        tp->next->prev = tp->prev;
    tp->prev = tp->next = NULL;
    tp->owner = NULL;
    tp->linked = false;
}

void mtl_buf_link(struct pl_gpu_metal *p, struct pl_buf_metal *bp)
{
    bp->prev = NULL;
    bp->next = p->bufs_head;
    if (p->bufs_head)
        p->bufs_head->prev = bp;
    p->bufs_head = bp;
    bp->owner = p;
    bp->linked = true;
}

void mtl_buf_unlink(struct pl_gpu_metal *p, struct pl_buf_metal *bp)
{
    if (!bp->linked)
        return;
    if (bp->prev)
        bp->prev->next = bp->next;
    else
        p->bufs_head = bp->next;
    if (bp->next)
        bp->next->prev = bp->prev;
    bp->prev = bp->next = NULL;
    bp->owner = NULL;
    bp->linked = false;
}

static uint64_t mtl_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static enum mtl_wait_result wait_resource_ex(pl_gpu gpu, uint64_t *last_gen,
                                            uint64_t *committed_gen,
                                            uint64_t timeout)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    uint64_t start = timeout == UINT64_MAX ? 0 : mtl_now_ns();
    for (;;) {
        uint64_t gen = *last_gen;
        if (!gen)
            return MTL_WAIT_DONE;
        if (gen == MTL_FAILED_GEN)
            return MTL_WAIT_FAILED;
        uint64_t remaining = timeout;
        if (timeout != UINT64_MAX) {
            uint64_t elapsed = mtl_now_ns() - start;
            remaining = elapsed >= timeout ? 0 : timeout - elapsed;
        }
        enum mtl_wait_result r = metal_wait_gen_ex(p, gen, remaining);
        // Waiting may process an older command-buffer error and restore this
        // resource from a discarded pending generation to an older committed
        // generation. Re-evaluate the restored stamp with remaining timeout
        // instead of clobbering it.
        if (*last_gen != gen)
            continue;
        if (r == MTL_WAIT_DONE) {
            *last_gen = 0;
            *committed_gen = 0;
        } else if (r == MTL_WAIT_FAILED) {
            *last_gen = MTL_FAILED_GEN;
            *committed_gen = MTL_FAILED_GEN;
        }
        return r;
    }
}

static bool wait_resource(pl_gpu gpu, uint64_t *last_gen,
                          uint64_t *committed_gen)
{
    return wait_resource_ex(gpu, last_gen, committed_gen,
                            UINT64_MAX) == MTL_WAIT_DONE;
}

// Conservative non-blocking check for the zero-copy/idle fast paths. Failed,
// discarded, uncommitted, or completion-state-pending generations are treated
// as requiring the slow synchronization path.
bool metal_resource_busy(struct pl_gpu_metal *p, uint64_t last_gen)
{
    if (!last_gen)
        return false;
    if (last_gen == MTL_FAILED_GEN || metal_gen_failed(p, last_gen))
        return true;
    if (last_gen == p->current_gen || last_gen > p->last_committed_gen)
        return true;
    if (metal_gen_tracked(p, last_gen))
        return true;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    return !ev || ev.signaledValue < last_gen;
}

// ------------------------------------------------------ upload staging pool
//
// CPU uploads are copied synchronously into shared MTLBuffers and then blitted
// into the texture on the GPU. Staging buffers are retained by the pool and
// reused once their last GPU generation has completed (checked via the shared
// event, never by waiting on the CPU), so no per-upload completion callback is
// needed. Completed non-current buffers are trimmed by mtl_stage_pool_trim()
// to keep live count <= MTL_STAGE_POOL_MAX and live bytes <=
// MTL_STAGE_RETAINED_BUDGET (min(MTL_STAGE_POOL_BUDGET,
// MTL_STAGE_POOL_MAX * MTL_STAGE_KEEP_SMALL)). The idle finish path also drops
// oversized completed buffers so only small fast-path slots stay warm.
// Current-generation and in-flight buffers are never touched.

static bool stage_entry_done(struct pl_gpu_metal *p,
                             const struct mtl_stage_buf *sb)
{
    if (!sb->last_gen)
        return true;
    if (sb->last_gen == p->current_gen)
        return false;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    return ev && ev.signaledValue >= sb->last_gen;
}

static bool stage_entry_completed_noncurrent(struct pl_gpu_metal *p,
                                             const struct mtl_stage_buf *sb)
{
    return sb->buf && sb->last_gen != p->current_gen &&
           stage_entry_done(p, sb);
}

static void mtl_stage_buf_release(struct pl_gpu_metal *p,
                                  struct mtl_stage_buf *sb)
{
    if (!sb->buf)
        return;
    [(__bridge id<MTLBuffer>) sb->buf release];
    if (sb->last_gen != p->current_gen && p->stage_noncurrent_count)
        p->stage_noncurrent_count--;
    if (p->stage_live_count)
        p->stage_live_count--;
    if (p->stage_live_bytes >= sb->capacity)
        p->stage_live_bytes -= sb->capacity;
    else
        p->stage_live_bytes = 0;
    *sb = (struct mtl_stage_buf) {0};
}

static void mtl_stage_buf_mark_current(struct pl_gpu_metal *p,
                                       struct mtl_stage_buf *sb)
{
    if (sb->last_gen != p->current_gen && p->stage_noncurrent_count)
        p->stage_noncurrent_count--;
    sb->last_gen = p->current_gen;
}

static int mtl_stage_capacity_cmp_desc(const void *a, const void *b)
{
    const struct mtl_stage_buf *sa = *(const struct mtl_stage_buf * const *) a;
    const struct mtl_stage_buf *sb = *(const struct mtl_stage_buf * const *) b;
    if (sa->capacity < sb->capacity)
        return 1;
    if (sa->capacity > sb->capacity)
        return -1;
    return 0;
}

static void mtl_stage_pool_compact(struct pl_gpu_metal *p)
{
    size_t dst = 0;
    for (size_t i = 0; i < p->num_stage_bufs; i++) {
        if (!p->stage_bufs[i].buf)
            continue;
        if (dst != i)
            p->stage_bufs[dst] = p->stage_bufs[i];
        dst++;
    }
    p->num_stage_bufs = dst;
    p->stage_live_count = dst;
    p->stage_noop_valid = false;
    if (dst == 0) {
        pl_free(p->stage_bufs);
        p->stage_bufs = NULL;
        p->cap_stage_bufs = 0;
        return;
    }
    size_t keep_cap = PL_MAX(dst, (size_t) 4);
    if (keep_cap < p->cap_stage_bufs) {
        p->stage_bufs = pl_realloc(NULL, p->stage_bufs,
                                   keep_cap * sizeof(*p->stage_bufs));
        p->cap_stage_bufs = keep_cap;
    }
}

void mtl_stage_pool_destroy(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_stage_bufs; i++) {
        if (p->stage_bufs[i].buf)
            [(__bridge id<MTLBuffer>) p->stage_bufs[i].buf release];
    }
    pl_free(p->stage_bufs);
    p->stage_bufs = NULL;
    p->num_stage_bufs = p->cap_stage_bufs = 0;
    p->stage_live_count = p->stage_live_bytes = 0;
    p->stage_noncurrent_count = 0;
    p->stage_noop_valid = false;
}

void mtl_stage_pool_generation_advanced(struct pl_gpu_metal *p)
{
    // Every entry that was current becomes non-current at generation advance.
    p->stage_noncurrent_count = p->stage_live_count;
    p->stage_noop_valid = false;
}

void mtl_stage_pool_trim(struct pl_gpu_metal *p, bool idle)
{
    size_t byte_cap = MTL_STAGE_RETAINED_BUDGET;
    if (p->stage_noncurrent_count == 0)
        return;
    if (!idle && p->stage_live_count <= MTL_STAGE_POOL_MAX &&
        p->stage_live_bytes <= byte_cap)
    {
        return;
    }

    uint64_t signal = 0;
    if (!idle) {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
        signal = ev ? ev.signaledValue : 0;
        // Repeated burst uploads with no eligible completed entries can skip
        // scanning until the event, generation or non-current set changes.
        if (p->stage_noop_valid && p->stage_noop_gen == p->current_gen &&
            p->stage_noop_signal == signal &&
            p->stage_noop_noncurrent == p->stage_noncurrent_count)
        {
            return;
        }
    }

    bool released = false;
    bool need_caps = p->stage_live_count > MTL_STAGE_POOL_MAX ||
                     p->stage_live_bytes > byte_cap;
    struct mtl_stage_buf **cand = NULL;
    size_t ncand = 0, cand_cap = 0;

    // Single pass: collect completed non-current candidates and release idle
    // oversized buffers right away. Completion state can change asynchronously
    // while this loop runs, so only entries observed eligible here are used.
    for (size_t i = 0; i < p->num_stage_bufs; i++) {
        struct mtl_stage_buf *sb = &p->stage_bufs[i];
        if (!stage_entry_completed_noncurrent(p, sb))
            continue;
        if (idle && sb->capacity > MTL_STAGE_KEEP_SMALL) {
            mtl_stage_buf_release(p, sb);
            released = true;
            continue;
        }
        if (!need_caps)
            continue;
        if (ncand == cand_cap) {
            cand_cap = cand_cap ? cand_cap * 2 : 8;
            cand = pl_realloc(NULL, cand, cand_cap * sizeof(*cand));
        }
        cand[ncand++] = sb;
    }

    if (need_caps && ncand > 0 &&
        (p->stage_live_count > MTL_STAGE_POOL_MAX ||
         p->stage_live_bytes > byte_cap))
    {
        // Release largest candidates first until both caps are met (or only
        // current/in-flight slots remain).
        qsort(cand, ncand, sizeof(*cand), mtl_stage_capacity_cmp_desc);
        for (size_t i = 0; i < ncand; i++) {
            if (p->stage_live_count <= MTL_STAGE_POOL_MAX &&
                p->stage_live_bytes <= byte_cap)
            {
                break;
            }
            mtl_stage_buf_release(p, cand[i]);
            released = true;
        }
    }
    pl_free(cand);

    if (!idle && !released && ncand == 0) {
        p->stage_noop_valid = true;
        p->stage_noop_gen = p->current_gen;
        p->stage_noop_signal = signal;
        p->stage_noop_noncurrent = p->stage_noncurrent_count;
    }

    if (released)
        mtl_stage_pool_compact(p);
}

// Reserve `size` bytes in a staging buffer usable by the current pending
// command buffer. Returns the buffer (borrowed from the pool) and its offset.
static id<MTLBuffer> stage_buf_alloc(pl_gpu gpu, size_t size, size_t *offset)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    size_t aligned = PL_ALIGN2(PL_MAX(size, (size_t) 1), MTL_STAGE_ALIGNMENT);
    mtl_stage_pool_trim(p, false);

    // Append to a buffer already in use by the current pending command buffer.
    for (size_t i = 0; i < p->num_stage_bufs; i++) {
        struct mtl_stage_buf *sb = &p->stage_bufs[i];
        if (!sb->buf || sb->last_gen != p->current_gen)
            continue;
        size_t off = PL_ALIGN2(sb->used, MTL_STAGE_ALIGNMENT);
        if (off <= sb->capacity && aligned <= sb->capacity - off) {
            sb->used = off + aligned;
            *offset = off;
            return (__bridge id<MTLBuffer>) sb->buf;
        }
    }

    // Reuse a completed buffer with enough capacity (prefer the smallest
    // match so small uploads don't pin a huge buffer).
    struct mtl_stage_buf *best = NULL;
    struct mtl_stage_buf *reclaim = NULL;
    for (size_t i = 0; i < p->num_stage_bufs; i++) {
        struct mtl_stage_buf *sb = &p->stage_bufs[i];
        if (!sb->buf)
            continue;
        if (!stage_entry_done(p, sb)) {
            if (!reclaim && sb->last_gen != p->current_gen)
                reclaim = sb;
            continue;
        }
        if (sb->capacity >= aligned) {
            if (!best || sb->capacity < best->capacity)
                best = sb;
        } else if (!reclaim) {
            reclaim = sb; // completed but too small: replace/grow
        }
    }
    if (best) {
        best->used = aligned;
        mtl_stage_buf_mark_current(p, best);
        *offset = 0;
        return (__bridge id<MTLBuffer>) best->buf;
    }

    // Pick an empty slot, or recycle an older generation's buffer. A buffer
    // still referenced by an in-flight command buffer may be released here:
    // Metal retains resources used by encoded/blitted command buffers.
    if (!reclaim) {
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            if (!p->stage_bufs[i].buf) {
                reclaim = &p->stage_bufs[i];
                break;
            }
        }
    }
    if (!reclaim && p->num_stage_bufs >= MTL_STAGE_POOL_MAX) {
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            if (p->stage_bufs[i].buf &&
                p->stage_bufs[i].last_gen != p->current_gen)
            {
                reclaim = &p->stage_bufs[i];
                break;
            }
        }
    }
    if (!reclaim) {
        if (p->num_stage_bufs == p->cap_stage_bufs) {
            size_t newcap = p->cap_stage_bufs ? p->cap_stage_bufs * 2 : 4;
            p->stage_bufs = pl_realloc(NULL, p->stage_bufs,
                                       newcap * sizeof(*p->stage_bufs));
            p->cap_stage_bufs = newcap;
        }
        reclaim = &p->stage_bufs[p->num_stage_bufs++];
        *reclaim = (struct mtl_stage_buf) {0};
    }

    // Overprovision by up to min(aligned, MTL_STAGE_HEADROOM): small buffers
    // get 2x capacity for appending subsequent planes/rows in the same batch,
    // while large uploads add at most 1 MiB of headroom (or the aligned size
    // if smaller). Enforce MTL_STAGE_MIN_CAPACITY as the floor.
    size_t slack = PL_MIN(aligned, (size_t) MTL_STAGE_HEADROOM);
    size_t newcap = aligned > SIZE_MAX - slack ? aligned : aligned + slack;
    newcap = PL_MAX(newcap, (size_t) MTL_STAGE_MIN_CAPACITY);
    id<MTLBuffer> buf = [mtl_device(gpu)
        newBufferWithLength:newcap
                    options:MTLResourceStorageModeShared];
    if (!buf) {
        PL_ERR(gpu, "Metal: failed allocating %zu-byte upload staging buffer",
               newcap);
        return nil;
    }
    if (reclaim->buf)
        mtl_stage_buf_release(p, reclaim);
    reclaim->buf = (__bridge void *) buf; // +1 from newBuffer
    reclaim->capacity = newcap;
    reclaim->used = aligned;
    reclaim->last_gen = p->current_gen;
    p->stage_live_count++;
    p->stage_live_bytes += newcap;
    *offset = 0;
    return buf;
}

// ---------------------------------------------------------------- buffers

pl_buf mtl_buf_create(pl_gpu gpu, const struct pl_buf_params *params)
{
    struct pl_buf_t *buf = pl_zalloc_obj(NULL, buf, struct pl_buf_metal);
    buf->params = *params;
    buf->params.initial_data = NULL;
    struct pl_buf_metal *bp = PL_PRIV(buf);

    bool is_texel = params->format && (params->uniform || params->storable);

    @autoreleasepool {
        id<MTLDevice> dev = mtl_device(gpu);
        size_t align = 4;
        if (is_texel) {
            align = PL_MAX((size_t) 4, params->format->texel_size);
            NSUInteger gran = [dev minimumTextureBufferAlignmentForPixelFormat:
                                   mtl_fmt(params->format)];
            if (gran)
                align = pl_lcm(align, (size_t) gran);
        }

        size_t size = PL_MAX(params->size, (size_t) 1);
        size = ((size + align - 1) / align) * align;

        MTLResourceOptions opts = MTLResourceStorageModeShared;
        if (!params->host_readable && !params->host_mapped)
            opts |= MTLResourceCPUCacheModeWriteCombined;

        id<MTLBuffer> mbuf = [dev newBufferWithLength:size options:opts];
        if (!mbuf) {
            PL_ERR(gpu, "Metal: newBuffer(length %zu) failed", size);
            pl_free((void *) buf);
            return NULL;
        }
        bp->buf = (__bridge void *) mbuf; // owns +1 from newBuffer

        if (params->initial_data) {
            void *dst = mbuf.contents;
            if (!dst) {
                [(__bridge id<MTLBuffer>) bp->buf release];
                pl_free((void *) buf);
                return NULL;
            }
            memcpy(dst, params->initial_data, params->size);
        }

        if (params->host_mapped)
            buf->data = mbuf.contents;

        if (is_texel) {
            MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
            td.textureType = MTLTextureTypeTextureBuffer;
            td.pixelFormat = mtl_fmt(params->format);
            td.width = size / params->format->texel_size;
            td.height = 1;
            td.depth = 1;
            td.mipmapLevelCount = 1;
            td.sampleCount = 1;
            td.arrayLength = 1;
            td.resourceOptions = mbuf.resourceOptions;
            td.usage = MTLTextureUsageShaderRead |
                       (params->storable ? MTLTextureUsageShaderWrite : 0);
            id<MTLTexture> texel =
                [mbuf newTextureWithDescriptor:td
                                        offset:0
                                   bytesPerRow:(NSUInteger) size];
            [td release];
            if (!texel) {
                PL_ERR(gpu, "Metal: failed creating texel buffer view for "
                       "format '%s'", params->format->name);
                [(__bridge id<MTLBuffer>) bp->buf release];
                pl_free((void *) buf);
                return NULL;
            }
            bp->texel_tex = (__bridge void *) texel; // owns +1 from newTexture
        }
    }

    mtl_buf_link(PL_PRIV(gpu), bp);
    return buf;
}

void mtl_buf_destroy(pl_gpu gpu, pl_buf buf)
{
    struct pl_buf_metal *bp = PL_PRIV(buf);
    mtl_buf_unlink(PL_PRIV(gpu), bp);
    // Metal command buffers retain referenced resources until completion, so
    // there is no need to block the CPU waiting for prior GPU use here.
    if (bp->texel_tex)
        [(__bridge id<MTLTexture>) bp->texel_tex release];
    if (bp->buf)
        [(__bridge id<MTLBuffer>) bp->buf release];
    pl_free((void *) buf);
}

void mtl_buf_write(pl_gpu gpu, pl_buf buf, size_t offset,
                   const void *data, size_t size)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct pl_buf_metal *bp = PL_PRIV(buf);
    if (!bp->buf || size == 0)
        return;

    // A generation whose event already signaled but whose completion state
    // is still tracked (e.g. deferred success/error publication) must be
    // resolved before overwriting, so wait through the normal sync path
    // instead of queueing an asynchronous staged blit.
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    bool pending_resolution = metal_gen_tracked(p, bp->last_gen) &&
        (!ev || ev.signaledValue >= bp->last_gen);

    // Host-mapped buffers expose `buf->data` directly, odd sizes cannot use
    // a 4-byte-aligned Metal blit, and failed/discarded generations must go
    // through the error-recovery wait path before overwriting.
    bool need_sync = buf->params.host_mapped || (size % 4) != 0 ||
                     !p->pending_cb || metal_is_failed(p) ||
                     bp->last_gen == MTL_FAILED_GEN ||
                     metal_gen_failed(p, bp->last_gen) ||
                     pending_resolution;
    if (!need_sync && !metal_resource_busy(p, bp->last_gen)) {
        // Zero-copy fast path: no pending GPU use and no failed stamp.
        bp->last_gen = 0;
        bp->committed_gen = 0;
        uint8_t *dst =
            (uint8_t *) ((__bridge id<MTLBuffer>) bp->buf).contents;
        if (dst)
            memcpy(dst + offset, data, size);
        return;
    }

    if (need_sync) {
        id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>) bp->buf;
        [mbuf retain];
        enum mtl_wait_result r = wait_resource_ex(gpu, &bp->last_gen,
                                                  &bp->committed_gen,
                                                  UINT64_MAX);
        if (r == MTL_WAIT_FAILED) {
            // Before clearing a recoverable failed sentinel and overwriting,
            // ensure all previously committed submissions that could
            // reference this buffer are synchronized/completed.
            mtl_wait_all_committed(p);
            if (metal_is_failed(p)) {
                [mbuf release];
                return;
            }
            // The failed/discarded submission is now complete/abandoned.
            bp->last_gen = 0;
            bp->committed_gen = 0;
        } else if (r != MTL_WAIT_DONE) {
            [mbuf release];
            return;
        }
        mtl_drain_callbacks(gpu);
        uint8_t *dst = (uint8_t *) mbuf.contents;
        if (dst)
            memcpy(dst + offset, data, size);
        [mbuf release];
        return;
    }

    // The buffer is in use by a valid pending/committed command buffer.
    // Stage the bytes and queue an ordered blit instead of blocking the CPU.
    @autoreleasepool {
        size_t stage_off = 0;
        id<MTLBuffer> stage = stage_buf_alloc(gpu, size, &stage_off);
        if (!stage)
            return;
        uint8_t *src = (uint8_t *) stage.contents + stage_off;
        if (!src)
            return;
        memcpy(src, data, size);

        id<MTLCommandBuffer> cb =
            (__bridge id<MTLCommandBuffer>) p->pending_cb;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            PL_ERR(gpu, "Metal: failed creating blit encoder for buffer write");
            mtl_mark_failed(p);
            return;
        }
        [blit copyFromBuffer:stage
                sourceOffset:(NSUInteger) stage_off
                    toBuffer:(__bridge id<MTLBuffer>) bp->buf
           destinationOffset:(NSUInteger) offset
                        size:(NSUInteger) size];
        [blit endEncoding];
        p->pending_work = true;
        metal_stamp_buf(p, buf);
    }
}

bool mtl_buf_read(pl_gpu gpu, pl_buf buf, size_t offset,
                  void *dest, size_t size)
{
    mtl_drain_callbacks(gpu);
    struct pl_buf_metal *bp = PL_PRIV(buf);
    id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>) bp->buf;
    if (mbuf)
        [mbuf retain];
    bool ok = wait_resource(gpu, &bp->last_gen, &bp->committed_gen);
    mtl_drain_callbacks(gpu);
    if (!ok || !mbuf) {
        [mbuf release];
        return false;
    }
    const uint8_t *src = (const uint8_t *) mbuf.contents;
    bool read_ok = false;
    if (src) {
        memcpy(dest, src + offset, size);
        read_ok = true;
    }
    [mbuf release];
    return read_ok;
}

void mtl_buf_copy(pl_gpu gpu, pl_buf dst, size_t dst_offset,
                  pl_buf src, size_t src_offset, size_t size)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct pl_buf_metal *sp = PL_PRIV(src);
    struct pl_buf_metal *dp = PL_PRIV(dst);
    if (size == 0)
        return;
    if (!sp->buf || !dp->buf) {
        PL_ERR(gpu, "Metal: buffer copy without resources");
        mtl_mark_failed(p);
        return;
    }

    // Metal buffer blits require 4-byte-aligned offsets and size. Fall back
    // to a synchronized CPU copy for unaligned byte ranges (both buffers are
    // shared-storage MTLBuffers in this backend). Keep local MTLBuffer
    // references across drain_callbacks(), which may destroy the wrappers.
    if ((size % 4) != 0 || (src_offset % 4) != 0 || (dst_offset % 4) != 0) {
        if (metal_is_failed(p))
            return;
        id<MTLBuffer> sbuf = (__bridge id<MTLBuffer>) sp->buf;
        id<MTLBuffer> dbuf = (__bridge id<MTLBuffer>) dp->buf;
        [sbuf retain];
        [dbuf retain];
        bool ok = wait_resource(gpu, &sp->last_gen, &sp->committed_gen) &&
                  wait_resource(gpu, &dp->last_gen, &dp->committed_gen);
        if (!ok) {
            [sbuf release];
            [dbuf release];
            return;
        }
        mtl_drain_callbacks(gpu);
        const uint8_t *s = (const uint8_t *) sbuf.contents;
        uint8_t *d = (uint8_t *) dbuf.contents;
        if (s && d)
            memcpy(d + dst_offset, s + src_offset, size);
        [sbuf release];
        [dbuf release];
        return;
    }

    if (!p->pending_cb) {
        PL_ERR(gpu, "Metal: buffer copy without command buffer");
        mtl_mark_failed(p);
        return;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            PL_ERR(gpu, "Metal: failed creating blit encoder for buffer copy");
            mtl_mark_failed(p);
            return;
        }
        [blit copyFromBuffer:(__bridge id<MTLBuffer>) sp->buf
                sourceOffset:(NSUInteger) src_offset
                    toBuffer:(__bridge id<MTLBuffer>) dp->buf
           destinationOffset:(NSUInteger) dst_offset
                        size:(NSUInteger) size];
        [blit endEncoding];
        p->pending_work = true;
        metal_stamp_buf(p, src);
        metal_stamp_buf(p, dst);
    }
}

bool mtl_buf_poll(pl_gpu gpu, pl_buf buf, uint64_t timeout)
{
    mtl_drain_callbacks(gpu);
    struct pl_buf_metal *bp = PL_PRIV(buf);
    enum mtl_wait_result r = wait_resource_ex(gpu, &bp->last_gen,
                                              &bp->committed_gen, timeout);
    mtl_drain_callbacks(gpu);
    // Completed and terminally failed buffers are both no longer in use.
    return r == MTL_WAIT_TIMEOUT;
}

// --------------------------------------------------------------- textures

pl_tex mtl_tex_create(pl_gpu gpu, const struct pl_tex_params *params)
{
    struct pl_tex_t *tex = pl_zalloc_obj(NULL, tex, struct pl_tex_metal);
    tex->params = *params;
    tex->params.initial_data = NULL;
    tex->sampler_type = PL_SAMPLER_NORMAL;
    struct pl_tex_metal *tp = PL_PRIV(tex);

    @autoreleasepool {
        if (params->import_handle == PL_HANDLE_MTL_TEX) {
            id<MTLTexture> mtex = (__bridge id<MTLTexture>) params->shared_mem.handle.handle;
            if (!mtex) {
                PL_ERR(gpu, "Metal: missing MTLTexture handle for import");
                goto error;
            }
            int imported_dims = pl_tex_params_dimension(*params);
            MTLTextureType expected_type = imported_dims == 3
                                         ? MTLTextureType3D
                                         : MTLTextureType2D;
            if (mtex.textureType != expected_type || mtex.arrayLength != 1) {
                PL_ERR(gpu, "Metal: imported MTLTexture type %lu does not "
                       "match %dD texture representation",
                       (unsigned long) mtex.textureType, imported_dims);
                goto error;
            }
            if (imported_dims == 1 && mtex.height != 1) {
                PL_ERR(gpu, "Metal: imported 1D texture must be a 2D "
                       "MTLTexture of height 1");
                goto error;
            }
            if (mtex.pixelFormat != mtl_fmt(params->format)) {
                PL_ERR(gpu, "Metal: imported MTLTexture pixel format (%lu) does "
                       "not match pl_fmt '%s' (%lu)",
                       (unsigned long) mtex.pixelFormat, params->format->name,
                       (unsigned long) mtl_fmt(params->format));
                goto error;
            }
            if (mtex.sampleCount != 1) {
                PL_ERR(gpu, "Metal: cannot import multisampled MTLTexture");
                goto error;
            }
            if ((NSUInteger) params->w > mtex.width ||
                (params->h && (NSUInteger) params->h > mtex.height) ||
                (params->d && (NSUInteger) params->d > mtex.depth))
            {
                PL_ERR(gpu, "Metal: imported MTLTexture is smaller than requested");
                goto error;
            }

            MTLTextureUsage usage = mtex.usage;
            if (params->sampleable && !(usage & MTLTextureUsageShaderRead)) {
                PL_ERR(gpu, "Metal: imported texture is not readable by shaders");
                goto error;
            }
            if (params->renderable && !(usage & MTLTextureUsageRenderTarget)) {
                PL_ERR(gpu, "Metal: imported texture is not a render target");
                goto error;
            }
            if (params->storable &&
                (!(usage & MTLTextureUsageShaderRead) ||
                 !(usage & MTLTextureUsageShaderWrite)))
            {
                PL_ERR(gpu, "Metal: imported texture is not writable by shaders");
                goto error;
            }
            if (params->blit_src && !(usage & MTLTextureUsageShaderRead)) {
                PL_ERR(gpu, "Metal: imported texture cannot be blitted from");
                goto error;
            }
            if (params->blit_dst && !(usage & MTLTextureUsageRenderTarget)) {
                PL_ERR(gpu, "Metal: imported texture cannot be blitted to");
                goto error;
            }
            if (params->blit_dst && imported_dims != 2) {
                if (!(params->format->caps & PL_FMT_CAP_STORABLE)) {
                    PL_ERR(gpu, "Metal: cannot emulate 1D/3D blit into "
                           "imported non-storable format '%s'",
                           params->format->name);
                    goto error;
                }
                if (!(usage & MTLTextureUsageShaderWrite)) {
                    PL_ERR(gpu, "Metal: imported 1D/3D texture is not writable "
                           "by shaders");
                    goto error;
                }
            }
            if (params->host_writable || params->host_readable) {
                if (mtex.storageMode != MTLStorageModeShared) {
                    PL_ERR(gpu, "Metal: imported texture is not CPU accessible");
                    goto error;
                }
            }

            if (params->blit_src)
                tex->params.sampleable = true;
            if (params->blit_dst) {
                tex->params.renderable = true;
                if ((params->format->caps & PL_FMT_CAP_STORABLE) &&
                    (usage & MTLTextureUsageShaderWrite))
                {
                    tex->params.storable = true;
                }
            }

            [mtex retain];
            tp->tex = (__bridge void *) mtex;
            tex->shared_mem = params->shared_mem;
            mtl_tex_link(PL_PRIV(gpu), tp);
            return tex;
        }

        if (params->import_handle == PL_HANDLE_IOSURFACE) {
            IOSurfaceRef io = (IOSurfaceRef) params->shared_mem.handle.handle;
            if (!io) {
                PL_ERR(gpu, "Metal: missing IOSurface handle for import");
                goto error;
            }
            if (pl_tex_params_dimension(*params) != 2) {
                PL_ERR(gpu, "Metal: IOSurface import only supports 2D textures");
                goto error;
            }

            MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
            desc.pixelFormat = mtl_fmt(params->format);
            desc.width = (NSUInteger) params->w;
            desc.height = (NSUInteger) PL_DEF(params->h, 1);
            desc.depth = 1;
            desc.mipmapLevelCount = 1;
            desc.sampleCount = 1;
            desc.textureType = MTLTextureType2D;
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                         MTLTextureUsageRenderTarget;
            id<MTLTexture> mtex = [mtl_device(gpu)
                newTextureWithDescriptor:desc
                               iosurface:io
                                   plane:(NSUInteger) params->shared_mem.plane];
            [desc release];
            if (!mtex) {
                PL_ERR(gpu, "Metal: failed creating texture from IOSurface");
                goto error;
            }
            if (params->blit_src)
                tex->params.sampleable = true;
            if (params->blit_dst)
                tex->params.renderable = true;
            tp->tex = (__bridge void *) mtex;
            tex->shared_mem = params->shared_mem;
            mtl_tex_link(PL_PRIV(gpu), tp);
            return tex;
        }

        int dims = pl_tex_params_dimension(*params);
        if (dims < 1 || dims > 3) {
            PL_ERR(gpu, "Metal: invalid texture dimension");
            goto error;
        }

        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.pixelFormat = mtl_fmt(params->format);
        desc.width = (NSUInteger) params->w;
        desc.height = (NSUInteger) PL_MAX(params->h, 1);
        desc.depth = dims == 3 ? (NSUInteger) params->d : 1;
        desc.mipmapLevelCount = 1;
        desc.sampleCount = 1;
        // 1D textures are stored as 2D height=1 to match SPIRV-Cross's
        // MSL_TEXTURE_1D_AS_2D shader code.
        desc.textureType = dims == 3 ? MTLTextureType3D : MTLTextureType2D;

        // Host-writable-only textures (e.g. video frames) use private storage
        // and are fed by GPU blits from staging buffers, avoiding the slow
        // AGX CPU-facing texture compression path. Textures that need CPU
        // readback, export, or initial data stay shared-storage.
        bool shared = params->host_readable || params->export_handle ||
                      params->initial_data;
        desc.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;

        // Clear, scaled/flipped/converting blits use a render pass or shader.
        tex->params.sampleable |= params->blit_src;
        tex->params.renderable |= params->blit_dst;
        if (params->blit_dst &&
            (params->format->caps & PL_FMT_CAP_STORABLE))
        {
            // Blit emulation uses a compute shader, which needs imageStore()
            // access to the destination.
            tex->params.storable = true;
        }

        MTLTextureUsage usage = 0;
        if (tex->params.sampleable)
            usage |= MTLTextureUsageShaderRead;
        if (tex->params.storable)
            usage |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        if (tex->params.renderable)
            usage |= MTLTextureUsageRenderTarget;
        if (!usage)
            usage = MTLTextureUsageShaderRead; // export-only texture
        desc.usage = usage;

        id<MTLTexture> mtex = [mtl_device(gpu) newTextureWithDescriptor:desc];
        [desc release];
        if (!mtex) {
            PL_ERR(gpu, "Metal: failed creating texture (%dx%dx%d, fmt %s)",
                   params->w, params->h, params->d, params->format->name);
            goto error;
        }
        tp->tex = (__bridge void *) mtex; // owns +1 from newTexture

        if (params->export_handle == PL_HANDLE_MTL_TEX) {
            [mtex retain]; // extra retain for the exported handle
            tex->shared_mem = (struct pl_shared_mem) {
                .handle = { .handle = (void *) tp->tex },
                .size = (size_t) params->w * PL_DEF(params->h, 1) *
                        PL_DEF(params->d, 1) * params->format->texel_size,
            };
        }

        if (params->initial_data) {
            pl_rect3d rc = { 0, 0, 0, params->w, PL_DEF(params->h, 1),
                             PL_DEF(params->d, 1) };
            size_t row_pitch = (size_t) params->w * params->format->texel_size;
            struct pl_tex_transfer_params ul = {
                .tex = tex,
                .ptr = (void *) params->initial_data,
                .rc = rc,
                .row_pitch = row_pitch,
                .depth_pitch = row_pitch * PL_DEF(params->h, 1),
            };
            if (!mtl_tex_upload(gpu, &ul))
                goto error;
        }
        mtl_tex_link(PL_PRIV(gpu), tp);
        return tex;
    }

error:
    mtl_tex_destroy(gpu, tex);
    return NULL;
}

// Wrap an externally-owned MTLTexture through the public PL_HANDLE_MTL_TEX
// import path. The backend import path takes its own retain of the texture and
// releases it in pl_tex_destroy(), so we must not retain/release it here.
pl_tex mtl_tex_wrap_external(pl_gpu gpu, void *mtl_texture, pl_fmt fmt,
                             const char *debug_tag)
{
    id<MTLTexture> mtex = (__bridge id<MTLTexture>) mtl_texture;
    if (!mtex || !fmt || mtex.width == 0 || mtex.height == 0)
        return NULL;

    const enum pl_fmt_caps caps = fmt->caps;
    const MTLTextureUsage usage = mtex.usage;
    const bool shader_read = !!(usage & MTLTextureUsageShaderRead);
    const bool render_target = !!(usage & MTLTextureUsageRenderTarget);
    struct pl_tex_params params = {0};
    params.w = (int) mtex.width;
    params.h = (int) mtex.height;
    params.format = fmt;
    params.sampleable   = !!(caps & PL_FMT_CAP_SAMPLEABLE) && shader_read;
    params.renderable   = !!(caps & PL_FMT_CAP_RENDERABLE) && render_target;
    params.storable     = false; // drawable/external textures aren't guaranteed
    params.blit_src     = !!(caps & PL_FMT_CAP_BLITTABLE) && shader_read;
    params.blit_dst     = !!(caps & PL_FMT_CAP_BLITTABLE) && render_target;
    params.host_writable = false;
    params.host_readable = false;
    params.import_handle = PL_HANDLE_MTL_TEX;
    params.shared_mem.handle.handle = mtl_texture;
    params.shared_mem.plane = 0;
    params.debug_tag = debug_tag;
    return pl_tex_create(gpu, &params);
}

void mtl_tex_free_raw(pl_tex tex)
{
    struct pl_tex_metal *tp = PL_PRIV(tex);
    if (tp->owner)
        mtl_tex_unlink(tp->owner, tp);
    // Metal command buffers retain referenced resources until completion, so
    // release immediately instead of blocking on the last GPU generation.
    if (tp->tex) {
        [(__bridge id<MTLTexture>) tp->tex release];
        if (tex->params.export_handle == PL_HANDLE_MTL_TEX)
            [(__bridge id<MTLTexture>) tp->tex release];
    }
    pl_free((void *) tex);
}

void mtl_tex_destroy(pl_gpu gpu, pl_tex tex)
{
    (void) gpu;
    struct pl_tex_metal *tp = PL_PRIV(tex);
    if (tp->cache_entry) {
        // Cache-owned wrapper: let the cache drop ownership and refs.
        mtl_tex_cache_destroy_tex(tex);
        return;
    }
    mtl_tex_free_raw(tex);
}

void mtl_tex_invalidate(pl_gpu gpu, pl_tex tex)
{
    // Shared/private textures don't need explicit invalidation; overwritten
    // by clears/passes. No-op.
    (void) gpu;
    (void) tex;
}

static void xfer_pitches(pl_tex tex, const struct pl_tex_transfer_params *params,
                         int dims, size_t *row_pitch, size_t *depth_pitch)
{
    size_t texel = tex->params.format->texel_size;
    pl_rect3d rc = params->rc;
    *row_pitch = params->row_pitch ? params->row_pitch
                                   : (size_t) pl_rect_w(rc) * texel;
    if (dims >= 2) {
        *depth_pitch = params->depth_pitch ? params->depth_pitch
                                           : (size_t) pl_rect_h(rc) * *row_pitch;
    } else {
        *depth_pitch = *row_pitch;
    }
}

bool mtl_tex_upload(pl_gpu gpu, const struct pl_tex_transfer_params *params)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_tex tex = params->tex;
    struct pl_tex_metal *tp = PL_PRIV(tex);
    bool ok = false;

    @autoreleasepool {
        id<MTLTexture> mtex = (__bridge id<MTLTexture>) tp->tex;
        if (!mtex)
            return false;
        if (!p->pending_cb) {
            PL_ERR(gpu, "Metal: texture upload without command buffer");
            return false;
        }

        int dims = pl_tex_params_dimension(tex->params);
        pl_rect3d rc = params->rc;
        MTLRegion region = mtl_region(rc, dims);
        size_t row_pitch, depth_pitch;
        xfer_pitches(tex, params, dims, &row_pitch, &depth_pitch);

        NSUInteger width = (NSUInteger) pl_rect_w(rc);
        NSUInteger height = dims >= 2 ? (NSUInteger) pl_rect_h(rc) : 1;
        NSUInteger depth = dims >= 3 ? (NSUInteger) pl_rect_d(rc) : 1;
        NSUInteger row_bytes = width * tex->params.format->texel_size;

        id<MTLBuffer> src_buf = nil;
        NSUInteger src_offset = 0;
        NSUInteger src_row_pitch = 0;
        NSUInteger src_depth_pitch = 0;

        if (params->buf) {
            // Buffer source: blit directly from the pl_buf's MTLBuffer, with
            // no CPU copy. Queue ordering makes prior GPU writes visible and
            // stamping keeps the source buffer alive until completion.
            struct pl_buf_metal *bp = PL_PRIV(params->buf);
            src_buf = (__bridge id<MTLBuffer>) bp->buf;
            if (!src_buf)
                return false;
            src_offset = (NSUInteger) params->buf_offset;
            src_row_pitch = (NSUInteger) row_pitch;
            src_depth_pitch = (NSUInteger) depth_pitch;
        } else {
            // Host pointer source: copy into a shared staging buffer, using a
            // 256-byte aligned row pitch for the GPU blit source layout.
            const uint8_t *src = (const uint8_t *) params->ptr;
            if (!src)
                return false;
            size_t dst_row_pitch = PL_ALIGN2((size_t) row_bytes,
                                             MTL_STAGE_ALIGNMENT);
            size_t dst_depth_pitch = dst_row_pitch * height;
            size_t total = dst_depth_pitch * depth;
            size_t stage_off = 0;
            src_buf = stage_buf_alloc(gpu, total, &stage_off);
            if (!src_buf)
                return false;
            uint8_t *dst = (uint8_t *) src_buf.contents + stage_off;
            if (!dst)
                return false;
            for (NSUInteger z = 0; z < depth; z++) {
                for (NSUInteger y = 0; y < height; y++) {
                    memcpy(dst + z * dst_depth_pitch + y * dst_row_pitch,
                           src + z * depth_pitch + y * row_pitch,
                           row_bytes);
                }
            }
            src_offset = (NSUInteger) stage_off;
            src_row_pitch = (NSUInteger) dst_row_pitch;
            src_depth_pitch = (NSUInteger) dst_depth_pitch;
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;
        struct mtl_timer_op top = mtl_timer_op_begin(gpu, params->timer,
                                                     MTL_TIMER_OP_BLIT);
        id<MTLBlitCommandEncoder> blit = nil;
        if (top.mode == MTL_TIMER_SAMPLE_STAGE) {
            MTLBlitPassDescriptor *bpd =
                [MTLBlitPassDescriptor blitPassDescriptor];
            mtl_timer_op_attach_blit(gpu, &top, bpd);
            blit = [cb blitCommandEncoderWithDescriptor:bpd];
        } else {
            blit = [cb blitCommandEncoder];
        }
        if (!blit) {
            mtl_timer_op_cancel(gpu, &top);
            PL_ERR(gpu, "Metal: failed creating blit encoder for texture upload");
            return false;
        }
        mtl_timer_op_sample_blit(&top, blit, false);
        [blit copyFromBuffer:src_buf
                sourceOffset:src_offset
           sourceBytesPerRow:src_row_pitch
         sourceBytesPerImage:src_depth_pitch
                  sourceSize:MTLSizeMake(width, height, depth)
                   toTexture:mtex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:region.origin];
        mtl_timer_op_sample_blit(&top, blit, true);
        [blit endEncoding];
        p->pending_work = true;

        // The blit is ordered after any earlier commands on the queue, so no
        // host wait is required; stamping forces later CPU access/destruction
        // to synchronize with this command buffer.
        metal_stamp_tex(p, tex);
        if (params->buf)
            metal_stamp_buf(p, params->buf);
        ok = true;

        if (params->callback) {
            if (params->buf) {
                // The source host-shared MTLBuffer may be reused as soon as
                // the callback frees it; defer until GPU completion.
                mtl_callback_add(gpu, params->callback, params->priv);
            } else {
                // Host-pointer uploads copied into staging synchronously, so
                // the source memory is no longer needed.
                params->callback(params->priv);
            }
        }
    }

    return ok;
}

// Deferred host-pointer download state. Completion handlers cannot touch the
// user pointer, so the GPU blits into a temporary shared buffer and the
// deferred render-thread callback copies rows into the user pointer.
struct mtl_download_ptr_ctx {
    void *buf;              // id<MTLBuffer> (+1 owned)
    void *ptr;
    size_t row_bytes;
    size_t src_row_pitch;
    size_t src_depth_pitch;
    size_t dst_row_pitch;
    size_t dst_depth_pitch;
    unsigned height;
    unsigned depth;
    void (*callback)(void *);
    void *priv;
};

static void mtl_download_ptr_finish(void *priv)
{
    struct mtl_download_ptr_ctx *ctx = priv;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>) ctx->buf;
    const uint8_t *src = (const uint8_t *) buf.contents;
    uint8_t *dst = (uint8_t *) ctx->ptr;
    if (src && dst) {
        for (unsigned z = 0; z < ctx->depth; z++) {
            for (unsigned y = 0; y < ctx->height; y++) {
                memcpy(dst + (size_t) z * ctx->dst_depth_pitch +
                            (size_t) y * ctx->dst_row_pitch,
                       src + (size_t) z * ctx->src_depth_pitch +
                            (size_t) y * ctx->src_row_pitch,
                       ctx->row_bytes);
            }
        }
    }
    void (*cb)(void *) = ctx->callback;
    void *user = ctx->priv;
    if (buf)
        [buf release];
    pl_free(ctx);
    if (cb)
        cb(user);
}

static id<MTLBlitCommandEncoder> mtl_begin_blit(pl_gpu gpu,
                                                id<MTLCommandBuffer> cb,
                                                pl_timer timer,
                                                struct mtl_timer_op *op)
{
    *op = mtl_timer_op_begin(gpu, timer, MTL_TIMER_OP_BLIT);
    if (op->mode == MTL_TIMER_SAMPLE_STAGE) {
        MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor];
        mtl_timer_op_attach_blit(gpu, op, bpd);
        return [cb blitCommandEncoderWithDescriptor:bpd];
    }
    return [cb blitCommandEncoder];
}

bool mtl_tex_download(pl_gpu gpu, const struct pl_tex_transfer_params *params)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_tex tex = params->tex;
    struct pl_tex_metal *tp = PL_PRIV(tex);
    bool ok = false;

    @autoreleasepool {
        id<MTLTexture> mtex = (__bridge id<MTLTexture>) tp->tex;
        if (!mtex || metal_is_failed(p))
            return false;
        if (tp->last_gen == MTL_FAILED_GEN ||
            metal_gen_failed(p, tp->last_gen))
        {
            return false;
        }

        int dims = pl_tex_params_dimension(tex->params);
        pl_rect3d rc = params->rc;
        MTLRegion region = mtl_region(rc, dims);
        size_t row_pitch, depth_pitch;
        xfer_pitches(tex, params, dims, &row_pitch, &depth_pitch);

        NSUInteger width = (NSUInteger) pl_rect_w(rc);
        NSUInteger height = dims >= 2 ? (NSUInteger) pl_rect_h(rc) : 1;
        NSUInteger depth = dims >= 3 ? (NSUInteger) pl_rect_d(rc) : 1;
        NSUInteger row_bytes = width * tex->params.format->texel_size;

        if (params->buf) {
            // Buffer-to-texture transfers are asynchronous by API contract.
            // Queue the blit and return immediately; same-queue ordering
            // handles pending writes on both the texture and destination
            // buffer (including imported/exported texture aliases).
            struct pl_buf_metal *bp = PL_PRIV(params->buf);
            id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>) bp->buf;
            if (!mbuf || bp->last_gen == MTL_FAILED_GEN ||
                metal_gen_failed(p, bp->last_gen))
            {
                return false;
            }
            if (!p->pending_cb) {
                PL_ERR(gpu, "Metal: texture download without command buffer");
                return false;
            }

            id<MTLCommandBuffer> cb =
                (__bridge id<MTLCommandBuffer>) p->pending_cb;
            struct mtl_timer_op top;
            id<MTLBlitCommandEncoder> blit =
                mtl_begin_blit(gpu, cb, params->timer, &top);
            if (!blit) {
                mtl_timer_op_cancel(gpu, &top);
                PL_ERR(gpu, "Metal: failed creating blit encoder for "
                       "texture download");
                return false;
            }
            mtl_timer_op_sample_blit(&top, blit, false);
            [blit copyFromTexture:mtex
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:region.origin
                       sourceSize:MTLSizeMake(width, height, depth)
                         toBuffer:mbuf
                destinationOffset:(NSUInteger) params->buf_offset
           destinationBytesPerRow:(NSUInteger) row_pitch
         destinationBytesPerImage:(NSUInteger) depth_pitch];
            mtl_timer_op_sample_blit(&top, blit, true);
            [blit endEncoding];
            p->pending_work = true;
            metal_stamp_tex(p, tex);
            metal_stamp_buf(p, params->buf);
            if (params->callback)
                mtl_callback_add(gpu, params->callback, params->priv);
            return true;
        }

        if (params->callback) {
            // Host-pointer download with a callback is asynchronous: blit
            // into a temporary shared buffer and copy out once complete.
            if (!p->pending_cb || !params->ptr) {
                PL_ERR(gpu, "Metal: async texture download without "
                       "command buffer/pointer");
                return false;
            }

            size_t tight_pitch =
                PL_ALIGN2((size_t) row_bytes, MTL_STAGE_ALIGNMENT);
            size_t tight_depth_pitch = tight_pitch * (size_t) height;
            size_t tmp_size = tight_depth_pitch * (size_t) depth;
            id<MTLBuffer> tmp = [mtl_device(gpu)
                newBufferWithLength:PL_MAX(tmp_size, (size_t) 1)
                            options:MTLResourceStorageModeShared];
            if (!tmp) {
                PL_ERR(gpu, "Metal: failed allocating download staging buffer");
                return false;
            }

            struct mtl_download_ptr_ctx *ctx =
                pl_zalloc(NULL, sizeof(*ctx));
            if (!ctx) {
                [tmp release];
                return false;
            }
            id<MTLCommandBuffer> cb =
                (__bridge id<MTLCommandBuffer>) p->pending_cb;
            struct mtl_timer_op top;
            id<MTLBlitCommandEncoder> blit =
                mtl_begin_blit(gpu, cb, params->timer, &top);
            if (!blit) {
                mtl_timer_op_cancel(gpu, &top);
                [tmp release];
                pl_free(ctx);
                PL_ERR(gpu, "Metal: failed creating blit encoder for "
                       "texture download");
                return false;
            }
            mtl_timer_op_sample_blit(&top, blit, false);
            [blit copyFromTexture:mtex
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:region.origin
                       sourceSize:MTLSizeMake(width, height, depth)
                         toBuffer:tmp
                destinationOffset:0
           destinationBytesPerRow:(NSUInteger) tight_pitch
         destinationBytesPerImage:(NSUInteger) tight_depth_pitch];
            mtl_timer_op_sample_blit(&top, blit, true);
            [blit endEncoding];

            *ctx = (struct mtl_download_ptr_ctx) {
                .buf = (__bridge void *) tmp, // owns +1 from newBuffer
                .ptr = params->ptr,
                .row_bytes = (size_t) row_bytes,
                .src_row_pitch = tight_pitch,
                .src_depth_pitch = tight_depth_pitch,
                .dst_row_pitch = row_pitch,
                .dst_depth_pitch = depth_pitch,
                .height = (unsigned) height,
                .depth = (unsigned) depth,
                .callback = params->callback,
                .priv = params->priv,
            };
            p->pending_work = true;
            metal_stamp_tex(p, tex);
            mtl_callback_add(gpu, mtl_download_ptr_finish, ctx);
            return true;
        }

        // Synchronous host-pointer readback is required by the API contract;
        // no GPU transfer command is encoded here, so params->timer is unused.
        uint8_t *dst = (uint8_t *) params->ptr;
        if (!dst)
            return false;
        // Imported/exported textures may be written through an alias whose
        // generation lives on another pl_tex, so wait for pending work too;
        // ordinary textures only wait for their own last GPU touch.
        if (tex->params.import_handle || tex->params.export_handle) {
            uint64_t wait_gen = 0;
            if (p->pending_work)
                wait_gen = p->current_gen;
            else if (p->last_committed_gen &&
                     !metal_gen_failed(p, p->last_committed_gen))
                wait_gen = p->last_committed_gen;
            if (wait_gen &&
                metal_wait_gen_ex(p, wait_gen, UINT64_MAX) != MTL_WAIT_DONE)
                return false;
        }
        if (!wait_resource(gpu, &tp->last_gen, &tp->committed_gen))
            return false;
        // Keep the texture alive across callback drains, which may destroy
        // the pl_tex wrapper.
        [mtex retain];
        mtl_drain_callbacks(gpu);

        if (dims <= 2) {
            [mtex getBytes:dst
               bytesPerRow:row_pitch
                fromRegion:region
               mipmapLevel:0];
        } else {
            [mtex getBytes:dst
               bytesPerRow:row_pitch
             bytesPerImage:depth_pitch
                fromRegion:region
               mipmapLevel:0
                     slice:0];
        }
        [mtex release];
        ok = true;
    }

    return ok;
}

#define MTL_CLEAR_COMPUTE_DEPTH 64

static bool mtl_clear_compute(pl_gpu gpu, pl_tex tex,
                              const union pl_clear_color color)
{
    pl_fmt fmt = tex->params.format;
    pl_dispatch dp = pl_gpu_dispatch(gpu);
    if (!dp || !fmt->glsl_format || !gpu->glsl.compute)
        return false;

    pl_shader sh = pl_dispatch_begin(dp);
    if (!sh_try_compute(sh, 8, 8, false, 0)) {
        pl_dispatch_abort(dp, &sh);
        return false;
    }

    ident_t img = sh_desc(sh, (struct pl_shader_desc) {
        .binding.object = tex,
        .desc = {
            .name = "img",
            .type = PL_DESC_STORAGE_IMG,
            .access = PL_DESC_ACCESS_WRITEONLY,
        },
    });

    GLSL("ivec3 pos = ivec3(gl_GlobalInvocationID);               \n"
         "if (pos.x >= %d || pos.y >= %d || pos.z >= %d) return;  \n",
         tex->params.w, tex->params.h, tex->params.d);
    if (fmt->type == PL_FMT_UINT) {
        GLSL("imageStore("$", pos, uvec4(uint(%u), uint(%u), "
             "uint(%u), uint(%u)));\n", img,
             (unsigned) color.u[0], (unsigned) color.u[1],
             (unsigned) color.u[2], (unsigned) color.u[3]);
    } else if (fmt->type == PL_FMT_SINT) {
        GLSL("imageStore("$", pos, ivec4(%d, %d, %d, %d));\n", img,
             color.i[0], color.i[1], color.i[2], color.i[3]);
    } else {
        GLSL("imageStore("$", pos, vec4(%f, %f, %f, %f));\n", img,
             (double) color.f[0], (double) color.f[1],
             (double) color.f[2], (double) color.f[3]);
    }

    return pl_dispatch_compute(dp, pl_dispatch_compute_params(
        .shader = &sh,
        .dispatch_size = {
            PL_DIV_UP(tex->params.w, 8),
            PL_DIV_UP(tex->params.h, 8),
            tex->params.d,
        },
    ));
}

void mtl_tex_clear_ex(pl_gpu gpu, pl_tex tex, const union pl_clear_color color)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct pl_tex_metal *tp = PL_PRIV(tex);

    @autoreleasepool {
        id<MTLTexture> mtex = (__bridge id<MTLTexture>) tp->tex;
        if (!mtex)
            return;
        if (!p->pending_cb) {
            PL_ERR(gpu, "Metal: clear without command buffer");
            mtl_mark_failed(p);
            return;
        }

        if (tex->params.d > MTL_CLEAR_COMPUTE_DEPTH && tex->params.storable &&
            mtl_clear_compute(gpu, tex, color))
        {
            // Compute dispatch already stamps the texture and pending work.
            return;
        }

        enum pl_fmt_type type = tex->params.format->type;
        MTLClearColor clear_color;
        if (type == PL_FMT_UINT) {
            clear_color = MTLClearColorMake(color.u[0], color.u[1],
                                            color.u[2], color.u[3]);
        } else if (type == PL_FMT_SINT) {
            clear_color = MTLClearColorMake((double) color.i[0],
                                            (double) color.i[1],
                                            (double) color.i[2],
                                            (double) color.i[3]);
        } else {
            clear_color = MTLClearColorMake(color.f[0], color.f[1],
                                            color.f[2], color.f[3]);
        }

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;
        NSUInteger depth = tex->params.d ? (NSUInteger) tex->params.d : 1;
        bool encoded = false;
        for (NSUInteger z = 0; z < depth; z++) {
            MTLRenderPassDescriptor *rpd =
                [MTLRenderPassDescriptor renderPassDescriptor];
            MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[0];
            ca.texture = mtex;
            ca.depthPlane = z;
            ca.loadAction = MTLLoadActionClear;
            ca.storeAction = MTLStoreActionStore;
            ca.clearColor = clear_color;

            id<MTLRenderCommandEncoder> enc =
                [cb renderCommandEncoderWithDescriptor:rpd];
            if (!enc) {
                if (encoded) {
                    p->pending_work = true;
                    metal_stamp_tex(p, tex);
                }
                PL_ERR(gpu, "Metal: failed creating render encoder for clear");
                mtl_mark_failed(p);
                return;
            }
            [enc endEncoding];
            encoded = true;
        }
        if (encoded) {
            p->pending_work = true;
            metal_stamp_tex(p, tex);
        }
    }
}

static pl_fmt mtl_ordered_storage_fmt(pl_gpu gpu, pl_fmt fmt)
{
    int depth[4] = { 0 };
    for (int c = 0; c < fmt->num_components; c++)
        depth[fmt->sample_order[c]] = fmt->component_depth[c];

    for (int i = 0; i < gpu->num_formats; i++) {
        pl_fmt cand = gpu->formats[i];
        if ((cand->caps & (PL_FMT_CAP_STORABLE | PL_FMT_CAP_SAMPLEABLE |
                           PL_FMT_CAP_BLITTABLE)) !=
            (PL_FMT_CAP_STORABLE | PL_FMT_CAP_SAMPLEABLE |
             PL_FMT_CAP_BLITTABLE))
            continue;
        if (!cand->glsl_format || !pl_fmt_is_ordered(cand))
            continue;
        if (cand->type != fmt->type ||
            cand->num_components != fmt->num_components ||
            cand->internal_size != fmt->internal_size)
            continue;
        bool match = true;
        for (int c = 0; c < fmt->num_components; c++) {
            if (cand->component_depth[c] != depth[c])
                match = false;
        }
        if (match)
            return cand;
    }
    return NULL;
}

// Blit 1D/3D sources into a non-storable 2D destination by rendering through
// an ordered, storage-capable temporary texture.
static bool mtl_blit_via_temp(pl_gpu gpu, const struct pl_tex_blit_params *params)
{
    pl_fmt tmp_fmt = mtl_ordered_storage_fmt(gpu, params->dst->params.format);
    if (!tmp_fmt)
        return false;

    pl_tex tmp = pl_tex_create(gpu, pl_tex_params(
        .w = params->dst->params.w,
        .h = params->dst->params.h,
        .format = tmp_fmt,
        .sampleable = true,
        .storable = true,
    ));
    if (!tmp)
        return false;

    struct pl_tex_blit_params to_tmp = *params;
    to_tmp.dst = tmp;
    bool ok = pl_tex_blit_compute(gpu, &to_tmp);
    if (ok) {
        pl_rect3d dst_rc = params->dst_rc;
        pl_rect3d_normalize(&dst_rc);
        pl_tex_blit_raster(gpu, pl_tex_blit_params(
            .src = tmp,
            .dst = params->dst,
            .src_rc = dst_rc,
            .dst_rc = dst_rc,
            .sample_mode = PL_TEX_SAMPLE_NEAREST,
        ));
    }

    pl_tex_destroy(gpu, &tmp);
    return ok;
}

void mtl_tex_blit(pl_gpu gpu, const struct pl_tex_blit_params *params)
{
    mtl_drain_callbacks(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_tex src = params->src;
    pl_tex dst = params->dst;
    struct pl_tex_metal *sp = PL_PRIV(src);
    struct pl_tex_metal *dp = PL_PRIV(dst);

    @autoreleasepool {
        id<MTLTexture> s = (__bridge id<MTLTexture>) sp->tex;
        id<MTLTexture> d = (__bridge id<MTLTexture>) dp->tex;
        if (!s || !d || !p->pending_cb) {
            PL_ERR(gpu, "Metal: blit without valid textures/command buffer");
            mtl_mark_failed(p);
            return;
        }

        pl_rect3d src_rc = params->src_rc, dst_rc = params->dst_rc;
        bool needs_shader = src->params.format != dst->params.format ||
                            pl_rect_w(src_rc) != pl_rect_w(dst_rc) ||
                            pl_rect_h(src_rc) != pl_rect_h(dst_rc) ||
                            pl_rect_d(src_rc) != pl_rect_d(dst_rc);
        if (needs_shader) {
            if (!pl_tex_blit_compute(gpu, params)) {
                int src_dims = pl_tex_params_dimension(src->params);
                int dst_dims = pl_tex_params_dimension(dst->params);
                if (src_dims == 2 && dst_dims == 2) {
                    pl_tex_blit_raster(gpu, params);
                } else if (dst_dims == 2 && mtl_blit_via_temp(gpu, params)) {
                    // Rendered through temporary storage texture above.
                } else {
                    PL_ERR(gpu, "Metal: failed to emulate non-2D texture blit");
                    return;
                }
            }
            p->pending_work = true;
            return;
        }

        // Equal signed extents: any flip is shared by both sides and cancels
        // out, so a direct normalized blit copy is correct.
        pl_rect3d_normalize(&src_rc);
        pl_rect3d_normalize(&dst_rc);

        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) {
            PL_ERR(gpu, "Metal: failed creating blit encoder for texture blit");
            mtl_mark_failed(p);
            return;
        }
        [blit copyFromTexture:s
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake((NSUInteger) src_rc.x0,
                                            (NSUInteger) src_rc.y0,
                                            (NSUInteger) src_rc.z0)
                   sourceSize:MTLSizeMake((NSUInteger) pl_rect_w(src_rc),
                                          (NSUInteger) pl_rect_h(src_rc),
                                          (NSUInteger) pl_rect_d(src_rc))
                    toTexture:d
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake((NSUInteger) dst_rc.x0,
                                            (NSUInteger) dst_rc.y0,
                                            (NSUInteger) dst_rc.z0)];
        [blit endEncoding];
        p->pending_work = true;
        metal_stamp_tex(p, src);
        metal_stamp_tex(p, dst);
    }
}

bool mtl_tex_poll(pl_gpu gpu, pl_tex tex, uint64_t timeout)
{
    mtl_drain_callbacks(gpu);
    struct pl_tex_metal *tp = PL_PRIV(tex);
    enum mtl_wait_result r = wait_resource_ex(gpu, &tp->last_gen,
                                              &tp->committed_gen, timeout);
    mtl_drain_callbacks(gpu);
    return r == MTL_WAIT_TIMEOUT;
}
