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

/* Metal GPU backend for libplacebo — internal header.
 * Shared types + internal entry points for the Metal pl_gpu backend.
 */
#pragma once

#import <Metal/Metal.h>

// common.h must come before ../gpu.h (it defines PL_DEPRECATED_IN empty before
// config.h can define the real deprecation attribute).
#include "../common.h"
#include "../gpu.h"
#include "../glsl/spirv.h"
#include <libplacebo/swapchain.h>

// Backend-private object. First member MUST be the pl_gpu_fns vtable so that
// PL_PRIV(gpu) can be cast to it (same convention as struct pl_gl).
struct mtl_failed_flag {
    _Atomic(int) refs;
    _Atomic(int) failed;
    _Atomic(int) pending_timers; // committed timer completion handlers
};

struct mtl_stream_slot {
    void *buf;      // id<MTLBuffer> (+1 owned)
    size_t size;
    size_t used;
    uint64_t last_gen; // generation that last uploaded into this slot
};

struct mtl_stream_buf {
    struct mtl_stream_slot *slots; // usually a small 3-slot generation ring
    size_t num_slots; // array length including empty holes
    size_t cap_slots;
    size_t live_slots; // non-empty slots
    size_t live_bytes; // sum of live slot buffer sizes
    unsigned next;  // round-robin slot selection hint
};

// ---- temporary upload memory policy -------------------------------------
//
// Staging buffers and streaming VBO/IBO slots are retained across generations
// to avoid per-frame allocation churn, but only up to bounded counts/bytes:
//  - Staging buffers: idle finish releases completed buffers larger than
//    MTL_STAGE_KEEP_SMALL, and both idle and active trims drop completed
//    non-current buffers until live count <= MTL_STAGE_POOL_MAX and live bytes
//    <= MTL_STAGE_RETAINED_BUDGET (min(POOL_BUDGET, MAX*KEEP_SMALL)).
//    Current-generation and in-flight buffers are never released.
//  - Streaming VBO/IBO rings: idle finish releases completed buffers larger
//    than MTL_STREAM_KEEP_SMALL and reduces live slots to
//    MTL_STREAM_BASE_SLOTS; active trims reduce completed slot bytes to
//    MTL_STREAM_POOL_BUDGET while preserving current/in-flight slots.
//  - Trim compacts slot/buffer arrays; the idle paths also shrink array
//    capacity back toward the retained live count.
#define MTL_STAGE_POOL_MAX            6
#define MTL_STAGE_KEEP_SMALL   (256u << 10)
#define MTL_STAGE_POOL_BUDGET  (64u << 20)
#define MTL_STAGE_RETAINED_BUDGET                                      \
    PL_MIN((size_t) MTL_STAGE_POOL_BUDGET,                             \
           (size_t) MTL_STAGE_POOL_MAX * MTL_STAGE_KEEP_SMALL)
#define MTL_STAGE_ALIGNMENT    256
#define MTL_STAGE_MIN_CAPACITY (64u << 10)
#define MTL_STAGE_HEADROOM     (1u << 20)
#define MTL_STREAM_BASE_SLOTS         3
#define MTL_STREAM_KEEP_SMALL  (256u << 10)
#define MTL_STREAM_POOL_BUDGET (16u << 20)

// Internal introspection for trim/regression tests.
struct mtl_upload_memory_stats {
    size_t stage_bufs;       // live pooled staging buffers
    size_t stage_bytes;      // sum of their capacities
    size_t stream_slots;     // live VBO+IBO ring slots (holes excluded)
    size_t stream_cap_slots; // allocated VBO+IBO slot-array capacity
    size_t stream_bytes;     // sum of live VBO+IBO slot buffer sizes
};

// Pooled shared-storage staging buffer used to feed texture upload blits.
// Each entry records the generation whose pending_cb reads its contents so
// the CPU can reuse it only once that generation has completed.
struct mtl_stage_buf {
    void *buf;          // id<MTLBuffer> (+1 owned by the pool)
    size_t capacity;
    size_t used;        // bump offset within last_gen
    uint64_t last_gen;  // generation reading this buffer (0 = free)
};

struct pl_timer_t;
struct mtl_callback_task;
struct mtl_tex_cache_entry;
struct pl_metal_tex_cache_t;
struct mtl_timer_entry;
struct mtl_timer_segment;
struct mtl_cb_state;
struct pl_tex_metal;
struct pl_buf_metal;
struct mtl_shader_cache;

// Bounded pool of completed counter sample buffers (see gpu.m).
#define MTL_TIMER_POOL_MAX 4

// Sentinel stored in a resource's last_gen when its submission failed or was
// discarded. Resources are marked at failure time so failed-generation state
// does not need to be retained forever.
#define MTL_FAILED_GEN UINT64_MAX

// Bounded recent failed-generation history (ring). Resources keep long-term
// safety via the sentinel above; this ring covers recent/internal waits.
#define MTL_FAILED_GEN_RING 16

struct pl_gpu_metal {
    struct pl_gpu_fns impl;
    pl_log log;
    void *device;   // id<MTLDevice>        (bridged, +1 retained)
    void *queue;    // id<MTLCommandQueue>  (bridged, +1 retained)
    pl_spirv spirv; // GLSL → SPIR-V (shaderc/glslang); SPIR-V → MSL is ours

    // Lazily-built MTLSamplerState cache, [sample_mode][address_mode].
    void *samplers[PL_TEX_SAMPLE_MODE_COUNT][PL_TEX_ADDRESS_MODE_COUNT];

    // Batching + synchronization. All command encoding goes into pending_cb;
    // when it is committed it signals sync_event with current_gen. Every
    // resource touched is stamped with current_gen so CPU access/destruction
    // can wait for the exact submission that last used it.
    void *pending_cb;       // id<MTLCommandBuffer> (+1 retained)
    bool pending_work;      // pending_cb has encoded GPU work since commit
    void *sync_event;       // id<MTLSharedEvent>   (+1 retained)
    uint64_t current_gen;   // generation of pending_cb (starts at 1)
    uint64_t last_committed_gen; // highest generation actually committed
    uint64_t detached_commit_gen; // committed gen with no successor CB
    struct mtl_failed_flag *cb_failed; // shared, refcounted failure flag

    // Per-command-buffer completion state, used to distinguish recoverable
    // command-buffer errors from fatal device failures without touching the
    // gpu from Metal's completion-handler threads.
    struct mtl_cb_state **cb_states;
    size_t num_cb_states;
    size_t cap_cb_states;

    // Bounded ring of recent failed/discarded generations, plus whether the
    // latest committed generation failed. Live resources are stamped with
    // MTL_FAILED_GEN at failure time, so evicting old ring entries never makes
    // a live failed resource look successful.
    uint64_t failed_gens[MTL_FAILED_GEN_RING];
    unsigned failed_gen_head;
    unsigned num_failed_gens;
    bool last_committed_failed;

    // Live resource lists used to mark failed generations on their owners.
    struct pl_tex_metal *texs_head;
    struct pl_buf_metal *bufs_head;

    // Internal test-only fault injection (never part of the public API).
    int test_fail_cmd_buffers;
    bool test_fail_device;
    bool test_hold_cb_error;
    bool test_hold_cb_success;
    void (*test_wait_cb)(struct pl_gpu_metal *p, void *priv);
    void *test_wait_priv;
    // Test/diagnostic seams: blocking CPU waits on GPU completion and an
    // injected failure for the next command-buffer allocation.
    uint64_t cpu_waits;
    bool test_fail_next_cb;

    // Streaming VBO/IBO buffers for inline vertex/index data.
    struct mtl_stream_buf vbuf, ibuf;

    // Optional per-pass GPU timing via Metal hardware timestamp counters.
    // Counter set/capabilities are resolved once at creation; sample buffers
    // are allocated per pending command-buffer generation when needed and
    // completed buffers are recycled through a small bounded pool. When
    // unsupported (or sampling fails), timers fall back to whole-command-buffer
    // time.
    void *timer_counter_set;      // id<MTLCounterSet> (+1 retained)
    bool timer_stage_sampling;    // pass-descriptor stage boundary sampling
    bool timer_draw_sampling;     // encoder draw boundary sampling (render)
    bool timer_dispatch_sampling; // encoder dispatch boundary (compute)
    bool timer_blit_sampling;     // encoder blit boundary sampling
    bool timer_sampling_failed;   // permanent latch after allocation failure
    bool timer_force_fallback;    // test-only override; never clears failure

    // Completed sample buffers recycled across command-buffer generations.
    // Completion handlers return buffers here after resolving them; the lock
    // protects concurrent handler/render-thread access.
    atomic_flag timer_pool_lock;
    void *timer_pool_buffers[MTL_TIMER_POOL_MAX];
    unsigned num_timer_pool_buffers;

    // Timers used by the current pending_cb, plus the counter sample-buffer
    // segments filled while encoding that command buffer. Both are
    // transferred to a completion handler when the command buffer is
    // committed.
    struct mtl_timer_entry *pending_timers;
    size_t num_pending_timers;
    size_t cap_pending_timers;
    struct mtl_timer_segment *timer_segments;
    size_t num_timer_segments;
    size_t cap_timer_segments;

    // Deferred asynchronous upload callbacks. Only the render thread mutates
    // the list; completion handlers just mark their tasks ready.
    struct mtl_callback_task *callbacks_head;
    struct mtl_callback_task *callbacks_tail;
    struct mtl_callback_task **cb_callbacks;
    size_t num_cb_callbacks;
    size_t cap_cb_callbacks;

    // Reusable staging buffers for asynchronous texture uploads (gpu_tex.m).
    struct mtl_stage_buf *stage_bufs;
    size_t num_stage_bufs; // array length including empty holes
    size_t cap_stage_bufs;
    size_t stage_live_count; // live entries in stage_bufs (fast-path check)
    size_t stage_live_bytes; // sum of live entry capacities
    size_t stage_noncurrent_count; // live entries with last_gen != current_gen
    bool stage_noop_valid; // active trim found no eligible completed entries
    uint64_t stage_noop_gen;
    uint64_t stage_noop_signal;
    size_t stage_noop_noncurrent;

    // Live external-texture caches/entries (tex_cache.m), invalidated when
    // the gpu is destroyed.
    struct pl_metal_tex_cache_t *tex_caches;
    struct mtl_tex_cache_entry *tex_cache_entries;

    bool failed;            // permanent backend failure
    bool is_failed;         // alias kept for source compatibility

    struct mtl_shader_cache *shader_cache; // compiled Metal objects (gpu_pass.m)

    struct pl_metal_t *metal; // owning public wrapper, for pl_metal_get()
};

static inline id<MTLDevice> mtl_device(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    return (__bridge id<MTLDevice>) p->device;
}

static inline id<MTLCommandQueue> mtl_queue(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    return (__bridge id<MTLCommandQueue>) p->queue;
}

static inline uint64_t metal_cpu_waits(pl_gpu gpu)
{
    return ((struct pl_gpu_metal *) PL_PRIV(gpu))->cpu_waits;
}

// Per-format private: MTL pixel format + vertex format. Attached via PL_PRIV.
struct mtl_format_priv {
    MTLPixelFormat mtl;
    MTLVertexFormat vtx;
};

static inline MTLPixelFormat mtl_fmt(pl_fmt fmt)
{
    const struct mtl_format_priv *fp = PL_PRIV(fmt);
    return fp->mtl;
}

static inline MTLVertexFormat mtl_vertex_fmt(pl_fmt fmt)
{
    const struct mtl_format_priv *fp = PL_PRIV(fmt);
    return fp->vtx;
}

// Per-texture private. Holds the MTLTexture (+1) and the last generation
// that touched it (for synchronization/waits).
struct pl_tex_metal {
    void *tex;          // id<MTLTexture> (+1 retained)
    uint64_t last_gen;      // latest (possibly pending) GPU touch or sentinel
    uint64_t committed_gen; // last committed GPU touch (for restoring pending)
    struct pl_tex_metal *prev, *next;
    struct pl_gpu_metal *owner; // gpu while linked in its live-resource list
    bool linked;
    void *cache_entry;  // owning pl_metal_tex_cache entry, if acquired from one
};

// Per-buffer private. MTLBuffer is Shared-storage (host-coherent on Apple
// unified memory), so pl_buf.data points straight at [buf contents].
struct pl_buf_metal {
    void *buf;          // id<MTLBuffer> (+1 retained)
    void *texel_tex;    // id<MTLTexture> texture-buffer view (+1 retained)
    uint64_t last_gen;      // latest (possibly pending) GPU touch or sentinel
    uint64_t committed_gen; // last committed GPU touch (for restoring pending)
    struct pl_buf_metal *prev, *next;
    struct pl_gpu_metal *owner;
    bool linked;
};

// Per-pass private. One of render_pso / compute_pso is set.
struct pl_pass_metal {
    void *render_pso;       // id<MTLRenderPipelineState> (+1 retained)
    void *compute_pso;      // id<MTLComputePipelineState> (+1 retained)
    int push_constant_slot; // MSL [[buffer(N)]] for push consts, -1 if none
    int compute_threads[3]; // threadgroup size from GLSL local_size
    NSUInteger max_threads_per_threadgroup; // cached pso.maxTotalThreadsPerThreadgroup
};

// Diagnostic counters for the per-GPU compiled shader/pipeline cache.
struct mtl_shader_cache_stats {
    uint64_t stage_lookups;
    uint64_t stage_hits;
    uint64_t stage_misses;
    uint64_t library_compiles;
    uint64_t pipeline_lookups;
    uint64_t pipeline_hits;
    uint64_t pipeline_misses;
    uint64_t pipeline_compiles;
    uint64_t evictions;
    uint64_t invalidations;
    uint64_t archive_adds;
    uint64_t archive_loads;
    uint64_t archive_saves;
    uint64_t archive_conflicts;
    uint64_t archive_errors;
    uint64_t stage_entries;
    uint64_t pipeline_entries;
    uint64_t stage_capacity;
    uint64_t pipeline_capacity;
    uint64_t key_version;
    bool archive_active;
};

// Internal creation entry point. `mtl_device`/`mtl_queue` are opaque ObjC
// pointers (bridged from id<MTLDevice>/id<MTLCommandQueue>), retained by the
// created gpu. Returns a finalized pl_gpu or NULL on failure.
pl_gpu pl_gpu_create_metal(pl_log log, void *mtl_device, void *mtl_queue);

// Format table setup (formats.m). Takes the mutable in-construction gpu.
void    mtl_setup_formats(struct pl_gpu_t *gpu);
size_t  mtl_max_texel_size(void);

// Synchronization helpers (gpu.m). Exposed for swapchain.m compatibility.
enum mtl_wait_result {
    MTL_WAIT_TIMEOUT = 0, // still in flight / timed out
    MTL_WAIT_DONE    = 1, // completed successfully
    MTL_WAIT_FAILED  = 2, // terminal failure (failed/discarded gen or fatal GPU)
};

bool    metal_advance_cmd_buffer(struct pl_gpu_metal *p, bool wait);
bool    metal_wait_gen(struct pl_gpu_metal *p, uint64_t gen, uint64_t timeout);
enum mtl_wait_result metal_wait_gen_ex(struct pl_gpu_metal *p, uint64_t gen,
                                       uint64_t timeout);
bool    metal_gen_failed(const struct pl_gpu_metal *p, uint64_t gen);
bool    metal_gen_tracked(const struct pl_gpu_metal *p, uint64_t gen);
bool    metal_resource_busy(struct pl_gpu_metal *p, uint64_t last_gen);
bool    mtl_gpu_recover(pl_gpu gpu);
void    mtl_wait_all_committed(struct pl_gpu_metal *p);

// Live-resource list helpers (gpu_tex.m).
void    mtl_tex_link(struct pl_gpu_metal *p, struct pl_tex_metal *tp);
void    mtl_tex_unlink(struct pl_gpu_metal *p, struct pl_tex_metal *tp);
void    mtl_buf_link(struct pl_gpu_metal *p, struct pl_buf_metal *bp);
void    mtl_buf_unlink(struct pl_gpu_metal *p, struct pl_buf_metal *bp);

// Internal fault-injection seams for the Metal tests (not public API).
void    mtl_test_inject_cb_error(struct pl_gpu_metal *p, int count);
void    mtl_test_inject_device_error(struct pl_gpu_metal *p);
void    mtl_test_inject_deferred_cb_error(struct pl_gpu_metal *p);
bool    mtl_test_deferred_cb_error_ready(struct pl_gpu_metal *p);
void    mtl_test_publish_deferred_cb_error(struct pl_gpu_metal *p);
void    mtl_test_inject_deferred_cb_success(struct pl_gpu_metal *p);
bool    mtl_test_deferred_cb_success_ready(struct pl_gpu_metal *p);
void    mtl_test_publish_deferred_cb_success(struct pl_gpu_metal *p);
void    mtl_test_set_wait_hook(struct pl_gpu_metal *p,
                               void (*cb)(struct pl_gpu_metal *, void *),
                               void *priv);
bool    mtl_test_cb_error_is_fatal(void *ns_error);
static inline bool metal_is_failed(struct pl_gpu_metal *p)
{
    if (p->failed || p->is_failed)
        return true;
    if (p->cb_failed && atomic_load_explicit(&p->cb_failed->failed,
                                             memory_order_acquire))
        return true;
    return false;
}
void    mtl_mark_failed(struct pl_gpu_metal *p);
void    mtl_check_failed(struct pl_gpu_metal *p);

static inline void metal_stamp_buf(struct pl_gpu_metal *p, pl_buf buf)
{
    struct pl_buf_metal *bp = PL_PRIV(buf);
    if (bp->last_gen == p->current_gen)
        return;
    bp->committed_gen = bp->last_gen;
    bp->last_gen = p->current_gen;
}

static inline void metal_stamp_tex(struct pl_gpu_metal *p, pl_tex tex)
{
    struct pl_tex_metal *tp = PL_PRIV(tex);
    if (tp->last_gen == p->current_gen)
        return;
    tp->committed_gen = tp->last_gen;
    tp->last_gen = p->current_gen;
}

// pl_gpu_fns slot implementations (defined across gpu.m / gpu_tex.m / gpu_pass.m).
void    mtl_gpu_destroy(pl_gpu);
bool    mtl_gpu_is_failed(pl_gpu);
pl_tex  mtl_tex_create(pl_gpu, const struct pl_tex_params *);
void    mtl_tex_destroy(pl_gpu, pl_tex);
void    mtl_tex_free_raw(pl_tex);
pl_tex  mtl_tex_wrap_external(pl_gpu, void *mtl_texture, pl_fmt fmt,
                              const char *debug_tag);
void    mtl_tex_cache_destroy_tex(pl_tex);
void    mtl_tex_caches_gpu_destroy(struct pl_gpu_metal *p);
void    mtl_tex_invalidate(pl_gpu, pl_tex);
void    mtl_tex_clear_ex(pl_gpu, pl_tex, const union pl_clear_color);
void    mtl_tex_blit(pl_gpu, const struct pl_tex_blit_params *);
bool    mtl_tex_upload(pl_gpu, const struct pl_tex_transfer_params *);
bool    mtl_tex_download(pl_gpu, const struct pl_tex_transfer_params *);
bool    mtl_tex_poll(pl_gpu, pl_tex, uint64_t timeout);
pl_buf  mtl_buf_create(pl_gpu, const struct pl_buf_params *);
void    mtl_buf_destroy(pl_gpu, pl_buf);
void    mtl_buf_write(pl_gpu, pl_buf, size_t offset, const void *src, size_t size);
bool    mtl_buf_read(pl_gpu, pl_buf, size_t offset, void *dst, size_t size);
void    mtl_buf_copy(pl_gpu, pl_buf dst, size_t dst_offset,
                       pl_buf src, size_t src_offset, size_t size);
bool    mtl_buf_poll(pl_gpu, pl_buf, uint64_t timeout);
int     mtl_desc_namespace(pl_gpu, enum pl_desc_type type);
pl_pass mtl_pass_create(pl_gpu, const struct pl_pass_params *);
void    mtl_pass_destroy(pl_gpu, pl_pass);
void    mtl_pass_run(pl_gpu, const struct pl_pass_run_params *);
void    mtl_pass_cache_invalidate(pl_gpu);
void    mtl_pass_cache_invalidate_priv(struct pl_gpu_metal *p);
void    mtl_pass_cache_on_failure_priv(struct pl_gpu_metal *p);
void    mtl_pass_cache_destroy(pl_gpu);
// Internal cache diagnostics/test seams (gpu_pass.m).
void    mtl_pass_cache_get_stats(pl_gpu, struct mtl_shader_cache_stats *out);
void    mtl_pass_cache_set_key_version(pl_gpu, uint64_t version);
void    mtl_pass_cache_set_archive_dir(pl_gpu, const char *dir);
void    mtl_pass_cache_set_capacity_for_test(pl_gpu, uint64_t stage_cap,
                                             uint64_t pipe_cap);
void    mtl_pass_cache_test_fail_next_archive_add(pl_gpu);
void    mtl_pass_cache_test_fail_next_entry_rename(pl_gpu);
bool    mtl_pass_cache_test_peek_stage(pl_gpu, void **library, void **function);
const char *mtl_pass_cache_archive_path(pl_gpu);
void    mtl_gpu_finish(pl_gpu);
void    mtl_gpu_flush(pl_gpu);

// Per-operation GPU timer registration (gpu.m). `begin` reserves timestamp
// sample indices (or marks a whole-command-buffer fallback entry) and returns
// a token used to attach/sample the encoder; failures cancel registration.
// The first timed operation for a timer in a pending command buffer owns its
// sample; reusing the same timer again in the same batch is a no-op.
enum mtl_timer_op_kind {
    MTL_TIMER_OP_RENDER = 0,
    MTL_TIMER_OP_COMPUTE,
    MTL_TIMER_OP_BLIT,
};

enum mtl_timer_sample_mode {
    MTL_TIMER_SAMPLE_NONE = 0, // whole-command-buffer timing fallback
    MTL_TIMER_SAMPLE_STAGE,    // pass-descriptor stage-boundary samples
    MTL_TIMER_SAMPLE_ENCODER,  // encoder sampleCountersInBuffer samples
};

struct mtl_timer_op {
    struct pl_timer_t *timer;
    void *sample_buffer; // id<MTLCounterSampleBuffer> borrowed
    unsigned start_index;
    unsigned end_index;
    unsigned entry_index;
    enum mtl_timer_sample_mode mode;
    bool registered;
};

struct mtl_timer_op mtl_timer_op_begin(pl_gpu gpu, pl_timer timer,
                                       enum mtl_timer_op_kind kind);
void mtl_timer_op_cancel(pl_gpu gpu, struct mtl_timer_op *op);
bool mtl_timer_op_attach_render(pl_gpu gpu, const struct mtl_timer_op *op,
                                MTLRenderPassDescriptor *rpd);
bool mtl_timer_op_attach_compute(pl_gpu gpu, const struct mtl_timer_op *op,
                                 MTLComputePassDescriptor *cpd);
bool mtl_timer_op_attach_blit(pl_gpu gpu, const struct mtl_timer_op *op,
                              MTLBlitPassDescriptor *bpd);
void mtl_timer_op_sample_render(const struct mtl_timer_op *op,
                                id<MTLRenderCommandEncoder> enc, bool end);
void mtl_timer_op_sample_compute(const struct mtl_timer_op *op,
                                 id<MTLComputeCommandEncoder> enc, bool end);
void mtl_timer_op_sample_blit(const struct mtl_timer_op *op,
                              id<MTLBlitCommandEncoder> enc, bool end);

// Internal introspection/test seam: whether render-pass timers can use
// per-pass counters, and a temporary fallback override (it cannot clear the
// permanent allocation-failure latch).
bool mtl_timer_per_pass_supported(pl_gpu gpu);
void mtl_timer_force_fallback(pl_gpu gpu, bool force);

// Queue an asynchronous operation callback to fire after the current pending
// command buffer completes. Must be drained on the render thread (gpu.m).
void    mtl_callback_add(pl_gpu gpu, void (*callback)(void *), void *priv);
void    mtl_drain_callbacks(pl_gpu gpu);

// Release all pooled upload staging buffers (gpu_tex.m).
void    mtl_stage_pool_destroy(struct pl_gpu_metal *p);
void    mtl_stage_pool_generation_advanced(struct pl_gpu_metal *p);

// Trim completed staging buffers: idle releases oversized entries, otherwise
// enforces the completed-buffer byte budget without touching current-gen work.
void    mtl_stage_pool_trim(struct pl_gpu_metal *p, bool idle);

// Trim pooled staging buffers + streaming VBO/IBO rings (gpu.m/gpu_tex.m).
// `idle` performs the strict finish-time trim; false only enforces budgets.
void    mtl_upload_memory_trim(struct pl_gpu_metal *p, bool idle);
void    mtl_upload_memory_stats(struct pl_gpu_metal *p,
                                struct mtl_upload_memory_stats *out);

// Streaming buffer upload helper (gpu_pass.m / gpu_tex.m).
void   *mtl_stream_upload(pl_gpu gpu, struct mtl_stream_buf *stream,
                          const void *data, size_t size, size_t *out_offset);
