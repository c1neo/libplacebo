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

/* Metal GPU backend internals: shared types and entry points. */
#pragma once

#import <Metal/Metal.h>

// common.h must come before ../gpu.h (it defines PL_DEPRECATED_IN empty before
// config.h can define the real deprecation attribute).
#include "../common.h"
#include "../gpu.h"
#include "../glsl/spirv.h"
#include "../pl_thread.h"
#include <libplacebo/swapchain.h>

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

// Staging buffers and streaming VBO/IBO slots are retained across generations
// but bounded by the limits below. Idle trims release completed buffers larger
// than *_KEEP_SMALL and shrink toward baseline; active trims enforce budgets.
// Current-generation and in-flight memory is never released.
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

// Pooled shared-storage staging buffer for texture upload blits. `last_gen`
// records the pending_cb generation reading it; reusable once completed.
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

// Sentinel stored in a resource's last_gen/committed_gen for failed or
// discarded submissions; resources are marked at failure time.
#define MTL_FAILED_GEN UINT64_MAX

// Ring of recent failed generations for internal waits; live resources rely
// on the sentinel above for permanent failure state.
#define MTL_FAILED_GEN_RING 16

// Backend-private object; first member must be the pl_gpu_fns vtable so
// PL_PRIV(gpu) can be cast to it.
struct pl_gpu_metal {
    struct pl_gpu_fns impl;
    pl_log log;
    void *device;   // id<MTLDevice>        (bridged, +1 retained)
    void *queue;    // id<MTLCommandQueue>  (bridged, +1 retained)
    pl_spirv spirv; // GLSL → SPIR-V (shaderc/glslang); SPIR-V → MSL is ours

    // Lazily-built MTLSamplerState cache, [sample_mode][address_mode].
    void *samplers[PL_TEX_SAMPLE_MODE_COUNT][PL_TEX_ADDRESS_MODE_COUNT];

    // All encoding goes into pending_cb, which signals sync_event with
    // current_gen when committed. Resources are stamped with current_gen so CPU
    // access/destruction waits for the exact submission that last used them.
    void *pending_cb;       // id<MTLCommandBuffer> (+1 retained)
    bool pending_work;      // pending_cb has encoded GPU work since commit
    void *sync_event;       // id<MTLSharedEvent>   (+1 retained)
    uint64_t current_gen;   // generation of pending_cb (starts at 1)
    uint64_t last_committed_gen; // highest generation actually committed
    uint64_t detached_commit_gen; // committed gen with no successor CB
    struct mtl_failed_flag *cb_failed; // shared, refcounted failure flag

    // Per-command-buffer completion state filled by Metal handler threads to
    // classify recoverable command-buffer errors vs fatal device failures.
    struct mtl_cb_state **cb_states;
    size_t num_cb_states;
    size_t cap_cb_states;

    // Count of recoverable command-buffer errors reported, and the value
    // already consumed by pl_metal_recover_ex() or pl_metal_take_recovery().
    // Protected by the GPU lock.
    uint64_t recover_errors;
    uint64_t recover_consumed;

    // Ring of recent failed/discarded generations; `last_committed_failed`
    // covers the latest commit. Live resources are stamped with MTL_FAILED_GEN
    // so ring eviction cannot make a failed resource look valid.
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

    // Optional per-pass timing via Metal timestamp counters; falls back to
    // whole-command-buffer time when unsupported or sampling fails.
    void *timer_counter_set;      // id<MTLCounterSet> (+1 retained)
    bool timer_stage_sampling;    // pass-descriptor stage boundary sampling
    bool timer_draw_sampling;     // encoder draw boundary sampling (render)
    bool timer_dispatch_sampling; // encoder dispatch boundary (compute)
    bool timer_blit_sampling;     // encoder blit boundary sampling
    bool timer_sampling_failed;   // permanent latch after allocation failure
    bool timer_force_fallback;    // test-only override; never clears failure

    // Completed sample buffers recycled across generations; handlers return
    // them after resolving. The lock protects handler/render-thread access.
    atomic_flag timer_pool_lock;
    void *timer_pool_buffers[MTL_TIMER_POOL_MAX];
    unsigned num_timer_pool_buffers;

    // Timers and sample-buffer segments for the current pending_cb; both
    // transfer to a completion handler on commit.
    struct mtl_timer_entry *pending_timers;
    size_t num_pending_timers;
    size_t cap_pending_timers;
    struct mtl_timer_segment *timer_segments;
    size_t num_timer_segments;
    size_t cap_timer_segments;

    // Deferred callbacks (p->lock); handlers only mark tasks ready.
    struct mtl_callback_task *callbacks_head;
    struct mtl_callback_task *callbacks_tail;
    // Ready tasks detached for delivery outside p->lock.
    struct mtl_callback_task *deliver_head;
    struct mtl_callback_task *deliver_tail;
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

    // External-texture caches/entries (tex_cache.m); cleared on gpu destroy.
    struct pl_metal_tex_cache_t *tex_caches;
    struct mtl_tex_cache_entry *tex_cache_entries;

    bool failed;            // permanent backend failure
    bool is_failed;         // alias kept for source compatibility

    struct mtl_shader_cache *shader_cache; // compiled objects (gpu_pass.m)

    // Recursive GPU lock; lock_depth counts owner recursion for wait release.
    // Never held across user callbacks.
    pl_mutex lock;
    int lock_depth;

    // Serializes callback delivery; never held with p->lock.
    pl_mutex callback_lock;
    bool callback_running; // protected by p->lock
    bool destroying;       // teardown started; new GPU work is rejected
    int active_frames;     // started swapchain frames (protected by p->lock)
    int live_swapchains;   // live swapchains (protected by p->lock)
    int num_fx;            // live MetalFX scalers (protected by p->lock)

    // In-flight creators/operations; destruction waits for zero.
    pl_mutex ops_lock;
    pl_cond ops_cond;
    int active_ops;        // protected by ops_lock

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

// Per-texture private: owned MTLTexture and generation stamps for waits.
struct pl_tex_metal {
    void *tex;          // id<MTLTexture> (+1 retained)
    uint64_t last_gen;      // latest (possibly pending) GPU touch or sentinel
    uint64_t committed_gen; // last committed GPU touch (for restoring pending)
    struct pl_tex_metal *prev, *next;
    struct pl_gpu_metal *owner; // gpu while linked in its live-resource list
    bool linked;
    void *cache_entry;  // owning pl_metal_tex_cache entry, if acquired from one
};

// Per-buffer private. Shared-storage MTLBuffer is host-coherent on Apple
// unified memory, so pl_buf.data points straight at [buf contents].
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
    NSUInteger max_threads_per_threadgroup;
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

// Internal creation entry point. `mtl_device`/`mtl_queue` are bridged ObjC
// pointers retained by the gpu; returns NULL on failure.
pl_gpu pl_gpu_create_metal(pl_log log, void *mtl_device, void *mtl_queue);

// Format table setup (formats.m). Takes the mutable in-construction gpu.
void    mtl_setup_formats(struct pl_gpu_t *gpu);
size_t  mtl_max_texel_size(void);

// Synchronization helpers (gpu.m). Exposed for swapchain.m compatibility.
enum mtl_wait_result {
    MTL_WAIT_TIMEOUT = 0, // still in flight / timed out
    MTL_WAIT_DONE    = 1, // completed successfully
    MTL_WAIT_FAILED  = 2, // terminal failure (failed/discarded or fatal GPU)
};

bool    metal_advance_cmd_buffer(struct pl_gpu_metal *p, bool wait);
bool    metal_wait_gen(struct pl_gpu_metal *p, uint64_t gen, uint64_t timeout);
enum mtl_wait_result metal_wait_gen_ex(struct pl_gpu_metal *p, uint64_t gen,
                                       uint64_t timeout);
bool    metal_gen_failed(const struct pl_gpu_metal *p, uint64_t gen);
bool    metal_gen_tracked(const struct pl_gpu_metal *p, uint64_t gen);
bool    metal_resource_busy(struct pl_gpu_metal *p, uint64_t last_gen);
enum mtl_recovery_status {
    MTL_RECOVERY_NONE = 0,
    MTL_RECOVERY_RECOVERED,
    MTL_RECOVERY_FAILED,
};
bool    mtl_gpu_recover(pl_gpu gpu);
bool    mtl_gpu_recover_ex(pl_gpu gpu, bool *recovered);
enum mtl_recovery_status mtl_gpu_take_recovery(pl_gpu gpu);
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

// pl_gpu_fns implementations (gpu.m / gpu_tex.m / gpu_pass.m).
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

// Per-operation timer registration (gpu.m). `begin` reserves sample indices
// (or a fallback entry) and returns a token for the encoder; failures cancel
// registration. The first timed op per timer per pending command buffer wins.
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

// Introspection/test seam for per-pass timer support; force-fallback cannot
// clear the permanent sampling-failure latch.
bool mtl_timer_per_pass_supported(pl_gpu gpu);
void mtl_timer_force_fallback(pl_gpu gpu, bool force);

// Recursive GPU lock helpers (gpu.m); pair on the same thread.
void    mtl_gpu_lock(struct pl_gpu_metal *p);
void    mtl_gpu_unlock(struct pl_gpu_metal *p);

// Active-operation refs for construction/publication; destroy waits for zero.
bool    mtl_gpu_op_begin(pl_gpu gpu);
void    mtl_gpu_op_end(pl_gpu gpu);
// True while executing a user callback on the current thread.
bool    mtl_gpu_in_callback(void);

// Queue callback after pending command buffer completion (p->lock held).
void    mtl_callback_add(pl_gpu gpu, void (*callback)(void *), void *priv);
// Queue an already-ready callback through the same serialized path.
void    mtl_callback_add_ready(pl_gpu gpu, void (*callback)(void *), void *priv);
// Move ready callbacks to the delivery queue (p->lock held).
void    mtl_drain_callbacks(pl_gpu gpu);
// Deliver detached callbacks outside p->lock without blocking on another
// runner; skipped if the current thread holds a swapchain lock.
void    mtl_callbacks_pump(pl_gpu gpu);
// True if the current thread holds any swapchain lock.
bool    mtl_any_swapchain_locked(void);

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
