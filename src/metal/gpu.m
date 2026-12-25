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

/* Metal GPU backend: gpu object, synchronization and vtable.
 * Encoding batches into one pending MTLCommandBuffer, synchronized via
 * generation-stamped resources and an MTLSharedEvent. Manual MRC (no ARC).
 * Public entries serialize on a recursive lock; callbacks run unlocked.
 */

#import <Metal/Metal.h>

#include <stdatomic.h>
#include <time.h>
#include <unistd.h>

#include "gpu.h"

static const struct pl_gpu_fns pl_fns_metal;

static void mtl_timer_commit_pending(struct pl_gpu_metal *p,
                                     id<MTLCommandBuffer> cb,
                                     bool simulated_error);
static void mtl_timers_discard_pending(struct pl_gpu_metal *p);
static void mtl_wait_pending_timers(struct pl_gpu_metal *p);
static void mtl_wait_detached_commit(struct pl_gpu_metal *p);
static void mtl_callback_commit_pending(struct pl_gpu_metal *p,
                                        id<MTLCommandBuffer> cb);
static void mtl_callbacks_discard_pending(struct pl_gpu_metal *p);
static bool mtl_process_cb_errors(struct pl_gpu_metal *p);

static void mtl_record_failed_gen(struct pl_gpu_metal *p, uint64_t gen);
static void mtl_callbacks_collect_locked(struct pl_gpu_metal *p, bool force);
static void mtl_callbacks_drain_all(pl_gpu gpu);

// Current thread's active user callback owner, if any.
static _Thread_local struct pl_gpu_metal *mtl_tls_callback_owner;

// Current thread's active GPU operation references.
#define MTL_TLS_OP_MAX 8
struct mtl_tls_op {
    struct pl_gpu_metal *p;
    int depth;
};
static _Thread_local struct mtl_tls_op mtl_tls_ops[MTL_TLS_OP_MAX];
static _Thread_local int mtl_tls_num_ops;

static void mtl_tls_op_push(struct pl_gpu_metal *p)
{
    for (int i = 0; i < mtl_tls_num_ops; i++) {
        if (mtl_tls_ops[i].p == p) {
            mtl_tls_ops[i].depth++;
            return;
        }
    }
    pl_assert(mtl_tls_num_ops < MTL_TLS_OP_MAX);
    mtl_tls_ops[mtl_tls_num_ops++] =
        (struct mtl_tls_op) { .p = p, .depth = 1 };
}

static void mtl_tls_op_pop(struct pl_gpu_metal *p)
{
    for (int i = 0; i < mtl_tls_num_ops; i++) {
        if (mtl_tls_ops[i].p != p)
            continue;
        if (--mtl_tls_ops[i].depth == 0) {
            mtl_tls_ops[i] = mtl_tls_ops[--mtl_tls_num_ops];
        }
        return;
    }
    pl_assert(false);
}

static bool mtl_tls_in_op(struct pl_gpu_metal *p)
{
    for (int i = 0; i < mtl_tls_num_ops; i++) {
        if (mtl_tls_ops[i].p == p && mtl_tls_ops[i].depth > 0)
            return true;
    }
    return false;
}

void mtl_gpu_lock(struct pl_gpu_metal *p)
{
    pl_mutex_lock(&p->lock);
    p->lock_depth++;
}

void mtl_gpu_unlock(struct pl_gpu_metal *p)
{
    pl_assert(p->lock_depth > 0);
    p->lock_depth--;
    pl_mutex_unlock(&p->lock);
}

// Release all recursion levels for a blocking wait; reacquire before using p.
static int mtl_gpu_suspend(struct pl_gpu_metal *p)
{
    int depth = p->lock_depth;
    if (!depth)
        return 0;
    p->lock_depth = 0;
    for (int i = 0; i < depth; i++)
        pl_mutex_unlock(&p->lock);
    return depth;
}

static void mtl_gpu_resume(struct pl_gpu_metal *p, int depth)
{
    if (!depth)
        return;
    for (int i = 0; i < depth; i++)
        pl_mutex_lock(&p->lock);
    p->lock_depth = depth;
}

bool mtl_gpu_in_callback(void)
{
    return mtl_tls_callback_owner != NULL;
}

bool mtl_gpu_op_begin(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_gpu_lock(p);
    if (p->destroying) {
        mtl_gpu_unlock(p);
        return false;
    }
    pl_mutex_lock(&p->ops_lock);
    p->active_ops++;
    pl_mutex_unlock(&p->ops_lock);
    mtl_tls_op_push(p);
    mtl_gpu_unlock(p);
    return true;
}

void mtl_gpu_op_end(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_tls_op_pop(p);
    pl_mutex_lock(&p->ops_lock);
    pl_assert(p->active_ops > 0);
    p->active_ops--;
    if (p->active_ops == 0)
        pl_cond_broadcast(&p->ops_cond);
    pl_mutex_unlock(&p->ops_lock);
}

static bool mtl_gpu_destroy_begin(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (mtl_tls_callback_owner == p || mtl_any_swapchain_locked() ||
        mtl_tls_in_op(p))
        return false;

    for (;;) {
        // Wait for in-flight creators/operations to publish.
        pl_mutex_lock(&p->ops_lock);
        while (p->active_ops > 0)
            pl_cond_wait(&p->ops_cond, &p->ops_lock);
        pl_mutex_unlock(&p->ops_lock);

        mtl_gpu_lock(p);
        if (p->destroying || p->active_frames > 0 ||
            p->live_swapchains > 0 || p->num_fx > 0 ||
            p->callback_running)
        {
            mtl_gpu_unlock(p);
            return false;
        }
        // Recheck under ops_lock before marking destroying.
        pl_mutex_lock(&p->ops_lock);
        if (p->active_ops > 0) {
            pl_mutex_unlock(&p->ops_lock);
            mtl_gpu_unlock(p);
            continue;
        }
        p->destroying = true;
        pl_mutex_unlock(&p->ops_lock);
        mtl_gpu_unlock(p);
        return true;
    }
}

static struct mtl_failed_flag *mtl_failed_create(void)
{
    struct mtl_failed_flag *f = malloc(sizeof(*f));
    if (!f)
        return NULL;
    atomic_init(&f->refs, 1);
    atomic_init(&f->failed, 0);
    atomic_init(&f->pending_timers, 0);
    return f;
}

static void mtl_failed_retain(struct mtl_failed_flag *f)
{
    if (f)
        atomic_fetch_add_explicit(&f->refs, 1, memory_order_relaxed);
}

static void mtl_failed_release(struct mtl_failed_flag *f)
{
    if (!f)
        return;
    if (atomic_fetch_sub_explicit(&f->refs, 1, memory_order_acq_rel) == 1)
        free(f);
}

void mtl_mark_failed(struct pl_gpu_metal *p)
{
    bool newly_failed = !p->failed && !p->is_failed;
    p->failed = true;
    p->is_failed = true;
    if (p->cb_failed)
        atomic_store_explicit(&p->cb_failed->failed, 1, memory_order_release);
    // Compiled objects may be tied to the failed device state. Drop them so a
    // later pass creation recompiles instead of reusing stale pipeline state.
    if (newly_failed)
        mtl_pass_cache_on_failure_priv(p);
}

void mtl_check_failed(struct pl_gpu_metal *p)
{
    if (p->failed || p->is_failed)
        return;
    if (p->cb_failed &&
        atomic_load_explicit(&p->cb_failed->failed, memory_order_acquire))
    {
        mtl_mark_failed(p);
    }
}

// Completion handlers run on Metal threads and may outlive the gpu, so each
// committed command buffer owns a refcounted state. The render thread polls
// these states and classifies errors as recoverable or fatal.

struct mtl_cb_state {
    _Atomic int refs;
    uint64_t gen;
    _Atomic int completed; // handler finished successfully
    _Atomic int completed_deferred; // test seam: success not yet published
    _Atomic int error;     // handler observed (or injected) error
    _Atomic int error_deferred; // test seam: error not yet published
    _Atomic int fatal;     // error is unrecoverable for this device/queue
    char error_desc[256];
};

static struct mtl_cb_state *mtl_cb_state_create(uint64_t gen)
{
    struct mtl_cb_state *st = pl_zalloc(NULL, sizeof(*st));
    atomic_init(&st->refs, 1);
    st->gen = gen;
    atomic_init(&st->completed, 0);
    atomic_init(&st->completed_deferred, 0);
    atomic_init(&st->error, 0);
    atomic_init(&st->error_deferred, 0);
    atomic_init(&st->fatal, 0);
    return st;
}

static void mtl_cb_state_retain(struct mtl_cb_state *st)
{
    atomic_fetch_add_explicit(&st->refs, 1, memory_order_relaxed);
}

static void mtl_cb_state_release(struct mtl_cb_state *st)
{
    if (!st)
        return;
    if (atomic_fetch_sub_explicit(&st->refs, 1, memory_order_acq_rel) == 1)
        pl_free(st);
}

static void mtl_cb_state_add(struct pl_gpu_metal *p, struct mtl_cb_state *st)
{
    if (p->num_cb_states == p->cap_cb_states) {
        size_t newcap = p->cap_cb_states ? p->cap_cb_states * 2 : 8;
        p->cb_states = pl_realloc(NULL, p->cb_states,
                                  newcap * sizeof(*p->cb_states));
        p->cap_cb_states = newcap;
    }
    p->cb_states[p->num_cb_states++] = st;
}

static void mtl_cb_state_remove_at(struct pl_gpu_metal *p, size_t idx)
{
    struct mtl_cb_state *st = p->cb_states[idx];
    memmove(&p->cb_states[idx], &p->cb_states[idx + 1],
            (p->num_cb_states - idx - 1) * sizeof(*p->cb_states));
    p->num_cb_states--;
    mtl_cb_state_release(st);
}

static void mtl_cb_state_remove(struct pl_gpu_metal *p, struct mtl_cb_state *st)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        if (p->cb_states[i] == st) {
            mtl_cb_state_remove_at(p, i);
            return;
        }
    }
}

bool metal_gen_failed(const struct pl_gpu_metal *p, uint64_t gen)
{
    if (gen == MTL_FAILED_GEN)
        return true;
    if (!gen)
        return false;
    if (gen == p->last_committed_gen && p->last_committed_failed)
        return true;
    for (unsigned i = 0; i < p->num_failed_gens; i++) {
        if (p->failed_gens[i] == gen)
            return true;
    }
    return false;
}

bool metal_gen_tracked(const struct pl_gpu_metal *p, uint64_t gen)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        if (p->cb_states[i]->gen == gen)
            return true;
    }
    return false;
}

static void mtl_ring_failed_gen(struct pl_gpu_metal *p, uint64_t gen)
{
    if (!gen || gen == MTL_FAILED_GEN)
        return;
    bool present = false;
    for (unsigned i = 0; i < p->num_failed_gens; i++) {
        if (p->failed_gens[i] == gen) {
            present = true;
            break;
        }
    }
    if (!present) {
        p->failed_gens[p->failed_gen_head] = gen;
        p->failed_gen_head = (p->failed_gen_head + 1) % MTL_FAILED_GEN_RING;
        if (p->num_failed_gens < MTL_FAILED_GEN_RING)
            p->num_failed_gens++;
    }
}

// A committed generation failed. Any resource whose latest touch or latest
// committed touch is that generation is terminally invalid.
static void mtl_record_failed_gen(struct pl_gpu_metal *p, uint64_t gen)
{
    if (!gen || gen == MTL_FAILED_GEN)
        return;
    for (struct pl_buf_metal *bp = p->bufs_head; bp; bp = bp->next) {
        if (bp->last_gen == gen) {
            bp->last_gen = MTL_FAILED_GEN;
            bp->committed_gen = MTL_FAILED_GEN;
        } else if (bp->committed_gen == gen) {
            if (bp->last_gen > p->last_committed_gen) {
                // Newer touch is still uncommitted (and will be discarded).
                bp->last_gen = MTL_FAILED_GEN;
                bp->committed_gen = MTL_FAILED_GEN;
            } else {
                // last_gen is a newer committed generation; drop stale
                // committed_gen instead of over-poisoning the resource.
                bp->committed_gen = bp->last_gen;
            }
        }
    }
    for (struct pl_tex_metal *tp = p->texs_head; tp; tp = tp->next) {
        if (tp->last_gen == gen) {
            tp->last_gen = MTL_FAILED_GEN;
            tp->committed_gen = MTL_FAILED_GEN;
        } else if (tp->committed_gen == gen) {
            if (tp->last_gen > p->last_committed_gen) {
                tp->last_gen = MTL_FAILED_GEN;
                tp->committed_gen = MTL_FAILED_GEN;
            } else {
                tp->committed_gen = tp->last_gen;
            }
        }
    }
    mtl_ring_failed_gen(p, gen);
    if (gen == p->last_committed_gen)
        p->last_committed_failed = true;
}

// An uncommitted pending generation was discarded. Restore an older committed
// stamp if one exists; only a resource with no older committed touch becomes
// terminally failed.
static void mtl_discard_pending_gen(struct pl_gpu_metal *p, uint64_t gen)
{
    if (!gen || gen == MTL_FAILED_GEN)
        return;
    for (struct pl_buf_metal *bp = p->bufs_head; bp; bp = bp->next) {
        if (bp->last_gen != gen)
            continue;
        if (bp->committed_gen && bp->committed_gen != MTL_FAILED_GEN) {
            bp->last_gen = bp->committed_gen;
            bp->committed_gen = bp->last_gen;
        } else {
            bp->last_gen = MTL_FAILED_GEN;
            bp->committed_gen = MTL_FAILED_GEN;
        }
    }
    for (struct pl_tex_metal *tp = p->texs_head; tp; tp = tp->next) {
        if (tp->last_gen != gen)
            continue;
        if (tp->committed_gen && tp->committed_gen != MTL_FAILED_GEN) {
            tp->last_gen = tp->committed_gen;
            tp->committed_gen = tp->last_gen;
        } else {
            tp->last_gen = MTL_FAILED_GEN;
            tp->committed_gen = MTL_FAILED_GEN;
        }
    }
    mtl_ring_failed_gen(p, gen);
}

static bool mtl_cb_error_is_fatal(NSError *err)
{
    if (!err || ![err.domain isEqualToString:MTLCommandBufferErrorDomain])
        return false;
    switch (err.code) {
    case MTLCommandBufferErrorAccessRevoked:
    case MTLCommandBufferErrorNotPermitted:
    case 11: // MTLCommandBufferErrorDeviceRemoved (deprecated symbol)
        return true;
    default:
        return false;
    }
}

static void mtl_cb_state_attach(id<MTLCommandBuffer> cb,
                                struct mtl_cb_state *st,
                                bool simulated_error,
                                bool simulated_fatal,
                                bool simulated_deferred,
                                bool simulated_deferred_success)
{
    mtl_cb_state_retain(st);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
        @autoreleasepool {
            bool failed = simulated_error ||
                          c.status == MTLCommandBufferStatusError;
            if (failed) {
                NSError *err = c.error;
                bool fatal = simulated_fatal || mtl_cb_error_is_fatal(err);
                const char *desc = simulated_error
                    ? "injected command-buffer error"
                    : (err.localizedDescription
                       ? err.localizedDescription.UTF8String
                       : "unknown error");
                snprintf(st->error_desc, sizeof(st->error_desc), "%s",
                         desc ? desc : "unknown error");
                atomic_store_explicit(&st->fatal, fatal ? 1 : 0,
                                      memory_order_relaxed);
                if (simulated_deferred) {
                    atomic_store_explicit(&st->error_deferred, 1,
                                          memory_order_release);
                } else {
                    atomic_store_explicit(&st->error, 1,
                                          memory_order_release);
                }
            } else if (simulated_deferred_success) {
                atomic_store_explicit(&st->completed_deferred, 1,
                                      memory_order_release);
            } else {
                atomic_store_explicit(&st->completed, 1,
                                      memory_order_release);
            }
            mtl_cb_state_release(st);
        }
    }];
}

// Deferred callbacks run only on the render thread. Completion handlers mark
// tasks ready; the render thread drains them. Tasks stay alive across gpu
// destruction until both handler and drain release them.

struct mtl_callback_task {
    _Atomic int refs;
    _Atomic int ready;
    uint64_t gen;
    void (*callback)(void *);
    void *priv;
    struct mtl_callback_task *next;
};

struct mtl_callback_batch {
    struct mtl_callback_task **tasks;
    size_t count;
};

static inline void mtl_callback_task_retain(struct mtl_callback_task *t)
{
    atomic_fetch_add_explicit(&t->refs, 1, memory_order_relaxed);
}

static void mtl_callback_task_release(struct mtl_callback_task *t)
{
    if (!t)
        return;
    if (atomic_fetch_sub_explicit(&t->refs, 1, memory_order_acq_rel) == 1)
        pl_free(t);
}

static void mtl_callback_add_impl(pl_gpu gpu, void (*callback)(void *),
                                  void *priv, bool ready)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (!callback || p->destroying)
        return;

    struct mtl_callback_task *t = pl_zalloc(NULL, sizeof(*t));
    atomic_init(&t->refs, 1);
    atomic_init(&t->ready, 1);
    t->gen = p->current_gen;
    t->callback = callback;
    t->priv = priv;

    if (ready || !p->pending_cb) {
        if (p->deliver_tail)
            p->deliver_tail->next = t;
        else
            p->deliver_head = t;
        p->deliver_tail = t;
        return;
    }

    atomic_store_explicit(&t->ready, 0, memory_order_relaxed);
    if (p->callbacks_tail)
        p->callbacks_tail->next = t;
    else
        p->callbacks_head = t;
    p->callbacks_tail = t;

    if (p->num_cb_callbacks == p->cap_cb_callbacks) {
        size_t newcap = p->cap_cb_callbacks ? p->cap_cb_callbacks * 2 : 16;
        p->cb_callbacks = pl_realloc(NULL, p->cb_callbacks,
                                     newcap * sizeof(*p->cb_callbacks));
        p->cap_cb_callbacks = newcap;
    }
    p->cb_callbacks[p->num_cb_callbacks++] = t;
}

void mtl_callback_add(pl_gpu gpu, void (*callback)(void *), void *priv)
{
    mtl_callback_add_impl(gpu, callback, priv, false);
}

void mtl_callback_add_ready(pl_gpu gpu, void (*callback)(void *), void *priv)
{
    mtl_callback_add_impl(gpu, callback, priv, true);
}

static void mtl_callbacks_discard_pending(struct pl_gpu_metal *p)
{
    // Tasks for an uncommitted command buffer have no completion handler.
    // Mark them ready so drain invokes them as cleanup and releases refs.
    for (size_t i = 0; i < p->num_cb_callbacks; i++)
        atomic_store_explicit(&p->cb_callbacks[i]->ready, 1,
                              memory_order_release);
    p->num_cb_callbacks = 0;
}

static void mtl_callback_commit_pending(struct pl_gpu_metal *p,
                                        id<MTLCommandBuffer> cb)
{
    size_t count = p->num_cb_callbacks;
    p->num_cb_callbacks = 0;
    if (!count)
        return;

    struct mtl_callback_batch *batch = pl_alloc(NULL, sizeof(*batch));
    batch->count = count;
    batch->tasks = pl_alloc(NULL, count * sizeof(*batch->tasks));
    memcpy(batch->tasks, p->cb_callbacks, count * sizeof(*batch->tasks));
    for (size_t i = 0; i < count; i++)
        mtl_callback_task_retain(batch->tasks[i]);

    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
        (void) c;
        for (size_t i = 0; i < batch->count; i++) {
            atomic_store_explicit(&batch->tasks[i]->ready, 1,
                                  memory_order_release);
            mtl_callback_task_release(batch->tasks[i]);
        }
        pl_free(batch->tasks);
        pl_free(batch);
    }];
}

static void mtl_callbacks_fail_gen(struct pl_gpu_metal *p, uint64_t gen)
{
    // A failed submission never signals its event; mark its callbacks ready so
    // drain can release host resources promptly. The handler's batch ref still
    // keeps tasks alive until it runs.
    for (struct mtl_callback_task *t = p->callbacks_head; t; t = t->next) {
        if (t->gen == gen)
            atomic_store_explicit(&t->ready, 1, memory_order_release);
    }
}

static bool mtl_callback_task_ready(struct pl_gpu_metal *p,
                                    struct mtl_callback_task *t)
{
    if (atomic_load_explicit(&t->ready, memory_order_acquire))
        return true;
    // Never infer readiness for failed/discarded or still-tracked generations
    // from the shared event: a later successful generation may advance it.
    if (metal_gen_failed(p, t->gen))
        return false;
    if (metal_gen_tracked(p, t->gen))
        return false;
    if (p->sync_event) {
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
        if (ev.signaledValue >= t->gen)
            return true;
    }
    return false;
}

static void mtl_callbacks_collect_locked(struct pl_gpu_metal *p, bool force)
{
    while (p->callbacks_head) {
        struct mtl_callback_task *t = p->callbacks_head;
        if (!force && !mtl_callback_task_ready(p, t))
            break;
        p->callbacks_head = t->next;
        if (!p->callbacks_head)
            p->callbacks_tail = NULL;
        t->next = NULL;
        if (p->deliver_tail)
            p->deliver_tail->next = t;
        else
            p->deliver_head = t;
        p->deliver_tail = t;
    }
}

void mtl_drain_callbacks(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_process_cb_errors(p);
    mtl_callbacks_collect_locked(p, false);
}

static void mtl_callbacks_runner_stop(struct pl_gpu_metal *p)
{
    mtl_gpu_lock(p);
    // Drop callback_lock before clearing callback_running (p->lock held), so
    // teardown never sees an idle runner while callback_lock is held.
    pl_mutex_unlock(&p->callback_lock);
    p->callback_running = false;
    mtl_gpu_unlock(p);
}

static void mtl_callbacks_pump_impl(pl_gpu gpu, bool respect_swap_lock)
{
    if (respect_swap_lock && mtl_any_swapchain_locked())
        return;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_gpu_lock(p);
    mtl_callbacks_collect_locked(p, false);
    if (p->callback_running || !p->deliver_head) {
        mtl_gpu_unlock(p);
        return;
    }
    p->callback_running = true;
    mtl_gpu_unlock(p);

    pl_mutex_lock(&p->callback_lock);
    for (;;) {
        if (respect_swap_lock && mtl_any_swapchain_locked()) {
            // Stop if a callback acquired a swapchain lock.
            mtl_callbacks_runner_stop(p);
            return;
        }
        mtl_gpu_lock(p);
        mtl_callbacks_collect_locked(p, false);
        struct mtl_callback_task *t = p->deliver_head;
        if (!t) {
            pl_mutex_unlock(&p->callback_lock);
            p->callback_running = false;
            mtl_gpu_unlock(p);
            return;
        }
        p->deliver_head = t->next;
        if (!p->deliver_head)
            p->deliver_tail = NULL;
        t->next = NULL;
        void (*cb)(void *) = t->callback;
        void *priv = t->priv;
        mtl_gpu_unlock(p);

        mtl_tls_callback_owner = p;
        cb(priv);
        mtl_tls_callback_owner = NULL;
        mtl_callback_task_release(t);
    }
}

void mtl_callbacks_pump(pl_gpu gpu)
{
    mtl_callbacks_pump_impl(gpu, true);
}

static void mtl_callbacks_drain_all(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    for (;;) {
        mtl_gpu_lock(p);
        mtl_callbacks_collect_locked(p, true);
        bool have = p->deliver_head != NULL;
        bool running = p->callback_running;
        mtl_gpu_unlock(p);
        if (!have && !running)
            return;
        if (running) {
            // Back off while another thread delivers callbacks.
            usleep(100);
            continue;
        }
        // Teardown drains without swapchain-lock suppression.
        mtl_callbacks_pump_impl(gpu, false);
    }
}

static void mtl_report_cb_error(struct pl_gpu_metal *p, uint64_t gen,
                                bool fatal, const char *desc)
{
    pl_err(p->log, "Metal command buffer failed (generation %llu): %s",
           (unsigned long long) gen, desc ? desc : "unknown error");
    mtl_record_failed_gen(p, gen);
    mtl_callbacks_fail_gen(p, gen);
    if (fatal) {
        pl_err(p->log, "Metal: unrecoverable command-buffer/device failure");
        mtl_mark_failed(p);
    } else {
        p->recover_errors++;
        pl_warn(p->log, "Metal: command-buffer failure is recoverable");
    }
}

bool metal_advance_cmd_buffer(struct pl_gpu_metal *p, bool wait)
{
    bool had_error = mtl_process_cb_errors(p);
    mtl_check_failed(p);
    if (metal_is_failed(p))
        return false;
    if (!p->pending_cb)
        return false;
    if (had_error)
        return false;
    if (!p->pending_work) {
        if (wait && p->last_committed_gen)
            return metal_wait_gen(p, p->last_committed_gen, UINT64_MAX);
        return true;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>) p->pending_cb;
        id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>) p->sync_event;
        uint64_t gen = p->current_gen;

        bool inject_error = p->test_fail_cmd_buffers > 0;
        bool inject_fatal = false;
        bool inject_deferred = false;
        if (inject_error) {
            p->test_fail_cmd_buffers--;
            inject_fatal = p->test_fail_device;
            inject_deferred = p->test_hold_cb_error;
            p->test_fail_device = false;
            p->test_hold_cb_error = false;
        }
        bool inject_deferred_success = p->test_hold_cb_success;
        p->test_hold_cb_success = false;

        // Attach completion state before commit. Injected errors skip signaling
        // the event, matching a real failure where the signal never runs.
        struct mtl_cb_state *st = mtl_cb_state_create(gen);
        mtl_cb_state_add(p, st);
        if (event && !inject_error)
            [cb encodeSignalEvent:event value:gen];
        mtl_cb_state_attach(cb, st, inject_error, inject_fatal,
                            inject_deferred, inject_deferred_success);

        // Timers in this batch are sampled by the completion handler, which
        // retains the timer objects so they may be destroyed while in flight.
        mtl_timer_commit_pending(p, cb, inject_error);
        mtl_callback_commit_pending(p, cb);

        [cb commit];
        p->pending_work = false;
        p->last_committed_gen = gen;
        p->last_committed_failed = false;
        bool failed = false;
        if (wait) {
            p->cpu_waits++;
            [cb waitUntilCompleted];
            failed = inject_error ||
                     cb.status == MTLCommandBufferStatusError;
            if (failed) {
                bool fatal = inject_fatal ||
                    (cb.status == MTLCommandBufferStatusError &&
                     mtl_cb_error_is_fatal(cb.error));
                NSError *err = cb.error;
                const char *desc = inject_error
                    ? "injected command-buffer error"
                    : (err.localizedDescription
                       ? err.localizedDescription.UTF8String
                       : "unknown error");
                mtl_report_cb_error(p, gen, fatal, desc);
            }
            // The synchronous wait observed completion; drop the state so later
            // reconciliation does not report it again.
            mtl_cb_state_remove(p, st);
        }

        if (metal_is_failed(p)) {
            [cb release];
            p->pending_cb = NULL;
            return false;
        }

        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) p->queue;
        id<MTLCommandBuffer> next = nil;
        if (queue && !p->test_fail_next_cb)
            next = [queue commandBuffer];
        p->test_fail_next_cb = false;
        if (!next) {
            // `gen` was committed but no successor command buffer could be
            // allocated. Record it as detached so finish/destroy still wait,
            // and advance current_gen to keep it distinct.
            mtl_mark_failed(p);
            [cb release];
            p->pending_cb = NULL;
            p->detached_commit_gen = gen;
            p->current_gen++;
            mtl_stage_pool_generation_advanced(p);
            return false;
        }

        [next retain];
        [cb release];
        p->pending_cb = (__bridge void *) next;
        p->current_gen++;
        mtl_stage_pool_generation_advanced(p);
        if (failed) {
            pl_warn(p->log, "Metal: recovered with fresh command buffer "
                    "(generation %llu)",
                    (unsigned long long) p->current_gen);
            return false;
        }
        return true;
    }
}

static uint64_t mtl_wait_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static enum mtl_wait_result mtl_wait_done(struct pl_gpu_metal *p)
{
    mtl_upload_memory_trim(p, false);
    return MTL_WAIT_DONE;
}

enum mtl_wait_result metal_wait_gen_ex(struct pl_gpu_metal *p, uint64_t gen,
                                       uint64_t timeout)
{
    if (gen == 0)
        return MTL_WAIT_DONE;
    if (gen == MTL_FAILED_GEN)
        return MTL_WAIT_FAILED;
    if (!p->sync_event)
        return MTL_WAIT_FAILED;

    id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>) p->sync_event;
    if (metal_gen_failed(p, gen) || metal_is_failed(p))
        return MTL_WAIT_FAILED;

    if (p->test_wait_cb) {
        void (*cb)(struct pl_gpu_metal *, void *) = p->test_wait_cb;
        void *priv = p->test_wait_priv;
        p->test_wait_cb = NULL;
        p->test_wait_priv = NULL;
        cb(p, priv);
    }

    // Reconcile any asynchronous completion errors before trusting the event.
    mtl_process_cb_errors(p);
    if (metal_gen_failed(p, gen) || metal_is_failed(p))
        return MTL_WAIT_FAILED;
    if (event.signaledValue >= gen && !metal_gen_tracked(p, gen))
        return mtl_wait_done(p);

    if (gen >= p->current_gen && p->pending_work) {
        metal_advance_cmd_buffer(p, false);
        if (metal_gen_failed(p, gen) || metal_is_failed(p))
            return MTL_WAIT_FAILED;
        if (event.signaledValue >= gen && !metal_gen_tracked(p, gen))
            return mtl_wait_done(p);
    }

    // Failed command buffers never signal, and a later success may advance the
    // event past an earlier failure. Never trust the event while completion
    // state is pending; poll errors/success and wait in slices.
    uint64_t start = timeout == UINT64_MAX ? 0 : mtl_wait_now_ns();
    bool counted = false;
    for (;;) {
        mtl_process_cb_errors(p);
        if (metal_gen_failed(p, gen) || metal_is_failed(p))
            return MTL_WAIT_FAILED;
        bool tracked = metal_gen_tracked(p, gen);
        if (event.signaledValue >= gen && !tracked)
            return mtl_wait_done(p);
        if (timeout == 0)
            return MTL_WAIT_TIMEOUT;
        if (!counted) {
            p->cpu_waits++;
            counted = true;
        }
        uint64_t remaining = timeout;
        if (timeout != UINT64_MAX) {
            uint64_t elapsed = mtl_wait_now_ns() - start;
            if (elapsed >= timeout)
                return MTL_WAIT_TIMEOUT;
            remaining = timeout - elapsed;
        }
        int depth = mtl_gpu_suspend(p);
        if (event.signaledValue < gen) {
            uint64_t slice_ns = remaining == UINT64_MAX
                ? 100000000ull : PL_MIN(remaining, 100000000ull);
            uint32_t slice_ms = (uint32_t) ((slice_ns + 999999) / 1000000);
            [event waitUntilSignaledValue:gen timeoutMS:PL_MAX(slice_ms, 1u)];
        } else {
            // Event already advanced, but the completion handler for this
            // generation has not published success/error yet.
            usleep(50);
        }
        mtl_gpu_resume(p, depth);
    }
}

bool metal_wait_gen(struct pl_gpu_metal *p, uint64_t gen, uint64_t timeout)
{
    mtl_check_failed(p);
    enum mtl_wait_result r = metal_wait_gen_ex(p, gen, timeout);
    mtl_check_failed(p);
    if (r == MTL_WAIT_FAILED && timeout != 0)
        pl_err(p->log, "Metal command buffer failed, abandoning wait "
               "(generation %llu)", (unsigned long long) gen);
    return r == MTL_WAIT_DONE;
}

// Streaming VBO/IBO slots are recycled across generations and grow to fit the
// current upload. Active trims enforce the completed-slot budget; idle trims
// drop oversized buffers and excess slack, retaining baseline slots.

static void mtl_stream_buf_destroy(struct mtl_stream_buf *stream)
{
    for (size_t i = 0; i < stream->num_slots; i++) {
        if (stream->slots[i].buf)
            [(__bridge id<MTLBuffer>) stream->slots[i].buf release];
    }
    pl_free(stream->slots);
    stream->slots = NULL;
    stream->num_slots = stream->cap_slots = 0;
    stream->live_slots = stream->live_bytes = 0;
    stream->next = 0;
}

static bool mtl_stream_slot_reusable(struct pl_gpu_metal *p,
                                     const struct mtl_stream_slot *slot)
{
    if (!slot->buf || !slot->last_gen)
        return true;
    if (slot->last_gen == p->current_gen)
        return false;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    return ev && ev.signaledValue >= slot->last_gen;
}

static bool mtl_stream_slot_completed(struct pl_gpu_metal *p,
                                      const struct mtl_stream_slot *slot)
{
    if (!slot->buf || slot->last_gen == p->current_gen)
        return false;
    return mtl_stream_slot_reusable(p, slot);
}

static bool mtl_stream_slot_completed_noncurrent(struct pl_gpu_metal *p,
                                                  const struct mtl_stream_slot *slot)
{
    return slot->buf && slot->last_gen != p->current_gen &&
           mtl_stream_slot_completed(p, slot);
}

static void mtl_stream_slot_release(struct mtl_stream_buf *stream,
                                    struct mtl_stream_slot *slot)
{
    if (!slot->buf)
        return;
    [(__bridge id<MTLBuffer>) slot->buf release];
    if (stream->live_slots)
        stream->live_slots--;
    if (stream->live_bytes >= slot->size)
        stream->live_bytes -= slot->size;
    else
        stream->live_bytes = 0;
    *slot = (struct mtl_stream_slot) {0};
}

static int mtl_stream_size_cmp_desc(const void *a, const void *b)
{
    const struct mtl_stream_slot *sa = *(const struct mtl_stream_slot * const *) a;
    const struct mtl_stream_slot *sb = *(const struct mtl_stream_slot * const *) b;
    if (sa->size < sb->size)
        return 1;
    if (sa->size > sb->size)
        return -1;
    return 0;
}

static void mtl_stream_buf_compact(struct mtl_stream_buf *stream, bool shrink)
{
    size_t dst = 0;
    for (size_t i = 0; i < stream->num_slots; i++) {
        if (!stream->slots[i].buf)
            continue;
        if (dst != i)
            stream->slots[dst] = stream->slots[i];
        dst++;
    }
    stream->num_slots = dst;
    if (dst == 0)
        stream->next = 0;
    else if (stream->next >= dst)
        stream->next %= (unsigned) dst;

    if (shrink) {
        size_t keep_cap = PL_MAX(dst, (size_t) MTL_STREAM_BASE_SLOTS);
        if (keep_cap < stream->cap_slots) {
            stream->slots = pl_realloc(NULL, stream->slots,
                                       keep_cap * sizeof(*stream->slots));
            stream->cap_slots = keep_cap;
        }
    }
}

// Release completed candidates largest-first until `total` is <= `budget` (if
// enforcing bytes) and/or the live slot count is <= `max_live`. Current and
// in-flight slots are never released. Returns whether anything was released.
static bool mtl_stream_buf_trim_candidates(struct pl_gpu_metal *p,
                                           struct mtl_stream_buf *stream,
                                           bool enforce_budget, size_t budget,
                                           bool enforce_count, size_t max_live)
{
    // Single pass: completion can change asynchronously, so collect and sum
    // exactly the entries observed eligible during this pass.
    size_t total = 0;
    size_t live = 0;
    size_t ncand = 0, cand_cap = 0;
    struct mtl_stream_slot **cand = NULL;
    for (size_t i = 0; i < stream->num_slots; i++) {
        struct mtl_stream_slot *slot = &stream->slots[i];
        if (!slot->buf)
            continue;
        live++;
        if (!mtl_stream_slot_completed_noncurrent(p, slot))
            continue;
        total += slot->size;
        if (ncand == cand_cap) {
            cand_cap = cand_cap ? cand_cap * 2 : 8;
            cand = pl_realloc(NULL, cand, cand_cap * sizeof(*cand));
        }
        cand[ncand++] = slot;
    }
    if (ncand == 0) {
        pl_free(cand);
        if (live == 0)
            stream->next = 0;
        return false;
    }
    bool need = (enforce_budget && total > budget) ||
                (enforce_count && live > max_live);
    if (!need) {
        pl_free(cand);
        return false;
    }

    qsort(cand, ncand, sizeof(*cand), mtl_stream_size_cmp_desc);
    bool released = false;
    for (size_t i = 0; i < ncand; i++) {
        bool done = (!enforce_budget || total <= budget) &&
                    (!enforce_count || live <= max_live);
        if (done)
            break;
        size_t size = cand[i]->size;
        total = total >= size ? total - size : 0;
        live--;
        mtl_stream_slot_release(stream, cand[i]);
        released = true;
    }
    pl_free(cand);
    return released;
}

static void mtl_stream_buf_trim(struct pl_gpu_metal *p,
                                struct mtl_stream_buf *stream, bool idle)
{
    if (idle) {
        if (stream->live_slots == 0 &&
            stream->cap_slots <= MTL_STREAM_BASE_SLOTS)
        {
            return;
        }
        // Idle: drop completed oversized buffers, then reduce completed live
        // slots to the base ring, keeping small baseline slots warm.
        bool released = false;
        for (size_t i = 0; i < stream->num_slots; i++) {
            struct mtl_stream_slot *slot = &stream->slots[i];
            if (!mtl_stream_slot_completed_noncurrent(p, slot))
                continue;
            if (slot->size > MTL_STREAM_KEEP_SMALL) {
                mtl_stream_slot_release(stream, slot);
                released = true;
            }
        }
        if (stream->live_slots > MTL_STREAM_BASE_SLOTS) {
            if (mtl_stream_buf_trim_candidates(p, stream, false, 0,
                                               true, MTL_STREAM_BASE_SLOTS))
                released = true;
        }
        size_t keep_cap = PL_MAX(stream->live_slots,
                                 (size_t) MTL_STREAM_BASE_SLOTS);
        if (released || stream->cap_slots > keep_cap)
            mtl_stream_buf_compact(stream, true);
        return;
    }

    // Active: cheap no-op if even total live bytes are within budget.
    if (stream->live_bytes <= MTL_STREAM_POOL_BUDGET)
        return;
    if (mtl_stream_buf_trim_candidates(p, stream, true,
                                       MTL_STREAM_POOL_BUDGET, false, 0))
    {
        mtl_stream_buf_compact(stream, false);
    }
}

void mtl_upload_memory_trim(struct pl_gpu_metal *p, bool idle)
{
    mtl_stage_pool_trim(p, idle);
    mtl_stream_buf_trim(p, &p->vbuf, idle);
    mtl_stream_buf_trim(p, &p->ibuf, idle);
}

void mtl_upload_memory_stats(struct pl_gpu_metal *p,
                             struct mtl_upload_memory_stats *out)
{
    *out = (struct mtl_upload_memory_stats) {0};
    out->stage_bufs = p->stage_live_count;
    out->stage_bytes = p->stage_live_bytes;
    const struct mtl_stream_buf *streams[] = { &p->vbuf, &p->ibuf };
    for (size_t s = 0; s < PL_ARRAY_SIZE(streams); s++) {
        const struct mtl_stream_buf *stream = streams[s];
        out->stream_slots += stream->live_slots;
        out->stream_cap_slots += stream->cap_slots;
        out->stream_bytes += stream->live_bytes;
    }
}

void *mtl_stream_upload(pl_gpu gpu, struct mtl_stream_buf *stream,
                        const void *data, size_t size, size_t *out_offset)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);

    // Append to a slot already used by the current pending command buffer.
    for (size_t i = 0; i < stream->num_slots; i++) {
        struct mtl_stream_slot *slot = &stream->slots[i];
        if (!slot->buf || slot->last_gen != p->current_gen)
            continue;
        size_t aligned_used = PL_ALIGN2(slot->used, 256);
        if (aligned_used <= slot->size && size <= slot->size - aligned_used) {
            uint8_t *dst =
                (uint8_t *) ((__bridge id<MTLBuffer>) slot->buf).contents;
            if (!dst)
                return NULL;
            memcpy(dst + aligned_used, data, size);
            *out_offset = aligned_used;
            slot->used = aligned_used + size;
            return slot->buf;
        }
    }

    // Pick a reusable (free/completed) slot round-robin, then an older
    // in-flight slot whose buffer can be released safely (Metal retains it).
    size_t n = stream->num_slots;
    size_t pick = SIZE_MAX;
    bool reusable = false;
    bool fresh_slot = false;
    if (n) {
        for (size_t k = 0; k < n; k++) {
            size_t i = (stream->next + k) % n;
            if (mtl_stream_slot_reusable(p, &stream->slots[i])) {
                pick = i;
                reusable = true;
                break;
            }
        }
        if (pick == SIZE_MAX) {
            for (size_t k = 0; k < n; k++) {
                size_t i = (stream->next + k) % n;
                if (stream->slots[i].last_gen != p->current_gen) {
                    pick = i;
                    break;
                }
            }
        }
    }
    if (pick == SIZE_MAX) {
        // All slots belong to the current batch and are full: grow the ring
        // for this frame rather than reusing in-use storage.
        if (stream->num_slots == stream->cap_slots) {
            size_t newcap = stream->cap_slots ? stream->cap_slots * 2 : 3;
            stream->slots = pl_realloc(NULL, stream->slots,
                                       newcap * sizeof(*stream->slots));
            stream->cap_slots = newcap;
        }
        pick = stream->num_slots++;
        memset(&stream->slots[pick], 0, sizeof(stream->slots[pick]));
        reusable = true;
        fresh_slot = true;
    }
    struct mtl_stream_slot *slot = &stream->slots[pick];
    stream->next = (unsigned) ((pick + 1) % stream->num_slots);

    if (!fresh_slot && reusable && slot->buf && slot->size >= size) {
        uint8_t *dst =
            (uint8_t *) ((__bridge id<MTLBuffer>) slot->buf).contents;
        if (!dst)
            return NULL;
        memcpy(dst, data, size);
        *out_offset = 0;
        slot->used = size;
        slot->last_gen = p->current_gen;
        return slot->buf;
    }

    bool was_live = slot->buf != NULL;
    size_t old_size = was_live ? slot->size : 0;
    size_t new_size;
    if (old_size) {
        new_size = PL_MAX(old_size, (size_t) (16 * 1024));
        if (reusable) {
            while (new_size < size) {
                if (new_size > SIZE_MAX / 2) {
                    new_size = size;
                    break;
                }
                new_size *= 2;
            }
        } else if (new_size < size) {
            new_size = size;
        }
    } else {
        new_size = PL_MAX((size_t) (16 * 1024), size);
    }

    id<MTLBuffer> buf = [mtl_device(gpu)
        newBufferWithLength:new_size
                    options:MTLResourceStorageModeShared |
                            MTLResourceCPUCacheModeWriteCombined];
    if (!buf)
        return NULL;
    if (slot->buf)
        [(__bridge id<MTLBuffer>) slot->buf release];
    slot->buf = (__bridge void *) buf;
    slot->size = new_size;
    if (!was_live)
        stream->live_slots++;
    stream->live_bytes = stream->live_bytes >= old_size
                       ? stream->live_bytes - old_size : 0;
    stream->live_bytes += new_size;

    uint8_t *dst = (uint8_t *) buf.contents;
    if (!dst)
        return NULL;
    memcpy(dst, data, size);
    *out_offset = 0;
    slot->used = size;
    slot->last_gen = p->current_gen;
    return slot->buf;
}

void mtl_gpu_destroy(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (mtl_tls_callback_owner == p)
        return;
    mtl_gpu_lock(p);
    p->destroying = true;

    // Wait for committed work so callbacks can release GPU resources.
    mtl_process_cb_errors(p);
    if (p->queue) {
        if (p->pending_cb && p->pending_work)
            metal_advance_cmd_buffer(p, true);
        if (!metal_is_failed(p))
            mtl_wait_all_committed(p);
        else
            mtl_wait_detached_commit(p);
    }
    mtl_wait_pending_timers(p);
    mtl_gpu_unlock(p);

    // Drain remaining callbacks while the GPU is valid and unlocked; new GPU
    // work is rejected while destroying.
    mtl_callbacks_drain_all(gpu);

    mtl_gpu_lock(p);

    // Invalidate wrapper caches and release unpinned entries. Acquired wrappers
    // survive until release(), which frees them without touching the gpu.
    mtl_tex_caches_gpu_destroy(p);

    // Detach remaining live wrappers so wrappers that outlive the gpu (e.g.
    // pinned external-texture cache entries) can free safely.
    for (struct pl_tex_metal *tp = p->texs_head; tp; tp = tp->next)
        tp->owner = NULL;
    p->texs_head = NULL;
    for (struct pl_buf_metal *bp = p->bufs_head; bp; bp = bp->next)
        bp->owner = NULL;
    p->bufs_head = NULL;

    for (int s = 0; s < PL_TEX_SAMPLE_MODE_COUNT; s++) {
        for (int a = 0; a < PL_TEX_ADDRESS_MODE_COUNT; a++) {
            if (p->samplers[s][a])
                [(__bridge id<MTLSamplerState>) p->samplers[s][a] release];
            p->samplers[s][a] = NULL;
        }
    }

    mtl_pass_cache_destroy(gpu);
    pl_spirv_destroy(&p->spirv);
    mtl_stream_buf_destroy(&p->vbuf);
    mtl_stream_buf_destroy(&p->ibuf);

    // Drop uncommitted timers and free staging buffers. Buffers referenced by
    // committed command buffers are retained until those complete.
    mtl_timers_discard_pending(p);
    pl_free(p->pending_timers);
    p->pending_timers = NULL;
    p->cap_pending_timers = 0;
    pl_free(p->timer_segments);
    p->timer_segments = NULL;
    p->cap_timer_segments = 0;
    for (unsigned i = 0; i < p->num_timer_pool_buffers; i++) {
        if (p->timer_pool_buffers[i]) {
            [(__bridge id<MTLCounterSampleBuffer>)
                p->timer_pool_buffers[i] release];
            p->timer_pool_buffers[i] = NULL;
        }
    }
    p->num_timer_pool_buffers = 0;
    pl_free(p->cb_callbacks);
    p->cb_callbacks = NULL;
    p->cap_cb_callbacks = 0;
    mtl_stage_pool_destroy(p);

    if (p->timer_counter_set)
        [(__bridge id<MTLCounterSet>) p->timer_counter_set release];
    p->timer_counter_set = NULL;

    for (size_t i = 0; i < p->num_cb_states; i++)
        mtl_cb_state_release(p->cb_states[i]);
    pl_free(p->cb_states);
    p->cb_states = NULL;
    p->num_cb_states = p->cap_cb_states = 0;

    if (p->pending_cb)
        [(__bridge id<MTLCommandBuffer>) p->pending_cb release];
    p->pending_cb = NULL;
    if (p->sync_event)
        [(__bridge id<MTLSharedEvent>) p->sync_event release];
    p->sync_event = NULL;
    if (p->cb_failed)
        mtl_failed_release(p->cb_failed);
    p->cb_failed = NULL;
    if (p->queue)
        [(__bridge id<MTLCommandQueue>) p->queue release];
    p->queue = NULL;
    if (p->device)
        [(__bridge id<MTLDevice>) p->device release];
    p->device = NULL;

    // Unlock before destroying mutexes; teardown must not race with callers.
    pl_assert(!p->callback_running);
    pl_assert(p->active_ops == 0);
    mtl_gpu_unlock(p);
    pl_mutex_destroy(&p->lock);
    pl_mutex_destroy(&p->callback_lock);
    pl_cond_destroy(&p->ops_cond);
    pl_mutex_destroy(&p->ops_lock);
    pl_free((void *) gpu);
}

bool mtl_gpu_is_failed(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    // Recoverable command-buffer errors are reconciled into a fresh command
    // buffer; only unrecoverable/device failures report a failed GPU.
    mtl_process_cb_errors(p);
    mtl_check_failed(p);
    return metal_is_failed(p);
}

void mtl_gpu_finish(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_process_cb_errors(p);
    mtl_check_failed(p);
    if (p->pending_cb && p->pending_work)
        metal_advance_cmd_buffer(p, true);
    if (!metal_is_failed(p))
        mtl_wait_all_committed(p);
    else
        mtl_wait_detached_commit(p);
    // Completion handlers may run asynchronously after the command buffer
    // finishes; wait for timer handlers to publish before returning.
    mtl_wait_pending_timers(p);
    mtl_drain_callbacks(gpu);
    // All pending work has completed: drop temporary upload buffers while
    // keeping small fast-path slots warm.
    mtl_upload_memory_trim(p, true);
}

static void mtl_wait_pending_timers(struct pl_gpu_metal *p)
{
    if (!p->cb_failed)
        return;
    bool counted = false;
    while (atomic_load_explicit(&p->cb_failed->pending_timers,
                                memory_order_acquire) > 0)
    {
        if (!counted) {
            p->cpu_waits++;
            counted = true;
        }
        int depth = mtl_gpu_suspend(p);
        usleep(50);
        mtl_gpu_resume(p, depth);
    }
}

void mtl_gpu_flush(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_check_failed(p);
    mtl_drain_callbacks(gpu);
    if (p->pending_cb && p->pending_work)
        metal_advance_cmd_buffer(p, false);
    // Completed generations can release any over-budget temporary upload
    // memory now; current/in-flight generations are left untouched.
    mtl_upload_memory_trim(p, false);
}

bool mtl_gpu_recover_ex(pl_gpu gpu, bool *recovered)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (recovered)
        *recovered = false;
    mtl_gpu_lock(p);
    bool outer = p->lock_depth == 1;
    bool ret = false;
    if (!p->destroying) {
        mtl_process_cb_errors(p);
        if (!metal_is_failed(p)) {
            mtl_wait_all_committed(p);
            ret = !metal_is_failed(p);
        }
    }
    if (recovered) {
        *recovered = p->recover_errors != p->recover_consumed;
        p->recover_consumed = p->recover_errors;
    }
    mtl_gpu_unlock(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return ret;
}

bool mtl_gpu_recover(pl_gpu gpu)
{
    return mtl_gpu_recover_ex(gpu, NULL);
}

enum mtl_recovery_status mtl_gpu_take_recovery(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    mtl_gpu_lock(p);
    bool outer = p->lock_depth == 1;
    enum mtl_recovery_status ret = MTL_RECOVERY_NONE;
    if (p->destroying) {
        ret = MTL_RECOVERY_FAILED;
        p->recover_consumed = p->recover_errors;
    } else {
        mtl_process_cb_errors(p);
        mtl_check_failed(p);
        bool recovered = p->recover_errors != p->recover_consumed;
        if (metal_is_failed(p)) {
            ret = MTL_RECOVERY_FAILED;
        } else if (recovered) {
            ret = MTL_RECOVERY_RECOVERED;
        }
        if (recovered)
            p->recover_consumed = p->recover_errors;
    }
    mtl_gpu_unlock(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return ret;
}

// Per-pass timing uses Metal timestamp counter sample buffers attached at
// render/compute/blit pass stage boundaries where supported, or sampled around
// encoder operations; otherwise timers fall back to whole-command-buffer
// GPUStartTime/GPUEndTime. Sample buffers are allocated per pending command-
// buffer generation, resolved in its completion handler and published into
// each timer's ring; completed buffers are recycled through a bounded pool.
// Timers register at most once per pending command buffer (first op wins), and
// completion handlers retain timers so they may be destroyed while in flight.

#define MTL_TIMER_RING 8
#define MTL_TIMER_SEGMENT_SAMPLES 256

struct pl_timer_t {
    atomic_flag lock;
    _Atomic int refs;
    bool destroyed;
    uint64_t samples[MTL_TIMER_RING];
    unsigned head; // next sample to pop
    unsigned count;
    uint64_t registered_gen; // pending_cb generation already registered for
};

struct mtl_timer_segment {
    void *sample_buffer; // id<MTLCounterSampleBuffer> (+1 owned)
    unsigned used;       // sample indices reserved; only grows per generation
    unsigned capacity;
    uint64_t gen;        // pending_cb generation that filled this segment
};

struct mtl_timer_entry {
    struct pl_timer_t *timer; // retained until completion/cancel
    unsigned segment;         // index into the batch's segments
    unsigned start_index;     // start timestamp; end is start_index + 1
    bool sampled;             // false => whole-command-buffer fallback
};

struct mtl_timer_batch {
    struct mtl_timer_entry *entries;
    size_t count;
    struct mtl_timer_segment *segments;
    size_t num_segments;
};

static inline void mtl_timer_lock(struct pl_timer_t *t)
{
    while (atomic_flag_test_and_set_explicit(&t->lock, memory_order_acquire))
        ;
}

static inline void mtl_timer_unlock(struct pl_timer_t *t)
{
    atomic_flag_clear_explicit(&t->lock, memory_order_release);
}

static inline void mtl_timer_retain(struct pl_timer_t *t)
{
    atomic_fetch_add_explicit(&t->refs, 1, memory_order_relaxed);
}

static void mtl_timer_release(struct pl_timer_t *t)
{
    if (!t)
        return;
    if (atomic_fetch_sub_explicit(&t->refs, 1, memory_order_acq_rel) == 1)
        pl_free(t);
}

static void mtl_timer_publish(struct pl_timer_t *t, uint64_t sample)
{
    mtl_timer_lock(t);
    if (!t->destroyed && sample) {
        if (t->count == MTL_TIMER_RING) {
            t->head = (t->head + 1) % MTL_TIMER_RING;
            t->count--;
        }
        t->samples[(t->head + t->count) % MTL_TIMER_RING] = sample;
        t->count++;
    }
    mtl_timer_unlock(t);
}

static void mtl_timer_pool_lock(struct pl_gpu_metal *p)
{
    while (atomic_flag_test_and_set_explicit(&p->timer_pool_lock,
                                             memory_order_acquire))
        ;
}

static void mtl_timer_pool_unlock(struct pl_gpu_metal *p)
{
    atomic_flag_clear_explicit(&p->timer_pool_lock, memory_order_release);
}

static void *mtl_timer_pool_take(struct pl_gpu_metal *p)
{
    void *buf = NULL;
    mtl_timer_pool_lock(p);
    if (p->num_timer_pool_buffers)
        buf = p->timer_pool_buffers[--p->num_timer_pool_buffers];
    mtl_timer_pool_unlock(p);
    return buf;
}

static void mtl_timer_pool_put(struct pl_gpu_metal *p, void *sample_buffer)
{
    bool stored = false;
    mtl_timer_pool_lock(p);
    if (p->num_timer_pool_buffers < MTL_TIMER_POOL_MAX) {
        p->timer_pool_buffers[p->num_timer_pool_buffers++] = sample_buffer;
        stored = true;
    }
    mtl_timer_pool_unlock(p);
    if (!stored) {
        [(__bridge id<MTLCounterSampleBuffer>) sample_buffer release];
    }
}

static void mtl_timer_return_segments(struct pl_gpu_metal *p,
                                      struct mtl_timer_segment *segments,
                                      size_t num_segments)
{
    for (size_t i = 0; i < num_segments; i++) {
        if (segments[i].sample_buffer) {
            mtl_timer_pool_put(p, segments[i].sample_buffer);
            segments[i].sample_buffer = NULL;
        }
    }
}

static void mtl_timers_discard_pending(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_pending_timers; i++) {
        struct pl_timer_t *t = p->pending_timers[i].timer;
        if (t) {
            t->registered_gen = 0;
            mtl_timer_release(t);
        }
    }
    p->num_pending_timers = 0;
    mtl_timer_return_segments(p, p->timer_segments, p->num_timer_segments);
    p->num_timer_segments = 0;
}

static uint64_t mtl_timer_whole_buffer_ns(id<MTLCommandBuffer> c)
{
    CFTimeInterval elapsed = c.GPUEndTime - c.GPUStartTime;
    uint64_t ns = elapsed > 0 ? (uint64_t) (elapsed * 1e9) : 1;
    return ns ? ns : 1;
}

static void mtl_timer_commit_pending(struct pl_gpu_metal *p,
                                     id<MTLCommandBuffer> cb,
                                     bool simulated_error)
{
    size_t count = p->num_pending_timers;
    size_t num_segments = p->num_timer_segments;
    if (!count && !num_segments)
        return;

    struct mtl_timer_batch *batch = pl_alloc(NULL, sizeof(*batch));
    batch->entries = p->pending_timers;
    batch->count = count;
    batch->segments = p->timer_segments;
    batch->num_segments = num_segments;

    // Ownership moves to the completion handler; reset pending state so the
    // next command buffer generation starts with fresh sample indices.
    p->pending_timers = NULL;
    p->num_pending_timers = p->cap_pending_timers = 0;
    p->timer_segments = NULL;
    p->num_timer_segments = p->cap_timer_segments = 0;

    struct mtl_failed_flag *flag = p->cb_failed;
    if (flag) {
        mtl_failed_retain(flag);
        atomic_fetch_add_explicit(&flag->pending_timers, 1,
                                  memory_order_release);
    }

    // The handler also recycles sample buffers into `p`; gpu destruction and
    // finish wait for pending_timers before tearing down the gpu.
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
        @autoreleasepool {
            uint64_t whole_ns = mtl_timer_whole_buffer_ns(c);
            bool failed = simulated_error ||
                          c.status == MTLCommandBufferStatusError;

            NSData **resolved = NULL;
            if (!failed && batch->count && batch->num_segments) {
                resolved = pl_calloc(NULL, batch->num_segments,
                                     sizeof(*resolved));
            }
            for (size_t s = 0; s < batch->num_segments; s++) {
                struct mtl_timer_segment *seg = &batch->segments[s];
                if (failed || !resolved || !seg->sample_buffer || !seg->used)
                    continue;
                id<MTLCounterSampleBuffer> sb =
                    (__bridge id<MTLCounterSampleBuffer>) seg->sample_buffer;
                NSData *data = [sb resolveCounterRange:
                    NSMakeRange(0, (NSUInteger) seg->used)];
                NSUInteger need = (NSUInteger) seg->used *
                                  sizeof(MTLCounterResultTimestamp);
                if (data && data.length >= need)
                    resolved[s] = data;
            }

            for (size_t i = 0; i < batch->count; i++) {
                struct mtl_timer_entry *e = &batch->entries[i];
                uint64_t sample = 0;
                if (e->sampled && !failed && resolved &&
                    e->segment < batch->num_segments &&
                    resolved[e->segment] &&
                    e->start_index + 1 <
                        batch->segments[e->segment].used)
                {
                    const uint8_t *bytes = resolved[e->segment].bytes;
                    MTLCounterResultTimestamp t0, t1;
                    memcpy(&t0, bytes +
                        e->start_index * sizeof(MTLCounterResultTimestamp),
                        sizeof(t0));
                    memcpy(&t1, bytes +
                        (e->start_index + 1) *
                            sizeof(MTLCounterResultTimestamp),
                        sizeof(t1));
                    if (t0.timestamp != MTLCounterErrorValue &&
                        t1.timestamp != MTLCounterErrorValue &&
                        t1.timestamp >= t0.timestamp)
                    {
                        // MTLCommonCounterSetTimestamp resolves in nanoseconds
                        // on macOS (matching GPUStartTime/GPUEndTime); no
                        // tick-frequency conversion applies (MTL4's
                        // queryTimestampFrequency is for MTL4CounterHeap only).
                        uint64_t delta = t1.timestamp - t0.timestamp;
                        sample = delta ? delta : 1;
                    }
                }
                if (!failed) {
                    if (!sample)
                        sample = whole_ns; // fallback/unresolved sample
                    mtl_timer_publish(e->timer, sample);
                }
                mtl_timer_release(e->timer);
            }
            pl_free(resolved);        }

        mtl_timer_return_segments(p, batch->segments, batch->num_segments);
        pl_free(batch->segments);
        pl_free(batch->entries);
        pl_free(batch);
        if (flag) {
            atomic_fetch_sub_explicit(&flag->pending_timers, 1,
                                      memory_order_release);
            mtl_failed_release(flag);
        }
    }];
}

static bool mtl_timer_segment_create(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (!p->timer_counter_set)
        return false;

    void *sample_buffer = mtl_timer_pool_take(p);
    if (!sample_buffer) {
        @autoreleasepool {
            MTLCounterSampleBufferDescriptor *desc =
                [[MTLCounterSampleBufferDescriptor alloc] init];
            if (!desc)
                return false;
            desc.counterSet =
                (__bridge id<MTLCounterSet>) p->timer_counter_set;
            desc.storageMode = MTLStorageModeShared;
            desc.sampleCount = MTL_TIMER_SEGMENT_SAMPLES;

            NSError *err = nil;
            id<MTLCounterSampleBuffer> sb =
                [mtl_device(gpu) newCounterSampleBufferWithDescriptor:desc
                                                              error:&err];
            [desc release];
            if (!sb) {
                PL_WARN(p, "Metal: failed creating GPU timer sample buffer "
                        "(%s); falling back to whole-command-buffer timing",
                        err.localizedDescription ?
                        err.localizedDescription.UTF8String : "unknown error");
                return false;
            }
            sample_buffer = (__bridge void *) sb; // owns +1
        }
    }

    if (p->num_timer_segments == p->cap_timer_segments) {
        size_t newcap = p->cap_timer_segments ?
                        p->cap_timer_segments * 2 : 4;
        p->timer_segments = pl_realloc(NULL, p->timer_segments,
            newcap * sizeof(*p->timer_segments));
        p->cap_timer_segments = newcap;
    }
    p->timer_segments[p->num_timer_segments++] =
        (struct mtl_timer_segment) {
            .sample_buffer = sample_buffer,
            .used = 0,
            .capacity = MTL_TIMER_SEGMENT_SAMPLES,
            .gen = p->current_gen,
        };
    return true;
}

static bool mtl_timer_reserve_pair(pl_gpu gpu, unsigned *out_segment,
                                   unsigned *out_start,
                                   void **out_sample_buffer)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    struct mtl_timer_segment *seg = NULL;
    if (p->num_timer_segments) {
        seg = &p->timer_segments[p->num_timer_segments - 1];
        if (seg->gen != p->current_gen)
            seg = NULL;
    }
    if (!seg || seg->used + 2 > seg->capacity) {
        if (!mtl_timer_segment_create(gpu)) {
            p->timer_sampling_failed = true;
            return false;
        }
        seg = &p->timer_segments[p->num_timer_segments - 1];
    }

    *out_segment = (unsigned) (p->num_timer_segments - 1);
    *out_start = seg->used;
    seg->used += 2;
    *out_sample_buffer = seg->sample_buffer;
    return true;
}

static bool mtl_timer_sampling_supported(struct pl_gpu_metal *p,
                                         enum mtl_timer_op_kind kind,
                                         bool *out_stage)
{
    if (p->timer_sampling_failed || p->timer_force_fallback ||
        !p->timer_counter_set)
    {
        return false;
    }
    if (p->timer_stage_sampling) {
        *out_stage = true;
        return true;
    }
    bool encoder = false;
    switch (kind) {
    case MTL_TIMER_OP_RENDER:   encoder = p->timer_draw_sampling; break;
    case MTL_TIMER_OP_COMPUTE:  encoder = p->timer_dispatch_sampling; break;
    case MTL_TIMER_OP_BLIT:     encoder = p->timer_blit_sampling; break;
    }
    *out_stage = false;
    return encoder;
}

bool mtl_timer_per_pass_supported(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool stage = false;
    return mtl_timer_sampling_supported(p, MTL_TIMER_OP_RENDER, &stage);
}

void mtl_timer_force_fallback(pl_gpu gpu, bool force)
{
    if (!gpu)
        return;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    // Test override only: do not touch the permanent failure latch, so a
    // later force=false cannot resurrect sampling after allocation failed.
    p->timer_force_fallback = force;
}

struct mtl_timer_op mtl_timer_op_begin(pl_gpu gpu, pl_timer timer,
                                       enum mtl_timer_op_kind kind)
{
    struct mtl_timer_op op = {0};
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    if (!timer || !p->pending_cb)
        return op;

    // A timer may be registered at most once per pending command buffer.
    if (timer->registered_gen == p->current_gen)
        return op;

    bool stage = false;
    bool sampled = mtl_timer_sampling_supported(p, kind, &stage);
    unsigned segment = 0, start = 0;
    void *sample_buffer = NULL;
    if (sampled) {
        if (!mtl_timer_reserve_pair(gpu, &segment, &start,
                                    &sample_buffer))
        {
            sampled = false;
            stage = false;
        }
    }

    if (p->num_pending_timers == p->cap_pending_timers) {
        size_t newcap = p->cap_pending_timers ? p->cap_pending_timers * 2 : 16;
        p->pending_timers = pl_realloc(NULL, p->pending_timers,
            newcap * sizeof(*p->pending_timers));
        p->cap_pending_timers = newcap;
    }
    size_t idx = p->num_pending_timers++;
    p->pending_timers[idx] = (struct mtl_timer_entry) {
        .timer = timer,
        .segment = segment,
        .start_index = start,
        .sampled = sampled,
    };
    mtl_timer_retain(timer);
    timer->registered_gen = p->current_gen;

    op.timer = timer;
    op.registered = true;
    op.entry_index = (unsigned) idx;
    op.mode = sampled
            ? (stage ? MTL_TIMER_SAMPLE_STAGE : MTL_TIMER_SAMPLE_ENCODER)
            : MTL_TIMER_SAMPLE_NONE;
    if (sampled) {
        op.sample_buffer = sample_buffer;
        op.start_index = start;
        op.end_index = start + 1;
    }
    return op;
}

void mtl_timer_op_cancel(pl_gpu gpu, struct mtl_timer_op *op)
{
    if (!op || !op->registered)
        return;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    // Operations cancel their own freshly opened registration before encoding
    // any other operation, so it is always the most recent pending entry.
    if (op->entry_index + 1 == p->num_pending_timers &&
        p->pending_timers[op->entry_index].timer == op->timer)
    {
        struct mtl_timer_entry *e = &p->pending_timers[op->entry_index];
        // Never reuse reserved sample indices: an encoder or descriptor may
        // already reference them even if the operation failed.
        e->timer->registered_gen = 0;
        mtl_timer_release(e->timer);
        p->num_pending_timers--;
    }
    op->registered = false;
    op->sample_buffer = NULL;
    op->mode = MTL_TIMER_SAMPLE_NONE;
}

bool mtl_timer_op_attach_render(pl_gpu gpu, const struct mtl_timer_op *op,
                                MTLRenderPassDescriptor *rpd)
{
    (void) gpu;
    if (!op || op->mode != MTL_TIMER_SAMPLE_STAGE || !op->sample_buffer)
        return false;
    if (@available(macOS 11.0, *)) {
        MTLRenderPassSampleBufferAttachmentDescriptor *sa =
            rpd.sampleBufferAttachments[0];
        sa.sampleBuffer =
            (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer;
        sa.startOfVertexSampleIndex = op->start_index;
        sa.endOfVertexSampleIndex = MTLCounterDontSample;
        sa.startOfFragmentSampleIndex = MTLCounterDontSample;
        sa.endOfFragmentSampleIndex = op->end_index;
        return true;
    }
    return false;
}

bool mtl_timer_op_attach_compute(pl_gpu gpu, const struct mtl_timer_op *op,
                                 MTLComputePassDescriptor *cpd)
{
    (void) gpu;
    if (!op || op->mode != MTL_TIMER_SAMPLE_STAGE || !op->sample_buffer)
        return false;
    if (@available(macOS 11.0, *)) {
        MTLComputePassSampleBufferAttachmentDescriptor *sa =
            cpd.sampleBufferAttachments[0];
        sa.sampleBuffer =
            (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer;
        sa.startOfEncoderSampleIndex = op->start_index;
        sa.endOfEncoderSampleIndex = op->end_index;
        return true;
    }
    return false;
}

bool mtl_timer_op_attach_blit(pl_gpu gpu, const struct mtl_timer_op *op,
                              MTLBlitPassDescriptor *bpd)
{
    (void) gpu;
    if (!op || op->mode != MTL_TIMER_SAMPLE_STAGE || !op->sample_buffer)
        return false;
    if (@available(macOS 11.0, *)) {
        MTLBlitPassSampleBufferAttachmentDescriptor *sa =
            bpd.sampleBufferAttachments[0];
        sa.sampleBuffer =
            (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer;
        sa.startOfEncoderSampleIndex = op->start_index;
        sa.endOfEncoderSampleIndex = op->end_index;
        return true;
    }
    return false;
}

void mtl_timer_op_sample_render(const struct mtl_timer_op *op,
                                id<MTLRenderCommandEncoder> enc, bool end)
{
    if (!op || op->mode != MTL_TIMER_SAMPLE_ENCODER || !op->sample_buffer)
        return;
    // Only the end sample needs a barrier to order it after the operation;
    // the start sample has no prior work in this encoder.
    [enc sampleCountersInBuffer:
        (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer
                  atSampleIndex:end ? op->end_index : op->start_index
                    withBarrier:(end ? YES : NO)];
}

void mtl_timer_op_sample_compute(const struct mtl_timer_op *op,
                                 id<MTLComputeCommandEncoder> enc, bool end)
{
    if (!op || op->mode != MTL_TIMER_SAMPLE_ENCODER || !op->sample_buffer)
        return;
    [enc sampleCountersInBuffer:
        (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer
                  atSampleIndex:end ? op->end_index : op->start_index
                    withBarrier:(end ? YES : NO)];
}

void mtl_timer_op_sample_blit(const struct mtl_timer_op *op,
                              id<MTLBlitCommandEncoder> enc, bool end)
{
    if (!op || op->mode != MTL_TIMER_SAMPLE_ENCODER || !op->sample_buffer)
        return;
    [enc sampleCountersInBuffer:
        (__bridge id<MTLCounterSampleBuffer>) op->sample_buffer
                  atSampleIndex:end ? op->end_index : op->start_index
                    withBarrier:(end ? YES : NO)];
}

// Discard the uncommitted command buffer and create a fresh one. Work encoded
// after a recoverable error may depend on the failed submission, so it cannot
// be committed; invalidate its generation so waits never mistake a later
// generation's signal for completion.
static void mtl_recover_pending_cb(struct pl_gpu_metal *p)
{
    uint64_t dropped_gen = p->current_gen;
    mtl_discard_pending_gen(p, dropped_gen);

    mtl_timers_discard_pending(p);
    mtl_callbacks_discard_pending(p);

    if (p->pending_cb) {
        [(__bridge id<MTLCommandBuffer>) p->pending_cb release];
        p->pending_cb = NULL;
    }
    p->pending_work = false;

    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) p->queue;
    id<MTLCommandBuffer> next = queue ? [queue commandBuffer] : nil;
    if (!next) {
        pl_err(p->log, "Metal: failed creating recovery command buffer");
        mtl_mark_failed(p);
        return;
    }
    [next retain];
    p->pending_cb = (__bridge void *) next;
    p->current_gen++;
    pl_warn(p->log, "Metal: recovered with fresh command buffer "
            "(generation %llu, discarded generation %llu)",
            (unsigned long long) p->current_gen,
            (unsigned long long) dropped_gen);
}

// Inspect completion states recorded by Metal handlers; prune completed/errored
// entries, record failed generations and recover from recoverable errors.
static bool mtl_process_cb_errors(struct pl_gpu_metal *p)
{
    bool had_error = false;
    bool need_recover = false;

    for (size_t i = 0; i < p->num_cb_states; ) {
        struct mtl_cb_state *st = p->cb_states[i];
        bool err = atomic_load_explicit(&st->error, memory_order_acquire);
        if (err) {
            bool fatal = atomic_load_explicit(&st->fatal,
                                              memory_order_relaxed);
            mtl_report_cb_error(p, st->gen, fatal,
                                st->error_desc[0] ? st->error_desc
                                                  : "unknown error");
            mtl_cb_state_remove_at(p, i);
            had_error = true;
            if (!fatal)
                need_recover = true;
            continue;
        }
        // Only prune successes from the handler's own flag, never the event,
        // so a later generation's signal cannot mask a pending error.
        bool done = atomic_load_explicit(&st->completed,
                                         memory_order_acquire);
        if (done) {
            mtl_cb_state_remove_at(p, i);
            continue;
        }
        i++;
    }

    if (need_recover && !metal_is_failed(p))
        mtl_recover_pending_cb(p);
    return had_error;
}

// Wait for every committed completion handler to publish and the latest
// committed event to signal. A later success advancing the event must not
// mask an earlier failed generation whose handler has not run yet.
void mtl_wait_all_committed(struct pl_gpu_metal *p)
{
    while (!metal_is_failed(p)) {
        mtl_process_cb_errors(p);
        if (metal_is_failed(p))
            break;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
        bool event_done = !p->last_committed_gen ||
                          p->last_committed_failed ||
                          (ev && ev.signaledValue >= p->last_committed_gen);
        if (p->num_cb_states == 0 && event_done)
            break;
        if (p->last_committed_gen && !p->last_committed_failed) {
            enum mtl_wait_result r = metal_wait_gen_ex(p,
                p->last_committed_gen, 1000000);
            if (r == MTL_WAIT_DONE && p->num_cb_states > 0) {
                int depth = mtl_gpu_suspend(p);
                usleep(50);
                mtl_gpu_resume(p, depth);
            }
        } else {
            int depth = mtl_gpu_suspend(p);
            usleep(50);
            mtl_gpu_resume(p, depth);
        }
    }
    mtl_process_cb_errors(p);
}

// Wait for a committed generation with no successor command buffer. The gpu
// is terminally failed so metal_wait_gen_ex() refuses, but the command buffer
// must complete before finish/destroy drain callbacks and timers.
static void mtl_wait_detached_commit(struct pl_gpu_metal *p)
{
    uint64_t gen = p->detached_commit_gen;
    if (!gen)
        return;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    mtl_process_cb_errors(p);
    bool counted = false;
    while (ev && !metal_gen_failed(p, gen) && !p->last_committed_failed &&
           (ev.signaledValue < gen || metal_gen_tracked(p, gen)))
    {
        if (!counted) {
            p->cpu_waits++;
            counted = true;
        }
        int depth = mtl_gpu_suspend(p);
        if (ev.signaledValue < gen)
            [ev waitUntilSignaledValue:gen timeoutMS:100];
        else
            usleep(50);
        mtl_gpu_resume(p, depth);
        mtl_process_cb_errors(p);
    }
    p->detached_commit_gen = 0;
}

static pl_timer mtl_timer_create(pl_gpu gpu)
{
    (void) gpu;
    pl_timer t = pl_zalloc(NULL, sizeof(*t));
    atomic_flag_clear(&t->lock);
    atomic_init(&t->refs, 1);
    return t;
}

static void mtl_timer_destroy(pl_gpu gpu, pl_timer t)
{
    (void) gpu;
    mtl_timer_lock(t);
    t->destroyed = true;
    t->head = t->count = 0;
    mtl_timer_unlock(t);
    mtl_timer_release(t);
}

static uint64_t mtl_timer_query(pl_gpu gpu, pl_timer t)
{
    (void) gpu;
    uint64_t sample = 0;
    mtl_timer_lock(t);
    if (t->count) {
        sample = t->samples[t->head];
        t->head = (t->head + 1) % MTL_TIMER_RING;
        t->count--;
    }
    mtl_timer_unlock(t);
    return sample;
}

void mtl_test_inject_cb_error(struct pl_gpu_metal *p, int count)
{
    p->test_fail_cmd_buffers = count > 0 ? count : 1;
}

void mtl_test_inject_device_error(struct pl_gpu_metal *p)
{
    p->test_fail_cmd_buffers = 1;
    p->test_fail_device = true;
}

void mtl_test_inject_deferred_cb_error(struct pl_gpu_metal *p)
{
    p->test_fail_cmd_buffers = 1;
    p->test_hold_cb_error = true;
}

bool mtl_test_deferred_cb_error_ready(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        if (atomic_load_explicit(&p->cb_states[i]->error_deferred,
                                 memory_order_acquire))
            return true;
    }
    return false;
}

void mtl_test_publish_deferred_cb_error(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        struct mtl_cb_state *st = p->cb_states[i];
        if (atomic_exchange_explicit(&st->error_deferred, 0,
                                     memory_order_acq_rel))
        {
            atomic_store_explicit(&st->error, 1, memory_order_release);
        }
    }
}

void mtl_test_inject_deferred_cb_success(struct pl_gpu_metal *p)
{
    p->test_hold_cb_success = true;
}

bool mtl_test_deferred_cb_success_ready(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        if (atomic_load_explicit(&p->cb_states[i]->completed_deferred,
                                 memory_order_acquire))
            return true;
    }
    return false;
}

void mtl_test_publish_deferred_cb_success(struct pl_gpu_metal *p)
{
    for (size_t i = 0; i < p->num_cb_states; i++) {
        struct mtl_cb_state *st = p->cb_states[i];
        if (atomic_exchange_explicit(&st->completed_deferred, 0,
                                     memory_order_acq_rel))
        {
            atomic_store_explicit(&st->completed, 1, memory_order_release);
        }
    }
}

void mtl_test_set_wait_hook(struct pl_gpu_metal *p,
                            void (*cb)(struct pl_gpu_metal *, void *),
                            void *priv)
{
    p->test_wait_cb = cb;
    p->test_wait_priv = priv;
}

bool mtl_test_cb_error_is_fatal(void *ns_error)
{
    return mtl_cb_error_is_fatal((__bridge NSError *) ns_error);
}
static bool mtl_gpu_enter(struct pl_gpu_metal *p)
{
    mtl_gpu_lock(p);
    return p->lock_depth == 1;
}

static void mtl_gpu_leave(pl_gpu gpu, struct pl_gpu_metal *p, bool outer)
{
    bool pump = outer && !p->destroying;
    mtl_gpu_unlock(p);
    if (pump)
        mtl_callbacks_pump(gpu);
}

static pl_tex locked_tex_create(pl_gpu gpu, const struct pl_tex_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    pl_tex ret = p->destroying ? NULL : mtl_tex_create(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_tex_destroy(pl_gpu gpu, pl_tex tex)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    mtl_tex_destroy(gpu, tex);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_tex_invalidate(pl_gpu gpu, pl_tex tex)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    mtl_tex_invalidate(gpu, tex);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_tex_clear_ex(pl_gpu gpu, pl_tex tex,
                                const union pl_clear_color color)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_tex_clear_ex(gpu, tex, color);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_tex_blit(pl_gpu gpu, const struct pl_tex_blit_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_tex_blit(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
}

static bool locked_tex_upload(pl_gpu gpu,
                              const struct pl_tex_transfer_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = p->destroying ? false : mtl_tex_upload(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static bool locked_tex_download(pl_gpu gpu,
                                const struct pl_tex_transfer_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = p->destroying ? false : mtl_tex_download(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static bool locked_tex_poll(pl_gpu gpu, pl_tex tex, uint64_t timeout)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = p->destroying ? false : mtl_tex_poll(gpu, tex, timeout);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static pl_buf locked_buf_create(pl_gpu gpu, const struct pl_buf_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    pl_buf ret = p->destroying ? NULL : mtl_buf_create(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_buf_destroy(pl_gpu gpu, pl_buf buf)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    mtl_buf_destroy(gpu, buf);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_buf_write(pl_gpu gpu, pl_buf buf, size_t offset,
                             const void *data, size_t size)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_buf_write(gpu, buf, offset, data, size);
    mtl_gpu_leave(gpu, p, outer);
}

static bool locked_buf_read(pl_gpu gpu, pl_buf buf, size_t offset,
                            void *dest, size_t size)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = p->destroying ? false
                             : mtl_buf_read(gpu, buf, offset, dest, size);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_buf_copy(pl_gpu gpu, pl_buf dst, size_t dst_offset,
                            pl_buf src, size_t src_offset, size_t size)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_buf_copy(gpu, dst, dst_offset, src, src_offset, size);
    mtl_gpu_leave(gpu, p, outer);
}

static bool locked_buf_poll(pl_gpu gpu, pl_buf buf, uint64_t timeout)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = p->destroying ? false : mtl_buf_poll(gpu, buf, timeout);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static int locked_desc_namespace(pl_gpu gpu, enum pl_desc_type type)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    int ret = mtl_desc_namespace(gpu, type);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static pl_pass locked_pass_create(pl_gpu gpu,
                                  const struct pl_pass_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    pl_pass ret = p->destroying ? NULL : mtl_pass_create(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_pass_destroy(pl_gpu gpu, pl_pass pass)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    mtl_pass_destroy(gpu, pass);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_pass_run(pl_gpu gpu, const struct pl_pass_run_params *params)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_pass_run(gpu, params);
    mtl_gpu_leave(gpu, p, outer);
}

static pl_timer locked_timer_create(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    pl_timer ret = p->destroying ? NULL : mtl_timer_create(gpu);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_timer_destroy(pl_gpu gpu, pl_timer timer)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    mtl_timer_destroy(gpu, timer);
    mtl_gpu_leave(gpu, p, outer);
}

static uint64_t locked_timer_query(pl_gpu gpu, pl_timer timer)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    uint64_t ret = mtl_timer_query(gpu, timer);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}

static void locked_gpu_flush(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_gpu_flush(gpu);
    mtl_gpu_leave(gpu, p, outer);
}

static void locked_gpu_finish(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    if (!p->destroying)
        mtl_gpu_finish(gpu);
    mtl_gpu_leave(gpu, p, outer);
}

static bool locked_gpu_is_failed(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    bool outer = mtl_gpu_enter(p);
    bool ret = mtl_gpu_is_failed(gpu);
    mtl_gpu_leave(gpu, p, outer);
    return ret;
}
static const struct pl_gpu_fns pl_fns_metal = {
    .destroy        = mtl_gpu_destroy,
    .destroy_begin  = mtl_gpu_destroy_begin,
    .tex_create     = locked_tex_create,
    .tex_destroy    = locked_tex_destroy,
    .tex_invalidate = locked_tex_invalidate,
    .tex_clear_ex   = locked_tex_clear_ex,
    .tex_blit       = locked_tex_blit,
    .tex_upload     = locked_tex_upload,
    .tex_download   = locked_tex_download,
    .tex_poll       = locked_tex_poll,
    .buf_create     = locked_buf_create,
    .buf_destroy    = locked_buf_destroy,
    .buf_write      = locked_buf_write,
    .buf_read       = locked_buf_read,
    .buf_copy       = locked_buf_copy,
    .buf_poll       = locked_buf_poll,
    .desc_namespace = locked_desc_namespace,
    .pass_create    = locked_pass_create,
    .pass_destroy   = locked_pass_destroy,
    .pass_run       = locked_pass_run,
    .timer_create   = locked_timer_create,
    .timer_destroy  = locked_timer_destroy,
    .timer_query    = locked_timer_query,
    .gpu_flush      = locked_gpu_flush,
    .gpu_finish     = locked_gpu_finish,
    .gpu_is_failed  = locked_gpu_is_failed,
};

pl_gpu pl_gpu_create_metal(pl_log log, void *mtl_device, void *mtl_queue)
{
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>) mtl_device;
        if (!dev) {
            pl_err(log, "Metal: no device available");
            return NULL;
        }
        if (![dev supportsFamily:MTLGPUFamilyApple7]) {
            const char *name = dev.name ? [dev.name UTF8String] : "unknown";
            pl_err(log, "Metal device '%s' is not an Apple7 or newer GPU, which "
                   "is required", name);
            return NULL;
        }

        id<MTLCommandQueue> queue = nil;
        if (mtl_queue) {
            queue = (__bridge id<MTLCommandQueue>) mtl_queue;
            if ([queue device] != dev) {
                pl_err(log, "Metal: supplied command queue belongs to a "
                       "different device");
                return NULL;
            }
        }

        struct pl_gpu_t *gpu = pl_zalloc_obj(NULL, gpu, struct pl_gpu_metal);
        gpu->log = log;
        struct pl_gpu_metal *p = PL_PRIV(gpu);
        p->impl = pl_fns_metal;
        p->log = log;
        atomic_flag_clear(&p->timer_pool_lock);
        pl_mutex_init_type(&p->lock, PL_MUTEX_RECURSIVE);
        pl_mutex_init(&p->callback_lock);
        pl_mutex_init(&p->ops_lock);
        pl_assert(!pl_cond_init(&p->ops_cond));
        p->lock_depth = 0;
        p->active_ops = 0;

        [dev retain]; // gpu owns its own reference
        p->device = (__bridge void *) dev;

        if (queue) {
            [queue retain];
        } else {
            queue = [dev newCommandQueue]; // +1 owned by gpu
            if (!queue) {
                PL_ERR(gpu, "Metal: failed creating command queue");
                goto error;
            }
        }
        p->queue = (__bridge void *) queue;

        p->cb_failed = mtl_failed_create();
        if (!p->cb_failed) {
            PL_ERR(gpu, "Metal: failed allocating failure flag");
            goto error;
        }

        id<MTLSharedEvent> event = [dev newSharedEvent]; // +1 owned by gpu
        if (!event) {
            PL_ERR(gpu, "Metal: failed creating shared event");
            goto error;
        }
        p->sync_event = (__bridge void *) event;

        // Resolve timestamp sampling capabilities once; unsupported devices
        // leave all flags false.
        if (@available(macOS 10.15, *)) {
            id<MTLCounterSet> ts = nil;
            for (id<MTLCounterSet> cs in dev.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    ts = cs;
                    break;
                }
            }
            if (ts) {
                bool any = false;
                if (@available(macOS 11.0, *)) {
                    p->timer_stage_sampling = [dev supportsCounterSampling:
                        MTLCounterSamplingPointAtStageBoundary];
                    p->timer_draw_sampling = [dev supportsCounterSampling:
                        MTLCounterSamplingPointAtDrawBoundary];
                    p->timer_dispatch_sampling = [dev supportsCounterSampling:
                        MTLCounterSamplingPointAtDispatchBoundary];
                    p->timer_blit_sampling = [dev supportsCounterSampling:
                        MTLCounterSamplingPointAtBlitBoundary];
                    any = p->timer_stage_sampling ||
                          p->timer_draw_sampling ||
                          p->timer_dispatch_sampling ||
                          p->timer_blit_sampling;
                }
                if (any) {
                    [ts retain];
                    p->timer_counter_set = (__bridge void *) ts;
                }
            }
        }

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) {
            PL_ERR(gpu, "Metal: failed creating initial command buffer");
            goto error;
        }
        [cb retain];
        p->pending_cb = (__bridge void *) cb;
        p->current_gen = 1;

        // SPIR-V compiler (needed for GLSL → SPIR-V → MSL pipeline).
        uint32_t spv_ver = PL_SPV_VERSION(1, 3);
        p->spirv = pl_spirv_create(log, (struct pl_spirv_version) {
            .env_version = pl_spirv_version_to_vulkan(spv_ver),
            .spv_version = spv_ver,
        });
        if (!p->spirv) {
            PL_ERR(gpu, "Failed creating SPIR-V compiler (no shaderc/glslang?)");
            goto error;
        }

        gpu->glsl.version = 450;
        gpu->glsl.vulkan = true;
        gpu->glsl.compute = true;
        // Per-dimension limits follow the device, but the total workgroup cap
        // stays at 512: the shader generator bakes local_size before a pipeline
        // exists and kernels may have lower per-pipeline limits. Explicit
        // pl_pass shaders may exceed it up to their cached pipeline limit.
        MTLSize dev_max_tg = dev.maxThreadsPerThreadgroup;
        uint32_t max_threads_x = dev_max_tg.width
            ? (uint32_t) PL_MIN(dev_max_tg.width, (NSUInteger) UINT32_MAX)
            : 512;
        uint32_t max_threads_y = dev_max_tg.height
            ? (uint32_t) PL_MIN(dev_max_tg.height, (NSUInteger) UINT32_MAX)
            : 512;
        uint32_t max_threads_z = dev_max_tg.depth
            ? (uint32_t) PL_MIN(dev_max_tg.depth, (NSUInteger) UINT32_MAX)
            : 64;
        gpu->glsl.max_group_threads = 512;
        gpu->glsl.max_group_size[0] = max_threads_x;
        gpu->glsl.max_group_size[1] = max_threads_y;
        gpu->glsl.max_group_size[2] = max_threads_z;
        NSUInteger tg_mem = dev.maxThreadgroupMemoryLength;
        gpu->glsl.max_shmem_size = tg_mem ? (size_t) tg_mem : (32u << 10);

        size_t max_buf = (size_t) dev.maxBufferLength;
        if (!max_buf)
            max_buf = 256u << 20;
        size_t max_texel = mtl_max_texel_size();
        size_t max_ubo = PL_MIN(max_buf, (size_t) (64 * 1024));
        gpu->limits = (struct pl_gpu_limits) {
            .thread_safe = true,
            .callbacks = true,
            .max_buf_size = max_buf,
            .max_ubo_size = max_ubo,
            .max_ssbo_size = max_buf,
            .max_vbo_size = max_buf,
            .max_mapped_size = max_buf,
            .host_cached = true,
            .max_mapped_vram = max_buf,
            .max_tex_1d_dim = 16384,
            .max_tex_2d_dim = 16384,
            .max_tex_3d_dim = 2048,
            // max_buffer_texels is format-independent; bound by the largest
            // texel size so multi-byte formats cannot exceed maxBufferLength.
            .max_buffer_texels = max_texel ? max_buf / max_texel : 0,
            .blittable_1d_3d = true,
            .buf_transfer = true,
            .align_tex_xfer_pitch = 1,
            .align_tex_xfer_offset = 16,
            .max_variable_comps = 0,
            .max_constants = 0,
            .array_size_constants = false,
            .max_pushc_size = 4096,
            .align_vertex_stride = 1,
            .max_dispatch = { 65535, 65535, 65535 },
            .fragment_queues = 1,
            .compute_queues = 1,
        };

        gpu->export_caps.tex = PL_HANDLE_MTL_TEX;
        gpu->import_caps.tex = PL_HANDLE_MTL_TEX | PL_HANDLE_IOSURFACE;

        mtl_setup_formats(gpu);

        const char *name = dev.name ? [dev.name UTF8String] : "unknown";
        PL_INFO(gpu, "Metal GPU device: %s", name);
        return pl_gpu_finalize(gpu);

error:
        mtl_gpu_destroy(gpu);
        return NULL;
    }
}
