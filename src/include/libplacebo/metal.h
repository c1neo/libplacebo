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

#ifndef LIBPLACEBO_METAL_H_
#define LIBPLACEBO_METAL_H_

#include <libplacebo/gpu.h>
#include <libplacebo/swapchain.h>

PL_API_BEGIN

// Native Metal backend (macOS 14+, Apple7+ GPUs).
// Objective-C objects are passed as opaque `void *` (bridged `id<MTL...>` /
// `CAMetalLayer *`) and retained by the backend.
//
// Thread-safety: concurrent-safe with reentrant callbacks. Destruction must
// not race with use; GPU destruction is rejected while callbacks, active
// frames, live swapchains, live MetalFX scalers, teardown, or a reentrant
// active operation are present, and waits for in-flight creation.

typedef const struct pl_metal_t {
    pl_gpu gpu;
    void *device;   // id<MTLDevice>       (+1 retained)
    void *queue;    // id<MTLCommandQueue> (+1 retained)
} *pl_metal;

struct pl_metal_params {
    // Existing id<MTLDevice> (bridged to void *), or NULL for the system default.
    void *device;
    // Existing id<MTLCommandQueue> owned by `device`, or NULL to create one.
    void *queue;
};

#define pl_metal_params(...) (&(struct pl_metal_params) { __VA_ARGS__ })

// Optional pipeline archive persistence: set PL_METAL_ARCHIVE_DIR to an
// absolute, user-owned cache directory before creating the GPU. Otherwise
// compiled objects are cached in memory only.
PL_API pl_metal pl_metal_create(pl_log log, const struct pl_metal_params *params);
// Destroys the Metal GPU and all associated resources. Must not be called from
// a libplacebo callback or concurrently with other callers using this GPU.
PL_API void pl_metal_destroy(pl_metal *metal);
PL_API pl_metal pl_metal_get(pl_gpu gpu);

// Display capability probe result.
enum pl_metal_display_support {
    // Not queried (e.g. off the main thread or headless).
    PL_METAL_DISPLAY_SUPPORT_UNKNOWN = 0,
    // Queried and not supported.
    PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED,
    // Queried and supported.
    PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
};

// Display color capabilities, used as a best-effort fallback for automatic
// swapchain configuration when no explicit colorspace hint is set.
struct pl_metal_display_info {
    // Wide-color (Display P3) output support.
    enum pl_metal_display_support wide_color;
    // HDR/EDR output support (EDR headroom > 1.0).
    enum pl_metal_display_support hdr;
};

// Query display color capabilities for a CGDirectDisplayID (0 = main display).
//
// Safe to call from any thread and never dispatches to the main thread.
// HDR/EDR uses NSScreen when available and is only detected on the main
// thread (otherwise `hdr` is UNKNOWN). `out` must be non-NULL; if `out` is
// NULL or no online display is available (e.g. headless), returns false and/or
// leaves fields UNKNOWN. Partial results are possible; automatic swapchain
// fallback ignores incomplete results.
PL_API bool pl_metal_probe_display(uint32_t display_id,
                                   struct pl_metal_display_info *out);

// Attempt to recover from a recoverable Metal command-buffer failure.
//
// Command-buffer failures (e.g. GPU page faults or timeouts) are handled
// automatically at command-buffer boundaries: work from the failed generation
// is abandoned, uncommitted work encoded after it is discarded, and a fresh
// command buffer is started. This waits for previously submitted work to
// observe latent errors and returns true if the GPU is usable afterwards. It
// returns false if the device/queue failed unrecoverably; pl_gpu_is_failed()
// stays true and the GPU must be destroyed and recreated.
//
// Resources last touched in a failed or discarded generation report a
// terminal failure: pl_buf_poll/pl_tex_poll return false, while reads and
// downloads fail. A host write (pl_buf_write) or new GPU clear/upload/pass
// reinitializes them. The Metal swapchain drops frames whose pending work
// failed or was discarded.
PL_API bool pl_metal_recover(pl_metal metal);

// Like pl_metal_recover(), but if `recovered` is non-NULL, sets it to true if
// any recoverable command-buffer error was observed since the previous status
// query (pl_metal_recover_ex() with non-NULL `recovered`, or
// pl_metal_take_recovery()), whether it was reconciled automatically at a
// command-buffer boundary or during this call. The pending recovery status is
// consumed by a query using `recovered`, even if the query returns false due
// to an unrecoverable failure, so a subsequent query reports only later
// errors. pl_metal_recover() leaves the status untouched.
PL_API bool pl_metal_recover_ex(pl_metal metal, bool *recovered);

enum pl_metal_recovery_status {
    PL_METAL_RECOVERY_NONE = 0, // no recoverable error, GPU usable
    PL_METAL_RECOVERY_RECOVERED, // recoverable error(s) reconciled
    PL_METAL_RECOVERY_FAILED,   // unrecoverable GPU failure
};

// Non-blocking status query and consume for recoverable command-buffer
// errors. Reconciles completion-handler errors at the current boundary (without
// waiting for in-flight GPU work) and reports whether real recoverable errors
// were observed since the previous status query, or whether the GPU is
// terminally failed. Each query consumes the pending recovered status,
// including a query that reports FAILED; FAILED stays sticky and takes
// precedence over RECOVERED.
PL_API enum pl_metal_recovery_status pl_metal_take_recovery(pl_metal metal);

struct pl_metal_swapchain_params {
    // CAMetalLayer to present onto (bridged to void *). Required.
    void *layer;
    // Desired number of frames in flight (2..3 typical).
    int swapchain_depth;
    // Requested alpha depth (0 = opaque).
    int alpha_bits;
    // Requested color depth (0 = automatic).
    int color_bits;
    // Avoid 10-bit SDR formats when possible.
    bool disable_10bit_sdr;
    // Opt-in asynchronous presentation feedback (MTLDrawable presented
    // handler). When true, pl_swapchain_get_present_info() reports observed
    // presentation timestamps; false (the default) reports none.
    bool present_feedback;
    // Optional display capabilities used as fallback only when no explicit
    // colorspace hint is active. Must be complete (no UNKNOWN fields), from
    // pl_metal_probe_display() or populated for the layer's display;
    // otherwise no fallback is applied and built-in SDR sRGB defaults are
    // used. Explicit colorspace hints take precedence.
    const struct pl_metal_display_info *display_info;
};

#define pl_metal_swapchain_params(...) \
    (&(struct pl_metal_swapchain_params) { .swapchain_depth = 3, __VA_ARGS__ })

PL_API pl_swapchain pl_metal_create_swapchain(pl_metal metal,
    const struct pl_metal_swapchain_params *params);

// Wrap an externally-owned MTLTexture (bridged to void *) as a renderable pl_tex.
PL_API pl_tex pl_metal_wrap_tex(pl_metal metal, void *mtl_texture);

// LRU cache of pl_tex wrappers for external MTLTextures, e.g. plane textures
// from CoreVideo's CVMetalTextureCache (not a decoder or pixel buffer pool).
//
// Entries are keyed by (mtl_texture, format, w, h) and only support plain 2D
// textures (MTLTextureType2D, arrayLength 1, depth 1, one mip, not
// multisampled). `format` must match the texture's pixel format and belong to
// the cache's gpu, and the texture must belong to the gpu's MTLDevice;
// mismatched format, dimensions, type or device are rejected with NULL.
// Callers must pass a live MTLTexture/CVMetalTextureRef; stale or destroyed
// handles are unsafe and cannot be detected.
//
// Ownership: get()/get_corevideo() return an acquired wrapper reference that
// must be balanced by one release(cache, tex) or pl_tex_destroy(gpu, &tex).
// The cache holds wrappers until cleared, evicted (LRU prefers unpinned
// entries, detaching the LRU entry only if all are pinned), or destroyed;
// detached entries stay alive for their acquired references. release() and
// pl_tex_destroy() validate ownership and reference count: extra/foreign
// releases on live wrappers are rejected (extra calls log an error), and
// pl_tex_destroy() on a cached wrapper detaches it while consuming one
// acquired reference. Pass the owning cache to release(), or NULL only for a
// wrapper detached by a cache that has since been destroyed.
//
// The cache is bound to its Metal gpu and must be destroyed before
// pl_metal_destroy()/pl_gpu_destroy(). If the gpu is destroyed first, cached
// entries are invalidated automatically (get() returns NULL), the cache
// remains safe to destroy, and acquired wrappers may be released without
// touching the gpu but must not be used for GPU work.
//
// Retaining an MTLTexture alone does not prevent CoreVideo/VideoToolbox
// decoder pools from recycling the backing CVPixelBuffer: plain get() callers
// must retain the CVMetalTextureRef/CVPixelBuffer while using the wrapper.
// get_corevideo() retains the CVMetalTextureRef (and pixel buffer) only while
// the entry has acquired clients; when the last client releases or destroys
// the wrapper, the CV pin is dropped and idle cached entries keep only the
// MTLTexture. Distinct CV refs seen on hits stay retained until all acquired
// clients release.
//
// Not thread-safe; render thread only.
typedef struct pl_metal_tex_cache_t *pl_metal_tex_cache;

struct pl_metal_tex_cache_params {
    // Maximum number of cached wrappers (0 = default 64).
    int max_entries;
};
#define pl_metal_tex_cache_params(...) \
    (&(struct pl_metal_tex_cache_params) { __VA_ARGS__ })

PL_API pl_metal_tex_cache pl_metal_tex_cache_create(pl_metal metal,
    const struct pl_metal_tex_cache_params *params);
PL_API void pl_metal_tex_cache_destroy(pl_metal_tex_cache *cache);
PL_API void pl_metal_tex_cache_clear(pl_metal_tex_cache cache);

// Acquire a cached wrapper for an MTLTexture.
PL_API pl_tex pl_metal_tex_cache_get(pl_metal_tex_cache cache,
    void *mtl_texture, pl_fmt format, int w, int h);

// Acquire a cached wrapper from a CVMetalTextureRef (bridged to void *). The
// cache retains the CVMetalTextureRef (and its CVPixelBuffer) while the
// wrapper has acquired clients; the caller may release its own reference
// after this call returns.
PL_API pl_tex pl_metal_tex_cache_get_corevideo(pl_metal_tex_cache cache,
    void *cv_metal_texture, pl_fmt format, int w, int h);

// Drop one acquired wrapper reference. `cache` must be the owning cache, or
// NULL for a wrapper detached by a destroyed cache. Extra or foreign releases
// are rejected.
PL_API void pl_metal_tex_cache_release(pl_metal_tex_cache cache, pl_tex tex);

// MetalFX spatial upscaler (MTLFXSpatialScaler).
typedef struct pl_metal_fx_t *pl_metal_fx;

struct pl_metal_fx_params {
    int input_w, input_h;
    int output_w, output_h;
    pl_fmt input_format;
    pl_fmt output_format;
    // Target signal color space; selects MetalFX colorProcessingMode automatically.
    struct pl_color_space color;
};
#define pl_metal_fx_params(...) (&(struct pl_metal_fx_params) { __VA_ARGS__ })

// The scaler requires its parent `pl_metal` to outlive it; parent destruction
// is rejected while any scaler is alive.
PL_API pl_metal_fx pl_metal_fx_create(pl_metal metal, const struct pl_metal_fx_params *params);
// Must not race with pl_metal_fx_upscale() on the same scaler.
PL_API void pl_metal_fx_destroy(pl_metal_fx *fx);

// Encode a MetalFX spatial upscale from `src` into `dst` in the Metal gpu's
// pending command buffer, after previously encoded libplacebo work. `src` and
// `dst` must be Metal-backend textures with the formats and dimensions passed
// at creation; `dst` must use private storage. Caller flushes/presents as
// usual. MetalFX spatial upscaling is opaque-only: input alpha is ignored and
// output alpha is always 1.0.
PL_API bool pl_metal_fx_upscale(pl_metal_fx fx, pl_gpu gpu, pl_tex src, pl_tex dst);

PL_API_END

#endif // LIBPLACEBO_METAL_H_
