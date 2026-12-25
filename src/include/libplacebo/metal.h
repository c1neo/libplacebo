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
// Objective-C objects are passed across this C API as opaque `void *`
// (bridged from `id<MTL...>` / `CAMetalLayer *`) and retained by the backend.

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

PL_API pl_metal pl_metal_create(pl_log log, const struct pl_metal_params *params);
PL_API void pl_metal_destroy(pl_metal *metal);
PL_API pl_metal pl_metal_get(pl_gpu gpu);

// Tri-state display capability result.
enum pl_metal_display_support {
    // Capability could not be queried (e.g. off the main thread or headless).
    PL_METAL_DISPLAY_SUPPORT_UNKNOWN = 0,
    // Capability was queried and is not supported.
    PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED,
    // Capability was queried and is supported.
    PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
};

// Color capabilities of a display, used as a best-effort fallback hint for
// automatic swapchain configuration when no explicit colorspace hint is set.
struct pl_metal_display_info {
    // Wide-color (Display P3) output support.
    enum pl_metal_display_support wide_color;
    // HDR/EDR output support (display EDR headroom > 1.0).
    enum pl_metal_display_support hdr;
};

// Query display color capabilities for a CGDirectDisplayID (0 = main display).
//
// Wide-color detection uses CoreGraphics and is safe to call from any thread.
// HDR/EDR detection queries NSScreen when AppKit is available and only when
// called on the main thread; off the main thread `hdr` is left UNKNOWN. Never
// dispatches to the main thread. `out` must be non-NULL; when it is NULL or no
// online display is available (e.g. headless), returns false and/or leaves
// fields as UNKNOWN. A returned struct may still be partial (e.g. hdr UNKNOWN);
// swapchain automatic fallback ignores incomplete results.
PL_API bool pl_metal_probe_display(uint32_t display_id,
                                   struct pl_metal_display_info *out);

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
    // handler). When true, pl_swapchain_get_present_info() reports the latest
    // observed presentation timestamp; zero (the default) preserves the legacy
    // behavior and reports no presentation feedback.
    bool present_feedback;
    // Optional display capabilities used only as a fallback when no explicit
    // colorspace hint is active. Pass a complete pl_metal_display_info (e.g.
    // from pl_metal_probe_display(), or populated by the caller for the
    // layer's display). If NULL or incomplete (any field UNKNOWN), no
    // display-derived fallback is applied and built-in SDR sRGB defaults are
    // used. Explicit colorspace hints always take precedence.
    const struct pl_metal_display_info *display_info;
};

#define pl_metal_swapchain_params(...) \
    (&(struct pl_metal_swapchain_params) { .swapchain_depth = 3, __VA_ARGS__ })

PL_API pl_swapchain pl_metal_create_swapchain(pl_metal metal,
    const struct pl_metal_swapchain_params *params);

// Wrap an externally-owned MTLTexture (bridged to void *) as a renderable pl_tex.
PL_API pl_tex pl_metal_wrap_tex(pl_metal metal, void *mtl_texture);

// MetalFX spatial upscaler (classic MTLFXSpatialScaler).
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

PL_API pl_metal_fx pl_metal_fx_create(pl_metal metal, const struct pl_metal_fx_params *params);
PL_API void pl_metal_fx_destroy(pl_metal_fx *fx);

// Encode a MetalFX spatial upscale from `src` into `dst` into the Metal gpu's pending
// command buffer. src/dst must be Metal-backend pl_tex with the formats/dimensions
// passed at creation. dst must use private storage. Ordered after previously encoded
// libplacebo work; caller flushes/presents as usual. MetalFX spatial upscaling is
// opaque-only: it ignores input alpha and always writes alpha = 1.0.
PL_API bool pl_metal_fx_upscale(pl_metal_fx fx, pl_gpu gpu, pl_tex src, pl_tex dst);

PL_API_END

#endif // LIBPLACEBO_METAL_H_
