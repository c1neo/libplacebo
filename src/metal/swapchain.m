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

/* Metal GPU backend — swapchain (CAMetalLayer present).
 *
 * start_frame vends the next CAMetalDrawable and wraps its texture as a
 * renderable pl_tex (via PL_HANDLE_MTL_TEX import); the caller renders into it
 * through the normal libplacebo pass path; swap_buffers flushes pending GPU
 * work and presents the drawable on the libplacebo queue.
 *
 * Layer configuration (pixel format, CGColorSpace, EDR) is updated from
 * colorspace_hint(). Colorspace_hint() may be called while a frame is in
 * progress; in that case the new configuration is applied before the next
 * nextDrawable (CAMetalLayer properties must be set before vending a drawable).
 *
 * MRC (no -fobjc-arc): drawable/layer/condition are explicitly retained and
 * released on every path. The completed-handler block captures only raw
 * pointers; ownership of the drawable reference and the condition reference is
 * explicitly transferred to the handler. The wrapped drawable pl_tex is kept
 * in a pending-frame slot until its completion handler has fired and is only
 * destroyed on the render thread (pl_gpu is not thread-safe), after presentation.
 *
 * Opt-in presentation feedback registers a presented-handler block that retains
 * only the standalone refcounted feedback state (never the swapchain, layer,
 * drawable, or GPU), so callbacks may safely outlive swapchain destruction.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/CAEDRMetadata.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>
#include <objc/message.h>
#include <libkern/OSByteOrder.h>
#include <pthread.h>
#include <Block.h>

// Interne Header VOR <libplacebo/metal.h> (PL_DEPRECATED_IN-Redefine, siehe gpu.h).
#include "gpu.h"
#include "swapchain.h"
#include "../swapchain.h"
#include "swapchain.h"

#include <libplacebo/metal.h>

// Legacy/internal entry point (still used by the existing test harness).
pl_swapchain pl_metal_swapchain_create(pl_gpu gpu, void *layer_ptr);

#define MTL_MAX_PENDING_FRAMES 8

// Refcounted presentation feedback state. Deliberately standalone (no
// pointers back to the swapchain, GPU, layer, or drawable) so a presented
// handler can outlive pl_swapchain_destroy() safely. `presented_time` is a
// CFTimeInterval in seconds on the CACurrentMediaTime() host clock, matching
// MTLDrawable.presentedTime.
struct mtl_present_feedback {
    _Atomic int refs;
    pthread_mutex_t lock;
    uint64_t swaps;          // submitted swaps, 1-based ids
    uint64_t presented_swap; // newest swap observed presented (0 = none)
    double presented_time;   // presentation timestamp of `presented_swap`
};

struct mtl_present_feedback *mtl_present_feedback_create(void)
{
    struct mtl_present_feedback *fb = calloc(1, sizeof(*fb));
    if (!fb)
        return NULL;

    atomic_init(&fb->refs, 1);
    if (pthread_mutex_init(&fb->lock, NULL) != 0) {
        free(fb);
        return NULL;
    }
    return fb;
}

void mtl_present_feedback_retain(struct mtl_present_feedback *fb)
{
    if (!fb)
        return;
    atomic_fetch_add_explicit(&fb->refs, 1, memory_order_relaxed);
}

void mtl_present_feedback_release(struct mtl_present_feedback *fb)
{
    if (!fb)
        return;
    if (atomic_fetch_sub_explicit(&fb->refs, 1, memory_order_acq_rel) == 1) {
        pthread_mutex_destroy(&fb->lock);
        free(fb);
    }
}

int mtl_present_feedback_refcount(struct mtl_present_feedback *fb)
{
    return fb ? atomic_load_explicit(&fb->refs, memory_order_relaxed) : 0;
}

uint64_t mtl_present_feedback_record_swap(struct mtl_present_feedback *fb)
{
    if (!fb)
        return 0;

    pthread_mutex_lock(&fb->lock);
    uint64_t swap_id = ++fb->swaps;
    pthread_mutex_unlock(&fb->lock);
    return swap_id;
}

void mtl_present_feedback_publish(struct mtl_present_feedback *fb,
                                  uint64_t swap_id, double presented_time)
{
    // Ignore skipped/never-presented drawables and malformed ids.
    if (!fb || swap_id == 0 || !(presented_time > 0.0))
        return;

    pthread_mutex_lock(&fb->lock);
    // Never move feedback backwards if callbacks arrive out of order.
    if (swap_id > fb->presented_swap) {
        fb->presented_swap = swap_id;
        fb->presented_time = presented_time;
    }
    pthread_mutex_unlock(&fb->lock);
}

static int64_t present_age_ns(double now, double presented_time)
{
    double age_s = now - presented_time;
    if (!(age_s > 0.0))
        return 0;

    double age_ns = age_s * 1e9;
    if (!(age_ns < (double) INT64_MAX))
        return INT64_MAX;
    return (int64_t) age_ns;
}

bool mtl_present_feedback_query_at(struct mtl_present_feedback *fb,
                                   struct pl_swapchain_present_info *out,
                                   double now)
{
    if (!out)
        return false;
    *out = (struct pl_swapchain_present_info) {0};
    if (!fb)
        return false;

    pthread_mutex_lock(&fb->lock);
    uint64_t swaps = fb->swaps;
    uint64_t presented = fb->presented_swap;
    double presented_time = fb->presented_time;
    pthread_mutex_unlock(&fb->lock);

    if (!presented)
        return false;

    *out = (struct pl_swapchain_present_info) {
        .swaps = swaps,
        .presented_swap = presented,
        .presented_age_ns = present_age_ns(now, presented_time),
    };
    return true;
}

// Objective-C owner for the feedback reference held by a presented-handler
// block. The handler consumes the reference when it runs; if the block is
// destroyed without ever running (e.g. a discarded/never-presented drawable),
// -dealloc consumes it instead. Exactly one of the two paths releases it.
@interface PLMetalPresentFeedbackBox : NSObject {
    struct mtl_present_feedback *fb; // owned reference, or NULL once consumed
    uint64_t swap_seq;
    _Atomic bool consumed;
}
- (instancetype)initWithFeedback:(struct mtl_present_feedback *)feedback
                            swap:(uint64_t)swap_id;
- (void)presentedAtTime:(CFTimeInterval)presented_time;
@end

@implementation PLMetalPresentFeedbackBox

- (instancetype)initWithFeedback:(struct mtl_present_feedback *)feedback
                            swap:(uint64_t)swap_id
{
    self = [super init];
    if (self) {
        fb = feedback;
        swap_seq = swap_id;
        atomic_init(&consumed, false);
    }
    return self;
}

- (void)presentedAtTime:(CFTimeInterval)presented_time
{
    bool expected = false;
    if (!atomic_compare_exchange_strong(&consumed, &expected, true))
        return;

    struct mtl_present_feedback *owned = fb;
    fb = NULL;
    if (presented_time > 0.0)
        mtl_present_feedback_publish(owned, swap_seq, presented_time);
    mtl_present_feedback_release(owned);
}

- (void)dealloc
{
    bool expected = false;
    if (atomic_compare_exchange_strong(&consumed, &expected, true)) {
        struct mtl_present_feedback *owned = fb;
        fb = NULL;
        mtl_present_feedback_release(owned);
    }
    [super dealloc];
}

@end

// Create a copied presented-handler block that owns one feedback reference via
// PLMetalPresentFeedbackBox. The caller owns the returned block (+1) and must
// pass it to addPresentedHandler: (which copies/retains it) and then
// Block_release() its own reference.
static MTLDrawablePresentedHandler create_presented_handler(
    struct mtl_present_feedback *fb, uint64_t swap_seq)
{
    if (!fb)
        return NULL;

    mtl_present_feedback_retain(fb);
    PLMetalPresentFeedbackBox *box =
        [[PLMetalPresentFeedbackBox alloc] initWithFeedback:fb swap:swap_seq];
    if (!box) {
        mtl_present_feedback_release(fb);
        return NULL;
    }

    MTLDrawablePresentedHandler handler = Block_copy(^(id<MTLDrawable> drawable) {
        CFTimeInterval presented_time =
            drawable ? drawable.presentedTime : 0.0;
        [box presentedAtTime:presented_time];
    });
    [box release]; // the copied block owns the box reference now
    return handler;
}

void mtl_present_feedback_test_discard_handler(struct mtl_present_feedback *fb,
                                               uint64_t swap_id)
{
    MTLDrawablePresentedHandler handler = create_presented_handler(fb, swap_id);
    if (handler)
        Block_release(handler);
}

// Minimal test stand-in for a presented drawable; only `presentedTime` is read
// by the presented handler.
@interface PLMetalTestPresentedDrawable : NSObject {
    CFTimeInterval test_presented_time;
}
- (instancetype)initWithPresentedTime:(CFTimeInterval)time;
@end

@implementation PLMetalTestPresentedDrawable

- (instancetype)initWithPresentedTime:(CFTimeInterval)time
{
    self = [super init];
    if (self)
        test_presented_time = time;
    return self;
}

- (CFTimeInterval)presentedTime
{
    return test_presented_time;
}

@end

void mtl_present_feedback_test_run_handler(struct mtl_present_feedback *fb,
                                           uint64_t swap_id,
                                           double presented_time)
{
    MTLDrawablePresentedHandler handler =
        create_presented_handler(fb, swap_id);
    if (!handler)
        return;

    PLMetalTestPresentedDrawable *drawable =
        [[PLMetalTestPresentedDrawable alloc]
            initWithPresentedTime:(CFTimeInterval) presented_time];
    handler((id<MTLDrawable>) drawable);
    [drawable release];
    Block_release(handler);
}

struct mtl_sw_pending {
    pl_tex fbo;         // wrapped drawable texture, destroyed on render thread
    bool in_use;        // owned by render thread (set/cleared there)
    bool completed;     // set by completion handler, guarded by cond
};

struct pl_sw_metal {
    struct pl_sw_fns impl;
    void *layer;            // CAMetalLayer *           (+1 retained)
    void *drawable;         // id<CAMetalDrawable>      current frame, or NULL (+1)
    pl_tex fbo;             // wrapped texture of current frame, or NULL
    void *cond;             // NSCondition *            (+1 retained)

    // Presentation / backpressure state
    int swapchain_depth;    // requested frames in flight, clamped to [1, 3]
    int frames_in_flight;   // presented but not yet completed; guarded by cond
    bool submitted;         // submit_frame() called for the current frame
    struct mtl_sw_pending pending[MTL_MAX_PENDING_FRAMES];
    struct mtl_present_feedback *feedback; // owned ref, or NULL if disabled

    // pl_metal_swapchain_params copy
    int alpha_bits;
    int color_bits;
    bool disable_10bit_sdr;

    // Detected or caller-supplied display capabilities (fallback hint only).
    struct pl_metal_display_info display_info;

    // Active layer configuration
    MTLPixelFormat pixel_format;
    CFStringRef cs_name;    // static CGColorSpace name, non-owning; NULL = nil
    bool edr;
    bool config_dirty;      // defer applying to the layer until nextDrawable
    struct pl_color_space csp;  // what the layer signal actually is
    enum pl_alpha_mode alpha;

    // Cached capability/format lookups to avoid per-frame scans.
    bool has_bgr10;
    bool has_rgba16f;
    MTLPixelFormat drawable_fmt_pf;
    pl_fmt drawable_fmt;
    bool drawable_fmt_valid;

    // Last normalized colorspace hint, to skip no-op hints entirely.
    bool have_last_hint;
    bool last_hint_explicit;
    struct pl_color_space last_hint;
};

static inline CAMetalLayer *sw_layer(struct pl_sw_metal *p)
{
    return (__bridge CAMetalLayer *) p->layer;
}

static inline NSCondition *sw_cond(struct pl_sw_metal *p)
{
    return (__bridge NSCondition *) p->cond;
}

// Find a pl_fmt that corresponds to a MTLPixelFormat and is usable as a
// render target + blit source/destination (the swapchain fbo contract).
static pl_fmt find_fmt_for_mtl(pl_gpu gpu, MTLPixelFormat pf, bool need_render_blit)
{
    for (int i = 0; i < gpu->num_formats; i++) {
        pl_fmt fmt = gpu->formats[i];
        if (mtl_fmt(fmt) != pf)
            continue;
        if (need_render_blit) {
            const enum pl_fmt_caps req = PL_FMT_CAP_RENDERABLE |
                                         PL_FMT_CAP_BLITTABLE;
            if ((fmt->caps & req) != req)
                continue;
        }
        return fmt;
    }
    return NULL;
}

// Wrap a MTLTexture through the public PL_HANDLE_MTL_TEX import path. The
// backend import path takes its own retain of the texture and releases it in
// pl_tex_destroy(), so we must not retain/release it here.
static pl_tex create_imported_tex(pl_gpu gpu, id<MTLTexture> mtex, pl_fmt fmt,
                                  const char *debug_tag)
{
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
    params.shared_mem.handle.handle = (__bridge void *) mtex;
    params.shared_mem.plane = 0;
    params.debug_tag = debug_tag;
    return pl_tex_create(gpu, &params);
}

static bool layer_supports_edr(CAMetalLayer *layer)
{
    // wantsExtendedDynamicRangeContent is available on macOS 10.11+, but
    // probe rather than messaging an unrecognized selector (e.g. on tvOS).
    return [layer respondsToSelector:
            @selector(setWantsExtendedDynamicRangeContent:)];
}

// Query NSScreen EDR headroom without linking AppKit: only if AppKit is
// already loaded (e.g. in a GUI app/mpv), and only on the main thread.
static enum pl_metal_display_support probe_screen_hdr(CGDirectDisplayID did)
{
    if (![NSThread isMainThread])
        return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;

    @autoreleasepool {
        Class screenClass = NSClassFromString(@"NSScreen");
        if (!screenClass)
            return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;

        SEL screensSel = sel_registerName("screens");
        if (![screenClass respondsToSelector:screensSel])
            return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;

        id screens = ((id (*)(id, SEL)) objc_msgSend)((id) screenClass,
                                                       screensSel);
        if (![screens isKindOfClass:[NSArray class]])
            return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;

        for (id candidate in (NSArray *) screens) {
            SEL descSel = sel_registerName("deviceDescription");
            id desc = ((id (*)(id, SEL)) objc_msgSend)(candidate, descSel);
            if (![desc isKindOfClass:[NSDictionary class]])
                continue;

            NSNumber *num = ((NSDictionary *) desc)[@"NSScreenNumber"];
            if (![num isKindOfClass:[NSNumber class]] ||
                num.unsignedIntValue != (unsigned int) did)
            {
                continue;
            }

            // Do not fall back to NSScreen.mainScreen: it tracks the key
            // window's screen, not CGMainDisplayID().
            SEL maxEdrSel = sel_registerName(
                "maximumPotentialExtendedDynamicRangeColorComponentValue");
            if (![candidate respondsToSelector:maxEdrSel])
                return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;

            if (@available(macOS 10.15, *)) {
                CGFloat potential =
                    ((CGFloat (*)(id, SEL)) objc_msgSend)(candidate, maxEdrSel);
                return potential > 1.0 ? PL_METAL_DISPLAY_SUPPORT_SUPPORTED
                                       : PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED;
            }
            return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;
        }
    }
    return PL_METAL_DISPLAY_SUPPORT_UNKNOWN;
}

PL_API bool pl_metal_probe_display(uint32_t display_id,
                                   struct pl_metal_display_info *out)
{
    if (!out)
        return false;
    *out = (struct pl_metal_display_info) {0};

    CGDirectDisplayID did = display_id ? (CGDirectDisplayID) display_id
                                      : CGMainDisplayID();
    if (!did || CGDisplayIsOnline(did) != true ||
        CGDisplayPixelsWide(did) == 0 || CGDisplayPixelsHigh(did) == 0)
    {
        return false;
    }

    // CoreGraphics display color space access is safe off the main thread and
    // reliably reports wide-gamut display profiles (e.g. Display P3).
    CGColorSpaceRef cs = CGDisplayCopyColorSpace(did);
    if (cs) {
        if (@available(macOS 10.12, *)) {
            out->wide_color = CGColorSpaceIsWideGamutRGB(cs)
                ? PL_METAL_DISPLAY_SUPPORT_SUPPORTED
                : PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED;
        }
        CGColorSpaceRelease(cs);
    }

    out->hdr = probe_screen_hdr(did);
    return true;
}

static inline uint16_t sei_xy(float v)
{
    double scaled = (double) v * 100000.0 / 2.0;
    if (scaled < 0)
        scaled = 0;
    if (scaled > 65535)
        scaled = 65535;
    return OSSwapHostToBigInt16((uint16_t) (scaled + 0.5));
}

static inline uint32_t sei_luma(float nits)
{
    double scaled = (double) nits * 10000.0;
    if (scaled < 0)
        scaled = 0;
    if (scaled > 4294967295.0)
        scaled = 4294967295.0;
    return OSSwapHostToBigInt32((uint32_t) (scaled + 0.5));
}

static inline uint16_t sei_cll(float nits)
{
    double scaled = (double) nits;
    if (scaled < 0)
        scaled = 0;
    if (scaled > 65535)
        scaled = 65535;
    return OSSwapHostToBigInt16((uint16_t) (scaled + 0.5));
}

struct sei_xy {
    uint16_t x, y;
} __attribute__((packed));

struct sei_color_volume {
    struct sei_xy primaries[3]; // G, B, R per ISO/IEC 23008-2 D.2.28
    struct sei_xy white;
    uint32_t max_luma;
    uint32_t min_luma;
} __attribute__((packed));

struct sei_light_level {
    uint16_t max_cll;
    uint16_t max_fall;
} __attribute__((packed));

// Forward libplacebo HDR10 static metadata to CAEDRMetadata (24-byte MDCV +
// 4-byte CLLI, big-endian, matching MoltenVK's CAEDRMetadata conversion).
// Returns an autoreleased object or nil. `scale` is the optical output scale
// for the layer's buffer encoding; normalized PQ/HLG code values use 10000
// (per CAEDRMetadata.h).
static CAEDRMetadata *create_hdr10_metadata(const struct pl_hdr_metadata *hdr,
                                            float scale)
{
    if (!hdr || (hdr->max_luma <= 0 && hdr->max_cll <= 0))
        return nil;

    if (![CAEDRMetadata isAvailable])
        return nil;

    float max_luma = hdr->max_luma > 0 ? hdr->max_luma : hdr->max_cll;
    float min_luma = hdr->min_luma > 0 ? hdr->min_luma : 0.0f;

    if (!pl_primaries_valid(&hdr->prim)) {
        return [CAEDRMetadata HDR10MetadataWithMinLuminance:min_luma
                                                maxLuminance:max_luma
                                          opticalOutputScale:scale];
    }

    struct sei_color_volume vol = {0};
    vol.primaries[0].x = sei_xy(hdr->prim.green.x);
    vol.primaries[0].y = sei_xy(hdr->prim.green.y);
    vol.primaries[1].x = sei_xy(hdr->prim.blue.x);
    vol.primaries[1].y = sei_xy(hdr->prim.blue.y);
    vol.primaries[2].x = sei_xy(hdr->prim.red.x);
    vol.primaries[2].y = sei_xy(hdr->prim.red.y);
    vol.white.x = sei_xy(hdr->prim.white.x);
    vol.white.y = sei_xy(hdr->prim.white.y);
    vol.max_luma = sei_luma(max_luma);
    vol.min_luma = sei_luma(min_luma);

    NSData *display = [[NSData alloc] initWithBytes:&vol length:sizeof(vol)];
    NSData *content = nil;
    if (hdr->max_cll > 0 || hdr->max_fall > 0) {
        struct sei_light_level ll = {
            .max_cll = sei_cll(hdr->max_cll),
            .max_fall = sei_cll(hdr->max_fall),
        };
        content = [[NSData alloc] initWithBytes:&ll length:sizeof(ll)];
    }
    CAEDRMetadata *meta =
        [CAEDRMetadata HDR10MetadataWithDisplayInfo:display
                                        contentInfo:content
                                 opticalOutputScale:scale];
    [display release];
    [content release];
    return meta;
}

// Choose the layer pixel format / CGColorSpace / EDR state for a colorspace
// hint, and report the colorspace which matches the layer's signal encoding.
//
// The mapping mirrors libplacebo's Vulkan/MoltenVK path on macOS:
//  - SDR opaque (default color_bits=0, !disable_10bit_sdr): 10-bit direct-to-
//    display BGR10A2Unorm + sRGB, EDR off, report {BT709, SRGB}. With alpha
//    (alpha_bits>0) switch to BGRA8Unorm (BGR10A2 only has 2-bit alpha).
//    color_bits<=8 or disable_10bit_sdr selects BGRA8Unorm. color_bits>10 or
//    alpha_bits>8 selects RGBA16Float.
//  - SDR Display P3: DisplayP3 CGColorSpace, report {DISPLAY_P3, SRGB}, same
//    format rules.
//  - HDR PQ/HLG (BT.709, Display P3 or BT.2020): direct signaling in 10-bit
//    BGR10A2Unorm (opaque) or RGBA16Float (alpha/16-bit); ITUR_709 /
//    DisplayP3 / ITUR_2100_PQ_HLG CGColorSpace + EDR on; report PQ/HLG (+hdr).
//    EDRMetadata: HDR10 metadata for PQ, scene-referred HLGMetadata for HLG.
//  - SCRGB (extended linear sRGB): RGBA16Float + ExtendedLinearSRGB + EDR on;
//    report {BT709, SCRGB} for Vulkan/MoltenVK parity.
//  - LINEAR: RGBA16Float + ExtendedLinear{SRGB,DisplayP3,ITUR_2020} + EDR on;
//    report the matching primaries with LINEAR transfer.
//  - If EDR is requested but CAMetalLayer cannot enable it, or if named
//    colorspace creation fails in apply_layer_config(), fall back to SDR and
//    report the actual configuration.
//  - With no explicit hint (initial/reset), complete display capabilities are
//    used as a best-effort fallback: an HDR/EDR-capable display selects HDR10
//    PQ (BT.2020) when the layer supports EDR; otherwise a wide-color display
//    selects SDR Display P3; unknown/incomplete/headless display info keeps
//    SDR sRGB.
static struct pl_color_space normalize_hint(const struct pl_color_space *hint_in)
{
    struct pl_color_space hint = hint_in ? *hint_in : pl_color_space_srgb;
    if (mtl_sw_hint_is_reset(hint_in)) {
        // NULL/{0} resets to the preferred SDR colorspace.
        hint = pl_color_space_srgb;
    }
    if (hint.primaries == PL_COLOR_PRIM_UNKNOWN)
        hint.primaries = PL_COLOR_PRIM_BT_709;
    if (hint.transfer == PL_COLOR_TRC_UNKNOWN)
        hint.transfer = PL_COLOR_TRC_SRGB;
    return hint;
}

bool mtl_sw_hint_is_reset(const struct pl_color_space *hint)
{
    return !hint ||
           (hint->primaries == PL_COLOR_PRIM_UNKNOWN &&
            hint->transfer == PL_COLOR_TRC_UNKNOWN);
}

void mtl_sw_choose_config(const struct mtl_sw_choose_params *params,
                          struct mtl_sw_choose_result *out)
{
    *out = (struct mtl_sw_choose_result) {0};

    struct pl_color_space hint = normalize_hint(params->hint);

    // Automatic display capability fallback only applies when the caller has
    // not supplied an explicit hint (initial/reset state), and only when the
    // capability info is complete. Explicit hints are authoritative and must
    // not be overridden by detected capabilities.
    const bool display_known =
        params->display_info.wide_color != PL_METAL_DISPLAY_SUPPORT_UNKNOWN &&
        params->display_info.hdr != PL_METAL_DISPLAY_SUPPORT_UNKNOWN;
    if (params->allow_display_fallback && display_known) {
        if (params->display_info.hdr == PL_METAL_DISPLAY_SUPPORT_SUPPORTED &&
            params->layer_supports_edr)
        {
            // HDR/EDR-capable display: default to standard HDR10 PQ output.
            // Metadata remains as supplied (empty here), preserving existing
            // PQ metadata behavior.
            hint = pl_color_space_hdr10;
        } else if (params->display_info.wide_color ==
                   PL_METAL_DISPLAY_SUPPORT_SUPPORTED)
        {
            // Wide-color SDR display: expose Display P3 while keeping SDR.
            hint = pl_color_space_srgb;
            hint.primaries = PL_COLOR_PRIM_DISPLAY_P3;
        }
    }

    const int alpha_bits = PL_MAX(params->alpha_bits, 0);
    const int color_bits = PL_MAX(params->color_bits, 0);
    const bool opaque = alpha_bits == 0;
    const bool has_bgr10 = params->has_bgr10;
    const bool has_rgba16f = params->has_rgba16f;

    bool is_pq = hint.transfer == PL_COLOR_TRC_PQ;
    bool is_hlg = hint.transfer == PL_COLOR_TRC_HLG;
    bool is_scrgb = hint.transfer == PL_COLOR_TRC_SCRGB;
    bool is_linear = hint.transfer == PL_COLOR_TRC_LINEAR;
    bool hdr_linear = false; // HDR hint converted to linear after a fallback
    bool needs_edr = is_pq || is_hlg || is_scrgb;

    if (needs_edr && !params->layer_supports_edr) {
        out->edr_unavailable = true;
        hint.transfer = PL_COLOR_TRC_SRGB;
        is_pq = is_hlg = is_scrgb = false;
        is_linear = false;
        hdr_linear = false;
        needs_edr = false;
    }

    if (is_pq || is_hlg) {
        CFStringRef cs = NULL;
        switch (hint.primaries) {
        case PL_COLOR_PRIM_BT_2020:
            cs = is_pq ? kCGColorSpaceITUR_2100_PQ : kCGColorSpaceITUR_2100_HLG;
            break;
        case PL_COLOR_PRIM_DISPLAY_P3:
            cs = is_pq ? kCGColorSpaceDisplayP3_PQ : kCGColorSpaceDisplayP3_HLG;
            break;
        case PL_COLOR_PRIM_BT_709:
            cs = is_pq ? kCGColorSpaceITUR_709_PQ : kCGColorSpaceITUR_709_HLG;
            break;
        default:
            break;
        }
        if (cs) {
            MTLPixelFormat pf;
            if (opaque && color_bits <= 10 && has_bgr10)
                pf = MTLPixelFormatBGR10A2Unorm;
            else if (has_rgba16f)
                pf = MTLPixelFormatRGBA16Float;
            else
                pf = MTLPixelFormatBGR10A2Unorm;
            out->pixel_format = pf;
            out->cs_name = cs;
            out->edr = true;
            out->color_space = hint;
            return;
        }

        // Unsupported primaries for direct PQ/HLG signaling: use the EDR
        // linear container instead and let the renderer convert to linear.
        out->unsupported_hdr_primaries = true;
        out->unsupported_primaries = hint.primaries;
        hint.primaries = PL_COLOR_PRIM_BT_709;
        hint.transfer = PL_COLOR_TRC_LINEAR;
        if (!hint.hdr.max_luma)
            hint.hdr.max_luma = 10000;
        is_pq = is_hlg = is_scrgb = false;
        is_linear = true;
        hdr_linear = true;
    }

    if (is_linear || is_scrgb || hdr_linear) {
        CFStringRef cs = NULL;
        enum pl_color_primaries prim = hint.primaries;
        enum pl_color_transfer trc = hint.transfer;

        switch (prim) {
        case PL_COLOR_PRIM_DISPLAY_P3:
            cs = kCGColorSpaceExtendedLinearDisplayP3;
            // scRGB is only defined for BT.709 primaries.
            if (trc == PL_COLOR_TRC_SCRGB)
                trc = PL_COLOR_TRC_LINEAR;
            break;
        case PL_COLOR_PRIM_BT_2020:
            cs = kCGColorSpaceExtendedLinearITUR_2020;
            if (trc == PL_COLOR_TRC_SCRGB)
                trc = PL_COLOR_TRC_LINEAR;
            break;
        default:
            prim = PL_COLOR_PRIM_BT_709;
            cs = kCGColorSpaceExtendedLinearSRGB;
            break;
        }

        struct pl_color_space space = hint;
        space.primaries = prim;
        space.transfer = trc;
        if (is_scrgb && !space.hdr.max_luma)
            space.hdr.max_luma = 10000; // scRGB's nominal peak
        out->pixel_format = has_rgba16f ? MTLPixelFormatRGBA16Float
                                        : MTLPixelFormatBGRA8Unorm;
        out->cs_name = cs;
        out->edr = true;
        out->color_space = space;
        return;
    }

    // SDR path.
    out->edr = false;
    MTLPixelFormat pf;
    if (color_bits > 10 || alpha_bits > 8) {
        pf = has_rgba16f ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm;
    } else if (opaque && (color_bits == 0 || color_bits > 8) &&
               !params->disable_10bit_sdr && color_bits <= 10 && has_bgr10)
    {
        // Default (color_bits == 0) and >8-bit SDR use 10-bit direct-to-display.
        pf = MTLPixelFormatBGR10A2Unorm;
    } else {
        pf = MTLPixelFormatBGRA8Unorm;
    }

    struct pl_color_space space = hint;
    space.transfer = PL_COLOR_TRC_SRGB; // tagged sRGB CGColorSpace
    space.hdr = pl_hdr_metadata_empty;  // SDR swapchains carry no HDR metadata
    if (hint.primaries == PL_COLOR_PRIM_DISPLAY_P3) {
        space.primaries = PL_COLOR_PRIM_DISPLAY_P3;
        out->cs_name = kCGColorSpaceDisplayP3;
    } else {
        space.primaries = PL_COLOR_PRIM_BT_709;
        out->cs_name = kCGColorSpaceSRGB;
    }
    out->pixel_format = pf;
    out->color_space = space;
}

static void choose_config(pl_swapchain sw, const struct pl_color_space *hint_in,
                          bool allow_display_fallback,
                          MTLPixelFormat *out_pf, CFStringRef *out_cs,
                          bool *out_edr, struct pl_color_space *out_space)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    CAMetalLayer *layer = sw_layer(p);

    struct mtl_sw_choose_params params = {
        .hint = hint_in,
        .allow_display_fallback = allow_display_fallback,
        .display_info = p->display_info,
        .layer_supports_edr = layer_supports_edr(layer),
        .alpha_bits = p->alpha_bits,
        .color_bits = p->color_bits,
        .disable_10bit_sdr = p->disable_10bit_sdr,
        .has_bgr10 = p->has_bgr10,
        .has_rgba16f = p->has_rgba16f,
    };
    struct mtl_sw_choose_result res;
    mtl_sw_choose_config(&params, &res);

    if (res.edr_unavailable) {
        PL_WARN(sw, "CAMetalLayer lacks extended dynamic range support; "
                "falling back to SDR output");
    }
    if (res.unsupported_hdr_primaries) {
        PL_WARN(sw, "Unsupported HDR primaries %d for direct signaling; "
                "falling back to extended linear sRGB",
                (int) res.unsupported_primaries);
    }

    *out_pf = res.pixel_format;
    *out_cs = res.cs_name;
    *out_edr = res.edr;
    *out_space = res.color_space;
}

// Push the active configuration onto the CAMetalLayer. Must be called with no
// frame in progress (i.e. before nextDrawable). Direct property setting matches
// MoltenVK's CAMetalLayer usage; no main-thread dispatch is required (and
// dispatching to main could deadlock when mpv holds the main thread waiting on
// the VO thread).
static void apply_layer_config(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    CAMetalLayer *layer = sw_layer(p);

    CGColorSpaceRef cs = p->cs_name ?
        CGColorSpaceCreateWithName(p->cs_name) : NULL;
    if (p->cs_name && !cs) {
        PL_WARN(sw, "Failed creating CGColorSpace; falling back to sRGB");
        p->pixel_format = MTLPixelFormatBGRA8Unorm;
        p->cs_name = kCGColorSpaceSRGB;
        p->edr = false;
        p->csp = pl_color_space_srgb;
        cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    }

    // All layer properties must be set before nextDrawable; EDRMetadata in
    // particular is documented as taking effect only if set before nextDrawable.
    layer.pixelFormat = p->pixel_format;
    layer.colorspace = cs;
    if (cs)
        CGColorSpaceRelease(cs);

    const bool edr = p->edr && layer_supports_edr(layer);
    if (edr) {
        @autoreleasepool {
            CAEDRMetadata *meta = nil;
            if (p->csp.transfer == PL_COLOR_TRC_HLG) {
                // Scene-referred HLG: system applies OOTF based on display
                // peak brightness/ambient. HLGMetadata is the default.
                if ([CAEDRMetadata isAvailable])
                    meta = [CAEDRMetadata HLGMetadata];
            } else if (p->csp.transfer == PL_COLOR_TRC_PQ) {
                // Direct PQ layer stores normalized PQ code values [0, 1].
                meta = create_hdr10_metadata(&p->csp.hdr, 10000.0f);
            }
            // Extended linear layers (SCRGB/LINEAR): leave EDRMetadata nil;
            // libplacebo already tone-maps and nil avoids CA tone mapping.
            layer.EDRMetadata = meta;
        }
    } else {
        layer.EDRMetadata = nil;
    }
    layer.wantsExtendedDynamicRangeContent = edr ? YES : NO;
}

// Reap pending frames whose completion handler has fired: destroy the wrapped
// pl_tex on the render thread and mark the slot free. Safe to call from any
// swapchain entry point on the render thread; no-op if nothing completed.
static void reap_pending_frames(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    NSCondition *cond = sw_cond(p);

    for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
        pl_tex fbo = NULL;
        [cond lock];
        if (p->pending[i].in_use && p->pending[i].completed) {
            fbo = p->pending[i].fbo;
            p->pending[i].fbo = NULL;
            p->pending[i].in_use = false;
            p->pending[i].completed = false;
        }
        [cond unlock];
        if (fbo)
            pl_tex_destroy(sw->gpu, &fbo);
    }
}

// ------------------------------------------------------------------ swapchain

static void mtl_sw_destroy(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);

    // Discard any frame in progress (start_frame/submit_frame without swap).
    if (p->fbo)
        pl_tex_destroy(sw->gpu, &p->fbo);
    if (p->drawable) {
        [(__bridge id<CAMetalDrawable>) p->drawable release];
        p->drawable = NULL;
    }

    // Wait for all presented frames to complete before freeing the swapchain:
    // completed handlers only touch `p` under `cond`, and the wait guarantees
    // no handler can still be executing that critical section afterwards.
    NSCondition *cond = sw_cond(p);
    [cond lock];
    while (p->frames_in_flight > 0)
        [cond wait];
    [cond unlock];

    // All frames are complete; their wrapped textures can now be destroyed.
    for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
        if (p->pending[i].in_use && p->pending[i].fbo)
            pl_tex_destroy(sw->gpu, &p->pending[i].fbo);
        p->pending[i].in_use = false;
        p->pending[i].completed = false;
    }

    // Drop our feedback reference. Any still-pending presented handler holds
    // its own reference and only touches the standalone feedback state.
    mtl_present_feedback_release(p->feedback);
    p->feedback = NULL;

    [cond release];
    if (p->layer)
        [(__bridge CAMetalLayer *) p->layer release];
    pl_free((void *) sw);
}

struct mtl_present_feedback *pl_metal_swapchain_test_feedback(pl_swapchain sw)
{
    if (!sw)
        return NULL;
    struct pl_sw_metal *p = PL_PRIV(sw);
    return p->feedback;
}

static int mtl_sw_latency(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    return p->swapchain_depth;
}

static bool mtl_sw_get_present_info(pl_swapchain sw,
                                    struct pl_swapchain_present_info *out)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    if (!p->feedback)
        return false;

    // MTLDrawable.presentedTime uses the same host time base as
    // CACurrentMediaTime().
    return mtl_present_feedback_query_at(p->feedback, out,
                                         CACurrentMediaTime());
}

static bool mtl_sw_resize(pl_swapchain sw, int *width, int *height)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    CAMetalLayer *layer = sw_layer(p);

    if (p->drawable || p->fbo) {
        PL_ERR(sw, "Cannot resize Metal swapchain while a frame is in progress");
        return false;
    }

    CGSize cur = layer.drawableSize;
    const int req_w = *width > 0 ? *width : 0;
    const int req_h = *height > 0 ? *height : 0;
    if (req_w || req_h) {
        CGSize next = cur;
        if (req_w)
            next.width = req_w;
        if (req_h)
            next.height = req_h;
        // Ignore a no-op assignment to avoid needless drawable churn.
        if (next.width != cur.width || next.height != cur.height)
            layer.drawableSize = next;
        // Read back the actual value: subclasses (mpv's MetalLayer) may refuse
        // some sizes, so report what the layer really ended up with.
        cur = layer.drawableSize;
    }

    *width = cur.width > 0 ? (int) cur.width : 0;
    *height = cur.height > 0 ? (int) cur.height : 0;
    return true;
}

static void mtl_sw_colorspace_hint(pl_swapchain sw, const struct pl_color_space *csp)
{
    struct pl_sw_metal *p = PL_PRIV(sw);

    const bool explicit_hint = !mtl_sw_hint_is_reset(csp);
    struct pl_color_space hint = normalize_hint(csp);
    if (p->have_last_hint && p->last_hint_explicit == explicit_hint &&
        pl_color_space_equal(&p->last_hint, &hint))
        return;
    p->last_hint = hint;
    p->last_hint_explicit = explicit_hint;
    p->have_last_hint = true;

    MTLPixelFormat pf;
    CFStringRef cs;
    bool edr;
    struct pl_color_space space;
    choose_config(sw, csp, !explicit_hint, &pf, &cs, &edr, &space);

    const bool changed = p->pixel_format != pf || p->cs_name != cs ||
                         p->edr != edr ||
                         !pl_color_space_equal(&p->csp, &space);
    p->pixel_format = pf;
    p->cs_name = cs;
    p->edr = edr;
    p->csp = space;

    if (changed) {
        pl_fmt fmt = find_fmt_for_mtl(sw->gpu, pf, true);
        PL_INFO(sw, "Metal swapchain config: %s, EDR %s, reporting "
                "%s / %s", fmt ? fmt->name : "unsupported-format",
                edr ? "on" : "off",
                pl_color_primaries_name(space.primaries),
                pl_color_transfer_name(space.transfer));
    }

    // Only touch CAMetalLayer when something actually changed. Never mutate
    // layer properties while a drawable is alive; apply before nextDrawable.
    if (changed || p->config_dirty) {
        if (!p->drawable) {
            apply_layer_config(sw);
            p->config_dirty = false;
        } else {
            p->config_dirty = true;
        }
    }
}

static bool mtl_sw_start_frame(pl_swapchain sw, struct pl_swapchain_frame *out)
{
    struct pl_sw_metal *p = PL_PRIV(sw);

    if (pl_gpu_is_failed(sw->gpu))
        return false;
    if (p->drawable || p->fbo) {
        PL_ERR(sw, "start_frame called with a frame already in progress");
        return false;
    }

    reap_pending_frames(sw);
    mtl_drain_callbacks(sw->gpu);

    bool ok = false;
    @autoreleasepool {
        if (p->config_dirty) {
            apply_layer_config(sw);
            p->config_dirty = false;
        }

        CAMetalLayer *layer = sw_layer(p);
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) {
            // Common for hidden/occluded windows or nextDrawable timeout:
            // benign, callers retry later.
            PL_DEBUG(sw, "CAMetalLayer returned no drawable");
        } else {
            [drawable retain]; // +1, stored in p->drawable on success
            id<MTLTexture> mtex = drawable.texture;
            pl_fmt fmt = NULL;
            if (mtex) {
                if (p->drawable_fmt_valid &&
                    p->drawable_fmt_pf == mtex.pixelFormat)
                {
                    fmt = p->drawable_fmt;
                } else {
                    fmt = find_fmt_for_mtl(sw->gpu, mtex.pixelFormat, true);
                    p->drawable_fmt_pf = mtex.pixelFormat;
                    p->drawable_fmt = fmt;
                    p->drawable_fmt_valid = true;
                }
            }
            if (!fmt) {
                PL_ERR(sw, "Unsupported CAMetalLayer drawable pixel format %lu",
                       mtex ? (unsigned long) mtex.pixelFormat : 0ul);
                [drawable release];
            } else {
                pl_tex fbo = create_imported_tex(sw->gpu, mtex, fmt, PL_DEBUG_TAG);
                if (!fbo) {
                    PL_ERR(sw, "Failed wrapping CAMetalLayer drawable texture");
                    [drawable release];
                } else {
                    int bits = 0;
                    for (int i = 0; i < fmt->num_components; i++)
                        bits = PL_MAX(bits, fmt->component_depth[i]);

                    p->drawable = (__bridge void *) drawable; // owns the +1
                    p->fbo = fbo;
                    p->submitted = false;
                    *out = (struct pl_swapchain_frame) {
                        .fbo = fbo,
                        .flipped = false,
                        .color_repr = {
                            .sys = PL_COLOR_SYSTEM_RGB,
                            .levels = PL_COLOR_LEVELS_FULL,
                            .alpha = p->alpha,
                            .bits = {
                                .sample_depth = bits,
                                .color_depth = bits,
                            },
                        },
                        .color_space = p->csp,
                    };
                    ok = true;
                }
            }
        }
    }
    return ok;
}

static bool mtl_sw_submit_frame(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    if (!p->fbo || !p->drawable) {
        PL_ERR(sw, "submit_frame called without an active frame");
        return false;
    }
    if (p->submitted) {
        PL_ERR(sw, "submit_frame called twice for the same frame");
        return false;
    }
    p->submitted = true;
    return true;
}

static void mtl_sw_swap_buffers(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    if (!p->drawable) {
        PL_DEBUG(sw, "swap_buffers called without a started frame");
        return;
    }

    reap_pending_frames(sw);

    pl_gpu gpu = sw->gpu;
    id<MTLCommandQueue> queue = mtl_queue(gpu);
    NSCondition *cond = sw_cond(p);

    // Find a free pending slot for this presented frame. With depth <= 3 and
    // reaping at every entry point this normally succeeds immediately.
    struct mtl_sw_pending *slot = NULL;
    for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
        if (!p->pending[i].in_use) {
            slot = &p->pending[i];
            break;
        }
    }
    if (!slot) {
        // Extremely unlikely: wait for an outstanding frame and retry once.
        [cond lock];
        if (p->frames_in_flight > 0)
            [cond wait];
        [cond unlock];
        reap_pending_frames(sw);
        for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
            if (!p->pending[i].in_use) {
                slot = &p->pending[i];
                break;
            }
        }
        if (!slot) {
            PL_ERR(sw, "No pending frame slot available; dropping frame");
            if (p->fbo)
                pl_tex_destroy(gpu, &p->fbo);
            [(__bridge id<CAMetalDrawable>) p->drawable release];
            p->drawable = NULL;
            p->submitted = false;
            return;
        }
    }

    bool presented = false;

    // Flush any pending libplacebo work so all rendering command buffers are
    // committed on `queue` before the present command buffer is committed.
    mtl_drain_callbacks(gpu);
    pl_gpu_flush(gpu);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = queue ? [queue commandBuffer] : nil;
        if (!cb) {
            PL_ERR(sw, "Failed creating present command buffer");
        } else {
            // Retain cond for the handler; transfer the drawable's +1 to it.
            [cond retain];
            void *cond_ptr = p->cond;
            void *drawable_ptr = p->drawable;
            struct pl_sw_metal *pp = p;
            struct mtl_sw_pending *slot_ptr = slot;
            void *slot_raw = (void *) slot_ptr;
            p->drawable = NULL;

            [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
                (void) c;
                [(__bridge id<CAMetalDrawable>) drawable_ptr release];
                NSCondition *cnd = (__bridge NSCondition *) cond_ptr;
                struct pl_sw_metal *sp = (struct pl_sw_metal *) pp;
                struct mtl_sw_pending *s = (struct mtl_sw_pending *) slot_raw;
                [cnd lock];
                s->completed = true;
                sp->frames_in_flight--;
                [cnd signal];
                [cnd unlock];
                [cnd release];
            }];

            [cond lock];
            // Keep the wrapped fbo alive until the handler completes; it will
            // be destroyed on the render thread by reap_pending_frames().
            slot->fbo = p->fbo;
            p->fbo = NULL;
            slot->completed = false;
            slot->in_use = true;
            p->frames_in_flight++;
            [cond unlock];

            // Attach presentation feedback before presenting the drawable.
            // The handler owns its own reference to the standalone feedback
            // state (via the boxed token) and never touches the swapchain; it
            // runs asynchronously on another thread and may execute after
            // swapchain destruction. If the drawable is discarded and the
            // handler block is released without running, the box's -dealloc
            // releases that reference instead.
            if (p->feedback) {
                struct mtl_present_feedback *fb = p->feedback;
                uint64_t swap_seq = mtl_present_feedback_record_swap(fb);
                MTLDrawablePresentedHandler handler =
                    create_presented_handler(fb, swap_seq);
                if (handler) {
                    id<CAMetalDrawable> drawable =
                        (__bridge id<CAMetalDrawable>) drawable_ptr;
                    [drawable addPresentedHandler:handler];
                    Block_release(handler);
                }
            }

            [cb presentDrawable:(__bridge id<CAMetalDrawable>) drawable_ptr];
            [cb commit];
            presented = true;
        }
    }

    if (!presented) {
        // Present failed; release resources immediately.
        if (p->fbo)
            pl_tex_destroy(gpu, &p->fbo);
        [(__bridge id<CAMetalDrawable>) p->drawable release];
        p->drawable = NULL;
    }
    p->submitted = false;

    if (presented) {
        // Backpressure: never leave more than swapchain_depth presented frames
        // outstanding. With depth == 1 this blocks until the just-presented
        // frame completes, matching pl_swapchain_latency's contract.
        [cond lock];
        while (p->frames_in_flight >= p->swapchain_depth)
            [cond wait];
        [cond unlock];
        reap_pending_frames(sw);
    }
}

static const struct pl_sw_fns pl_fns_metal_sw = {
    .destroy         = mtl_sw_destroy,
    .latency         = mtl_sw_latency,
    .resize          = mtl_sw_resize,
    .colorspace_hint = mtl_sw_colorspace_hint,
    .start_frame      = mtl_sw_start_frame,
    .submit_frame     = mtl_sw_submit_frame,
    .swap_buffers     = mtl_sw_swap_buffers,
    .get_present_info = mtl_sw_get_present_info,
};

// ------------------------------------------------------------- construction

static pl_swapchain create_swapchain(pl_gpu gpu,
                                     const struct pl_metal_swapchain_params *params,
                                     void *layer_ptr)
{
    if (!gpu || !layer_ptr) {
        if (gpu)
            PL_ERR(gpu, "pl_metal_create_swapchain: NULL layer");
        return NULL;
    }

    CAMetalLayer *layer = (__bridge CAMetalLayer *) layer_ptr;
    if (![layer isKindOfClass:[CAMetalLayer class]]) {
        PL_ERR(gpu, "pl_metal_create_swapchain: layer is not a CAMetalLayer");
        return NULL;
    }

    id<MTLDevice> dev = mtl_device(gpu);
    if (!dev) {
        PL_ERR(gpu, "pl_metal_create_swapchain: Metal device unavailable");
        return NULL;
    }

    int depth = params ? params->swapchain_depth : 0;
    if (depth <= 0)
        depth = 3;
    depth = PL_CLAMP(depth, 1, 3);

    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct pl_sw_metal);
    *sw = (struct pl_swapchain_t) { .log = gpu->log, .gpu = gpu };
    struct pl_sw_metal *p = PL_PRIV(sw);
    p->impl = pl_fns_metal_sw;

    if (params && params->present_feedback) {
        p->feedback = mtl_present_feedback_create();
        if (!p->feedback) {
            PL_ERR(gpu, "pl_metal_create_swapchain: failed creating "
                    "presentation feedback state");
            pl_free((void *) sw);
            return NULL;
        }
    }

    NSCondition *cond = [[NSCondition alloc] init];
    if (!cond) {
        PL_ERR(gpu, "pl_metal_create_swapchain: failed creating condition");
        mtl_present_feedback_release(p->feedback);
        pl_free((void *) sw);
        return NULL;
    }
    p->cond = (__bridge void *) cond; // owns +1

    p->layer = (__bridge void *) [layer retain]; // owns +1
    p->swapchain_depth = depth;
    p->alpha_bits = params ? PL_MAX(params->alpha_bits, 0) : 0;
    p->color_bits = params ? PL_MAX(params->color_bits, 0) : 0;
    p->disable_10bit_sdr = params ? params->disable_10bit_sdr : false;
    p->alpha = p->alpha_bits > 0 ? PL_ALPHA_INDEPENDENT : PL_ALPHA_NONE;

    // Default-safe: no automatic main-display probe. Callers pass explicit
    // display_info (e.g. from pl_metal_probe_display()) for their layer.
    if (params && params->display_info) {
        p->display_info = *params->display_info;
    } else {
        p->display_info = (struct pl_metal_display_info) {0};
    }

    layer.device = dev;
    layer.framebufferOnly = NO; // allow blit/sample access off the drawable
    layer.displaySyncEnabled = YES;
    // CAMetalLayer only accepts [2, 3] drawables; values outside throw.
    layer.maximumDrawableCount = (NSUInteger) PL_MAX(depth, 2);

    // Cache format support used by all colorspace hints.
    p->has_bgr10 = find_fmt_for_mtl(gpu, MTLPixelFormatBGR10A2Unorm, true) != NULL;
    p->has_rgba16f = find_fmt_for_mtl(gpu, MTLPixelFormatRGBA16Float, true) != NULL;

    // Initial config: display capability fallback (SDR sRGB if unknown).
    choose_config(sw, NULL, true, &p->pixel_format, &p->cs_name, &p->edr,
                  &p->csp);
    p->last_hint = normalize_hint(NULL);
    p->last_hint_explicit = false;
    p->have_last_hint = true;
    apply_layer_config(sw);
    p->config_dirty = false;

    if (p->display_info.wide_color != PL_METAL_DISPLAY_SUPPORT_UNKNOWN ||
        p->display_info.hdr != PL_METAL_DISPLAY_SUPPORT_UNKNOWN)
    {
        static const char *support_names[] = {
            [PL_METAL_DISPLAY_SUPPORT_UNKNOWN] = "unknown",
            [PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED] = "no",
            [PL_METAL_DISPLAY_SUPPORT_SUPPORTED] = "yes",
        };
        PL_INFO(sw, "Metal display capabilities: wide-color %s, HDR %s",
                support_names[p->display_info.wide_color],
                support_names[p->display_info.hdr]);
    }
    PL_INFO(sw, "Metal swapchain created: depth %d (max drawables %lu)",
            p->swapchain_depth, (unsigned long) layer.maximumDrawableCount);
    return sw;
}

pl_tex pl_metal_wrap_tex(pl_metal metal, void *mtl_texture)
{
    if (!metal || !metal->gpu)
        return NULL;
    pl_gpu gpu = metal->gpu;
    id<MTLTexture> mtex = (__bridge id<MTLTexture>) mtl_texture;
    if (!mtex) {
        PL_ERR(gpu, "pl_metal_wrap_tex: NULL texture");
        return NULL;
    }
    if (mtex.width == 0 || mtex.height == 0) {
        PL_ERR(gpu, "pl_metal_wrap_tex: texture has zero dimensions");
        return NULL;
    }
    MTLPixelFormat pf = mtex.pixelFormat;
    pl_fmt fmt = find_fmt_for_mtl(gpu, pf, true);
    if (!fmt) {
        PL_ERR(gpu, "pl_metal_wrap_tex: no renderable/blit-capable pl_fmt for "
               "MTLPixelFormat %lu", (unsigned long) pf);
        return NULL;
    }
    return create_imported_tex(gpu, mtex, fmt, PL_DEBUG_TAG);
}

pl_swapchain pl_metal_create_swapchain(pl_metal metal,
    const struct pl_metal_swapchain_params *params)
{
    if (!metal || !metal->gpu)
        return NULL;
    if (!params || !params->layer) {
        PL_ERR(metal->gpu, "pl_metal_create_swapchain: NULL layer");
        return NULL;
    }
    return create_swapchain(metal->gpu, params, params->layer);
}

// Legacy/internal entry point kept for the existing Metal test harness and
// gpu.h; behaves like pl_metal_create_swapchain() with default parameters.
pl_swapchain pl_metal_swapchain_create(pl_gpu gpu, void *layer_ptr)
{
    static const struct pl_metal_swapchain_params defaults = {
        .swapchain_depth = 3,
    };
    return create_swapchain(gpu, &defaults, layer_ptr);
}
