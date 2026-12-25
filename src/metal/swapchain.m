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

/* Metal GPU backend swapchain (CAMetalLayer present).
 *
 * Wraps drawables as renderable pl_tex and presents them via the libplacebo
 * queue. Layer config changes are deferred until before the next drawable.
 *
 * start_frame/submit_frame hold a recursive lock across the frame pair;
 * callbacks run unlocked and pending textures are destroyed under the GPU lock.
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

// Internal headers must precede libplacebo/metal.h (gpu.h redefines
// PL_DEPRECATED_IN).
#include "gpu.h"
#include "swapchain.h"
#include "../swapchain.h"
#include "swapchain.h"

#include <libplacebo/metal.h>

// Legacy/internal entry point used by the test harness.
pl_swapchain pl_metal_swapchain_create(pl_gpu gpu, void *layer_ptr);

#define MTL_MAX_PENDING_FRAMES 8

// Standalone refcounted presentation feedback state, so presented handlers can
// outlive pl_swapchain_destroy(). `presented_time` is a CFTimeInterval in
// seconds on CACurrentMediaTime(), matching MTLDrawable.presentedTime.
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

// Consumes one feedback reference when the handler runs, or on -dealloc if the
// block is destroyed without running (e.g. a discarded drawable).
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

// Create a copied presented-handler block owning one feedback reference (+1);
// caller must Block_release() it after addPresentedHandler: copies it.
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
    [box release]; // the copied block owns the box
    return handler;
}

void mtl_present_feedback_test_discard_handler(struct mtl_present_feedback *fb,
                                               uint64_t swap_id)
{
    MTLDrawablePresentedHandler handler = create_presented_handler(fb, swap_id);
    if (handler)
        Block_release(handler);
}

// Test stand-in for a presented drawable; only `presentedTime` is read.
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
    bool in_use;        // render-thread owned
    bool completed;     // set by completion handler, guarded by cond
};

struct pl_sw_metal {
    struct pl_sw_fns impl;
    void *layer;            // CAMetalLayer *           (+1 retained)
    void *drawable;         // id<CAMetalDrawable>      current frame, or NULL (+1)
    pl_tex fbo;             // wrapped texture of current frame, or NULL
    void *cond;             // NSCondition *            (+1 retained)

    // Recursive swapchain lock; lock_depth tracks owner recursion for waits.
    pl_mutex lock;
    int lock_depth;
    bool frame_locked;      // lock held from start_frame through submit_frame
    bool destroying;
    _Atomic int active;     // active callers/waiters; destroy waits for zero

    // Presentation / backpressure state
    int swapchain_depth;    // requested frames in flight, clamped [1, 3]
    int frames_in_flight;   // presented but incomplete; guarded by cond
    bool submitted;         // submit_frame() called for current frame
    struct mtl_sw_pending pending[MTL_MAX_PENDING_FRAMES];
    struct mtl_present_feedback *feedback; // owned ref, or NULL if disabled

    // pl_metal_swapchain_params copy
    int alpha_bits;
    int color_bits;
    bool disable_10bit_sdr;

    // Display capabilities, used for fallback hints only.
    struct pl_metal_display_info display_info;

    // Active layer configuration
    MTLPixelFormat pixel_format;
    CFStringRef cs_name;    // static CGColorSpace name, non-owning; NULL = nil
    bool edr;
    bool config_dirty;      // defer applying to layer until nextDrawable
    struct pl_color_space csp;  // what the layer signal actually is
    enum pl_alpha_mode alpha;

    // Cached format lookups to avoid per-frame scans.
    bool has_bgr10;
    bool has_rgba16f;
    MTLPixelFormat drawable_fmt_pf;
    pl_fmt drawable_fmt;
    bool drawable_fmt_valid;

    // Last normalized hint, to skip no-op updates.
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

static _Thread_local int mtl_tls_swap_locks;

bool mtl_any_swapchain_locked(void)
{
    return mtl_tls_swap_locks > 0;
}

static void mtl_sw_lock(struct pl_sw_metal *p)
{
    pl_mutex_lock(&p->lock);
    p->lock_depth++;
    mtl_tls_swap_locks++;
}

static void mtl_sw_unlock(struct pl_sw_metal *p)
{
    pl_assert(p->lock_depth > 0);
    p->lock_depth--;
    mtl_tls_swap_locks--;
    pl_mutex_unlock(&p->lock);
}

static int mtl_sw_suspend(struct pl_sw_metal *p)
{
    int depth = p->lock_depth;
    pl_assert(depth > 0);
    p->lock_depth = 0;
    mtl_tls_swap_locks -= depth;
    for (int i = 0; i < depth; i++)
        pl_mutex_unlock(&p->lock);
    return depth;
}

static void mtl_sw_resume(struct pl_sw_metal *p, int depth)
{
    for (int i = 0; i < depth; i++)
        pl_mutex_lock(&p->lock);
    p->lock_depth = depth;
    mtl_tls_swap_locks += depth;
}

static void mtl_sw_exit(struct pl_sw_metal *p)
{
    NSCondition *cond = sw_cond(p);
    [cond lock];
    int prev = atomic_fetch_sub_explicit(&p->active, 1, memory_order_acq_rel);
    if (prev <= 2)
        [cond broadcast];
    [cond unlock];
}

static bool mtl_sw_enter(pl_swapchain sw, struct pl_sw_metal **out)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    atomic_fetch_add_explicit(&p->active, 1, memory_order_acq_rel);
    mtl_sw_lock(p);
    *out = p;
    if (p->destroying) {
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return false;
    }
    return true;
}

// Find a renderable/blit-capable pl_fmt matching a MTLPixelFormat.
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

static bool layer_supports_edr(CAMetalLayer *layer)
{
    // Available on macOS 10.11+; probe because tvOS lacks the selector.
    return [layer respondsToSelector:
            @selector(setWantsExtendedDynamicRangeContent:)];
}

// Query NSScreen EDR headroom without linking AppKit; main thread only.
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
            // window, not CGMainDisplayID().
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

    // CGDisplayCopyColorSpace is thread-safe and reports wide-gamut profiles.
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

// Convert HDR10 static metadata (24-byte MDCV + 4-byte CLLI, big-endian) to
// CAEDRMetadata. Returns an autoreleased object or nil; `scale` is the layer's
// optical output scale (10000 for normalized PQ/HLG code values).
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

// Map a colorspace hint and display capabilities to the layer pixel format,
// CGColorSpace, EDR state, and reported colorspace.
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

    // Capability fallback only applies to implicit/reset hints with complete
    // display info; explicit hints are authoritative.
    const bool display_known =
        params->display_info.wide_color != PL_METAL_DISPLAY_SUPPORT_UNKNOWN &&
        params->display_info.hdr != PL_METAL_DISPLAY_SUPPORT_UNKNOWN;
    if (params->allow_display_fallback && display_known) {
        if (params->display_info.hdr == PL_METAL_DISPLAY_SUPPORT_SUPPORTED &&
            params->layer_supports_edr)
        {
            // HDR/EDR-capable display: default to HDR10 PQ.
            hint = pl_color_space_hdr10;
        } else if (params->display_info.wide_color ==
                   PL_METAL_DISPLAY_SUPPORT_SUPPORTED)
        {
            // Wide-color display: expose SDR Display P3.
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

        // Unsupported primaries for direct PQ/HLG: use the EDR linear
        // container and let the renderer convert to linear.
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
        // Default (0) and >8-bit SDR use 10-bit direct-to-display.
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

// Apply the active config to the CAMetalLayer. Must be called with no drawable
// in flight; set properties directly to avoid a main-thread deadlock in mpv.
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

    // All layer properties, including EDRMetadata, must be set before
    // nextDrawable.
    layer.pixelFormat = p->pixel_format;
    layer.colorspace = cs;
    if (cs)
        CGColorSpaceRelease(cs);

    const bool edr = p->edr && layer_supports_edr(layer);
    if (edr) {
        @autoreleasepool {
            CAEDRMetadata *meta = nil;
            if (p->csp.transfer == PL_COLOR_TRC_HLG) {
                // Scene-referred HLG: let the system apply OOTF based on
                // display peak brightness/ambient. HLGMetadata is the default.
                if ([CAEDRMetadata isAvailable])
                    meta = [CAEDRMetadata HLGMetadata];
            } else if (p->csp.transfer == PL_COLOR_TRC_PQ) {
                // Direct PQ layer stores normalized PQ values [0, 1].
                meta = create_hdr10_metadata(&p->csp.hdr, 10000.0f);
            }
            // Extended linear (SCRGB/LINEAR): leave EDRMetadata nil to avoid
            // CA tone mapping; libplacebo already tone-maps.
            layer.EDRMetadata = meta;
        }
    } else {
        layer.EDRMetadata = nil;
    }
    layer.wantsExtendedDynamicRangeContent = edr ? YES : NO;
}

// Destroy wrapped textures of completed pending frames; swapchain lock held.
static void reap_pending_frames(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    struct pl_gpu_metal *gp = PL_PRIV(sw->gpu);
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
        if (fbo) {
            mtl_gpu_lock(gp);
            pl_tex_destroy(sw->gpu, &fbo);
            mtl_gpu_unlock(gp);
        }
    }
}

// ------------------------------------------------------------------ swapchain

static void mtl_sw_destroy(pl_swapchain sw)
{
    struct pl_sw_metal *p = PL_PRIV(sw);
    struct pl_gpu_metal *gp = PL_PRIV(sw->gpu);

    atomic_fetch_add_explicit(&p->active, 1, memory_order_acq_rel);
    mtl_sw_lock(p);
    if (p->destroying) {
        // Another destroyer owns teardown; wait for our active ref to drop.
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return;
    }
    p->destroying = true;
    bool had_frame = p->frame_locked;
    p->frame_locked = false;

    // Discard any active frame.
    mtl_gpu_lock(gp);
    if (had_frame) {
        pl_assert(gp->active_frames > 0);
        gp->active_frames--;
    }
    if (p->fbo)
        pl_tex_destroy(sw->gpu, &p->fbo);
    mtl_gpu_unlock(gp);
    if (p->drawable) {
        [(__bridge id<CAMetalDrawable>) p->drawable release];
        p->drawable = NULL;
    }

    // Wake waiters, then wait for frames and callers to drain.
    NSCondition *cond = sw_cond(p);
    [cond lock];
    [cond broadcast];
    [cond unlock];

    // Release all held swapchain lock depths so waiters can resume and exit.
    mtl_sw_suspend(p);

    // Wait for frames and other active callers/waiters to drain.
    for (;;) {
        [cond lock];
        bool frames_done = p->frames_in_flight == 0;
        bool callers_done =
            atomic_load_explicit(&p->active, memory_order_acquire) <= 1;
        if (frames_done && callers_done) {
            [cond unlock];
            break;
        }
        [cond wait];
        [cond unlock];
    }

    // Destroy pending textures without the swapchain lock.
    mtl_gpu_lock(gp);
    for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
        if (p->pending[i].in_use && p->pending[i].fbo)
            pl_tex_destroy(sw->gpu, &p->pending[i].fbo);
        p->pending[i].fbo = NULL;
        p->pending[i].in_use = false;
        p->pending[i].completed = false;
    }
    mtl_gpu_unlock(gp);

    // Drop our feedback reference; pending handlers hold their own.
    mtl_present_feedback_release(p->feedback);
    p->feedback = NULL;

    // No callers remain; the swapchain mutex is unlocked.
    pl_mutex_destroy(&p->lock);
    [cond release];
    if (p->layer)
        [(__bridge CAMetalLayer *) p->layer release];

    mtl_gpu_lock(gp);
    pl_assert(gp->live_swapchains > 0);
    gp->live_swapchains--;
    mtl_gpu_unlock(gp);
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
    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return 0;
    bool outer = p->lock_depth == 1;
    int ret = p->swapchain_depth;
    mtl_sw_unlock(p);
    mtl_sw_exit(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return ret;
}

static bool mtl_sw_get_present_info(pl_swapchain sw,
                                    struct pl_swapchain_present_info *out)
{
    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return false;
    bool outer = p->lock_depth == 1;
    bool ret = false;
    if (p->feedback) {
        // presentedTime uses the CACurrentMediaTime() clock.
        ret = mtl_present_feedback_query_at(p->feedback, out,
                                            CACurrentMediaTime());
    }
    mtl_sw_unlock(p);
    mtl_sw_exit(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return ret;
}

static bool mtl_sw_resize(pl_swapchain sw, int *width, int *height)
{
    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return false;
    bool outer = p->lock_depth == 1;

    // Same-thread recursive resize while a frame is active.
    if (p->drawable || p->fbo) {
        PL_ERR(sw, "Cannot resize Metal swapchain while a frame is in progress");
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return false;
    }

    CAMetalLayer *layer = sw_layer(p);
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
        // Read back actual value; subclasses (e.g. mpv's MetalLayer) may
        // reject sizes.
        cur = layer.drawableSize;
    }

    *width = cur.width > 0 ? (int) cur.width : 0;
    *height = cur.height > 0 ? (int) cur.height : 0;
    mtl_sw_unlock(p);
    mtl_sw_exit(p);
    if (outer)
        mtl_callbacks_pump(gpu);
    return true;
}

static void mtl_sw_colorspace_hint(pl_swapchain sw,
                                   const struct pl_color_space *csp)
{
    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return;
    bool outer = p->lock_depth == 1;

    const bool explicit_hint = !mtl_sw_hint_is_reset(csp);
    struct pl_color_space hint = normalize_hint(csp);
    if (!(p->have_last_hint && p->last_hint_explicit == explicit_hint &&
          pl_color_space_equal(&p->last_hint, &hint)))
    {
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

        // Only touch the layer when something changed; never mutate it while
        // a drawable is alive.
        if (changed || p->config_dirty) {
            if (!p->drawable) {
                apply_layer_config(sw);
                p->config_dirty = false;
            } else {
                p->config_dirty = true;
            }
        }
    }

    mtl_sw_unlock(p);
    mtl_sw_exit(p);
    if (outer)
        mtl_callbacks_pump(gpu);
}

static bool mtl_sw_start_frame(pl_swapchain sw,
                               struct pl_swapchain_frame *out)
{
    if (mtl_gpu_in_callback()) {
        PL_ERR(sw, "Cannot start a Metal swapchain frame from a callback");
        return false;
    }

    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return false;
    bool outer = p->lock_depth == 1;
    struct pl_gpu_metal *gp = PL_PRIV(gpu);

    if (p->frame_locked) {
        // Same-thread recursive start on an active frame.
        PL_ERR(sw, "start_frame called with a frame already in progress");
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return false;
    }
    if (p->drawable || p->fbo) {
        PL_ERR(sw, "start_frame called with a frame already in progress");
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        if (outer)
            mtl_callbacks_pump(gpu);
        return false;
    }

    mtl_gpu_lock(gp);
    bool failed = metal_is_failed(gp) || gp->destroying;
    mtl_gpu_unlock(gp);
    if (failed) {
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        if (outer)
            mtl_callbacks_pump(gpu);
        return false;
    }

    reap_pending_frames(sw);

    bool ok = false;
    @autoreleasepool {
        if (p->config_dirty) {
            apply_layer_config(sw);
            p->config_dirty = false;
        }

        // Keep swapchain lock across nextDrawable; do not hold GPU lock.
        CAMetalLayer *layer = sw_layer(p);
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) {
            // Common for hidden/occluded windows or timeout; benign.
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
                // Hold GPU lock so nested tex creation cannot pump callbacks.
                mtl_gpu_lock(gp);
                pl_tex fbo = NULL;
                if (!gp->destroying) {
                    fbo = mtl_tex_wrap_external(gpu,
                        (__bridge void *) mtex, fmt, PL_DEBUG_TAG);
                    if (fbo)
                        gp->active_frames++;
                }
                mtl_gpu_unlock(gp);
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
                    p->frame_locked = true;
                    ok = true;
                }
            }
        }
    }

    if (!ok) {
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        if (outer)
            mtl_callbacks_pump(gpu);
        return false;
    }
    // Lock remains held until submit_frame.
    mtl_sw_exit(p);
    return true;
}

static bool mtl_sw_submit_frame(pl_swapchain sw)
{
    if (mtl_gpu_in_callback()) {
        PL_ERR(sw, "Cannot submit a Metal swapchain frame from a callback");
        return false;
    }

    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return false;
    if (!mtl_gpu_op_begin(gpu)) {
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return false;
    }
    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    bool owned = p->frame_locked;
    bool ok = false;
    bool presented = false;

    if (!p->fbo || !p->drawable) {
        PL_ERR(sw, "submit_frame called without an active frame");
        goto out;
    }
    if (p->submitted) {
        PL_ERR(sw, "submit_frame called twice for the same frame");
        goto out;
    }
    p->submitted = true;

    reap_pending_frames(sw);

    // Capture the frame generation before flush in case recovery restores it.
    uint64_t frame_gen = 0;
    if (p->fbo)
        frame_gen = ((struct pl_tex_metal *) PL_PRIV(p->fbo))->last_gen;

    // Flush pending GPU work before queuing presentation.
    mtl_gpu_lock(gp);
    bool gpu_destroying = gp->destroying;
    if (!gpu_destroying)
        mtl_gpu_flush(gpu);
    mtl_gpu_unlock(gp);
    if (gpu_destroying) {
        PL_ERR(sw, "submit_frame called during GPU destruction");
        goto out;
    }

    // Drop frames whose flushed GPU work failed or was discarded.
    bool frame_failed = metal_is_failed(gp);
    if (!frame_failed && frame_gen && metal_gen_failed(gp, frame_gen))
        frame_failed = true;
    if (!frame_failed && p->fbo) {
        struct pl_tex_metal *fp = PL_PRIV(p->fbo);
        if (fp->last_gen && metal_gen_failed(gp, fp->last_gen))
            frame_failed = true;
    }
    if (frame_failed) {
        PL_WARN(sw, "Metal swapchain: dropping frame whose GPU work failed "
                "or was discarded");
        ok = true;
        goto out;
    }

    // Find a free pending slot for this presented frame.
    struct mtl_sw_pending *slot = NULL;
    for (int i = 0; i < MTL_MAX_PENDING_FRAMES; i++) {
        if (!p->pending[i].in_use) {
            slot = &p->pending[i];
            break;
        }
    }
    if (!slot) {
        // Fallback: keep swapchain lock; handler only needs cond.
        NSCondition *cond = sw_cond(p);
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
            goto out;
        }
    }

    {
        NSCondition *cond = sw_cond(p);
        id<MTLCommandQueue> queue = mtl_queue(gpu);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = queue ? [queue commandBuffer] : nil;
            if (!cb) {
                PL_ERR(sw, "Failed creating present command buffer");
                goto out;
            }

            // Retain cond for the handler; transfer the drawable's +1 to it.
            [cond retain];
            void *cond_ptr = p->cond;
            void *drawable_ptr = p->drawable;
            struct pl_sw_metal *pp = p;
            struct mtl_sw_pending *slot_ptr = slot;
            p->drawable = NULL;

            [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
                (void) c;
                [(__bridge id<CAMetalDrawable>) drawable_ptr release];
                NSCondition *cnd = (__bridge NSCondition *) cond_ptr;
                struct pl_sw_metal *sp = (struct pl_sw_metal *) pp;
                struct mtl_sw_pending *s = (struct mtl_sw_pending *) slot_ptr;
                [cnd lock];
                s->completed = true;
                sp->frames_in_flight--;
                [cnd broadcast];
                [cnd unlock];
                [cnd release];
            }];

            [cond lock];
            // Keep the wrapped fbo alive until completion; reaped on the render
            // thread by reap_pending_frames().
            slot->fbo = p->fbo;
            p->fbo = NULL;
            slot->completed = false;
            slot->in_use = true;
            p->frames_in_flight++;
            [cond unlock];

            // Attach feedback before presenting; the handler owns its own
            // reference and may run after swapchain destruction. If the
            // drawable is discarded without running, the box releases it.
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
            ok = true;
        }
    }

out:
    if (!presented) {
        // The started frame is consumed even on failure/drop.
        if (p->fbo) {
            mtl_gpu_lock(gp);
            pl_tex_destroy(gpu, &p->fbo);
            mtl_gpu_unlock(gp);
        }
        if (p->drawable) {
            [(__bridge id<CAMetalDrawable>) p->drawable release];
            p->drawable = NULL;
        }
    }
    p->submitted = false;
    p->frame_locked = false;
    if (owned) {
        mtl_gpu_lock(gp);
        pl_assert(gp->active_frames > 0);
        gp->active_frames--;
        mtl_gpu_unlock(gp);
    }
    mtl_sw_unlock(p); // submit call lock
    if (owned)
        mtl_sw_unlock(p); // frame lock held since start_frame
    mtl_sw_exit(p);
    mtl_callbacks_pump(gpu);
    mtl_gpu_op_end(gpu);
    return ok;
}

static void mtl_sw_swap_buffers(pl_swapchain sw)
{
    pl_gpu gpu = sw->gpu;
    struct pl_sw_metal *p;
    if (!mtl_sw_enter(sw, &p))
        return;
    bool outer = p->lock_depth == 1;
    if (p->frame_locked) {
        // Same-thread recursive call before submit_frame; do not present.
        PL_DEBUG(sw, "swap_buffers called before submit_frame");
        mtl_sw_unlock(p);
        mtl_sw_exit(p);
        return;
    }

    reap_pending_frames(sw);

    // Backpressure until frames_in_flight < swapchain_depth, releasing the
    // swapchain lock while waiting.
    NSCondition *cond = sw_cond(p);
    for (;;) {
        [cond lock];
        if (p->destroying) {
            [cond unlock];
            mtl_sw_unlock(p);
            mtl_sw_exit(p);
            return;
        }
        if (p->frames_in_flight < p->swapchain_depth) {
            [cond unlock];
            break;
        }
        int depth = mtl_sw_suspend(p);
        [cond wait];
        [cond unlock];
        mtl_sw_resume(p, depth);
        if (p->destroying) {
            mtl_sw_unlock(p);
            mtl_sw_exit(p);
            return;
        }
    }

    reap_pending_frames(sw);
    mtl_sw_unlock(p);
    mtl_sw_exit(p);
    if (outer)
        mtl_callbacks_pump(gpu);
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

static pl_swapchain mtl_create_swapchain_impl(pl_gpu gpu,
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

    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    mtl_gpu_lock(gp);
    bool destroying = gp->destroying;
    id<MTLDevice> dev = destroying ? nil : mtl_device(gpu);
    mtl_gpu_unlock(gp);
    if (destroying) {
        PL_ERR(gpu, "pl_metal_create_swapchain: GPU is being destroyed");
        return NULL;
    }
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
    pl_mutex_init_type(&p->lock, PL_MUTEX_RECURSIVE);
    p->lock_depth = 0;
    atomic_init(&p->active, 0);

    p->layer = (__bridge void *) [layer retain]; // owns +1
    p->swapchain_depth = depth;
    p->alpha_bits = params ? PL_MAX(params->alpha_bits, 0) : 0;
    p->color_bits = params ? PL_MAX(params->color_bits, 0) : 0;
    p->disable_10bit_sdr = params ? params->disable_10bit_sdr : false;
    p->alpha = p->alpha_bits > 0 ? PL_ALPHA_INDEPENDENT : PL_ALPHA_NONE;

    // Default-safe: no automatic display probe; use caller-supplied info.
    if (params && params->display_info) {
        p->display_info = *params->display_info;
    } else {
        p->display_info = (struct pl_metal_display_info) {0};
    }

    layer.device = dev;
    layer.framebufferOnly = NO; // allow blit/sample access off the drawable
    layer.displaySyncEnabled = YES;
    // CAMetalLayer accepts only [2, 3] drawables; others throw.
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
    mtl_gpu_lock(gp);
    gp->live_swapchains++;
    mtl_gpu_unlock(gp);
    return sw;
}

static pl_swapchain create_swapchain(pl_gpu gpu,
                                     const struct pl_metal_swapchain_params *params,
                                     void *layer_ptr)
{
    if (!gpu)
        return NULL;
    if (!mtl_gpu_op_begin(gpu)) {
        PL_ERR(gpu, "pl_metal_create_swapchain: GPU is being destroyed");
        return NULL;
    }
    pl_swapchain sw = mtl_create_swapchain_impl(gpu, params, layer_ptr);
    mtl_gpu_op_end(gpu);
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
    return mtl_tex_wrap_external(gpu, mtl_texture, fmt, PL_DEBUG_TAG);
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

// Legacy/internal entry point for the test harness and gpu.h; uses defaults.
pl_swapchain pl_metal_swapchain_create(pl_gpu gpu, void *layer_ptr)
{
    static const struct pl_metal_swapchain_params defaults = {
        .swapchain_depth = 3,
    };
    return create_swapchain(gpu, &defaults, layer_ptr);
}
