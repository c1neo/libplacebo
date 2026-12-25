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

#pragma once

#include <libplacebo/swapchain.h>

#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>

#include <libplacebo/colorspace.h>
#include <libplacebo/metal.h>

// Internal-only presentation feedback state and deterministic test seam for
// the Metal swapchain. Not part of the public API.

struct mtl_present_feedback;

struct mtl_present_feedback *mtl_present_feedback_create(void);
void mtl_present_feedback_retain(struct mtl_present_feedback *fb);
void mtl_present_feedback_release(struct mtl_present_feedback *fb);
int mtl_present_feedback_refcount(struct mtl_present_feedback *fb);

// Monotonically assign the next 1-based swap id.
uint64_t mtl_present_feedback_record_swap(struct mtl_present_feedback *fb);

// Publish a presentation observation. `presented_time` is a CFTimeInterval in
// seconds on the CACurrentMediaTime() clock. Zero/non-positive timestamps
// (skipped/never presented drawables) and observations older than the newest
// recorded swap id are ignored.
void mtl_present_feedback_publish(struct mtl_present_feedback *fb,
                                  uint64_t swap_id, double presented_time);

// Query presentation state against an explicit `now` timestamp (seconds on
// the same clock as `presented_time`) to make age calculations deterministic
// in tests. The public entry point uses CACurrentMediaTime().
bool mtl_present_feedback_query_at(struct mtl_present_feedback *fb,
                                   struct pl_swapchain_present_info *out,
                                   double now);

// Expose a live swapchain's feedback state for lifetime/seam tests. The
// returned pointer is borrowed; callers must retain it before extending its
// lifetime beyond the swapchain.
struct mtl_present_feedback *pl_metal_swapchain_test_feedback(pl_swapchain sw);

// Deterministic handler-lifetime seams. The first simulates a presented
// handler block being copied and then destroyed without ever executing (e.g.
// discarded drawable), which must release its feedback reference. The second
// simulates a handler running once with a synthetic presentedTime and must
// publish that observation while also releasing its reference exactly once.
void mtl_present_feedback_test_discard_handler(struct mtl_present_feedback *fb,
                                               uint64_t swap_id);
void mtl_present_feedback_test_run_handler(struct mtl_present_feedback *fb,
                                           uint64_t swap_id,
                                           double presented_time);

#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>

#include <libplacebo/colorspace.h>
#include <libplacebo/metal.h>

struct mtl_sw_choose_params {
    // Raw caller colorspace hint (NULL for reset/default).
    const struct pl_color_space *hint;
    // True for implicit/default/reset hints; false for explicit hints.
    bool allow_display_fallback;
    // Display capabilities used only when allow_display_fallback is true.
    struct pl_metal_display_info display_info;
    bool layer_supports_edr;
    int alpha_bits;
    int color_bits;
    bool disable_10bit_sdr;
    bool has_bgr10;
    bool has_rgba16f;
};

struct mtl_sw_choose_result {
    MTLPixelFormat pixel_format;
    CFStringRef cs_name;
    bool edr;
    struct pl_color_space color_space;

    // Logging flags for the wrapper (not used by the pure decision itself).
    bool edr_unavailable;
    bool unsupported_hdr_primaries;
    enum pl_color_primaries unsupported_primaries;
};

// Returns true if `hint` means "reset to preferred/default settings".
bool mtl_sw_hint_is_reset(const struct pl_color_space *hint);

// Pure capability-to-config decision: maps a hint, display capabilities, and
// layer/format constraints to the layer configuration and reported space.
void mtl_sw_choose_config(const struct mtl_sw_choose_params *params,
                          struct mtl_sw_choose_result *out);
