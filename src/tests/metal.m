/* Metal backend conformance tests. */

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/QuartzCore.h>

#import <QuartzCore/CAEDRMetadata.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "gpu_tests.h"
#include "metal/gpu.h"
#include "metal/swapchain.h"
#include "shaders.h"
#include <libplacebo/dispatch.h>
#include <libplacebo/dummy.h>
#include <libplacebo/metal.h>

static void metal_queue_param_test(pl_log log, pl_metal metal)
{
    id<MTLDevice> dev = (__bridge id<MTLDevice>) metal->device;
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    REQUIRE(queue);

    pl_metal m2 = pl_metal_create(log, pl_metal_params(
        .device = metal->device,
        .queue = (__bridge void *) queue,
    ));
    REQUIRE(m2);
    REQUIRE(m2->queue == (__bridge void *) queue);
    REQUIRE(m2->device == metal->device);
    REQUIRE(pl_metal_get(m2->gpu) == m2);

    pl_buf buf = pl_buf_create(m2->gpu, pl_buf_params(
        .size = 16, .host_writable = true, .host_readable = true));
    REQUIRE(buf);
    static const uint32_t data[4] = { 1, 2, 3, 4 };
    uint32_t out[4] = { 0 };
    pl_buf_write(m2->gpu, buf, 0, data, sizeof(data));
    REQUIRE(pl_buf_read(m2->gpu, buf, 0, out, sizeof(out)));
    REQUIRE_MEMEQ(out, data, sizeof(out));
    pl_buf_destroy(m2->gpu, &buf);

    pl_metal_destroy(&m2);
    REQUIRE(queue.retainCount == 1);
    [queue release];
    printf("metal: custom device/queue params ok\n");
}

static pl_pass metal_compute_fill_pass(pl_gpu gpu, int lx, int ly, int lz)
{
    char glsl[1024];
    snprintf(glsl, sizeof(glsl),
             "#version 450\n"
             "layout(local_size_x = %d, local_size_y = %d, "
             "local_size_z = %d) in;\n"
             "layout(std430, binding = 0) writeonly buffer Out {\n"
             "    uvec4 data[];\n"
             "};\n"
             "void main() {\n"
             "    uint gx = gl_GlobalInvocationID.x;\n"
             "    uint gy = gl_GlobalInvocationID.y;\n"
             "    uint gw = uint(gl_NumWorkGroups.x) * gl_WorkGroupSize.x;\n"
             "    uint idx = gy * gw + gx;\n"
             "    data[idx] = uvec4(gx, gy, gl_LocalInvocationID.x,\n"
             "                      gl_LocalInvocationID.y);\n"
             "}\n",
             lx, ly, lz);
    struct pl_desc desc = {
        .name = "data",
        .type = PL_DESC_BUF_STORAGE,
        .binding = 0,
        .access = PL_DESC_ACCESS_WRITEONLY,
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_COMPUTE,
        .glsl_shader = glsl,
        .descriptors = &desc,
        .num_descriptors = 1,
    ));
}

static void metal_compute_fill_verify(pl_gpu gpu, int lx, int ly, int groups_x,
                                      int groups_y)
{
    pl_pass pass = metal_compute_fill_pass(gpu, lx, ly, 1);
    REQUIRE(pass);
    struct pl_pass_metal *pm = PL_PRIV(pass);
    id<MTLComputePipelineState> pso =
        (__bridge id<MTLComputePipelineState>) pm->compute_pso;
    REQUIRE(pm->max_threads_per_threadgroup == pso.maxTotalThreadsPerThreadgroup);
    REQUIRE(pm->max_threads_per_threadgroup >=
            (NSUInteger) lx * (NSUInteger) ly);

    size_t count = (size_t) lx * ly * groups_x * groups_y;
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = count * sizeof(uint32_t) * 4,
        .storable = true,
        .host_readable = true,
    ));
    REQUIRE(buf);

    struct pl_desc_binding binding = { .object = buf };
    pl_pass_run(gpu, pl_pass_run_params(
        .pass = pass,
        .desc_bindings = &binding,
        .compute_groups = { groups_x, groups_y, 1 },
    ));

    uint32_t *out = calloc(count, sizeof(uint32_t) * 4);
    REQUIRE(out);
    REQUIRE(pl_buf_read(gpu, buf, 0, out, count * sizeof(uint32_t) * 4));
    int gw = lx * groups_x;
    for (size_t i = 0; i < count; i++) {
        uint32_t gx = (uint32_t) (i % gw);
        uint32_t gy = (uint32_t) (i / gw);
        uint32_t lx_out = (uint32_t) (gx % lx);
        uint32_t ly_out = (uint32_t) (gy % ly);
        REQUIRE(out[i * 4 + 0] == gx);
        REQUIRE(out[i * 4 + 1] == gy);
        REQUIRE(out[i * 4 + 2] == lx_out);
        REQUIRE(out[i * 4 + 3] == ly_out);
    }
    free(out);
    pl_buf_destroy(gpu, &buf);
    pl_pass_destroy(gpu, &pass);
}

static pl_pass metal_heavy_compute_pass(pl_gpu gpu, int local_size)
{
    char glsl[8192];
    int len = snprintf(glsl, sizeof(glsl),
        "#version 450\n"
        "layout(local_size_x = %d, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(std430, binding = 0) readonly buffer In {\n"
        "    vec4 inp[];\n"
        "};\n"
        "layout(std430, binding = 1) writeonly buffer Out {\n"
        "    vec4 outp[];\n"
        "};\n"
        "void main() {\n"
        "    uint idx = gl_GlobalInvocationID.x;\n",
        local_size);
    enum { NV = 32 };
    for (int i = 0; i < NV; i++)
        len += snprintf(glsl + len, sizeof(glsl) - len,
                        "    vec4 v%d = inp[idx + %d];\n", i, i);
    len += snprintf(glsl + len, sizeof(glsl) - len,
                    "    for (int k = 0; k < 8; k++) {\n");
    for (int i = 0; i < NV; i++)
        len += snprintf(glsl + len, sizeof(glsl) - len,
                        "        v%d = v%d * 1.01 + inp[idx + %d];\n",
                        i, i, i);
    len += snprintf(glsl + len, sizeof(glsl) - len,
                    "    }\n"
                    "    vec4 s = vec4(0.0);\n");
    for (int i = 0; i < NV; i++)
        len += snprintf(glsl + len, sizeof(glsl) - len,
                        "    s += v%d;\n", i);
    snprintf(glsl + len, sizeof(glsl) - len,
             "    outp[idx] = s;\n"
             "}\n");

    struct pl_desc descs[2] = {
        {
            .name = "inp",
            .type = PL_DESC_BUF_STORAGE,
            .binding = 0,
            .access = PL_DESC_ACCESS_READONLY,
        }, {
            .name = "outp",
            .type = PL_DESC_BUF_STORAGE,
            .binding = 1,
            .access = PL_DESC_ACCESS_WRITEONLY,
        },
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_COMPUTE,
        .glsl_shader = glsl,
        .descriptors = descs,
        .num_descriptors = PL_ARRAY_SIZE(descs),
    ));
}

static void metal_workgroup_limit_tests(pl_gpu gpu)
{
    // Generator limits must not exceed device dimensions.
    id<MTLDevice> dev = mtl_device(gpu);
    MTLSize dev_max = dev.maxThreadsPerThreadgroup;
    REQUIRE(gpu->glsl.max_group_size[0] <= dev_max.width);
    REQUIRE(gpu->glsl.max_group_size[1] <= dev_max.height);
    REQUIRE(gpu->glsl.max_group_size[2] <= dev_max.depth);

    metal_compute_fill_verify(gpu, 512, 1, 2, 1);
    metal_compute_fill_verify(gpu, 32, 16, 1, 1);

    // Explicit passes may exceed generator limits if the pipeline allows it.
    pl_pass probe = metal_compute_fill_pass(gpu, 32, 1, 1);
    REQUIRE(probe);
    struct pl_pass_metal *probe_pm = PL_PRIV(probe);
    NSUInteger probe_max = probe_pm->max_threads_per_threadgroup;
    pl_pass_destroy(gpu, &probe);
    if (probe_max >= 1024 && dev_max.width >= 1024)
        metal_compute_fill_verify(gpu, 1024, 1, 1, 1);

    // Over-limit heavy kernel must fail at pass creation.
    pl_pass heavy = metal_heavy_compute_pass(gpu, 512);
    if (heavy) {
        // If the kernel fits, its cached limit must cover the request.
        struct pl_pass_metal *hpm = PL_PRIV(heavy);
        REQUIRE(hpm->max_threads_per_threadgroup >= 512);
        pl_pass_destroy(gpu, &heavy);
        printf("metal: heavy 512-thread pass fits this GPU\n");
    } else {
        REQUIRE(!pl_gpu_is_failed(gpu));
        printf("metal: over-limit compute pass creation rejected\n");
    }

    printf("metal: per-pipeline workgroup cache and dispatch ok\n");
}

static void metal_cached_limit_failure_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for cached limit test - skipping\n");
        return;
    }
    pl_gpu gpu = m->gpu;

    pl_pass pass = metal_compute_fill_pass(gpu, 32, 1, 1);
    REQUIRE(pass);
    struct pl_pass_metal *pm = PL_PRIV(pass);
    REQUIRE(pm->max_threads_per_threadgroup >= 32);

    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = 32 * sizeof(uint32_t) * 4,
        .storable = true,
        .host_readable = true,
        .initial_data = (uint32_t[32 * 4]) { [0 ... 32 * 4 - 1] = 0xdeadbeefu },
    ));
    REQUIRE(buf);

    // Lower the cached limit below local size to exercise validation seam.
    pm->max_threads_per_threadgroup = 31;
    pl_pass_run(gpu, pl_pass_run_params(
        .pass = pass,
        .desc_bindings = &(struct pl_desc_binding) { .object = buf },
        .compute_groups = { 1, 1, 1 },
    ));
    REQUIRE(pl_gpu_is_failed(gpu));

    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    REQUIRE(!gp->pending_work);

    uint32_t out[32 * 4] = { 0 };
    REQUIRE(pl_buf_read(gpu, buf, 0, out, sizeof(out)));
    for (int i = 0; i < PL_ARRAY_SIZE(out); i++)
        REQUIRE(out[i] == 0xdeadbeefu);

    pl_buf_destroy(gpu, &buf);
    pl_pass_destroy(gpu, &pass);
    pl_metal_destroy(&m);
    printf("metal: cached over-limit dispatch rejected without encoding\n");
}

static void metal_readwrite_tests(pl_gpu gpu)
{
    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    REQUIRE(dp);
    for (int i = 0; i < gpu->num_formats; i++) {
        pl_fmt fmt = gpu->formats[i];
        if (!(fmt->caps & PL_FMT_CAP_READWRITE) ||
            fmt->type == PL_FMT_UINT || fmt->type == PL_FMT_SINT)
            continue;
        printf("metal: readwrite test %s\n", fmt->name);
        pl_tex tex[2];
        uint8_t px[2][4 * 4 * 16];
        for (int j = 0; j < 2; j++) {
            tex[j] = pl_tex_create(gpu, pl_tex_params(
                .w = 4, .h = 4, .format = fmt, .storable = true,
                .blit_dst = true, .host_readable = true));
            REQUIRE(tex[j]);
            pl_tex_clear(gpu, tex[j], (float[4]) { 1.0f, 1.0f, 1.0f, 1.0f });
            pl_shader sh = pl_dispatch_begin(dp);
            REQUIRE(sh_try_compute(sh, 4, 4, false, 0));
            ident_t img = sh_desc(sh, (struct pl_shader_desc) {
                .binding.object = tex[j],
                .desc = {
                    .name = "img",
                    .type = PL_DESC_STORAGE_IMG,
                    .access = j == 0 ? PL_DESC_ACCESS_READWRITE
                                     : PL_DESC_ACCESS_WRITEONLY,
                },
            });
            GLSL("ivec2 pos = ivec2(gl_GlobalInvocationID.xy);\n");
            if (j == 0)
                GLSL("imageStore("$", pos, imageLoad("$", pos) * vec4(0.5));\n",
                     img, img);
            else
                GLSL("imageStore("$", pos, vec4(0.5));\n", img);
            REQUIRE(pl_dispatch_compute(dp, pl_dispatch_compute_params(
                .shader = &sh, .dispatch_size = { 1, 1, 1 })));
            REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
                .tex = tex[j], .ptr = px[j])));
        }
        REQUIRE_MEMEQ(px[0], px[1], 4 * 4 * fmt->texel_size);
        pl_tex_destroy(gpu, &tex[0]);
        pl_tex_destroy(gpu, &tex[1]);
    }
    pl_dispatch_destroy(&dp);
}

static void metal_vertex_format_tests(pl_gpu gpu)
{
    pl_fmt fbo_fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 32, 32,
                                 PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    pl_fmt pos_fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2);
    REQUIRE(fbo_fmt && pos_fmt);
    pl_tex fbo = pl_tex_create(gpu, pl_tex_params(
        .w = 4, .h = 4, .format = fbo_fmt, .renderable = true,
        .host_readable = true));
    REQUIRE(fbo);

    static const uint16_t halfs[4] = { 0x3400, 0x3800, 0x3A00, 0x3C00 };
    int tested = 0;
    for (int f = 0; f < gpu->num_formats; f++) {
        pl_fmt fmt = gpu->formats[f];
        if (!(fmt->caps & PL_FMT_CAP_VERTEX))
            continue;
        int n = fmt->num_components, bits = fmt->component_depth[0];
        struct { float pos[2]; uint8_t attr[16]; } verts[3] = {
            {{ -1, -1 }}, {{ 3, -1 }}, {{ -1, 3 }},
        };
        float expect[4] = { 0 };
        for (int i = 0; i < n; i++) {
            REQUIRE_CMP(fmt->component_depth[i], ==, bits, "d");
            uint32_t raw;
            float val;
            switch (fmt->type) {
            case PL_FMT_UNORM:
                raw = (i + 1u) << (bits - 3);
                val = raw / (float) ((1ull << bits) - 1);
                break;
            case PL_FMT_SNORM:
                raw = (i + 1u) << (bits - 4);
                val = raw / (float) ((1ull << (bits - 1)) - 1);
                break;
            case PL_FMT_UINT:  raw = i + 1;              val = i + 1.0f; break;
            case PL_FMT_SINT:  raw = (uint32_t) -(i + 1); val = -(i + 1.0f); break;
            case PL_FMT_FLOAT:
                val = 0.25f * (i + 1);
                if (bits == 16) raw = halfs[i]; else memcpy(&raw, &val, sizeof(raw));
                break;
            default: pl_unreachable();
            }
            for (int v = 0; v < 3; v++)
                memcpy(&verts[v].attr[i * bits / 8], &raw, bits / 8);
            expect[fmt->sample_order[i]] = val;
        }

        bool integer = fmt->type == PL_FMT_UINT || fmt->type == PL_FMT_SINT;
        static const char *widen[] = { NULL, "float(val), 0.0, 0.0, 0.0",
            "vec2(val), 0.0, 0.0", "vec3(val), 0.0", "vec4(val)" };
        char vert[512], frag[512];
        snprintf(vert, sizeof(vert),
                 "#version 450\n"
                 "layout(location=0) in vec2 pos;\n"
                 "layout(location=1) in %s attr;\n"
                 "layout(location=0) out %s%s val;\n"
                 "void main() { gl_Position = vec4(pos, 0.0, 1.0); val = attr; }\n",
                 fmt->glsl_type, integer ? "flat " : "", fmt->glsl_type);
        snprintf(frag, sizeof(frag),
                 "#version 450\n"
                 "layout(location=0) in %s%s val;\n"
                 "layout(location=0) out vec4 out_color;\n"
                 "void main() { out_color = vec4(%s); }\n",
                 integer ? "flat " : "", fmt->glsl_type, widen[n]);

        pl_pass pass = pl_pass_create(gpu, pl_pass_params(
            .type = PL_PASS_RASTER, .target_format = fbo_fmt,
            .vertex_shader = vert, .glsl_shader = frag,
            .vertex_type = PL_PRIM_TRIANGLE_LIST,
            .vertex_stride = sizeof(verts[0]),
            .num_vertex_attribs = 2,
            .vertex_attribs = (struct pl_vertex_attrib[]) {
                { .name = "pos",  .fmt = pos_fmt, .location = 0 },
                { .name = "attr", .fmt = fmt, .location = 1,
                  .offset = offsetof(__typeof__(verts[0]), attr) },
            },
        ));
        REQUIRE(pass);
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = pass, .target = fbo, .vertex_count = 3,
            .vertex_data = verts));
        float out[4 * 4 * 4];
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = fbo, .ptr = out)));
        for (int c = 0; c < 4; c++)
            REQUIRE_FEQ(out[c], expect[c], 1e-4);
        pl_pass_destroy(gpu, &pass);
        tested++;
    }
    printf("metal: %d vertex formats checked\n", tested);
    REQUIRE_CMP(tested, >, 0, "d");
    pl_tex_destroy(gpu, &fbo);
}

static bool metal_texel_fetch(pl_dispatch dp, pl_buf src, pl_tex dst)
{
    pl_shader sh = pl_dispatch_begin(dp);
    if (!sh_try_compute(sh, 1, 1, false, 0)) {
        pl_dispatch_abort(dp, &sh);
        return false;
    }
    ident_t in = sh_desc(sh, (struct pl_shader_desc) {
        .binding.object = src,
        .desc = { .name = "in", .type = PL_DESC_BUF_TEXEL_UNIFORM },
    });
    ident_t out = sh_desc(sh, (struct pl_shader_desc) {
        .binding.object = dst,
        .desc = {
            .name = "out",
            .type = PL_DESC_STORAGE_IMG,
            .access = PL_DESC_ACCESS_WRITEONLY,
        },
    });
    GLSL("imageStore("$", ivec2(0, 0), texelFetch("$", 0));\n", out, in);
    return pl_dispatch_compute(dp, pl_dispatch_compute_params(
        .shader = &sh, .dispatch_size = { 1, 1, 1 }));
}

static void metal_texel_buffer_tests(pl_gpu gpu)
{
    pl_fmt rgba32f = pl_find_named_fmt(gpu, "rgba32f");
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    pl_fmt r32f = pl_find_named_fmt(gpu, "r32f");
    REQUIRE(rgba32f && rgba8 && r32f);
    enum { N = 4 };

    // Every advertised texel-buffer format must create a backing buffer.
    int num_uniform = 0, num_storage = 0;
    for (int i = 0; i < gpu->num_formats; i++) {
        pl_fmt fmt = gpu->formats[i];
        bool uniform = fmt->caps & PL_FMT_CAP_TEXEL_UNIFORM;
        bool storage = fmt->caps & PL_FMT_CAP_TEXEL_STORAGE;
        if (!(fmt->caps & PL_FMT_CAP_SAMPLEABLE)) {
            REQUIRE(!uniform && !storage);
            continue;
        }
        if (!uniform && !storage)
            continue;
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = N * fmt->texel_size,
            .format = fmt,
            .uniform = uniform,
            .storable = storage,
            .host_writable = true,
        ));
        REQUIRE(buf);
        pl_buf_destroy(gpu, &buf);
        num_uniform += uniform;
        num_storage += storage;
    }
    printf("metal: texel buffers validated for %d uniform / %d storage formats\n",
           num_uniform, num_storage);
    REQUIRE_CMP(num_uniform, >, 0, "d");
    REQUIRE_CMP(num_storage, >, 0, "d");

    // Vertex-only and unsupported formats reject texel buffers.
    pl_fmt rgb32f = pl_find_named_fmt(gpu, "rgb32f");
    pl_fmt bgr10a2 = pl_find_named_fmt(gpu, "bgr10a2");
    REQUIRE(rgb32f && bgr10a2);
    REQUIRE(!(bgr10a2->caps & PL_FMT_CAP_TEXEL_UNIFORM));
    REQUIRE(!(bgr10a2->caps & PL_FMT_CAP_TEXEL_STORAGE));
    enum pl_log_level prev_level =
        pl_log_level_update(gpu->log, PL_LOG_NONE);
    pl_buf bad = pl_buf_create(gpu, pl_buf_params(
        .size = 16, .format = rgb32f, .uniform = true));
    REQUIRE(!bad);
    bad = pl_buf_create(gpu, pl_buf_params(
        .size = 16, .format = bgr10a2, .uniform = true));
    REQUIRE(!bad);
    pl_fmt bgra8 = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(bgra8 && !(bgra8->caps & PL_FMT_CAP_TEXEL_STORAGE));
    bad = pl_buf_create(gpu, pl_buf_params(
        .size = 16, .format = bgra8, .storable = true));
    REQUIRE(!bad);
    pl_log_level_update(gpu->log, prev_level);

    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    REQUIRE(dp);

    // Exercise every advertised texel-buffer format through SPIRV-Cross.
    pl_tex out_tex[3] = { 0 };
    const char *out_names[3] = { "rgba32f", "rgba32u", "rgba32i" };
    static const uint8_t zeros[N * 16] = { 0 };
    for (int i = 0; i < gpu->num_formats; i++) {
        pl_fmt fmt = gpu->formats[i];
        bool uniform = fmt->caps & PL_FMT_CAP_TEXEL_UNIFORM;
        bool storage = fmt->caps & PL_FMT_CAP_TEXEL_STORAGE;
        if (!uniform && !storage)
            continue;

        int ti = fmt->type == PL_FMT_UINT ? 1 :
                 fmt->type == PL_FMT_SINT ? 2 : 0;
        if (!out_tex[ti]) {
            out_tex[ti] = pl_tex_create(gpu, pl_tex_params(
                .w = 1, .h = 1, .format = pl_find_named_fmt(gpu, out_names[ti]),
                .storable = true,
            ));
            REQUIRE(out_tex[ti]);
        }

        if (uniform) {
            pl_buf buf = pl_buf_create(gpu, pl_buf_params(
                .size = N * fmt->texel_size,
                .format = fmt,
                .uniform = true,
                .host_writable = true,
                .initial_data = zeros,
            ));
            REQUIRE(buf);
            pl_shader sh = pl_dispatch_begin(dp);
            REQUIRE(sh_try_compute(sh, 1, 1, false, 0));
            ident_t in = sh_desc(sh, (struct pl_shader_desc) {
                .binding.object = buf,
                .desc = { .name = "in", .type = PL_DESC_BUF_TEXEL_UNIFORM },
            });
            ident_t out = sh_desc(sh, (struct pl_shader_desc) {
                .binding.object = out_tex[ti],
                .desc = {
                    .name = "out",
                    .type = PL_DESC_STORAGE_IMG,
                    .access = PL_DESC_ACCESS_WRITEONLY,
                },
            });
            GLSL("imageStore("$", ivec2(0, 0), texelFetch("$", 0));\n",
                 out, in);
            bool ok = pl_dispatch_compute(dp, pl_dispatch_compute_params(
                .shader = &sh, .dispatch_size = { 1, 1, 1 }));
            if (!ok)
                printf("metal: uniform texel buffer failed for %s\n", fmt->name);
            REQUIRE(ok);
            pl_buf_destroy(gpu, &buf);
        }

        if (storage) {
            pl_buf buf = pl_buf_create(gpu, pl_buf_params(
                .size = N * fmt->texel_size,
                .format = fmt,
                .storable = true,
                .host_writable = true,
                .initial_data = zeros,
            ));
            REQUIRE(buf);
            pl_shader sh = pl_dispatch_begin(dp);
            REQUIRE(sh_try_compute(sh, 1, 1, false, 0));
            ident_t out = sh_desc(sh, (struct pl_shader_desc) {
                .binding.object = buf,
                .desc = {
                    .name = "out",
                    .type = PL_DESC_BUF_TEXEL_STORAGE,
                    .access = PL_DESC_ACCESS_WRITEONLY,
                },
            });
            if (fmt->type == PL_FMT_UINT)
                GLSL("imageStore("$", 0, uvec4(0u));\n", out);
            else if (fmt->type == PL_FMT_SINT)
                GLSL("imageStore("$", 0, ivec4(0));\n", out);
            else
                GLSL("imageStore("$", 0, vec4(0.0));\n", out);
            bool ok = pl_dispatch_compute(dp, pl_dispatch_compute_params(
                .shader = &sh, .dispatch_size = { 1, 1, 1 }));
            if (!ok)
                printf("metal: storage texel buffer failed for %s\n", fmt->name);
            REQUIRE(ok);

            if (fmt->caps & PL_FMT_CAP_READWRITE) {
                sh = pl_dispatch_begin(dp);
                REQUIRE(sh_try_compute(sh, 1, 1, false, 0));
                out = sh_desc(sh, (struct pl_shader_desc) {
                    .binding.object = buf,
                    .desc = {
                        .name = "out",
                        .type = PL_DESC_BUF_TEXEL_STORAGE,
                        .access = PL_DESC_ACCESS_READWRITE,
                    },
                });
                if (fmt->type == PL_FMT_UINT) {
                    GLSL("uvec4 v = imageLoad("$", 0);\n"
                         "imageStore("$", 0, v);\n", out, out);
                } else if (fmt->type == PL_FMT_SINT) {
                    GLSL("ivec4 v = imageLoad("$", 0);\n"
                         "imageStore("$", 0, v);\n", out, out);
                } else {
                    GLSL("vec4 v = imageLoad("$", 0);\n"
                         "imageStore("$", 0, v);\n", out, out);
                }
                ok = pl_dispatch_compute(dp, pl_dispatch_compute_params(
                    .shader = &sh, .dispatch_size = { 1, 1, 1 }));
                if (!ok)
                    printf("metal: readwrite texel buffer failed for %s\n",
                           fmt->name);
                REQUIRE(ok);
            }

            pl_buf_destroy(gpu, &buf);
        }
    }
    for (int i = 0; i < 3; i++)
        pl_tex_destroy(gpu, &out_tex[i]);

    {
        float src_data[N * 4];
        for (int i = 0; i < N * 4; i++)
            src_data[i] = (float) (i * 3 + 1) * 0.25f;
        pl_buf src = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src_data),
            .format = rgba32f,
            .uniform = true,
            .host_writable = true,
            .initial_data = src_data,
        ));
        REQUIRE(src);
        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = N, .h = 1, .format = rgba32f,
            .storable = true, .host_readable = true,
        ));
        REQUIRE(dst);

        pl_shader sh = pl_dispatch_begin(dp);
        REQUIRE(sh_try_compute(sh, N, 1, false, 0));
        ident_t in = sh_desc(sh, (struct pl_shader_desc) {
            .binding.object = src,
            .desc = { .name = "in", .type = PL_DESC_BUF_TEXEL_UNIFORM },
        });
        ident_t out = sh_desc(sh, (struct pl_shader_desc) {
            .binding.object = dst,
            .desc = {
                .name = "out",
                .type = PL_DESC_STORAGE_IMG,
                .access = PL_DESC_ACCESS_WRITEONLY,
            },
        });
        GLSL("int i = int(gl_GlobalInvocationID.x);\n"
             "imageStore("$", ivec2(i, 0), texelFetch("$", i));\n", out, in);
        REQUIRE(pl_dispatch_compute(dp, pl_dispatch_compute_params(
            .shader = &sh, .dispatch_size = { 1, 1, 1 })));

        float got[N * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .ptr = got)));
        REQUIRE_MEMEQ(src_data, got, sizeof(got));
        pl_tex_destroy(gpu, &dst);
        pl_buf_destroy(gpu, &src);
    }

    {
        pl_buf dst = pl_buf_create(gpu, pl_buf_params(
            .size = N * sizeof(float),
            .format = r32f,
            .storable = true,
            .host_writable = true,
            .host_readable = true,
        ));
        REQUIRE(dst);
        pl_shader sh = pl_dispatch_begin(dp);
        REQUIRE(sh_try_compute(sh, N, 1, false, 0));
        ident_t buf = sh_desc(sh, (struct pl_shader_desc) {
            .binding.object = dst,
            .desc = {
                .name = "buf",
                .type = PL_DESC_BUF_TEXEL_STORAGE,
                .access = PL_DESC_ACCESS_READWRITE,
            },
        });
        GLSL("int i = int(gl_GlobalInvocationID.x);\n"
             "imageStore("$", i, vec4(float(i) + 1.5));\n", buf);
        REQUIRE(r32f->caps & PL_FMT_CAP_READWRITE);
        REQUIRE(pl_dispatch_compute(dp, pl_dispatch_compute_params(
            .shader = &sh, .dispatch_size = { 1, 1, 1 })));
        float got[N] = { 0 };
        REQUIRE(pl_buf_read(gpu, dst, 0, got, sizeof(got)));
        for (int i = 0; i < N; i++)
            REQUIRE_FEQ(got[i], (float) i + 1.5f, 1e-6);

        sh = pl_dispatch_begin(dp);
        REQUIRE(sh_try_compute(sh, N, 1, false, 0));
        buf = sh_desc(sh, (struct pl_shader_desc) {
            .binding.object = dst,
            .desc = {
                .name = "buf",
                .type = PL_DESC_BUF_TEXEL_STORAGE,
                .access = PL_DESC_ACCESS_READWRITE,
            },
        });
        GLSL("int i = int(gl_GlobalInvocationID.x);\n"
             "float v = imageLoad("$", i).r;\n"
             "imageStore("$", i, vec4(v * 2.0));\n", buf, buf);
        REQUIRE(pl_dispatch_compute(dp, pl_dispatch_compute_params(
            .shader = &sh, .dispatch_size = { 1, 1, 1 })));
        memset(got, 0, sizeof(got));
        REQUIRE(pl_buf_read(gpu, dst, 0, got, sizeof(got)));
        for (int i = 0; i < N; i++)
            REQUIRE_FEQ(got[i], 2.0f * (float) i + 3.0f, 1e-6);
        pl_buf_destroy(gpu, &dst);
    }

    {
        static const uint8_t texel[4] = { 64, 128, 191, 255 };
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(texel), .format = rgba8, .uniform = true,
            .host_writable = true, .initial_data = texel,
        ));
        REQUIRE(buf);
        pl_tex target = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8,
            .renderable = true, .host_readable = true,
        ));
        REQUIRE(target);

        static const char *vert =
            "#version 450\n"
            "layout(location = 0) in vec2 pos;\n"
            "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
        static const char *frag =
            "#version 450\n"
            "layout(binding = 0) uniform samplerBuffer buf;\n"
            "layout(location = 0) out vec4 color;\n"
            "void main() { color = texelFetch(buf, 0); }\n";
        struct pl_vertex_attrib attr = {
            .name = "pos", .fmt = pl_find_named_fmt(gpu, "rg32f"),
            .location = 0,
        };
        struct pl_desc desc = {
            .name = "buf", .type = PL_DESC_BUF_TEXEL_UNIFORM, .binding = 0,
        };
        pl_pass pass = pl_pass_create(gpu, pl_pass_params(
            .type = PL_PASS_RASTER,
            .glsl_shader = frag,
            .vertex_shader = vert,
            .vertex_type = PL_PRIM_TRIANGLE_LIST,
            .vertex_attribs = &attr,
            .num_vertex_attribs = 1,
            .vertex_stride = 2 * sizeof(float),
            .target_format = rgba8,
            .descriptors = &desc,
            .num_descriptors = 1,
        ));
        REQUIRE(pass);
        static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
        struct pl_desc_binding binding = { .object = buf };
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = pass,
            .target = target,
            .vertex_count = 3,
            .vertex_data = verts,
            .desc_bindings = &binding,
        ));
        uint8_t got[4 * 4 * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = target, .ptr = got)));
        for (int i = 0; i < 16; i++)
            REQUIRE_MEMEQ(&got[i * 4], texel, 4);
        pl_pass_destroy(gpu, &pass);
        pl_tex_destroy(gpu, &target);
        pl_buf_destroy(gpu, &buf);
    }

    // Odd sizes cover row-byte alignment and both CPU cache modes.
    {
        static const struct { const char *name; uint8_t fill; } cases[] = {
            { "r8", 0x80 }, { "rg8", 0x40 }, { "rgb10a2", 0x33 },
            { "rgba32f", 0x11 },
        };
        pl_tex out = pl_tex_create(gpu, pl_tex_params(
            .w = 1, .h = 1, .format = rgba32f, .storable = true,
        ));
        REQUIRE(out);
        for (int c = 0; c < PL_ARRAY_SIZE(cases); c++) {
            pl_fmt fmt = pl_find_named_fmt(gpu, cases[c].name);
            REQUIRE(fmt);
            const size_t sizes[2] = {
                fmt->texel_size, fmt->texel_size + 5,
            };
            for (int s = 0; s < 2; s++) {
                size_t size = sizes[s];
                uint8_t data[64];
                REQUIRE(size <= sizeof(data));
                for (size_t i = 0; i < sizeof(data); i++)
                    data[i] = (uint8_t) (cases[c].fill + i);

                pl_buf readable = pl_buf_create(gpu, pl_buf_params(
                    .size = size,
                    .format = fmt,
                    .uniform = true,
                    .host_writable = true,
                    .host_readable = true,
                    .initial_data = data,
                ));
                REQUIRE(readable);
                uint8_t readback[64] = { 0 };
                REQUIRE(pl_buf_read(gpu, readable, 0, readback, size));
                REQUIRE_MEMEQ(data, readback, size);
                REQUIRE(metal_texel_fetch(dp, readable, out));

                pl_buf writecombined = pl_buf_create(gpu, pl_buf_params(
                    .size = size,
                    .format = fmt,
                    .uniform = true,
                    .host_writable = true,
                    .initial_data = data,
                ));
                REQUIRE(writecombined);
                REQUIRE(metal_texel_fetch(dp, writecombined, out));

                pl_buf_destroy(gpu, &writecombined);
                pl_buf_destroy(gpu, &readable);
            }
        }
        pl_tex_destroy(gpu, &out);
    }

    {
        struct {
            const char *name;
            uint8_t data[16];
            size_t size;
            float expect[4];
        } cases[] = {
            { "bgra8", { 10, 20, 30, 255 }, 4,
              { 30.0f / 255, 20.0f / 255, 10.0f / 255, 1.0f } },
            { "rgba16hf", { 0x00, 0x3c, 0x00, 0x38, 0x00, 0xbc, 0x00, 0x40 }, 8,
              { 1.0f, 0.5f, -1.0f, 2.0f } },
            // rgb10a2: R in low 10 bits, G next, B next, A in high 2 bits.
            { "rgb10a2", { 0xff, 0x03, 0x00, 0xe0 }, 4,
              { 1.0f, 0.0f, 512.0f / 1023, 1.0f } },
            // rg11b10f: R 11 bits, G 11 bits, B 10 bits.
            { "rg11b10f", { 0xc0, 0x03, 0x1c, 0x78 }, 4,
              { 1.0f, 0.5f, 1.0f, 0.0f } },
        };
        pl_tex out = pl_tex_create(gpu, pl_tex_params(
            .w = 1, .h = 1, .format = rgba32f, .storable = true,
            .host_readable = true,
        ));
        REQUIRE(out);
        for (int c = 0; c < PL_ARRAY_SIZE(cases); c++) {
            pl_fmt fmt = pl_find_named_fmt(gpu, cases[c].name);
            REQUIRE(fmt);
            REQUIRE(fmt->caps & PL_FMT_CAP_TEXEL_UNIFORM);
            pl_buf buf = pl_buf_create(gpu, pl_buf_params(
                .size = cases[c].size,
                .format = fmt,
                .uniform = true,
                .host_writable = true,
                .initial_data = cases[c].data,
            ));
            REQUIRE(buf);
            REQUIRE(metal_texel_fetch(dp, buf, out));
            float got[4] = { 0 };
            REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
                .tex = out, .ptr = got)));
            for (int i = 0; i < 4; i++) {
                if (strcmp(cases[c].name, "rg11b10f") == 0 && i == 3)
                    continue; // alpha of 3-component format is unspecified
                REQUIRE_FEQ(got[i], cases[c].expect[i], 1e-3);
            }
            pl_buf_destroy(gpu, &buf);
        }
        pl_tex_destroy(gpu, &out);
    }

    {
        pl_fmt fmt = pl_find_named_fmt(gpu, "rgba8u");
        REQUIRE(fmt);
        REQUIRE(fmt->caps & PL_FMT_CAP_TEXEL_UNIFORM);
        static const uint8_t data[4] = { 1, 2, 3, 4 };
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(data),
            .format = fmt,
            .uniform = true,
            .host_writable = true,
            .initial_data = data,
        ));
        REQUIRE(buf);
        pl_tex out = pl_tex_create(gpu, pl_tex_params(
            .w = 1, .h = 1, .format = pl_find_named_fmt(gpu, "rgba32u"),
            .storable = true, .host_readable = true,
        ));
        REQUIRE(out);
        REQUIRE(metal_texel_fetch(dp, buf, out));
        uint32_t got[4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = out, .ptr = got)));
        for (int i = 0; i < 4; i++)
            REQUIRE(got[i] == data[i]);
        pl_tex_destroy(gpu, &out);
        pl_buf_destroy(gpu, &buf);
    }

    pl_dispatch_destroy(&dp);
    printf("metal: texel-buffer descriptors ok\n");
}

static void metal_blit_1d_3d_tests(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    pl_fmt bgra8 = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(rgba8 && bgra8);
    REQUIRE(gpu->limits.blittable_1d_3d);

    // 1D blit is compute-emulated over 2D height-1 storage.
    {
        enum { SW = 8, DW = 4 };
        uint8_t src[SW * 4];
        for (int x = 0; x < SW; x++) {
            src[x * 4 + 0] = (uint8_t) (10 + x);
            src[x * 4 + 1] = (uint8_t) (100 + x);
            src[x * 4 + 2] = (uint8_t) (200 - x);
            src[x * 4 + 3] = 255;
        }
        pl_tex s = pl_tex_create(gpu, pl_tex_params(
            .w = SW, .format = rgba8,
            .blit_src = true, .host_writable = true, .host_readable = true,
        ));
        pl_tex d = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .format = rgba8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(s && d);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = s, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = s, .dst = d, .sample_mode = PL_TEX_SAMPLE_NEAREST));

        uint8_t out[DW * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int x = 0; x < DW; x++)
            REQUIRE_MEMEQ(&out[x * 4], &src[(x * 2 + 1) * 4], 4);

        // Flipped 1D blit also exercises compute sampling.
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = s, .dst = d,
            .src_rc = { .x0 = SW, .x1 = 0 },
            .dst_rc = { .x0 = 0, .x1 = DW },
            .sample_mode = PL_TEX_SAMPLE_NEAREST,
        ));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int x = 0; x < DW; x++)
            REQUIRE_MEMEQ(&out[x * 4], &src[(SW - 1 - x * 2) * 4], 4);

        // Clear on a 1D texture (stored as 2D height 1).
        pl_tex_clear(gpu, d, (float[4]) { 1.0f, 0.0f, 0.0f, 1.0f });
        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int x = 0; x < DW; x++) {
            REQUIRE(out[x * 4 + 0] == 255);
            REQUIRE(out[x * 4 + 1] == 0);
            REQUIRE(out[x * 4 + 2] == 0);
            REQUIRE(out[x * 4 + 3] == 255);
        }

        pl_tex_destroy(gpu, &d);
        pl_tex_destroy(gpu, &s);
    }

    // Clear on a 3D texture must cover every depth plane.
    {
        enum { W = 2, H = 2, D = 3 };
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = rgba8,
            .blit_dst = true, .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        uint8_t src[W * H * D * 4];
        memset(src, 0x7f, sizeof(src));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src)));
        pl_tex_clear(gpu, tex, (float[4]) { 0.0f, 0.5f, 1.0f, 1.0f });
        uint8_t out[W * H * D * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out)));
        for (int i = 0; i < W * H * D; i++) {
            REQUIRE(abs((int) out[i * 4 + 0] - 0) <= 2);
            REQUIRE(abs((int) out[i * 4 + 1] - 128) <= 2);
            REQUIRE(abs((int) out[i * 4 + 2] - 255) <= 2);
            REQUIRE(out[i * 4 + 3] == 255);
        }
        pl_tex_destroy(gpu, &tex);
    }

    {
        enum { W = 2, H = 2, D = 2 };
        uint8_t src[W * H * D * 4];
        for (int i = 0; i < W * H * D; i++) {
            src[i * 4 + 0] = (uint8_t) (i * 10 + 1); // B
            src[i * 4 + 1] = (uint8_t) (i * 10 + 2); // G
            src[i * 4 + 2] = (uint8_t) (i * 10 + 3); // R
            src[i * 4 + 3] = (uint8_t) (i * 10 + 4); // A
        }
        pl_tex s = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = bgra8,
            .blit_src = true, .host_writable = true,
        ));
        pl_tex d = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = rgba8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(s && d);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = s, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(.src = s, .dst = d));

        uint8_t out[W * H * D * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int i = 0; i < W * H * D; i++) {
            REQUIRE(out[i * 4 + 0] == src[i * 4 + 2]);
            REQUIRE(out[i * 4 + 1] == src[i * 4 + 1]);
            REQUIRE(out[i * 4 + 2] == src[i * 4 + 0]);
            REQUIRE(out[i * 4 + 3] == src[i * 4 + 3]);
        }
        pl_tex_destroy(gpu, &d);
        pl_tex_destroy(gpu, &s);
    }

    {
        enum { SW = 8, DW = 4, DH = 2 };
        uint8_t src[SW * 4];
        for (int x = 0; x < SW; x++) {
            src[x * 4 + 0] = (uint8_t) (20 + x);
            src[x * 4 + 1] = (uint8_t) (80 + x);
            src[x * 4 + 2] = (uint8_t) (180 - x);
            src[x * 4 + 3] = 255;
        }
        pl_tex s = pl_tex_create(gpu, pl_tex_params(
            .w = SW, .format = rgba8,
            .blit_src = true, .host_writable = true,
        ));
        pl_tex d = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .h = DH, .format = bgra8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(s && d);
        REQUIRE(d->params.storable ==
                !!(d->params.format->caps & PL_FMT_CAP_STORABLE));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = s, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = s, .dst = d, .sample_mode = PL_TEX_SAMPLE_NEAREST));
        uint8_t out[DH * DW * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int y = 0; y < DH; y++) {
            for (int x = 0; x < DW; x++) {
                const uint8_t *in = &src[(x * 2 + 1) * 4];
                const uint8_t *px = &out[(y * DW + x) * 4];
                REQUIRE(px[0] == in[2]);
                REQUIRE(px[1] == in[1]);
                REQUIRE(px[2] == in[0]);
                REQUIRE(px[3] == in[3]);
            }
        }
        pl_tex_destroy(gpu, &d);
        pl_tex_destroy(gpu, &s);
    }

    {
        enum { W = 4, H = 4, D = 2, DW = 2, DH = 2 };
        uint8_t src[W * H * D * 4];
        for (int z = 0; z < D; z++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int base = z * 80 + y * 16 + x * 4;
                    uint8_t *p = &src[((z * H + y) * W + x) * 4];
                    p[0] = (uint8_t) (base + 2); // B
                    p[1] = (uint8_t) (base + 1); // G
                    p[2] = (uint8_t) base;       // R
                    p[3] = 200;
                }
            }
        }
        pl_tex s = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = bgra8,
            .blit_src = true, .host_writable = true,
        ));
        pl_tex d = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .h = DH, .format = rgba8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(s && d);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = s, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = s, .dst = d,
            .src_rc = { .x0 = 1, .y0 = 1, .z0 = 1,
                        .x1 = 3, .y1 = 3, .z1 = 2 },
            .dst_rc = { .x0 = 0, .y0 = 0, .z0 = 0,
                        .x1 = DW, .y1 = DH, .z1 = 1 },
        ));
        uint8_t out[DW * DH * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = d, .ptr = out)));
        for (int y = 0; y < DH; y++) {
            for (int x = 0; x < DW; x++) {
                const uint8_t *p =
                    &src[((1 * H + (1 + y)) * W + (1 + x)) * 4];
                const uint8_t *px = &out[(y * DW + x) * 4];
                REQUIRE(px[0] == p[2]);
                REQUIRE(px[1] == p[1]);
                REQUIRE(px[2] == p[0]);
                REQUIRE(px[3] == p[3]);
            }
        }
        pl_tex_destroy(gpu, &d);
        pl_tex_destroy(gpu, &s);
    }

    // Large-depth 3D clear uses the compute fallback.
    {
        enum { W = 2, H = 2, D = 128 };
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = rgba8,
            .blit_dst = true, .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        uint8_t src[W * H * D * 4];
        memset(src, 0xff, sizeof(src));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src)));
        pl_tex_clear(gpu, tex, (float[4]) { 0.25f, 0.5f, 0.75f, 1.0f });
        uint8_t out[W * H * D * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out)));
        for (int i = 0; i < W * H * D; i++) {
            REQUIRE(abs((int) out[i * 4 + 0] - 64) <= 2);
            REQUIRE(abs((int) out[i * 4 + 1] - 128) <= 2);
            REQUIRE(abs((int) out[i * 4 + 2] - 191) <= 2);
            REQUIRE(out[i * 4 + 3] == 255);
        }
        pl_tex_destroy(gpu, &tex);
    }

    printf("metal: 1D/3D compute-emulated blits ok\n");
}

static void metal_import_dimensional_tests(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    pl_fmt bgra8 = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(rgba8 && bgra8);

    {
        enum { W = 8 };
        uint8_t src[W * 4];
        for (int x = 0; x < W; x++) {
            src[x * 4 + 0] = (uint8_t) (10 + x);
            src[x * 4 + 1] = (uint8_t) (100 + x);
            src[x * 4 + 2] = (uint8_t) (200 - x);
            src[x * 4 + 3] = 255;
        }
        pl_tex exp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .format = rgba8,
            .export_handle = PL_HANDLE_MTL_TEX,
            .host_writable = true, .host_readable = true,
            .blit_src = true, .blit_dst = true,
        ));
        REQUIRE(exp);
        id<MTLTexture> emtex =
            (__bridge id<MTLTexture>) exp->shared_mem.handle.handle;
        REQUIRE(emtex);
        REQUIRE(emtex.textureType == MTLTextureType2D && emtex.height == 1);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = exp, .ptr = src)));

        pl_tex imp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX,
            .shared_mem = exp->shared_mem,
            .host_writable = true, .host_readable = true,
            .blit_src = true, .blit_dst = true,
        ));
        REQUIRE(imp);

        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = W / 2, .h = 2, .format = bgra8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(dst);
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = imp, .dst = dst,
            .sample_mode = PL_TEX_SAMPLE_NEAREST));
        uint8_t out[(W / 2) * 2 * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .ptr = out)));
        for (int y = 0; y < 2; y++) {
            for (int x = 0; x < W / 2; x++) {
                const uint8_t *in = &src[(x * 2 + 1) * 4];
                const uint8_t *px = &out[(y * (W / 2) + x) * 4];
                REQUIRE(px[0] == in[2]);
                REQUIRE(px[1] == in[1]);
                REQUIRE(px[2] == in[0]);
                REQUIRE(px[3] == in[3]);
            }
        }
        pl_tex_destroy(gpu, &dst);

        pl_tex row = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = 1, .format = rgba8,
            .blit_src = true, .host_writable = true,
        ));
        REQUIRE(row);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = row, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(.src = row, .dst = imp));
        pl_tex_destroy(gpu, &row);

        pl_tex_clear(gpu, imp, (float[4]) { 0.0f, 1.0f, 0.0f, 1.0f });
        uint8_t cleared[W * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = imp, .ptr = cleared)));
        for (int x = 0; x < W; x++) {
            REQUIRE(cleared[x * 4 + 0] == 0);
            REQUIRE(cleared[x * 4 + 1] == 255);
            REQUIRE(cleared[x * 4 + 2] == 0);
            REQUIRE(cleared[x * 4 + 3] == 255);
        }
        pl_tex_destroy(gpu, &imp);
        pl_tex_destroy(gpu, &exp);
    }

    {
        enum { W = 2, H = 2, D = 2 };
        uint8_t src[W * H * D * 4];
        for (int i = 0; i < W * H * D; i++) {
            src[i * 4 + 0] = (uint8_t) (10 + i * 7);
            src[i * 4 + 1] = (uint8_t) (100 + i * 5);
            src[i * 4 + 2] = (uint8_t) (200 - i * 3);
            src[i * 4 + 3] = 255;
        }
        pl_tex exp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = rgba8,
            .export_handle = PL_HANDLE_MTL_TEX,
            .host_writable = true, .host_readable = true,
            .blit_src = true, .blit_dst = true,
        ));
        REQUIRE(exp);
        id<MTLTexture> emtex =
            (__bridge id<MTLTexture>) exp->shared_mem.handle.handle;
        REQUIRE(emtex);
        REQUIRE(emtex.textureType == MTLTextureType3D);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = exp, .ptr = src)));

        pl_tex imp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .d = D, .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX,
            .shared_mem = exp->shared_mem,
            .host_writable = true, .host_readable = true,
            .blit_src = true, .blit_dst = true,
        ));
        REQUIRE(imp);

        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = bgra8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(dst);
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = imp, .dst = dst,
            .src_rc = { .x0 = 0, .y0 = 0, .z0 = 1,
                        .x1 = W, .y1 = H, .z1 = 2 },
            .dst_rc = { .x0 = 0, .y0 = 0, .z0 = 0,
                        .x1 = W, .y1 = H, .z1 = 1 },
        ));
        uint8_t out[W * H * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .ptr = out)));
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int i = (1 * H + y) * W + x;
                const uint8_t *px = &out[(y * W + x) * 4];
                REQUIRE(px[0] == src[i * 4 + 2]);
                REQUIRE(px[1] == src[i * 4 + 1]);
                REQUIRE(px[2] == src[i * 4 + 0]);
                REQUIRE(px[3] == src[i * 4 + 3]);
            }
        }
        pl_tex_destroy(gpu, &dst);

        pl_tex slice = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .blit_src = true, .host_writable = true,
        ));
        REQUIRE(slice);
        uint8_t slice_data[W * H * 4];
        for (int i = 0; i < W * H; i++) {
            slice_data[i * 4 + 0] = (uint8_t) (50 + i);
            slice_data[i * 4 + 1] = (uint8_t) (60 + i);
            slice_data[i * 4 + 2] = (uint8_t) (70 + i);
            slice_data[i * 4 + 3] = 255;
        }
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = slice, .ptr = slice_data)));
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = slice, .dst = imp,
            .src_rc = { .x0 = 0, .y0 = 0, .z0 = 0,
                        .x1 = W, .y1 = H, .z1 = 1 },
            .dst_rc = { .x0 = 0, .y0 = 0, .z0 = 1,
                        .x1 = W, .y1 = H, .z1 = 2 },
        ));
        pl_tex_destroy(gpu, &slice);
        uint8_t sliced[W * H * D * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = imp, .ptr = sliced)));
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                const uint8_t *px =
                    &sliced[((1 * H + y) * W + x) * 4];
                const uint8_t *in = &slice_data[(y * W + x) * 4];
                REQUIRE_MEMEQ(px, in, 4);
            }
        }

        pl_tex_clear(gpu, imp, (float[4]) { 1.0f, 0.0f, 0.0f, 1.0f });
        uint8_t cleared[W * H * D * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = imp, .ptr = cleared)));
        for (int i = 0; i < W * H * D; i++) {
            REQUIRE(cleared[i * 4 + 0] == 255);
            REQUIRE(cleared[i * 4 + 1] == 0);
            REQUIRE(cleared[i * 4 + 2] == 0);
            REQUIRE(cleared[i * 4 + 3] == 255);
        }
        pl_tex_destroy(gpu, &imp);
        pl_tex_destroy(gpu, &exp);
    }

    // 1D -> imported 2D without shader-write uses storage-render fallback.
    {
        enum { W = 4, H = 2 };
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType2D;
        td.pixelFormat = mtl_fmt(bgra8);
        td.width = W;
        td.height = H;
        td.depth = 1;
        td.mipmapLevelCount = 1;
        td.sampleCount = 1;
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        id<MTLTexture> raw = [mtl_device(gpu) newTextureWithDescriptor:td];
        [td release];
        REQUIRE(raw);
        struct pl_shared_mem sm = {
            .handle = { .handle = (__bridge void *) raw },
        };
        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = bgra8,
            .import_handle = PL_HANDLE_MTL_TEX, .shared_mem = sm,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(dst);
        REQUIRE(!dst->params.storable);
        uint8_t src[W * 4];
        for (int x = 0; x < W; x++) {
            src[x * 4 + 0] = (uint8_t) (10 + x);
            src[x * 4 + 1] = (uint8_t) (90 + x);
            src[x * 4 + 2] = (uint8_t) (170 - x);
            src[x * 4 + 3] = 255;
        }
        pl_tex s = pl_tex_create(gpu, pl_tex_params(
            .w = W, .format = rgba8,
            .blit_src = true, .host_writable = true,
        ));
        REQUIRE(s);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = s, .ptr = src)));
        pl_tex_blit(gpu, pl_tex_blit_params(.src = s, .dst = dst));
        uint8_t out[W * H * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .ptr = out)));
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                const uint8_t *in = &src[x * 4];
                const uint8_t *px = &out[(y * W + x) * 4];
                REQUIRE(px[0] == in[2]);
                REQUIRE(px[1] == in[1]);
                REQUIRE(px[2] == in[0]);
                REQUIRE(px[3] == in[3]);
            }
        }
        pl_tex_destroy(gpu, &s);
        pl_tex_destroy(gpu, &dst);
        [raw release];
    }

    // Invalid imported texture representations must fail cleanly.
    {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureType2D;
        td.pixelFormat = mtl_fmt(rgba8);
        td.width = 4;
        td.height = 4;
        td.depth = 1;
        td.mipmapLevelCount = 1;
        td.sampleCount = 1;
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        id<MTLTexture> bad2d = [mtl_device(gpu) newTextureWithDescriptor:td];
        [td release];
        REQUIRE(bad2d);
        struct pl_shared_mem bad_sm = {
            .handle = { .handle = (__bridge void *) bad2d },
        };

        enum pl_log_level prev = pl_log_level_update(gpu->log, PL_LOG_NONE);
        pl_tex bad = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX, .shared_mem = bad_sm,
        ));
        REQUIRE(!bad);
        bad = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .d = 2, .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX, .shared_mem = bad_sm,
        ));
        REQUIRE(!bad);
        pl_tex exp3 = pl_tex_create(gpu, pl_tex_params(
            .w = 2, .h = 2, .d = 2, .format = rgba8,
            .export_handle = PL_HANDLE_MTL_TEX,
        ));
        REQUIRE(exp3);
        bad = pl_tex_create(gpu, pl_tex_params(
            .w = 2, .h = 2, .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX,
            .shared_mem = exp3->shared_mem,
        ));
        REQUIRE(!bad);
        pl_tex_destroy(gpu, &exp3);
        pl_log_level_update(gpu->log, prev);
        [bad2d release];
    }

    printf("metal: imported 1D/3D blit/clear and type validation ok\n");
}

static void metal_iosurface_tests(pl_gpu gpu)
{
    enum { W = 8, H = 8, BPE = 4, SIZE = W * H * BPE };
    CFMutableDictionaryRef props =
        CFDictionaryCreateMutable(kCFAllocatorDefault, 4,
                                  &kCFTypeDictionaryKeyCallBacks,
                                  &kCFTypeDictionaryValueCallBacks);
    REQUIRE(props);
    const struct { const CFStringRef key; int value; } ints[] = {
        { kIOSurfaceWidth, W },
        { kIOSurfaceHeight, H },
        { kIOSurfaceBytesPerElement, BPE },
        { kIOSurfacePixelFormat, 'BGRA' },
    };
    for (size_t i = 0; i < PL_ARRAY_SIZE(ints); i++) {
        CFNumberRef num = CFNumberCreate(kCFAllocatorDefault,
                                         kCFNumberIntType, &ints[i].value);
        CFDictionarySetValue(props, ints[i].key, num);
        CFRelease(num);
    }
    IOSurfaceRef surf = IOSurfaceCreate(props);
    CFRelease(props);
    if (!surf) {
        printf("metal: IOSurfaceCreate failed - skipping\n");
        return;
    }

    uint8_t expected[SIZE];
    for (int i = 0; i < SIZE; i++)
        expected[i] = (uint8_t) (i * 7 + 1);
    REQUIRE(IOSurfaceLock(surf, 0, NULL) == 0);
    uint8_t *base = IOSurfaceGetBaseAddress(surf);
    size_t stride = IOSurfaceGetBytesPerRow(surf);
    for (int y = 0; y < H; y++)
        memcpy(base + y * stride, expected + y * W * BPE, W * BPE);
    REQUIRE(IOSurfaceUnlock(surf, 0, NULL) == 0);

    pl_fmt fmt = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(fmt);
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = fmt,
        .import_handle = PL_HANDLE_IOSURFACE,
        .shared_mem = { .handle = { .handle = surf } },
        .sampleable = true,
        .host_readable = true,
    ));
    if (tex) {
        uint8_t readback[SIZE] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = readback)));
        REQUIRE_MEMEQ(expected, readback, sizeof(expected));
        pl_tex_destroy(gpu, &tex);
        printf("metal: IOSurface import ok\n");
    } else {
        printf("metal: IOSurface import failed - skipping\n");
    }
    CFRelease(surf);
}

static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (!mant) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static void metal_fx_tests(pl_gpu gpu)
{
    enum { IN = 16, OUT = 32 };
    pl_fmt fmt = pl_find_named_fmt(gpu, "rgba16hf");
    REQUIRE(fmt);

    pl_tex src = pl_tex_create(gpu, pl_tex_params(
        .w = IN, .h = IN, .format = fmt,
        .sampleable = true,
        .host_writable = true,
    ));
    REQUIRE(src);

    uint16_t pixels[IN * IN * 4];
    for (int i = 0; i < IN * IN; i++) {
        pixels[i * 4 + 0] = 0x3800; // 0.5
        pixels[i * 4 + 1] = 0x3800;
        pixels[i * 4 + 2] = 0x3800;
        pixels[i * 4 + 3] = 0x3C00; // 1.0
    }
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = src, .ptr = pixels)));

    // No host/export usage implies MTLStorageModePrivate.
    pl_tex dst = pl_tex_create(gpu, pl_tex_params(
        .w = OUT, .h = OUT, .format = fmt,
        .storable = true, .renderable = true, .blit_src = true,
    ));
    REQUIRE(dst);
    id<MTLTexture> dst_mtex =
        (__bridge id<MTLTexture>) ((struct pl_tex_metal *) PL_PRIV(dst))->tex;
    REQUIRE(dst_mtex);
    REQUIRE(dst_mtex.storageMode == MTLStorageModePrivate);

    pl_metal_fx fx = pl_metal_fx_create(pl_metal_get(gpu),
        pl_metal_fx_params(
            .input_w = IN, .input_h = IN,
            .output_w = OUT, .output_h = OUT,
            .input_format = fmt, .output_format = fmt,
            .color = { .transfer = PL_COLOR_TRC_SRGB },
        ));
    if (!fx) {
        printf("metal: MetalFX spatial scaler unavailable - skipping\n");
        pl_tex_destroy(gpu, &dst);
        pl_tex_destroy(gpu, &src);
        return;
    }

    // Non-Metal GPU rejected before private-data access.
    pl_gpu dummy = pl_gpu_dummy_create(gpu->log, NULL);
    if (dummy) {
        REQUIRE(!pl_metal_fx_upscale(fx, dummy, src, dst));
        pl_gpu_dummy_destroy(&dummy);
    }

    // Parent destruction rejected while scaler is alive.
    pl_metal parent = pl_metal_get(gpu);
    pl_metal_destroy(&parent);
    REQUIRE(parent == pl_metal_get(gpu));

    if (!pl_metal_fx_upscale(fx, gpu, src, dst)) {
        printf("metal: MetalFX upscale unsupported - skipping\n");
        pl_metal_fx_destroy(&fx);
        pl_tex_destroy(gpu, &dst);
        pl_tex_destroy(gpu, &src);
        return;
    }

    pl_tex out = pl_tex_create(gpu, pl_tex_params(
        .w = OUT, .h = OUT, .format = fmt,
        .blit_dst = true, .host_readable = true,
    ));
    REQUIRE(out);
    pl_tex_blit(gpu, pl_tex_blit_params(.src = dst, .dst = out));

    uint16_t readback[OUT * OUT * 4] = { 0 };
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = out, .ptr = readback)));

    int cx = OUT / 2, cy = OUT / 2;
    uint16_t *c = &readback[(cy * OUT + cx) * 4];
    float r = half_to_float(c[0]), g = half_to_float(c[1]),
          b = half_to_float(c[2]), a = half_to_float(c[3]);
    printf("metal: MetalFX center pixel = (%.3f, %.3f, %.3f, %.3f)\n",
           r, g, b, a);
    REQUIRE(fabsf(r - 0.5f) < 0.1f);
    REQUIRE(fabsf(g - 0.5f) < 0.1f);
    REQUIRE(fabsf(b - 0.5f) < 0.1f);
    REQUIRE(a > 0.9f);

    // Failed generation touching src/dst must make MetalFX reject them.
    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    mtl_test_inject_cb_error(gp, 1);
    REQUIRE(pl_metal_fx_upscale(fx, gpu, src, dst));
    pl_gpu_flush(gpu);
    REQUIRE(pl_metal_recover(pl_metal_get(gpu)));
    REQUIRE(!pl_metal_fx_upscale(fx, gpu, src, dst));

    pl_tex_destroy(gpu, &out);
    pl_metal_fx_destroy(&fx);
    pl_tex_destroy(gpu, &dst);
    pl_tex_destroy(gpu, &src);
    printf("metal: MetalFX spatial upscale ok\n");
}

static uint64_t metal_wait_timer(pl_gpu gpu, pl_timer timer)
{
    uint64_t ns = 0;
    for (int i = 0; i < 10000 && !ns; i++) {
        ns = pl_timer_query(gpu, timer);
        if (!ns)
            usleep(100);
    }
    return ns;
}

static uint64_t metal_min_u64(const uint64_t *vals, size_t n)
{
    uint64_t best = vals[0];
    for (size_t i = 1; i < n; i++) {
        if (vals[i] < best)
            best = vals[i];
    }
    return best;
}

static pl_pass metal_simple_pass(pl_gpu gpu)
{
    static const char *vert =
        "#version 450\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *frag =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.25, 0.5, 0.75, 1.0); }\n";
    struct pl_vertex_attrib attr = {
        .name = "pos",
        .fmt = pl_find_named_fmt(gpu, "rg32f"),
        .offset = 0,
        .location = 0,
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_RASTER,
        .glsl_shader = frag,
        .vertex_shader = vert,
        .vertex_type = PL_PRIM_TRIANGLE_LIST,
        .vertex_attribs = &attr,
        .num_vertex_attribs = 1,
        .vertex_stride = 2 * sizeof(float),
        .target_format = pl_find_named_fmt(gpu, "rgba8"),
    ));
}

static pl_pass metal_busy_pass(pl_gpu gpu)
{
    static const char *vert =
        "#version 450\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *frag =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() {\n"
        "    float acc = 0.0;\n"
        "    for (int i = 0; i < 128; i++)\n"
        "        acc += cos(float(i) + gl_FragCoord.x * gl_FragCoord.y);\n"
        "    color = vec4(acc * 1e-6, 0.5, 0.75, 1.0);\n"
        "}\n";
    struct pl_vertex_attrib attr = {
        .name = "pos",
        .fmt = pl_find_named_fmt(gpu, "rg32f"),
        .offset = 0,
        .location = 0,
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_RASTER,
        .glsl_shader = frag,
        .vertex_shader = vert,
        .vertex_type = PL_PRIM_TRIANGLE_LIST,
        .vertex_attribs = &attr,
        .num_vertex_attribs = 1,
        .vertex_stride = 2 * sizeof(float),
        .target_format = pl_find_named_fmt(gpu, "rgba8"),
    ));
}

static void metal_timer_tests(pl_gpu gpu)
{
    enum { W = 8, H = 8 };
    pl_tex target = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H,
        .format = pl_find_named_fmt(gpu, "rgba8"),
        .renderable = true,
        .host_readable = true,
    ));
    REQUIRE(target);
    pl_pass pass = metal_simple_pass(gpu);
    REQUIRE(pass);

    static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
    struct pl_pass_run_params rp = {
        .pass = pass,
        .target = target,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, W, H },
        .scissors = { 0, 0, W, H },
    };

    pl_timer timer = pl_timer_create(gpu);
    REQUIRE(timer);
    rp.timer = timer;
    pl_pass_run(gpu, &rp);
    pl_gpu_flush(gpu);
    uint64_t ns_flush = metal_wait_timer(gpu, timer);
    printf("metal: timer sample after flush = %llu ns\n",
           (unsigned long long) ns_flush);
    REQUIRE(ns_flush > 0);
    REQUIRE(pl_timer_query(gpu, timer) == 0);

    pl_pass_run(gpu, &rp);
    pl_gpu_finish(gpu);
    uint64_t ns_finish = metal_wait_timer(gpu, timer);
    printf("metal: timer sample after finish = %llu ns\n",
           (unsigned long long) ns_finish);
    REQUIRE(ns_finish > 0);
    REQUIRE(pl_timer_query(gpu, timer) == 0);

    // Reusing a timer twice in one batch yields one sample.
    pl_pass_run(gpu, &rp);
    pl_pass_run(gpu, &rp);
    pl_gpu_finish(gpu);
    REQUIRE(metal_wait_timer(gpu, timer) > 0);
    REQUIRE(pl_timer_query(gpu, timer) == 0);
    pl_timer_destroy(gpu, &timer);

    pl_timer rp_timer = pl_timer_create(gpu);
    REQUIRE(rp_timer);
    rp.timer = rp_timer;
    pl_pass_run(gpu, &rp);
    pl_timer_destroy(gpu, &rp_timer);
    pl_gpu_finish(gpu);

    // Destroy timer after commit while completion may still run.
    pl_timer inflight = pl_timer_create(gpu);
    REQUIRE(inflight);
    rp.timer = inflight;
    pl_pass_run(gpu, &rp);
    pl_gpu_flush(gpu);
    pl_timer_destroy(gpu, &inflight);
    uint8_t px[W * H * 4];
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = target, .ptr = px,
    )));
    usleep(10000);

    pl_pass_destroy(gpu, &pass);
    pl_tex_destroy(gpu, &target);
    printf("metal: timer completion/ring/in-flight-destroy ok\n");
}

static void metal_per_pass_timer_tests(pl_gpu gpu)
{
    enum { MED = 384, HEAVY = 1024, BALL = 2048, TRIALS = 7 };
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    pl_tex medium = pl_tex_create(gpu, pl_tex_params(
        .w = MED, .h = MED, .format = rgba8, .renderable = true,
    ));
    pl_tex heavy = pl_tex_create(gpu, pl_tex_params(
        .w = HEAVY, .h = HEAVY, .format = rgba8, .renderable = true,
    ));
    pl_tex ballast = pl_tex_create(gpu, pl_tex_params(
        .w = BALL, .h = BALL, .format = rgba8, .renderable = true,
    ));
    REQUIRE(medium && heavy && ballast);
    pl_pass busy_pass = metal_busy_pass(gpu);
    pl_pass cpass = pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_COMPUTE,
        .glsl_shader =
            "#version 450\n"
            "layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n"
            "void main() {}\n",
    ));
    REQUIRE(busy_pass && cpass);

    static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
    struct pl_pass_run_params rp_med = {
        .pass = busy_pass,
        .target = medium,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, MED, MED },
        .scissors = { 0, 0, MED, MED },
    };
    struct pl_pass_run_params rp_heavy = {
        .pass = busy_pass,
        .target = heavy,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, HEAVY, HEAVY },
        .scissors = { 0, 0, HEAVY, HEAVY },
    };
    struct pl_pass_run_params rp_compute = {
        .pass = cpass,
        .compute_groups = { 1, 1, 1 },
    };
    struct pl_pass_run_params rp_ballast = {
        .pass = busy_pass,
        .target = ballast,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, BALL, BALL },
        .scissors = { 0, 0, BALL, BALL },
    };

    // Warm up pipelines/targets to exclude JIT from timings.
    pl_pass_run(gpu, &rp_med);
    pl_pass_run(gpu, &rp_heavy);
    pl_pass_run(gpu, &rp_compute);
    pl_pass_run(gpu, &rp_ballast);
    pl_gpu_finish(gpu);

    struct pl_gpu_metal *mp = PL_PRIV(gpu);
    bool per_pass = mtl_timer_per_pass_supported(gpu);
    bool compute_per_pass = per_pass && !mp->timer_sampling_failed &&
        (mp->timer_stage_sampling || mp->timer_dispatch_sampling);
    printf("metal: per-pass timer sampling %s\n",
           per_pass ? "enabled" : "unsupported (using fallback)");

    // Cancelled reservations must not reuse consumed sample indices.
    pl_timer t_cancel = pl_timer_create(gpu);
    REQUIRE(t_cancel);
    struct mtl_timer_op cancel_op =
        mtl_timer_op_begin(gpu, t_cancel, MTL_TIMER_OP_RENDER);
    REQUIRE(cancel_op.registered);
    if (cancel_op.mode != MTL_TIMER_SAMPLE_NONE) {
        unsigned start = cancel_op.start_index;
        mtl_timer_op_cancel(gpu, &cancel_op);
        struct mtl_timer_op retry =
            mtl_timer_op_begin(gpu, t_cancel, MTL_TIMER_OP_RENDER);
        REQUIRE(retry.registered);
        REQUIRE(retry.mode != MTL_TIMER_SAMPLE_NONE);
        REQUIRE(retry.start_index >= start + 2);
        mtl_timer_op_cancel(gpu, &retry);
    } else {
        mtl_timer_op_cancel(gpu, &cancel_op);
    }
    pl_timer_destroy(gpu, &t_cancel);
    // Commit untimed work to retire cancelled sample buffers.
    pl_pass_run(gpu, &rp_med);
    pl_gpu_flush(gpu);
    pl_gpu_finish(gpu);

    struct pl_pass_run_params rp;
    // Warm up timed sampling path to exclude setup/JIT costs.
    for (int w = 0; w < 2; w++) {
        pl_timer tw1 = pl_timer_create(gpu);
        pl_timer tw2 = pl_timer_create(gpu);
        pl_timer tw3 = pl_timer_create(gpu);
        REQUIRE(tw1 && tw2 && tw3);
        rp = rp_med;
        rp.timer = tw1;
        pl_pass_run(gpu, &rp);
        rp = rp_heavy;
        rp.timer = tw2;
        pl_pass_run(gpu, &rp);
        rp = rp_compute;
        rp.timer = tw3;
        pl_pass_run(gpu, &rp);
        pl_pass_run(gpu, &rp_ballast);
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_timer(gpu, tw1) > 0);
        REQUIRE(metal_wait_timer(gpu, tw2) > 0);
        REQUIRE(metal_wait_timer(gpu, tw3) > 0);
        pl_timer_destroy(gpu, &tw3);
        pl_timer_destroy(gpu, &tw2);
        pl_timer_destroy(gpu, &tw1);
    }

    // GPU timestamps are inherently noisy under external GPU contention.
    // Measure several trials with alternating issue order and keep the least
    // perturbed sample for each workload instead of a single noisy ordering
    // check.
    uint64_t med_samples[TRIALS];
    uint64_t heavy_samples[TRIALS];
    uint64_t compute_samples[TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        pl_timer t_med = pl_timer_create(gpu);
        pl_timer t_heavy = pl_timer_create(gpu);
        pl_timer t_compute = pl_timer_create(gpu);
        REQUIRE(t_med && t_heavy && t_compute);

        bool heavy_first = t & 1;
        struct pl_pass_run_params first = heavy_first ? rp_heavy : rp_med;
        struct pl_pass_run_params second = heavy_first ? rp_med : rp_heavy;
        first.timer = heavy_first ? t_heavy : t_med;
        second.timer = heavy_first ? t_med : t_heavy;
        pl_pass_run(gpu, &first);
        pl_pass_run(gpu, &second);
        rp = rp_compute;
        rp.timer = t_compute;
        pl_pass_run(gpu, &rp);
        // Untimed ballast keeps fallback interval larger than each sample.
        pl_pass_run(gpu, &rp_ballast);
        pl_gpu_flush(gpu);

        uint64_t s_med = metal_wait_timer(gpu, t_med);
        uint64_t s_heavy = metal_wait_timer(gpu, t_heavy);
        uint64_t s_compute = metal_wait_timer(gpu, t_compute);
        REQUIRE(s_med > 0 && s_heavy > 0 && s_compute > 0);
        REQUIRE(pl_timer_query(gpu, t_med) == 0);
        REQUIRE(pl_timer_query(gpu, t_heavy) == 0);
        REQUIRE(pl_timer_query(gpu, t_compute) == 0);
        if (!per_pass)
            REQUIRE(s_med == s_heavy && s_heavy == s_compute);
        med_samples[t] = s_med;
        heavy_samples[t] = s_heavy;
        compute_samples[t] = s_compute;
        pl_timer_destroy(gpu, &t_compute);
        pl_timer_destroy(gpu, &t_heavy);
        pl_timer_destroy(gpu, &t_med);
    }

    uint64_t ns_med = metal_min_u64(med_samples, TRIALS);
    uint64_t ns_heavy = metal_min_u64(heavy_samples, TRIALS);
    uint64_t ns_compute = metal_min_u64(compute_samples, TRIALS);
    printf("metal: per-pass timers (min of %d) "
           "med=%llu heavy=%llu compute=%llu ns\n", TRIALS,
           (unsigned long long) ns_med, (unsigned long long) ns_heavy,
           (unsigned long long) ns_compute);
    if (per_pass) {
        REQUIRE(ns_heavy > ns_med);
        if (compute_per_pass) {
            REQUIRE(ns_med > ns_compute);
            REQUIRE(ns_heavy > ns_compute);
        } else {
            // Whole-buffer fallback covers med + heavy + ballast.
            REQUIRE(ns_compute > ns_med + ns_heavy);
        }
    } else {
        REQUIRE(ns_med == ns_heavy && ns_heavy == ns_compute);
    }

    // Measure whole-buffer fallback for the same three ops.
    mtl_timer_force_fallback(gpu, true);
    uint64_t fb_samples[TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        pl_timer t_fb_med = pl_timer_create(gpu);
        pl_timer t_fb_heavy = pl_timer_create(gpu);
        pl_timer t_fb_compute = pl_timer_create(gpu);
        REQUIRE(t_fb_med && t_fb_heavy && t_fb_compute);

        rp = rp_med;
        rp.timer = t_fb_med;
        pl_pass_run(gpu, &rp);
        rp = rp_heavy;
        rp.timer = t_fb_heavy;
        pl_pass_run(gpu, &rp);
        rp = rp_compute;
        rp.timer = t_fb_compute;
        pl_pass_run(gpu, &rp);
        pl_pass_run(gpu, &rp_ballast);
        pl_gpu_flush(gpu);

        uint64_t s_fb = metal_wait_timer(gpu, t_fb_med);
        uint64_t s_fb_heavy = metal_wait_timer(gpu, t_fb_heavy);
        uint64_t s_fb_compute = metal_wait_timer(gpu, t_fb_compute);
        REQUIRE(s_fb > 0);
        REQUIRE(s_fb == s_fb_heavy && s_fb == s_fb_compute);
        fb_samples[t] = s_fb;
        pl_timer_destroy(gpu, &t_fb_compute);
        pl_timer_destroy(gpu, &t_fb_heavy);
        pl_timer_destroy(gpu, &t_fb_med);
    }

    uint64_t ns_fb = metal_min_u64(fb_samples, TRIALS);
    printf("metal: fallback whole-buffer (min of %d) = %llu / %llu / %llu ns\n",
           TRIALS, (unsigned long long) ns_fb, (unsigned long long) ns_fb,
           (unsigned long long) ns_fb);
    if (per_pass) {
        // Per-pass samples must nest strictly inside fallback interval.
        REQUIRE(ns_med < ns_fb);
        REQUIRE(ns_heavy < ns_fb);
        if (compute_per_pass) {
            REQUIRE(ns_compute < ns_fb);
            REQUIRE(ns_med + ns_heavy + ns_compute <= ns_fb);
        }
    }
    mtl_timer_force_fallback(gpu, false);

    // Destroy timer after flush while sibling timer remains alive.
    pl_timer doomed = pl_timer_create(gpu);
    pl_timer survivor = pl_timer_create(gpu);
    REQUIRE(doomed && survivor);
    rp = rp_med;
    rp.timer = doomed;
    pl_pass_run(gpu, &rp);
    rp = rp_heavy;
    rp.timer = survivor;
    pl_pass_run(gpu, &rp);
    pl_gpu_flush(gpu);
    pl_timer_destroy(gpu, &doomed);
    uint64_t ns_survivor = metal_wait_timer(gpu, survivor);
    printf("metal: in-flight destroy survivor = %llu ns\n",
           (unsigned long long) ns_survivor);
    REQUIRE(ns_survivor > 0);
    REQUIRE(pl_timer_query(gpu, survivor) == 0);
    pl_timer_destroy(gpu, &survivor);

    // >128 timed ops in one batch must span multiple segments.
    enum { TSIZE = 8, TIMER_BATCH = 130 };
    pl_tex tiny = pl_tex_create(gpu, pl_tex_params(
        .w = TSIZE, .h = TSIZE, .format = rgba8, .renderable = true,
        .host_readable = true,
    ));
    REQUIRE(tiny);
    pl_pass simple_pass = metal_simple_pass(gpu);
    REQUIRE(simple_pass);
    struct pl_pass_run_params rp_tiny = {
        .pass = simple_pass,
        .target = tiny,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, TSIZE, TSIZE },
        .scissors = { 0, 0, TSIZE, TSIZE },
    };
    pl_pass_run(gpu, &rp_tiny);
    pl_gpu_finish(gpu);

    pl_timer *timers = calloc(TIMER_BATCH, sizeof(*timers));
    REQUIRE(timers);
    for (int i = 0; i < TIMER_BATCH; i++) {
        timers[i] = pl_timer_create(gpu);
        REQUIRE(timers[i]);
        rp = rp_tiny;
        rp.timer = timers[i];
        pl_pass_run(gpu, &rp);
    }
    if (per_pass)
        REQUIRE(mp->num_timer_segments >= 2);
    pl_gpu_flush(gpu);
    pl_gpu_finish(gpu);
    for (int i = 0; i < TIMER_BATCH; i++) {
        REQUIRE(pl_timer_query(gpu, timers[i]) > 0);
        REQUIRE(pl_timer_query(gpu, timers[i]) == 0);
        pl_timer_destroy(gpu, &timers[i]);
    }
    free(timers);

    if (per_pass) {
        // Completed segments are pooled (bounded) for reuse.
        REQUIRE(mp->num_timer_pool_buffers >= 1);
        REQUIRE(mp->num_timer_pool_buffers <= MTL_TIMER_POOL_MAX);
        unsigned pooled = mp->num_timer_pool_buffers;
        pl_timer t_reuse = pl_timer_create(gpu);
        REQUIRE(t_reuse);
        rp = rp_tiny;
        rp.timer = t_reuse;
        pl_pass_run(gpu, &rp);
        REQUIRE(mp->num_timer_pool_buffers == pooled - 1);
        pl_gpu_finish(gpu);
        REQUIRE(metal_wait_timer(gpu, t_reuse) > 0);
        REQUIRE(mp->num_timer_pool_buffers == pooled);
        pl_timer_destroy(gpu, &t_reuse);
    }

    // With no sampling points, timers skip sampling and use fallback.
    bool saved_stage = mp->timer_stage_sampling;
    bool saved_draw = mp->timer_draw_sampling;
    bool saved_dispatch = mp->timer_dispatch_sampling;
    bool saved_blit = mp->timer_blit_sampling;
    bool saved_failed = mp->timer_sampling_failed;
    mp->timer_stage_sampling = false;
    mp->timer_draw_sampling = false;
    mp->timer_dispatch_sampling = false;
    mp->timer_blit_sampling = false;
    mtl_timer_force_fallback(gpu, false);
    REQUIRE(!mtl_timer_per_pass_supported(gpu));

    pl_timer t_skip = pl_timer_create(gpu);
    REQUIRE(t_skip);
    for (int kind = MTL_TIMER_OP_RENDER; kind <= MTL_TIMER_OP_BLIT; kind++) {
        struct mtl_timer_op skip_op = mtl_timer_op_begin(
            gpu, t_skip, (enum mtl_timer_op_kind) kind);
        REQUIRE(skip_op.registered);
        REQUIRE(skip_op.mode == MTL_TIMER_SAMPLE_NONE);
        mtl_timer_op_cancel(gpu, &skip_op);
    }
    pl_timer_destroy(gpu, &t_skip);

    pl_timer t_v1 = pl_timer_create(gpu);
    pl_timer t_v2 = pl_timer_create(gpu);
    REQUIRE(t_v1 && t_v2);
    rp = rp_tiny;
    rp.timer = t_v1;
    pl_pass_run(gpu, &rp);
    rp = rp_tiny;
    rp.timer = t_v2;
    pl_pass_run(gpu, &rp);
    REQUIRE(mp->num_timer_segments == 0); // skipped sampling cleanly
    pl_gpu_flush(gpu);
    uint64_t ns_v1 = metal_wait_timer(gpu, t_v1);
    uint64_t ns_v2 = metal_wait_timer(gpu, t_v2);
    REQUIRE(ns_v1 > 0 && ns_v1 == ns_v2);
    REQUIRE(pl_timer_query(gpu, t_v1) == 0);
    REQUIRE(pl_timer_query(gpu, t_v2) == 0);
    pl_timer_destroy(gpu, &t_v2);
    pl_timer_destroy(gpu, &t_v1);

    // Restore caps; override cannot clear permanent sampling failure.
    mp->timer_stage_sampling = saved_stage;
    mp->timer_draw_sampling = saved_draw;
    mp->timer_dispatch_sampling = saved_dispatch;
    mp->timer_blit_sampling = saved_blit;
    mp->timer_sampling_failed = true;
    mtl_timer_force_fallback(gpu, false);
    REQUIRE(!mtl_timer_per_pass_supported(gpu));
    mp->timer_sampling_failed = saved_failed;

    pl_pass_destroy(gpu, &simple_pass);
    pl_pass_destroy(gpu, &cpass);
    pl_pass_destroy(gpu, &busy_pass);
    pl_tex_destroy(gpu, &tiny);
    pl_tex_destroy(gpu, &ballast);
    pl_tex_destroy(gpu, &heavy);
    pl_tex_destroy(gpu, &medium);
    printf("metal: per-pass timer sampling/fallback/lifecycle ok\n");
}

static void metal_upload_timer_tests(pl_gpu gpu)
{
    enum {
        SW = 8, SH = 8, LW = 1536, LH = 1536, BW = 3072, BH = 3072,
        TRIALS = 7,
    };
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    pl_tex small = pl_tex_create(gpu, pl_tex_params(
        .w = SW, .h = SH, .format = rgba8,
        .sampleable = true, .blit_src = true, .host_writable = true,
    ));
    pl_tex large = pl_tex_create(gpu, pl_tex_params(
        .w = LW, .h = LH, .format = rgba8,
        .sampleable = true, .blit_src = true, .host_writable = true,
    ));
    pl_tex ballast = pl_tex_create(gpu, pl_tex_params(
        .w = BW, .h = BH, .format = rgba8,
        .sampleable = true, .blit_src = true, .host_writable = true,
    ));
    REQUIRE(small && large && ballast);
    size_t small_size = (size_t) SW * SH * 4;
    size_t large_size = (size_t) LW * LH * 4;
    size_t ballast_size = (size_t) BW * BH * 4;
    uint8_t *small_src = calloc(1, small_size);
    uint8_t *large_src = calloc(1, large_size);
    uint8_t *ballast_src = calloc(1, ballast_size);
    REQUIRE(small_src && large_src && ballast_src);

    // Warm up timed private-storage upload path.
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = small, .ptr = small_src,
    )));
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = large, .ptr = large_src,
    )));
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = ballast, .ptr = ballast_src,
    )));
    pl_gpu_finish(gpu);
    for (int w = 0; w < 2; w++) {
        pl_timer tw1 = pl_timer_create(gpu);
        pl_timer tw2 = pl_timer_create(gpu);
        REQUIRE(tw1 && tw2);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = small, .ptr = small_src, .timer = tw1,
        )));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = large, .ptr = large_src, .timer = tw2,
        )));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = ballast, .ptr = ballast_src,
        )));
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_timer(gpu, tw1) > 0);
        REQUIRE(metal_wait_timer(gpu, tw2) > 0);
        pl_timer_destroy(gpu, &tw2);
        pl_timer_destroy(gpu, &tw1);
    }

    bool per_pass = mtl_timer_per_pass_supported(gpu);
    // GPU timestamps are inherently noisy under external GPU contention.
    // Measure several trials with alternating issue order and keep the least
    // perturbed sample for each upload instead of a single noisy ordering
    // check.
    uint64_t small_samples[TRIALS];
    uint64_t large_samples[TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        pl_timer t_small = pl_timer_create(gpu);
        pl_timer t_large = pl_timer_create(gpu);
        REQUIRE(t_small && t_large);

        bool large_first = t & 1;
        if (large_first) {
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = large, .ptr = large_src, .timer = t_large,
            )));
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = small, .ptr = small_src, .timer = t_small,
            )));
        } else {
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = small, .ptr = small_src, .timer = t_small,
            )));
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = large, .ptr = large_src, .timer = t_large,
            )));
        }
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = ballast, .ptr = ballast_src,
        )));
        pl_gpu_flush(gpu);

        uint64_t s_small = metal_wait_timer(gpu, t_small);
        uint64_t s_large = metal_wait_timer(gpu, t_large);
        REQUIRE(s_small > 0 && s_large > 0);
        REQUIRE(pl_timer_query(gpu, t_small) == 0);
        REQUIRE(pl_timer_query(gpu, t_large) == 0);
        if (!per_pass)
            REQUIRE(s_large == s_small);
        small_samples[t] = s_small;
        large_samples[t] = s_large;
        pl_timer_destroy(gpu, &t_large);
        pl_timer_destroy(gpu, &t_small);
    }

    uint64_t ns_small = metal_min_u64(small_samples, TRIALS);
    uint64_t ns_large = metal_min_u64(large_samples, TRIALS);
    printf("metal: upload timers (min of %d) small=%llu slow=%llu ns\n",
           TRIALS, (unsigned long long) ns_small,
           (unsigned long long) ns_large);
    if (per_pass)
        REQUIRE(ns_large > ns_small);
    else
        REQUIRE(ns_large == ns_small);

    // Compare against whole-buffer fallback for the same uploads.
    mtl_timer_force_fallback(gpu, true);
    uint64_t fb_samples[TRIALS];
    for (int t = 0; t < TRIALS; t++) {
        pl_timer t_fb_small = pl_timer_create(gpu);
        pl_timer t_fb_large = pl_timer_create(gpu);
        REQUIRE(t_fb_small && t_fb_large);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = small, .ptr = small_src, .timer = t_fb_small,
        )));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = large, .ptr = large_src, .timer = t_fb_large,
        )));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = ballast, .ptr = ballast_src,
        )));
        pl_gpu_flush(gpu);

        uint64_t s_fb = metal_wait_timer(gpu, t_fb_small);
        uint64_t s_fb_large = metal_wait_timer(gpu, t_fb_large);
        REQUIRE(s_fb > 0 && s_fb == s_fb_large);
        fb_samples[t] = s_fb;
        pl_timer_destroy(gpu, &t_fb_large);
        pl_timer_destroy(gpu, &t_fb_small);
    }

    uint64_t ns_fb = metal_min_u64(fb_samples, TRIALS);
    printf("metal: upload fallback whole-buffer (min of %d) = %llu / %llu ns\n",
           TRIALS, (unsigned long long) ns_fb, (unsigned long long) ns_fb);
    if (per_pass) {
        REQUIRE(ns_small < ns_fb);
        REQUIRE(ns_large < ns_fb);
        REQUIRE(ns_small + ns_large <= ns_fb);
    }
    mtl_timer_force_fallback(gpu, false);
    free(ballast_src);
    free(large_src);
    free(small_src);
    pl_tex_destroy(gpu, &ballast);
    pl_tex_destroy(gpu, &large);
    pl_tex_destroy(gpu, &small);
    printf("metal: per-pass upload timers/fallback ok\n");
}

static void metal_upload_tests(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    enum { W = 8, H = 8 };

    // Host-writable-only texture uploads via blit to private storage.
    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .sampleable = true, .blit_src = true,
            .host_writable = true,
        ));
        REQUIRE(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>)
            ((struct pl_tex_metal *) PL_PRIV(tex))->tex;
        REQUIRE(mt.storageMode == MTLStorageModePrivate);

        enum { PITCH = W * 4 + 16 };
        uint8_t src[H * PITCH];
        uint8_t expect[W * H * 4];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                uint8_t *p = &src[y * PITCH + x * 4];
                p[0] = (uint8_t) (x * 17 + y * 3);
                p[1] = (uint8_t) (y * 29 + x);
                p[2] = (uint8_t) (x ^ (y * 11));
                p[3] = 255;
                memcpy(&expect[(y * W + x) * 4], p, 4);
            }
        }

        pl_timer timer = pl_timer_create(gpu);
        REQUIRE(timer);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src, .row_pitch = PITCH, .timer = timer,
        )));

        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(dst);
        pl_tex_blit(gpu, pl_tex_blit_params(.src = tex, .dst = dst));
        uint8_t out[W * H * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .ptr = out,
        )));
        REQUIRE_MEMEQ(expect, out, sizeof(out));
        REQUIRE(metal_wait_timer(gpu, timer) > 0);
        pl_timer_destroy(gpu, &timer);
        pl_tex_destroy(gpu, &dst);
        pl_tex_destroy(gpu, &tex);
        printf("metal: private-storage staged upload ok\n");
    }

    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .renderable = true, .blit_dst = true,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        pl_tex_clear(gpu, tex, (float[4]) { 0, 0, 0, 0 });

        enum { X0 = 2, Y0 = 3, RW = 4, RH = 4, PITCH = 32, OFF = 64 };
        uint8_t src[OFF + RH * PITCH];
        memset(src, 0, sizeof(src));
        for (int y = 0; y < RH; y++) {
            for (int x = 0; x < RW; x++) {
                uint8_t *p = &src[OFF + y * PITCH + x * 4];
                p[0] = (uint8_t) (50 + x * 10);
                p[1] = (uint8_t) (100 + y * 20);
                p[2] = 200;
                p[3] = 255;
            }
        }

        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(buf);
        pl_buf_write(gpu, buf, OFF, src + OFF, RH * PITCH);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .buf = buf, .buf_offset = OFF,
            .rc = { .x0 = X0, .y0 = Y0, .x1 = X0 + RW, .y1 = Y0 + RH },
            .row_pitch = PITCH, .depth_pitch = RH * PITCH,
        )));

        uint8_t out[W * H * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                uint8_t *p = &out[(y * W + x) * 4];
                if (x >= X0 && x < X0 + RW && y >= Y0 && y < Y0 + RH) {
                    uint8_t *e = &src[OFF + (y - Y0) * PITCH + (x - X0) * 4];
                    REQUIRE_MEMEQ(p, e, 4);
                } else {
                    REQUIRE(p[0] == 0 && p[1] == 0 && p[2] == 0 &&
                            p[3] == 0);
                }
            }
        }
        pl_buf_destroy(gpu, &buf);
        pl_tex_destroy(gpu, &tex);
        printf("metal: buffer-source subrect upload ok\n");
    }

    {
        enum { DW = 4, DH = 4, DD = 4, RP = 32, DP = 5 * RP };
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .h = DH, .d = DD, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        uint8_t src[DD * DP];
        memset(src, 0, sizeof(src));
        for (int z = 0; z < DD; z++) {
            for (int y = 0; y < DH; y++) {
                for (int x = 0; x < DW; x++) {
                    uint8_t *p = &src[z * DP + y * RP + x * 4];
                    p[0] = (uint8_t) (x * 40 + z);
                    p[1] = (uint8_t) (y * 30 + z * 5);
                    p[2] = (uint8_t) (x * 7 + y * 9 + z * 13);
                    p[3] = 255;
                }
            }
        }
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src, .row_pitch = RP, .depth_pitch = DP,
        )));
        uint8_t out[DW * DH * DD * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        for (int z = 0; z < DD; z++) {
            for (int y = 0; y < DH; y++) {
                for (int x = 0; x < DW; x++) {
                    uint8_t *p = &out[((z * DH + y) * DW + x) * 4];
                    uint8_t *e = &src[z * DP + y * RP + x * 4];
                    REQUIRE_MEMEQ(p, e, 4);
                }
            }
        }
        pl_tex_destroy(gpu, &tex);
        printf("metal: 3D padded-pitch upload ok\n");
    }
}

static void metal_upload_trim_tests(pl_gpu gpu)
{
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    pl_gpu_finish(gpu);
    // Start from a clean staging pool for exact reuse checks.
    mtl_stage_pool_destroy(p);
    struct mtl_upload_memory_stats base;
    mtl_upload_memory_stats(p, &base);
    REQUIRE(base.stage_bufs == 0 && base.stage_bytes == 0);

    // Normal uploads reuse retained staging slots.
    {
        enum { W = 64, H = 64, SIZE = W * H * 4 };
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        uint8_t src[SIZE], out[SIZE];
        for (int i = 0; i < SIZE; i++)
            src[i] = (uint8_t) (i * 5 + 1);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats first;
        mtl_upload_memory_stats(p, &first);
        REQUIRE(first.stage_bufs == 1);
        REQUIRE(first.stage_bytes > 0);
        REQUIRE(first.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);

        struct mtl_stage_buf *slot = NULL;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            if (p->stage_bufs[i].buf) {
                REQUIRE(!slot);
                slot = &p->stage_bufs[i];
            }
        }
        REQUIRE(slot);
        void *first_ptr = slot->buf;
        size_t first_cap = slot->capacity;

        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(src, out, sizeof(src));

        // Second generation reuses the same staging buffer and capacity.
        for (int i = 0; i < SIZE; i++)
            src[i] = (uint8_t) (255 - i * 3);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));
        struct mtl_stage_buf *active = NULL;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            struct mtl_stage_buf *sb = &p->stage_bufs[i];
            if (sb->buf && sb->last_gen == p->current_gen) {
                REQUIRE(!active);
                active = sb;
            }
        }
        REQUIRE(active);
        REQUIRE(active->buf == first_ptr);
        REQUIRE(active->capacity == first_cap);
        REQUIRE(active->used == PL_ALIGN2((size_t) SIZE, 256));

        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats second;
        mtl_upload_memory_stats(p, &second);
        REQUIRE(second.stage_bytes == first.stage_bytes);
        REQUIRE(second.stage_bufs == first.stage_bufs);
        REQUIRE(p->num_stage_bufs == 1);
        REQUIRE(p->stage_bufs[0].buf == first_ptr);
        REQUIRE(p->stage_bufs[0].capacity == first_cap);
        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(src, out, sizeof(src));
        pl_tex_destroy(gpu, &tex);
        printf("metal: staging reuse pointer/capacity ok\n");
    }

    // Idle oversized staging is released on finish.
    {
        enum { W = 256, H = 160, SIZE = (size_t) W * H * 4 };
        uint8_t *src = pl_alloc(NULL, SIZE);
        REQUIRE(src);
        for (size_t i = 0; i < SIZE; i++)
            src[i] = (uint8_t) (i * 7 + 3);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats before;
        mtl_upload_memory_stats(p, &before);
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));
        uint64_t gen = p->current_gen;
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_gen(p, gen, UINT64_MAX));
        struct mtl_upload_memory_stats after_wait;
        mtl_upload_memory_stats(p, &after_wait);
        REQUIRE(after_wait.stage_bufs <= MTL_STAGE_POOL_MAX);
        REQUIRE(after_wait.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
        bool oversized_retained = false;
        size_t oversized_cap = 0;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            if (p->stage_bufs[i].buf &&
                p->stage_bufs[i].capacity > MTL_STAGE_KEEP_SMALL)
            {
                oversized_retained = true;
                oversized_cap = p->stage_bufs[i].capacity;
            }
        }
        REQUIRE(oversized_retained);
        REQUIRE(after_wait.stage_bytes > before.stage_bytes);

        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats after_finish;
        mtl_upload_memory_stats(p, &after_finish);
        REQUIRE(after_finish.stage_bufs <= MTL_STAGE_POOL_MAX);
        REQUIRE(after_finish.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
        REQUIRE(after_finish.stage_bytes <= before.stage_bytes);
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            REQUIRE(!p->stage_bufs[i].buf ||
                    p->stage_bufs[i].capacity <= MTL_STAGE_KEEP_SMALL);
        }
        uint8_t *out = pl_alloc(NULL, SIZE);
        REQUIRE(out);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(src, out, SIZE);
        pl_free(out);
        pl_free(src);
        pl_tex_destroy(gpu, &tex);
        printf("metal: idle oversized staging release ok (cap=%zu)\n",
               oversized_cap);
    }

    // Small staging buffers are bounded for idle and active pools.
    {
        enum { W = 256, H = 128, SIZE = W * H * 4 };
        enum { UPLOADS = 40 };
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        uint8_t *src = pl_alloc(NULL, SIZE);
        uint8_t *out = pl_alloc(NULL, SIZE);
        REQUIRE(src && out);
        memset(src, 0x19, SIZE);

        // Idle finish enforces count and byte caps for small buffers.
        pl_gpu_finish(gpu);
        for (int i = 0; i < UPLOADS; i++) {
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = tex, .ptr = src,
            )));
        }
        struct mtl_upload_memory_stats burst;
        mtl_upload_memory_stats(p, &burst);
        REQUIRE(burst.stage_bufs > MTL_STAGE_POOL_MAX);
        REQUIRE(burst.stage_bytes > MTL_STAGE_RETAINED_BUDGET);
        REQUIRE(p->cap_stage_bufs >= burst.stage_bufs);

        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats idle_trimmed;
        mtl_upload_memory_stats(p, &idle_trimmed);
        REQUIRE(idle_trimmed.stage_bufs <= MTL_STAGE_POOL_MAX);
        REQUIRE(idle_trimmed.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
        REQUIRE(p->cap_stage_bufs <= MTL_STAGE_POOL_MAX);
        memset(out, 0, SIZE);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(src, out, SIZE);

        // Active trim enforces the same caps without pl_gpu_finish().
        memset(src, 0x73, SIZE);
        for (int i = 0; i < UPLOADS; i++) {
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = tex, .ptr = src,
            )));
        }
        struct mtl_upload_memory_stats burst2;
        mtl_upload_memory_stats(p, &burst2);
        REQUIRE(burst2.stage_bufs > MTL_STAGE_POOL_MAX);
        REQUIRE(burst2.stage_bytes > MTL_STAGE_RETAINED_BUDGET);
        uint64_t gen = p->current_gen;
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_gen(p, gen, UINT64_MAX));
        struct mtl_upload_memory_stats active_trimmed;
        mtl_upload_memory_stats(p, &active_trimmed);
        REQUIRE(active_trimmed.stage_bufs <= MTL_STAGE_POOL_MAX);
        REQUIRE(active_trimmed.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
        REQUIRE(p->cap_stage_bufs <= MTL_STAGE_POOL_MAX);
        memset(out, 0, SIZE);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(src, out, SIZE);

        pl_free(src);
        pl_free(out);
        pl_tex_destroy(gpu, &tex);
        printf("metal: %d small staging uploads bounded idle+active ok\n",
               UPLOADS);
    }

    // Oversized staging is trimmed after a large job.
    {
        enum { W = 4096, H = 4096, SIZE = (size_t) W * H * 4 };
        uint8_t *src = pl_alloc(NULL, SIZE);
        REQUIRE(src);
        memset(src, 0x5a, SIZE);
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < 4; x++) {
                for (int c = 0; c < 4; c++) {
                    src[((size_t) y * W + x) * 4 + c] =
                        (uint8_t) (y * 31 + x * 7 + c * 13);
                }
            }
        }
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .blit_src = true, .sampleable = true,
        ));
        REQUIRE(tex);
        id<MTLTexture> mt = (__bridge id<MTLTexture>)
            ((struct pl_tex_metal *) PL_PRIV(tex))->tex;
        REQUIRE(mt.storageMode == MTLStorageModePrivate);

        pl_gpu_finish(gpu);
        mtl_upload_memory_stats(p, &base);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));
        struct mtl_upload_memory_stats during;
        mtl_upload_memory_stats(p, &during);
        REQUIRE(during.stage_bytes >= SIZE);
        REQUIRE(during.stage_bytes > base.stage_bytes);
        REQUIRE(during.stage_bytes <=
                SIZE + MTL_STAGE_HEADROOM + MTL_STAGE_ALIGNMENT +
                base.stage_bytes);

        struct mtl_stage_buf *big_slot = NULL;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            struct mtl_stage_buf *sb = &p->stage_bufs[i];
            if (sb->buf && sb->last_gen == p->current_gen) {
                REQUIRE(!big_slot);
                big_slot = sb;
            }
        }
        REQUIRE(big_slot);
        void *big_ptr = big_slot->buf;
        size_t big_cap = big_slot->capacity;

        // Non-idle trim preserves the current generation while dropping
        // completed non-current slots over budget.
        mtl_upload_memory_trim(p, false);
        struct mtl_upload_memory_stats pending;
        mtl_upload_memory_stats(p, &pending);
        REQUIRE(pending.stage_bytes >= SIZE);
        REQUIRE(pending.stage_bytes <= during.stage_bytes);
        bool big_preserved = false;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            struct mtl_stage_buf *sb = &p->stage_bufs[i];
            if (sb->buf == big_ptr) {
                REQUIRE(sb->last_gen == p->current_gen);
                REQUIRE(sb->capacity == big_cap);
                big_preserved = true;
            }
        }
        REQUIRE(big_preserved);

        uint64_t upload_gen = p->current_gen;
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_gen(p, upload_gen, UINT64_MAX));
        // Automatic wait-time trim must bound the pool before explicit trim.
        struct mtl_upload_memory_stats trimmed;
        mtl_upload_memory_stats(p, &trimmed);
        REQUIRE(trimmed.stage_bytes < SIZE);
        REQUIRE(trimmed.stage_bufs <= MTL_STAGE_POOL_MAX);
        REQUIRE(trimmed.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
        REQUIRE(trimmed.stage_bytes <= base.stage_bytes);
        mtl_upload_memory_trim(p, false);
        struct mtl_upload_memory_stats trimmed_again;
        mtl_upload_memory_stats(p, &trimmed_again);
        REQUIRE(trimmed_again.stage_bytes == trimmed.stage_bytes);
        REQUIRE(trimmed_again.stage_bufs == trimmed.stage_bufs);

        pl_tex crop = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8,
            .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(crop);
        pl_tex_blit(gpu, pl_tex_blit_params(
            .src = tex, .dst = crop,
            .src_rc = { .x1 = 4, .y1 = 4, .z1 = 1 },
            .dst_rc = { .x1 = 4, .y1 = 4, .z1 = 1 },
        ));
        uint8_t out[4 * 4 * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = crop, .ptr = out,
        )));
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < 4; x++) {
                REQUIRE_MEMEQ(&out[(y * 4 + x) * 4],
                              &src[((size_t) y * W + x) * 4], 4);
            }
        }
        pl_tex_destroy(gpu, &crop);
        pl_tex_destroy(gpu, &tex);
        pl_free(src);
        printf("metal: large staging upload trimmed ok\n");
    }

    // Streaming rings retain small slots and trim excess.
    {
        pl_tex target = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8, .blit_dst = true,
        ));
        REQUIRE(target);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats before_stream;
        mtl_upload_memory_stats(p, &before_stream);

        uint8_t small[2048];
        memset(small, 0x24, sizeof(small));
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t off1 = 0, off2 = 0;
        void *b1 = mtl_stream_upload(gpu, &p->vbuf, small, sizeof(small), &off1);
        void *b2 = mtl_stream_upload(gpu, &p->vbuf, small, sizeof(small), &off2);
        REQUIRE(b1 && b2);
        REQUIRE(b1 == b2);
        REQUIRE(off1 == 0);
        REQUIRE(off2 == PL_ALIGN2(sizeof(small), 256));
        size_t small_slot_size = 0;
        bool found_small = false;
        for (size_t i = 0; i < p->vbuf.num_slots; i++) {
            if (p->vbuf.slots[i].buf == b1) {
                small_slot_size = p->vbuf.slots[i].size;
                found_small = true;
                break;
            }
        }
        REQUIRE(found_small);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats retained;
        mtl_upload_memory_stats(p, &retained);
        REQUIRE(p->vbuf.num_slots >= 1);
        REQUIRE(p->vbuf.num_slots <= MTL_STREAM_BASE_SLOTS);
        REQUIRE(p->vbuf.cap_slots <= MTL_STREAM_BASE_SLOTS);
        REQUIRE(retained.stream_bytes <=
                2 * (size_t) MTL_STREAM_BASE_SLOTS * MTL_STREAM_KEEP_SMALL);

        // Next small generation must reuse the exact retained slot/capacity.
        unsigned b1_slot = 0;
        bool found_b1 = false;
        for (size_t i = 0; i < p->vbuf.num_slots; i++) {
            if (p->vbuf.slots[i].buf == b1) {
                b1_slot = (unsigned) i;
                found_b1 = true;
                break;
            }
        }
        REQUIRE(found_b1);
        p->vbuf.next = b1_slot;
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t off3 = 0;
        void *b3 = mtl_stream_upload(gpu, &p->vbuf, small, sizeof(small), &off3);
        REQUIRE(b3 == b1);
        REQUIRE(off3 == 0);
        bool reused_small = false;
        for (size_t i = 0; i < p->vbuf.num_slots; i++) {
            if (p->vbuf.slots[i].buf == b1) {
                REQUIRE(p->vbuf.slots[i].size == small_slot_size);
                reused_small = true;
                break;
            }
        }
        REQUIRE(reused_small);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats retained2;
        mtl_upload_memory_stats(p, &retained2);
        REQUIRE(retained2.stream_bytes == retained.stream_bytes);

        // Non-idle trim preserves an over-budget uncommitted ring.
        enum { PENDING_CHUNKS = 17, PENDING_CHUNK = 1024 * 1024 };
        uint8_t *pchunk = pl_alloc(NULL, PENDING_CHUNK);
        REQUIRE(pchunk);
        memset(pchunk, 0x42, PENDING_CHUNK);
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        for (int i = 0; i < PENDING_CHUNKS; i++) {
            size_t off = 0;
            REQUIRE(mtl_stream_upload(gpu, &p->ibuf, pchunk, PENDING_CHUNK,
                                      &off));
        }
        struct mtl_upload_memory_stats grown;
        mtl_upload_memory_stats(p, &grown);
        REQUIRE(p->ibuf.num_slots > MTL_STREAM_BASE_SLOTS);
        REQUIRE(grown.stream_bytes > MTL_STREAM_POOL_BUDGET);
        REQUIRE(grown.stream_slots > MTL_STREAM_BASE_SLOTS);

        mtl_upload_memory_trim(p, false);
        struct mtl_upload_memory_stats grown_pending;
        mtl_upload_memory_stats(p, &grown_pending);
        REQUIRE(grown_pending.stream_bytes == grown.stream_bytes);
        REQUIRE(grown_pending.stream_slots == grown.stream_slots);
        REQUIRE(p->ibuf.num_slots >= PENDING_CHUNKS);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats shrunk;
        mtl_upload_memory_stats(p, &shrunk);
        REQUIRE(p->ibuf.num_slots <= MTL_STREAM_BASE_SLOTS);
        REQUIRE(p->ibuf.cap_slots <= MTL_STREAM_BASE_SLOTS);
        REQUIRE(shrunk.stream_slots < grown.stream_slots);
        REQUIRE(shrunk.stream_bytes <=
                2 * (size_t) MTL_STREAM_BASE_SLOTS * MTL_STREAM_KEEP_SMALL);
        pl_free(pchunk);

        // A large single streaming buffer is released after completion.
        enum { BIG = 512 * 1024 };
        uint8_t *large = pl_alloc(NULL, BIG);
        REQUIRE(large);
        memset(large, 0x33, BIG);
        mtl_upload_memory_stats(p, &before_stream);
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t big_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->vbuf, large, BIG, &big_off));
        struct mtl_upload_memory_stats during_big;
        mtl_upload_memory_stats(p, &during_big);
        REQUIRE(during_big.stream_bytes >= BIG);
        mtl_upload_memory_trim(p, false);
        struct mtl_upload_memory_stats big_pending;
        mtl_upload_memory_stats(p, &big_pending);
        REQUIRE(big_pending.stream_bytes == during_big.stream_bytes);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats after_big;
        mtl_upload_memory_stats(p, &after_big);
        REQUIRE(after_big.stream_bytes < during_big.stream_bytes);
        REQUIRE(after_big.stream_bytes <= before_stream.stream_bytes);
        REQUIRE(after_big.stream_bytes <=
                2 * (size_t) MTL_STREAM_BASE_SLOTS * MTL_STREAM_KEEP_SMALL);

        // Streaming data above budget is trimmed on generation completion.
        enum { STREAM_HUGE = MTL_STREAM_POOL_BUDGET + (512 * 1024) };
        uint8_t *huge = pl_alloc(NULL, STREAM_HUGE);
        REQUIRE(huge);
        memset(huge, 0x77, STREAM_HUGE);
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        uint64_t huge_gen = p->current_gen;
        size_t huge_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->vbuf, huge, STREAM_HUGE,
                                  &huge_off));
        struct mtl_upload_memory_stats during_huge;
        mtl_upload_memory_stats(p, &during_huge);
        REQUIRE(during_huge.stream_bytes >= STREAM_HUGE);
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_gen(p, huge_gen, UINT64_MAX));
        struct mtl_upload_memory_stats after_huge;
        mtl_upload_memory_stats(p, &after_huge);
        REQUIRE(after_huge.stream_bytes <= MTL_STREAM_POOL_BUDGET);
        pl_gpu_finish(gpu);
        pl_free(huge);

        // Two live generations above budget: gen A owns two slots, gen B
        // grows one; active trim keeps current/under-budget slots.
        enum { GEN_A_CHUNK = 8 * 1024 * 1024,
               GEN_B_CHUNK = 9 * 1024 * 1024 };
        uint8_t *gen_data = pl_alloc(NULL, GEN_B_CHUNK);
        REQUIRE(gen_data);
        memset(gen_data, 0x55, GEN_B_CHUNK);
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t gen_a_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->ibuf, gen_data, GEN_A_CHUNK,
                                  &gen_a_off));
        REQUIRE(mtl_stream_upload(gpu, &p->ibuf, gen_data, GEN_A_CHUNK,
                                  &gen_a_off));
        pl_gpu_flush(gpu);
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t gen_b_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->ibuf, gen_data, GEN_B_CHUNK,
                                  &gen_b_off));
        struct mtl_upload_memory_stats gen_mid;
        mtl_upload_memory_stats(p, &gen_mid);
        REQUIRE(gen_mid.stream_bytes > MTL_STREAM_POOL_BUDGET);
        mtl_upload_memory_trim(p, false);
        struct mtl_upload_memory_stats gen_after;
        mtl_upload_memory_stats(p, &gen_after);
        REQUIRE(gen_after.stream_bytes == gen_mid.stream_bytes);
        REQUIRE(gen_after.stream_slots == gen_mid.stream_slots);
        pl_gpu_finish(gpu);
        struct mtl_upload_memory_stats gen_final;
        mtl_upload_memory_stats(p, &gen_final);
        REQUIRE(p->ibuf.num_slots <= MTL_STREAM_BASE_SLOTS);
        REQUIRE(gen_final.stream_bytes <=
                2 * (size_t) MTL_STREAM_BASE_SLOTS * MTL_STREAM_KEEP_SMALL);
        pl_free(gen_data);

        // Render pass works after the streaming ring trims to baseline.
        pl_gpu_finish(gpu);
        enum { DW = 8, DH = 8 };
        pl_tex draw_target = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .h = DH, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(draw_target);
        pl_pass draw_pass = metal_simple_pass(gpu);
        REQUIRE(draw_pass);
        static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = draw_pass,
            .target = draw_target,
            .vertex_count = 3,
            .vertex_data = verts,
            .viewport = { 0, 0, DW, DH },
            .scissors = { 0, 0, DW, DH },
        ));
        uint8_t draw_out[DW * DH * 4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = draw_target, .ptr = draw_out,
        )));
        for (int i = 0; i < DW * DH; i++) {
            const uint8_t *px = &draw_out[i * 4];
            REQUIRE(abs((int) px[0] - 64) <= 2);
            REQUIRE(abs((int) px[1] - 128) <= 2);
            REQUIRE(abs((int) px[2] - 191) <= 2);
            REQUIRE(px[3] == 255);
        }
        // Indexed draw consumes the trimmed index ring.
        pl_tex_clear(gpu, draw_target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        static const uint16_t indices[3] = { 0, 1, 2 };
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = draw_pass,
            .target = draw_target,
            .vertex_count = 3,
            .vertex_data = verts,
            .index_data = indices,
            .index_fmt = PL_INDEX_UINT16,
            .viewport = { 0, 0, DW, DH },
            .scissors = { 0, 0, DW, DH },
        ));
        memset(draw_out, 0, sizeof(draw_out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = draw_target, .ptr = draw_out,
        )));
        for (int i = 0; i < DW * DH; i++) {
            const uint8_t *px = &draw_out[i * 4];
            REQUIRE(abs((int) px[0] - 64) <= 2);
            REQUIRE(abs((int) px[1] - 128) <= 2);
            REQUIRE(abs((int) px[2] - 191) <= 2);
            REQUIRE(px[3] == 255);
        }
        pl_pass_destroy(gpu, &draw_pass);
        pl_tex_destroy(gpu, &draw_target);

        pl_free(large);
        pl_tex_destroy(gpu, &target);
        printf("metal: streaming ring trim + pending safety + draw ok\n");
    }

    pl_gpu_finish(gpu);
    struct mtl_upload_memory_stats final;
    mtl_upload_memory_stats(p, &final);
    REQUIRE(final.stage_bufs <= MTL_STAGE_POOL_MAX);
    REQUIRE(final.stage_bytes <= MTL_STAGE_RETAINED_BUDGET);
    REQUIRE(final.stream_bytes <=
            2 * (size_t) MTL_STREAM_BASE_SLOTS * MTL_STREAM_KEEP_SMALL);
    printf("metal: upload memory trim tests ok\n");
}

static void metal_upload_trim_completion_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for completion trim test - skipping\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    REQUIRE(ev);
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    // Trim releases completed over-budget staging, retaining current.
    {
        enum { OLD_W = 512, OLD_H = 512,
               NEW_W = 1024, NEW_H = 512 };
        size_t old_size = (size_t) OLD_W * OLD_H * 4;
        size_t new_size = (size_t) NEW_W * NEW_H * 4;
        uint8_t *old_src = pl_alloc(NULL, old_size);
        uint8_t *new_src = pl_alloc(NULL, new_size);
        REQUIRE(old_src && new_src);
        memset(old_src, 0x31, old_size);
        memset(new_src, 0x72, new_size);

        pl_tex old_tex = pl_tex_create(gpu, pl_tex_params(
            .w = OLD_W, .h = OLD_H, .format = rgba8,
            .host_writable = true,
        ));
        pl_tex new_tex = pl_tex_create(gpu, pl_tex_params(
            .w = NEW_W, .h = NEW_H, .format = rgba8,
            .host_writable = true,
        ));
        REQUIRE(old_tex && new_tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = old_tex, .ptr = old_src,
        )));
        REQUIRE(p->stage_live_count == 1);
        REQUIRE(p->stage_live_bytes > MTL_STAGE_RETAINED_BUDGET);
        void *old_ptr = p->stage_bufs[0].buf;
        uint64_t old_gen = p->current_gen;
        REQUIRE(metal_advance_cmd_buffer(p, false));
        REQUIRE(p->current_gen == old_gen + 1);
        REQUIRE([ev waitUntilSignaledValue:old_gen timeoutMS:5000]);
        REQUIRE(p->stage_noncurrent_count == p->stage_live_count);

        // Temporarily mark old slot current so both slots coexist.
        p->stage_bufs[0].last_gen = p->current_gen;
        p->stage_noncurrent_count = 0;
        p->stage_noop_valid = false;
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = new_tex, .ptr = new_src,
        )));
        REQUIRE(p->stage_live_count == 2);
        struct mtl_stage_buf *old_slot = NULL, *cur_slot = NULL;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            struct mtl_stage_buf *sb = &p->stage_bufs[i];
            if (!sb->buf)
                continue;
            if (sb->buf == old_ptr)
                old_slot = sb;
            else
                cur_slot = sb;
        }
        REQUIRE(old_slot && cur_slot);
        REQUIRE(cur_slot->last_gen == p->current_gen);
        void *cur_ptr = cur_slot->buf;
        size_t cur_cap = cur_slot->capacity;
        // Restore old slot as non-current; over-budget old and current coexist.
        old_slot->last_gen = old_gen;
        size_t noncur = 0;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            if (p->stage_bufs[i].buf &&
                p->stage_bufs[i].last_gen != p->current_gen)
                noncur++;
        }
        p->stage_noncurrent_count = noncur;
        REQUIRE(noncur == 1);
        p->stage_noop_valid = false;

        mtl_upload_memory_trim(p, false);
        bool found_old = false, found_cur = false;
        for (size_t i = 0; i < p->num_stage_bufs; i++) {
            struct mtl_stage_buf *sb = &p->stage_bufs[i];
            if (!sb->buf)
                continue;
            if (sb->buf == old_ptr)
                found_old = true;
            if (sb->buf == cur_ptr) {
                found_cur = true;
                REQUIRE(sb->last_gen == p->current_gen);
                REQUIRE(sb->capacity == cur_cap);
            }
        }
        REQUIRE(!found_old);
        REQUIRE(found_cur);
        struct mtl_upload_memory_stats out;
        mtl_upload_memory_stats(p, &out);
        REQUIRE(out.stage_bufs == 1);
        REQUIRE(out.stage_bytes == cur_cap);
        REQUIRE(p->stage_noncurrent_count == 0);

        pl_gpu_finish(gpu);
        mtl_upload_memory_stats(p, &out);
        REQUIRE(out.stage_bufs == 0);
        REQUIRE(out.stage_bytes == 0);
        pl_tex_destroy(gpu, &old_tex);
        pl_tex_destroy(gpu, &new_tex);
        pl_free(old_src);
        pl_free(new_src);
    }

    // Stream ring trim drops completed over-budget slot, keeps current.
    {
        pl_tex target = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8, .blit_dst = true,
        ));
        REQUIRE(target);
        enum { CUR_SIZE = 1024 * 1024 };
        size_t old_size = MTL_STREAM_POOL_BUDGET + CUR_SIZE;
        uint8_t *old_src = pl_alloc(NULL, old_size);
        uint8_t *cur_src = pl_alloc(NULL, CUR_SIZE);
        REQUIRE(old_src && cur_src);
        memset(old_src, 0x44, old_size);
        memset(cur_src, 0x66, CUR_SIZE);

        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        size_t old_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->ibuf, old_src, old_size,
                                  &old_off));
        REQUIRE(p->ibuf.live_slots == 1);
        REQUIRE(p->ibuf.live_bytes >= old_size);
        void *old_ptr = p->ibuf.slots[0].buf;
        uint64_t old_gen = p->current_gen;
        REQUIRE(metal_advance_cmd_buffer(p, false));
        REQUIRE(p->current_gen == old_gen + 1);
        REQUIRE([ev waitUntilSignaledValue:old_gen timeoutMS:5000]);

        struct mtl_stream_slot *old_slot = NULL;
        for (size_t i = 0; i < p->ibuf.num_slots; i++) {
            if (p->ibuf.slots[i].buf == old_ptr)
                old_slot = &p->ibuf.slots[i];
        }
        REQUIRE(old_slot);
        // Mark old slot current so upload allocates a second slot.
        old_slot->last_gen = p->current_gen;
        size_t cur_off = 0;
        REQUIRE(mtl_stream_upload(gpu, &p->ibuf, cur_src, CUR_SIZE,
                                  &cur_off));
        REQUIRE(p->ibuf.live_slots == 2);
        REQUIRE(p->ibuf.live_bytes > MTL_STREAM_POOL_BUDGET);
        struct mtl_stream_slot *cur_slot = NULL;
        for (size_t i = 0; i < p->ibuf.num_slots; i++) {
            struct mtl_stream_slot *slot = &p->ibuf.slots[i];
            if (slot->buf && slot->buf != old_ptr)
                cur_slot = slot;
        }
        REQUIRE(cur_slot);
        void *cur_ptr = cur_slot->buf;
        size_t cur_size = cur_slot->size;
        old_slot->last_gen = old_gen;
        // Encode work so finish advances past current slot's generation.
        pl_tex_clear(gpu, target, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });

        mtl_upload_memory_trim(p, false);
        bool found_old = false, found_cur = false;
        for (size_t i = 0; i < p->ibuf.num_slots; i++) {
            struct mtl_stream_slot *slot = &p->ibuf.slots[i];
            if (!slot->buf)
                continue;
            if (slot->buf == old_ptr)
                found_old = true;
            if (slot->buf == cur_ptr) {
                found_cur = true;
                REQUIRE(slot->last_gen == p->current_gen);
                REQUIRE(slot->size == cur_size);
            }
        }
        REQUIRE(!found_old);
        REQUIRE(found_cur);
        REQUIRE(p->ibuf.live_slots == 1);
        REQUIRE(p->ibuf.live_bytes == cur_size);

        pl_gpu_finish(gpu);
        REQUIRE(p->ibuf.live_slots == 0);
        REQUIRE(p->ibuf.live_bytes == 0);
        pl_tex_destroy(gpu, &target);
        pl_free(old_src);
        pl_free(cur_src);
    }

    pl_metal_destroy(&m);
    printf("metal: completed over-budget vs live current trim ok\n");
}

struct metal_cb_ctx {
    int count;
};

static void metal_cb_increment(void *priv)
{
    struct metal_cb_ctx *ctx = priv;
    ctx->count++;
}

static void metal_callback_tests(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    enum { W = 8, H = 8 };

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .host_writable = true, .host_readable = true,
    ));
    REQUIRE(tex);

    uint8_t src[W * H * 4];
    for (int i = 0; i < (int) sizeof(src); i++)
        src[i] = (uint8_t) (i * 13 + 7);

    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true, .host_readable = true,
    ));
    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, src, sizeof(src));

    struct metal_cb_ctx ctx = { 0 };
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_cb_increment, .priv = &ctx,
    )));
    REQUIRE(ctx.count == 0); // buffer-source callbacks are deferred

    // Destroy source buffer while upload is pending; Metal must retain it.
    pl_buf_destroy(gpu, &buf);
    pl_gpu_flush(gpu);
    REQUIRE(ctx.count == 0);

    uint8_t out[W * H * 4] = { 0 };
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out,
    )));
    REQUIRE_MEMEQ(src, out, sizeof(out));
    REQUIRE(ctx.count == 1);

    // Further GPU entry points must not double-invoke the callback.
    pl_gpu_flush(gpu);
    pl_gpu_finish(gpu);
    REQUIRE(ctx.count == 1);

    buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true, .host_readable = true,
    ));
    REQUIRE(buf);
    for (int i = 0; i < (int) sizeof(src); i++)
        src[i] = (uint8_t) (255 - i);
    pl_buf_write(gpu, buf, 0, src, sizeof(src));
    struct metal_cb_ctx ctx2 = { 0 };
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_cb_increment, .priv = &ctx2,
    )));
    REQUIRE(ctx2.count == 0);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out,
    )));
    REQUIRE_MEMEQ(src, out, sizeof(out));
    REQUIRE(ctx2.count == 1);
    pl_buf_destroy(gpu, &buf);

    // Rapid create/upload/destroy stresses retention and callback lifetimes.
    struct metal_cb_ctx many = { 0 };
    enum { ITERS = 16 };
    for (int i = 0; i < ITERS; i++) {
        pl_tex t = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true,
        ));
        REQUIRE(t);
        pl_buf b = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true,
        ));
        REQUIRE(b);
        pl_buf_write(gpu, b, 0, src, sizeof(src));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = t, .buf = b,
            .callback = metal_cb_increment, .priv = &many,
        )));
        if (i & 1)
            pl_gpu_flush(gpu);
        pl_tex_destroy(gpu, &t);
        pl_buf_destroy(gpu, &b);
    }
    pl_gpu_finish(gpu);
    REQUIRE(many.count == ITERS);
    REQUIRE(ctx.count == 1 && ctx2.count == 1);

    pl_tex_destroy(gpu, &tex);
    printf("metal: deferred buffer-source callbacks + destroy retention ok\n");
}

static void metal_nonblocking_wait_tests(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    enum { W = 4, H = 4, SIZE = W * H * 4 };
    uint8_t old[SIZE], fresh[SIZE], out[SIZE];
    for (int i = 0; i < SIZE; i++) {
        old[i] = (uint8_t) (i * 3 + 1);
        fresh[i] = (uint8_t) (255 - i * 5);
    }

    // Writing a busy buffer queues behind pending work: the upload sees
    // old bytes while the buffer later reads back new bytes.
    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true,
        ));
        REQUIRE(buf);
        pl_buf_write(gpu, buf, 0, old, sizeof(old));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .buf = buf,
        )));

        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_write(gpu, buf, 0, fresh, sizeof(fresh));
        REQUIRE(metal_cpu_waits(gpu) == waits);

        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(old, out, sizeof(out));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, buf, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(fresh, out, sizeof(out));

        pl_buf_destroy(gpu, &buf);
        pl_tex_destroy(gpu, &tex);
        printf("metal: non-blocking buffer write ordering ok\n");
    }

    // Odd-sized busy writes fall back to a blocking direct copy
    // (Metal blits require 4-byte-multiple sizes).
    {
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true,
        ));
        pl_buf other = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_readable = true,
        ));
        REQUIRE(buf && other);
        pl_buf_write(gpu, buf, 0, old, sizeof(old));

        uint8_t expect[SIZE];
        memcpy(expect, old, sizeof(expect));
        pl_buf_copy(gpu, other, 0, buf, 0, SIZE); // keep buf busy

        uint64_t waits = metal_cpu_waits(gpu);
        uint8_t b1 = 0xAB;
        pl_buf_write(gpu, buf, 4, &b1, 1);
        expect[4] = b1;
        REQUIRE(metal_cpu_waits(gpu) > waits);

        uint8_t b3[3] = { 0x11, 0x22, 0x33 };
        pl_buf_write(gpu, buf, 12, b3, 3);
        memcpy(expect + 12, b3, 3);

        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, buf, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(expect, out, sizeof(out));
        pl_buf_destroy(gpu, &other);
        pl_buf_destroy(gpu, &buf);
        printf("metal: busy odd-size buffer writes ok\n");
    }

    // Busy host-mapped writes block and update buf->data in place.
    {
        pl_buf mapped = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_mapped = true, .host_writable = true,
        ));
        pl_buf other = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_readable = true,
        ));
        REQUIRE(mapped && other && mapped->data);
        pl_buf_write(gpu, mapped, 0, old, sizeof(old));
        REQUIRE_MEMEQ(mapped->data, old, sizeof(old));

        pl_buf_copy(gpu, other, 0, mapped, 0, SIZE); // keep mapped busy
        static const uint8_t patch[4] = { 0xDE, 0xAD, 0xBE, 0xEF };
        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_write(gpu, mapped, 8, patch, sizeof(patch));
        REQUIRE(metal_cpu_waits(gpu) > waits);
        REQUIRE_MEMEQ(mapped->data + 8, patch, sizeof(patch));
        REQUIRE_MEMEQ(mapped->data, old, 8);
        REQUIRE(!pl_buf_poll(gpu, mapped, 0));

        pl_buf_destroy(gpu, &other);
        pl_buf_destroy(gpu, &mapped);
        printf("metal: host-mapped busy write immediate + blocking ok\n");
    }

    // Unaligned buffer copies fall back via shared memory.
    {
        pl_buf src = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true,
        ));
        pl_buf dst = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true,
        ));
        REQUIRE(src && dst);
        pl_buf_write(gpu, src, 0, old, sizeof(old));
        memset(out, 0, sizeof(out));
        pl_buf_write(gpu, dst, 0, out, sizeof(out));

        pl_buf_copy(gpu, dst, 4, src, 4, 7); // unaligned size
        pl_buf_copy(gpu, dst, 20, src, 21, 4); // unaligned offsets
        uint8_t expect[SIZE];
        memset(expect, 0, sizeof(expect));
        memcpy(expect + 4, old + 4, 7);
        memcpy(expect + 20, old + 21, 4);

        REQUIRE(pl_buf_read(gpu, dst, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(expect, out, sizeof(out));
        pl_buf_destroy(gpu, &dst);
        pl_buf_destroy(gpu, &src);
        printf("metal: unaligned buffer copies ok\n");
    }

    // Unaligned copy with both buffers busy in current generation.
    {
        enum { BS = 64 };
        pl_buf src = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true, .host_readable = true,
        ));
        pl_buf dst = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true, .host_readable = true,
        ));
        pl_buf pa = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true,
        ));
        pl_buf pb = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true,
        ));
        REQUIRE(src && dst && pa && pb);
        uint8_t a[BS], b[BS];
        for (int i = 0; i < BS; i++) {
            a[i] = (uint8_t) (i * 3 + 7);
            b[i] = (uint8_t) (0xF0 - i);
        }
        pl_buf_write(gpu, pa, 0, a, sizeof(a));
        pl_buf_write(gpu, pb, 0, b, sizeof(b));
        pl_buf_copy(gpu, src, 0, pa, 0, BS); // pending write to src
        pl_buf_copy(gpu, dst, 0, pb, 0, BS); // pending write to dst

        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_copy(gpu, dst, 4, src, 8, 7);
        REQUIRE(metal_cpu_waits(gpu) > waits);

        uint8_t expect[BS];
        memcpy(expect, b, sizeof(expect));
        memcpy(expect + 4, a + 8, 7);
        uint8_t got[BS];
        REQUIRE(pl_buf_read(gpu, dst, 0, got, sizeof(got)));
        REQUIRE_MEMEQ(expect, got, sizeof(got));
        pl_buf_destroy(gpu, &pb);
        pl_buf_destroy(gpu, &pa);
        pl_buf_destroy(gpu, &dst);
        pl_buf_destroy(gpu, &src);
        printf("metal: unaligned copy with busy current-gen buffers ok\n");
    }

    // Same copy with both buffers busy in a prior in-flight generation.
    {
        enum { BS = 16 * 1024 * 1024 };
        pl_buf src = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true,
        ));
        pl_buf dst = pl_buf_create(gpu, pl_buf_params(
            .size = BS, .host_writable = true, .host_readable = true,
        ));
        REQUIRE(src && dst);
        uint8_t *a = malloc(BS);
        REQUIRE(a);
        for (int i = 0; i < BS; i++)
            a[i] = (uint8_t) (i * 7 + 3);
        pl_buf_write(gpu, src, 0, a, BS);

        bool pending = false;
        for (int attempt = 0; attempt < 4 && !pending; attempt++) {
            for (int i = 0; i < 3; i++)
                pl_buf_copy(gpu, dst, 0, src, 0, BS);
            pl_gpu_flush(gpu);
            pending = pl_buf_poll(gpu, dst, 0);
        }
        REQUIRE(pending);

        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_copy(gpu, dst, 4, src, 8, 7);
        REQUIRE(metal_cpu_waits(gpu) > waits);

        uint8_t expect[32], got[32];
        for (int i = 0; i < 32; i++)
            expect[i] = (i >= 4 && i < 11) ? a[(i - 4) + 8] : a[i];
        REQUIRE(pl_buf_read(gpu, dst, 0, got, sizeof(got)));
        REQUIRE_MEMEQ(expect, got, sizeof(got));

        free(a);
        pl_buf_destroy(gpu, &dst);
        pl_buf_destroy(gpu, &src);
        printf("metal: unaligned copy with busy prior-gen buffers ok\n");
    }

    // CPU-side copy/clear/blit/upload and async downloads do not block.
    {
        pl_tex src = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .blit_src = true,
        ));
        pl_tex dst = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        REQUIRE(src && dst);
        pl_buf b1 = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true,
        ));
        pl_buf b2 = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_readable = true,
        ));
        pl_buf down = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_readable = true,
        ));
        REQUIRE(b1 && b2 && down);
        pl_buf_write(gpu, b1, 0, fresh, sizeof(fresh));

        uint64_t waits = metal_cpu_waits(gpu);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = src, .ptr = fresh,
        )));
        pl_buf_copy(gpu, b2, 0, b1, 0, SIZE);
        pl_tex_clear(gpu, dst, (float[4]) { 0.0f, 0.0f, 0.0f, 0.0f });
        pl_tex_blit(gpu, pl_tex_blit_params(.src = src, .dst = dst));

        struct metal_cb_ctx cb = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = dst, .buf = down,
            .callback = metal_cb_increment, .priv = &cb,
        )));
        REQUIRE(metal_cpu_waits(gpu) == waits);
        REQUIRE(cb.count == 0);

        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, b2, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(fresh, out, sizeof(out));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, down, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(fresh, out, sizeof(out));
        pl_gpu_finish(gpu);
        REQUIRE(cb.count == 1);

        pl_buf_destroy(gpu, &down);
        pl_buf_destroy(gpu, &b2);
        pl_buf_destroy(gpu, &b1);
        pl_tex_destroy(gpu, &dst);
        pl_tex_destroy(gpu, &src);
        printf("metal: non-blocking copy/clear/blit/upload + "
               "async download ok\n");
    }

    // Cross-generation write: after flush, a second write queues behind
    // the in-flight command buffer without blocking.
    {
        enum { BW = 2048, BH = 2048, BSIZE = BW * BH * 4 };
        uint8_t *big = malloc(BSIZE);
        REQUIRE(big);
        memset(big, 0x11, BSIZE);

        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = BW, .h = BH, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = BSIZE, .host_writable = true, .host_readable = true,
            .uniform = false, .storable = false,
        ));
        REQUIRE(tex && buf);
        pl_buf_write(gpu, buf, 0, big, BSIZE);
        free(big);

        bool pending = false;
        for (int attempt = 0; attempt < 4 && !pending; attempt++) {
            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = tex, .buf = buf,
            )));
            pl_gpu_flush(gpu);
            pending = pl_buf_poll(gpu, buf, 0);
        }
        REQUIRE(pending);

        static const uint8_t patch[4] = { 0x22, 0x22, 0x22, 0x22 };
        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_write(gpu, buf, 0, patch, sizeof(patch));
        REQUIRE(metal_cpu_waits(gpu) == waits);

        uint8_t px[4] = { 0 };
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = px,
            .rc = { .x0 = 0, .y0 = 0, .x1 = 1, .y1 = 1 },
        )));
        REQUIRE(px[0] == 0x11 && px[1] == 0x11 &&
                px[2] == 0x11 && px[3] == 0x11);

        uint8_t got[4] = { 0 };
        REQUIRE(pl_buf_read(gpu, buf, 0, got, sizeof(got)));
        REQUIRE_MEMEQ(patch, got, sizeof(got));

        pl_buf_destroy(gpu, &buf);
        pl_tex_destroy(gpu, &tex);
        printf("metal: cross-generation in-flight buffer write ok\n");
    }

    // Async pointer downloads keep timers alive.
    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = fresh,
        )));
        pl_timer timer = pl_timer_create(gpu);
        REQUIRE(timer);
        struct metal_cb_ctx cb = { 0 };
        memset(out, 0, sizeof(out));
        uint64_t waits = metal_cpu_waits(gpu);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
            .callback = metal_cb_increment, .priv = &cb,
            .timer = timer,
        )));
        REQUIRE(metal_cpu_waits(gpu) == waits);
        REQUIRE(cb.count == 0);
        pl_gpu_finish(gpu);
        REQUIRE(metal_cpu_waits(gpu) > waits);
        REQUIRE(cb.count == 1);
        REQUIRE_MEMEQ(fresh, out, sizeof(fresh));
        REQUIRE(metal_wait_timer(gpu, timer) > 0);
        pl_timer_destroy(gpu, &timer);
        pl_tex_destroy(gpu, &tex);
        printf("metal: async pointer download callback + timer ok\n");
    }

    // Async 2D subrect download with source destroyed before completion.
    {
        enum { SW = 8, SH = 8, X0 = 2, Y0 = 3, RW = 4, RH = 3 };
        enum { RP = RW * 4 + 8, PAD = 16 };
        uint8_t src[SW * SH * 4];
        for (int y = 0; y < SH; y++) {
            for (int x = 0; x < SW; x++) {
                uint8_t *p = &src[(y * SW + x) * 4];
                p[0] = (uint8_t) (x * 13 + y);
                p[1] = (uint8_t) (y * 17 + x * 3);
                p[2] = (uint8_t) (x ^ (y * 9));
                p[3] = 255;
            }
        }
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = SW, .h = SH, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));

        uint8_t dst[PAD + RH * RP + PAD];
        memset(dst, 0xA5, sizeof(dst));
        uint8_t *out2 = dst + PAD;
        pl_timer timer = pl_timer_create(gpu);
        REQUIRE(timer);
        struct metal_cb_ctx cb = { 0 };
        uint64_t waits = metal_cpu_waits(gpu);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out2,
            .rc = { .x0 = X0, .y0 = Y0, .x1 = X0 + RW, .y1 = Y0 + RH },
            .row_pitch = RP,
            .callback = metal_cb_increment, .priv = &cb,
            .timer = timer,
        )));
        REQUIRE(metal_cpu_waits(gpu) == waits);
        REQUIRE(cb.count == 0);

        pl_tex_destroy(gpu, &tex); // texture destruction must not block/wait
        REQUIRE(metal_cpu_waits(gpu) == waits);
        pl_gpu_finish(gpu);
        REQUIRE(cb.count == 1);
        REQUIRE(metal_wait_timer(gpu, timer) > 0);

        for (int y = 0; y < RH; y++) {
            for (int x = 0; x < RW; x++) {
                const uint8_t *e = &src[((Y0 + y) * SW + (X0 + x)) * 4];
                REQUIRE_MEMEQ(out2 + y * RP + x * 4, e, 4);
            }
            for (int b = RW * 4; b < RP; b++)
                REQUIRE(out2[y * RP + b] == 0xA5);
        }
        for (int b = 0; b < PAD; b++) {
            REQUIRE(dst[b] == 0xA5);
            REQUIRE(dst[PAD + RH * RP + b] == 0xA5);
        }

        pl_timer_destroy(gpu, &timer);
        printf("metal: async pointer subrect/padded download + destroy ok\n");
    }

    {
        enum { DW = 4, DH = 3, DD = 2, RP = DW * 4 + 8, DP = RP * 5 };
        uint8_t src[DW * DH * DD * 4];
        for (int z = 0; z < DD; z++) {
            for (int y = 0; y < DH; y++) {
                for (int x = 0; x < DW; x++) {
                    uint8_t *p = &src[((z * DH + y) * DW + x) * 4];
                    p[0] = (uint8_t) (x * 11 + y * 3 + z);
                    p[1] = (uint8_t) (y * 7 + z * 19);
                    p[2] = (uint8_t) (x + y * 5 + z * 23);
                    p[3] = 255;
                }
            }
        }
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = DW, .h = DH, .d = DD, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = src,
        )));

        uint8_t dst[DD * DP];
        memset(dst, 0x5A, sizeof(dst));
        struct metal_cb_ctx cb = { 0 };
        uint64_t waits = metal_cpu_waits(gpu);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = dst,
            .row_pitch = RP, .depth_pitch = DP,
            .callback = metal_cb_increment, .priv = &cb,
        )));
        REQUIRE(metal_cpu_waits(gpu) == waits);
        pl_gpu_finish(gpu);
        REQUIRE(cb.count == 1);

        for (int z = 0; z < DD; z++) {
            for (int y = 0; y < DH; y++) {
                for (int x = 0; x < DW; x++) {
                    const uint8_t *e =
                        &src[((z * DH + y) * DW + x) * 4];
                    REQUIRE_MEMEQ(dst + z * DP + y * RP + x * 4, e, 4);
                }
                for (int b = DW * 4; b < RP; b++)
                    REQUIRE(dst[z * DP + y * RP + b] == 0x5A);
            }
            for (int b = DH * RP; b < DP; b++)
                REQUIRE(dst[z * DP + b] == 0x5A);
        }

        pl_tex_destroy(gpu, &tex);
        printf("metal: async pointer 3D/padded download ok\n");
    }

    // Sync pointer download ignores unrelated newer pending work.
    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = fresh,
        )));
        pl_gpu_finish(gpu);

        pl_tex other = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .renderable = true, .blit_dst = true,
        ));
        REQUIRE(other);
        pl_tex_clear(gpu, other, (float[4]) { 1.0f, 0.0f, 0.0f, 1.0f });

        memset(out, 0, sizeof(out));
        uint64_t waits = metal_cpu_waits(gpu);
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE(metal_cpu_waits(gpu) == waits);
        REQUIRE_MEMEQ(fresh, out, sizeof(fresh));

        pl_tex_destroy(gpu, &other);
        pl_tex_destroy(gpu, &tex);
        printf("metal: sync download ignores unrelated pending work ok\n");
    }

    // Destroying busy resources does not block; Metal retains them.
    {
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .host_readable = true,
        ));
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = SIZE, .host_writable = true,
        ));
        REQUIRE(tex && buf);
        pl_buf_write(gpu, buf, 0, fresh, sizeof(fresh));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .buf = buf,
        )));

        uint64_t waits = metal_cpu_waits(gpu);
        pl_buf_destroy(gpu, &buf);
        REQUIRE(metal_cpu_waits(gpu) == waits);
        pl_gpu_finish(gpu);

        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex, .ptr = out,
        )));
        REQUIRE_MEMEQ(fresh, out, sizeof(out));
        pl_tex_destroy(gpu, &tex);
        printf("metal: destroy retention + post-finish data validation ok\n");
    }
}

struct metal_fail_ctx {
    int count;
    void *event; // id<MTLSharedEvent>
    uint64_t gen;
    uint64_t signaled_at_cb;
};

static void metal_fail_cb(void *priv)
{
    struct metal_fail_ctx *ctx = priv;
    ctx->count++;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) ctx->event;
    ctx->signaled_at_cb = ev.signaledValue;
}

static void metal_cmd_buffer_fail_case(pl_log log, bool prior_gen,
                                       bool use_finish)
{
    pl_metal m = pl_metal_create(log, NULL);
    REQUIRE(m);
    pl_gpu gpu = m->gpu;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    enum { W = 2048, H = 2048, SIZE = W * H * 4 };
    const size_t count = use_finish ? 1 : 3;

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .host_writable = true, .host_readable = true,
        .renderable = true, .blit_dst = true,
    ));
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = SIZE, .host_writable = true,
    ));
    REQUIRE(tex && buf);

    if (prior_gen) {
        // Commit one success first so failure occurs at gen > 1.
        pl_tex_clear(gpu, tex, (float[4]) { 0.0f, 0.0f, 0.0f, 1.0f });
        pl_gpu_flush(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        REQUIRE(p->current_gen == 2);
    }

    uint8_t *src = malloc(SIZE);
    REQUIRE(src);
    memset(src, 0x5A, SIZE);
    pl_buf_write(gpu, buf, 0, src, SIZE);
    free(src);

    pl_timer timer = pl_timer_create(gpu);
    REQUIRE(timer);
    uint64_t gen = p->current_gen;
    REQUIRE(gen == (prior_gen ? 2 : 1));
    struct metal_fail_ctx ctx = { .event = p->sync_event, .gen = gen };
    for (size_t i = 0; i < count; i++) {
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .buf = buf,
            .timer = i == 0 ? timer : NULL,
        )));
    }

    // Async download in same gen validates data after detached wait.
    uint8_t out[4] = { 0 };
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out,
        .rc = { .x0 = 0, .y0 = 0, .x1 = 1, .y1 = 1 },
        .callback = metal_fail_cb, .priv = &ctx,
    )));

    p->test_fail_next_cb = true;
    pl_gpu_flush(gpu); // commits gen, fails to allocate successor CB
    REQUIRE(pl_gpu_is_failed(gpu));
    REQUIRE(!p->pending_work);
    REQUIRE(p->pending_cb == NULL);
    REQUIRE(!p->test_fail_next_cb);
    REQUIRE(p->current_gen == gen + 1); // committed gen is now last
    REQUIRE(p->last_committed_gen == gen);
    REQUIRE(p->detached_commit_gen == gen);

    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>) p->sync_event;
    bool need_wait = ev.signaledValue < gen;
    REQUIRE(metal_resource_busy(p, gen));

    // Failed state: host write must not touch the busy buffer.
    static const uint8_t patch[4] = { 0xAA, 0xBB, 0xCC, 0xDD };
    pl_buf_write(gpu, buf, 0, patch, sizeof(patch));

    uint64_t waits = metal_cpu_waits(gpu);
    if (use_finish) {
        pl_gpu_finish(gpu);
        REQUIRE(ctx.count == 1);
        REQUIRE(ctx.signaled_at_cb >= gen);
        REQUIRE(ev.signaledValue >= gen);
        if (need_wait)
            REQUIRE(metal_cpu_waits(gpu) > waits);
        REQUIRE(metal_wait_timer(gpu, timer) > 0);
        REQUIRE(out[0] == 0x5A && out[1] == 0x5A &&
                out[2] == 0x5A && out[3] == 0x5A);

        pl_timer_destroy(gpu, &timer);
        pl_buf_destroy(gpu, &buf);
        pl_tex_destroy(gpu, &tex);
        pl_metal_destroy(&m);
    } else {
        // Destroy waits for detached committed generation, then callbacks.
        pl_timer_destroy(gpu, &timer);
        pl_buf_destroy(gpu, &buf);
        pl_tex_destroy(gpu, &tex);
        pl_metal_destroy(&m);
        REQUIRE(ctx.count == 1);
        REQUIRE(ctx.signaled_at_cb >= gen);
        REQUIRE(out[0] == 0x5A && out[1] == 0x5A &&
                out[2] == 0x5A && out[3] == 0x5A);
    }
    printf("metal: injected cmd-buffer failure (%s, gen>1=%d) ok\n",
           use_finish ? "finish" : "destroy", prior_gen);
}

static void metal_cmd_buffer_fail_test(pl_log log)
{
    metal_cmd_buffer_fail_case(log, false, true);  // gen 1, finish
    metal_cmd_buffer_fail_case(log, true, false);  // gen 2, destroy
}

static void metal_callback_destroy_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for callback destroy test - skipping\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 4, .h = 4, .format = rgba8,
        .host_writable = true, .host_readable = true,
    ));
    REQUIRE(tex);
    uint8_t pixels[4 * 4 * 4];
    for (int i = 0; i < (int) sizeof(pixels); i++)
        pixels[i] = (uint8_t) (i + 1);
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(pixels),
        .host_writable = true,
    ));
    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, pixels, sizeof(pixels));

    struct metal_cb_ctx ctx = { 0 };
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_cb_increment, .priv = &ctx,
    )));
    REQUIRE(ctx.count == 0);
    pl_gpu_flush(gpu);
    REQUIRE(ctx.count == 0);
    pl_tex_destroy(gpu, &tex);
    pl_buf_destroy(gpu, &buf);

    // Destroy with in-flight callback waits and drains exactly once.
    pl_metal_destroy(&m);
    REQUIRE(ctx.count == 1);

    printf("metal: destroy-with-in-flight callback ok\n");
}

static void metal_present_feedback_seam_tests(void)
{
    struct mtl_present_feedback *fb = mtl_present_feedback_create();
    REQUIRE(fb);
    REQUIRE(mtl_present_feedback_refcount(fb) == 1);

    struct pl_swapchain_present_info info = {
        .swaps = 123, .presented_swap = 456, .presented_age_ns = 789,
    };
    REQUIRE(!mtl_present_feedback_query_at(fb, &info, 10.0));
    REQUIRE(info.swaps == 0 && info.presented_swap == 0 &&
            info.presented_age_ns == 0);

    uint64_t s1 = mtl_present_feedback_record_swap(fb);
    uint64_t s2 = mtl_present_feedback_record_swap(fb);
    uint64_t s3 = mtl_present_feedback_record_swap(fb);
    REQUIRE(s1 == 1 && s2 == 2 && s3 == 3);

    mtl_present_feedback_publish(fb, s1, 0.0);
    mtl_present_feedback_publish(fb, s1, -0.5);
    REQUIRE(!mtl_present_feedback_query_at(fb, &info, 10.0));

    mtl_present_feedback_publish(fb, s1, 2.0);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 3.5));
    REQUIRE(info.swaps == 3);
    REQUIRE(info.presented_swap == 1);
    REQUIRE(info.presented_age_ns == 1500000000LL);

    mtl_present_feedback_publish(fb, s3, 4.25);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 5.0));
    REQUIRE(info.presented_swap == 3);
    REQUIRE(info.presented_age_ns == 750000000LL);

    mtl_present_feedback_publish(fb, s2, 4.75);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 5.0));
    REQUIRE(info.presented_swap == 3);
    REQUIRE(info.presented_age_ns == 750000000LL);

    uint64_t s4 = mtl_present_feedback_record_swap(fb);
    REQUIRE(s4 == 4);
    mtl_present_feedback_publish(fb, s4, 0.0);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 5.0));
    REQUIRE(info.swaps == 4);
    REQUIRE(info.presented_swap == 3);
    REQUIRE(info.presented_age_ns == 750000000LL);

    REQUIRE(mtl_present_feedback_query_at(fb, &info, 4.0));
    REQUIRE(info.presented_age_ns == 0);

    // Discarded handler must release its feedback reference.
    struct mtl_present_feedback *fb_discard = mtl_present_feedback_create();
    REQUIRE(fb_discard);
    REQUIRE(mtl_present_feedback_refcount(fb_discard) == 1);
    uint64_t discard_seq = mtl_present_feedback_record_swap(fb_discard);
    REQUIRE(discard_seq == 1);
    mtl_present_feedback_test_discard_handler(fb_discard, discard_seq);
    REQUIRE(mtl_present_feedback_refcount(fb_discard) == 1);
    REQUIRE(!mtl_present_feedback_query_at(fb_discard, &info, 1.0));

    uint64_t run_seq = mtl_present_feedback_record_swap(fb_discard);
    REQUIRE(run_seq == 2);
    mtl_present_feedback_test_run_handler(fb_discard, run_seq, 12.5);
    REQUIRE(mtl_present_feedback_refcount(fb_discard) == 1);
    REQUIRE(mtl_present_feedback_query_at(fb_discard, &info, 13.0));
    REQUIRE(info.swaps == 2);
    REQUIRE(info.presented_swap == 2);
    REQUIRE(info.presented_age_ns == 500000000LL);
    mtl_present_feedback_release(fb_discard);

    // Owner release leaves a retained handler alive.
    mtl_present_feedback_retain(fb);
    REQUIRE(mtl_present_feedback_refcount(fb) == 2);
    mtl_present_feedback_release(fb); // simulate swapchain destroy
    REQUIRE(mtl_present_feedback_refcount(fb) == 1);

    mtl_present_feedback_publish(fb, s4, 10.0);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 10.25));
    REQUIRE(info.presented_swap == 4);
    REQUIRE(info.presented_age_ns == 250000000LL);

    mtl_present_feedback_release(fb);
    printf("metal: presentation feedback seam ok\n");
}

static void metal_present_feedback_swapchain_tests(pl_metal metal)
{
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(16, 16);

    const struct pl_metal_swapchain_params *defaults =
        pl_metal_swapchain_params(.layer = (__bridge void *) layer);
    REQUIRE(defaults->present_feedback == false);

    pl_swapchain sw = pl_metal_create_swapchain(metal, defaults);
    REQUIRE(sw);
    struct pl_swapchain_present_info info = {
        .swaps = 99, .presented_swap = 99, .presented_age_ns = 99,
    };
    REQUIRE(!pl_swapchain_get_present_info(sw, &info));
    REQUIRE(info.swaps == 0 && info.presented_swap == 0 &&
            info.presented_age_ns == 0);
    REQUIRE(!pl_swapchain_get_present_info(sw, NULL));
    REQUIRE(pl_metal_swapchain_test_feedback(sw) == NULL);
    pl_swapchain_destroy(&sw);

    sw = pl_metal_create_swapchain(metal, pl_metal_swapchain_params(
        .layer = (__bridge void *) layer,
        .present_feedback = true));
    REQUIRE(sw);
    struct mtl_present_feedback *fb = pl_metal_swapchain_test_feedback(sw);
    REQUIRE(fb);
    REQUIRE(mtl_present_feedback_refcount(fb) == 1);

    info = (struct pl_swapchain_present_info) {
        .swaps = 99, .presented_swap = 99, .presented_age_ns = 99,
    };
    REQUIRE(!pl_swapchain_get_present_info(sw, &info));
    REQUIRE(info.swaps == 0 && info.presented_swap == 0 &&
            info.presented_age_ns == 0);

    // Synthetic presentation drives the public query path.
    uint64_t seq1 = mtl_present_feedback_record_swap(fb);
    REQUIRE(seq1 == 1);
    REQUIRE(!pl_swapchain_get_present_info(sw, &info));
    mtl_present_feedback_publish(fb, seq1, CACurrentMediaTime());
    REQUIRE(pl_swapchain_get_present_info(sw, &info));
    REQUIRE(info.swaps == 1);
    REQUIRE(info.presented_swap == 1);
    REQUIRE(info.presented_age_ns >= 0);

    uint64_t seq2 = mtl_present_feedback_record_swap(fb);
    REQUIRE(seq2 == 2);
    mtl_present_feedback_publish(fb, seq2, 0.0);
    REQUIRE(pl_swapchain_get_present_info(sw, &info));
    REQUIRE(info.swaps == 2);
    REQUIRE(info.presented_swap == 1);

    // Pending presented handler outlives swapchain destroy.
    mtl_present_feedback_retain(fb);
    pl_swapchain_destroy(&sw);
    REQUIRE(mtl_present_feedback_refcount(fb) == 1);

    mtl_present_feedback_publish(fb, seq2, 50.0);
    REQUIRE(mtl_present_feedback_query_at(fb, &info, 50.5));
    REQUIRE(info.swaps == 2);
    REQUIRE(info.presented_swap == 2);
    REQUIRE(info.presented_age_ns == 500000000LL);
    mtl_present_feedback_release(fb);

    // Real frame path with pending handler survives destroy.
    sw = pl_metal_create_swapchain(metal, pl_metal_swapchain_params(
        .layer = (__bridge void *) layer,
        .present_feedback = true));
    REQUIRE(sw);
    struct pl_swapchain_frame frame;
    if (pl_swapchain_start_frame(sw, &frame)) {
        REQUIRE(frame.fbo);
        REQUIRE(pl_swapchain_submit_frame(sw));
        pl_swapchain_swap_buffers(sw);
        if (pl_swapchain_get_present_info(sw, &info)) {
            REQUIRE(info.presented_swap >= 1);
            REQUIRE(info.swaps >= info.presented_swap);
            REQUIRE(info.presented_age_ns >= 0);
        }
    }
    pl_swapchain_destroy(&sw);
    printf("metal: swapchain present feedback lifecycle ok\n");
}

@interface MetalConfigTestLayer : CAMetalLayer {
@public
    NSUInteger pixel_format_sets;
    NSUInteger colorspace_sets;
    NSUInteger edr_metadata_sets;
    NSUInteger wants_edr_sets;
}
@end

@implementation MetalConfigTestLayer
- (void)setPixelFormat:(MTLPixelFormat)pixelFormat
{
    pixel_format_sets++;
    [super setPixelFormat:pixelFormat];
}
- (void)setColorspace:(CGColorSpaceRef)colorspace
{
    colorspace_sets++;
    [super setColorspace:colorspace];
}
- (void)setEDRMetadata:(CAEDRMetadata *)EDRMetadata
{
    edr_metadata_sets++;
    [super setEDRMetadata:EDRMetadata];
}
- (void)setWantsExtendedDynamicRangeContent:(BOOL)value
{
    wants_edr_sets++;
    [super setWantsExtendedDynamicRangeContent:value];
}
@end

static void require_layer_colorspace(CAMetalLayer *layer, CFStringRef expected)
{
    CGColorSpaceRef cs = layer.colorspace;
    REQUIRE(cs != NULL);
    CFStringRef name = CGColorSpaceGetName(cs);
    REQUIRE(name != NULL);
    REQUIRE(CFEqual(name, expected));
}

struct probe_thread_ctx {
    bool ok;
    struct pl_metal_display_info info;
};

static void *probe_thread_fn(void *priv)
{
    struct probe_thread_ctx *ctx = priv;
    ctx->ok = pl_metal_probe_display(0, &ctx->info);
    return NULL;
}

static struct mtl_sw_choose_params display_choose_defaults(void)
{
    return (struct mtl_sw_choose_params) {
        .hint = NULL,
        .allow_display_fallback = true,
        .display_info = {0}, // both UNKNOWN
        .layer_supports_edr = true,
        .alpha_bits = 0,
        .color_bits = 0,
        .disable_10bit_sdr = false,
        .has_bgr10 = true,
        .has_rgba16f = true,
    };
}

static void metal_display_caps_tests(void)
{
    // Reset detection matches NULL/{0} hint semantics.
    REQUIRE(mtl_sw_hint_is_reset(NULL));
    struct pl_color_space zero = {0};
    REQUIRE(mtl_sw_hint_is_reset(&zero));
    REQUIRE(!mtl_sw_hint_is_reset(&pl_color_space_srgb));
    struct pl_color_space partial = { .transfer = PL_COLOR_TRC_SRGB };
    REQUIRE(!mtl_sw_hint_is_reset(&partial));

    struct mtl_sw_choose_result r;

    struct mtl_sw_choose_params params = display_choose_defaults();
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatBGR10A2Unorm);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_709);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    // Incomplete probe (HDR unknown) must not auto-apply even if wide.
    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_UNKNOWN,
    };
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_709);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_UNKNOWN,
        .hdr = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
    };
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED,
    };
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatBGR10A2Unorm);
    REQUIRE(r.cs_name == kCGColorSpaceDisplayP3);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_DISPLAY_P3);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
    };
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatBGR10A2Unorm);
    REQUIRE(r.cs_name == kCGColorSpaceITUR_2100_PQ);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_2020);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_PQ);

    params.alpha_bits = 8;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatRGBA16Float);
    REQUIRE(r.cs_name == kCGColorSpaceITUR_2100_PQ);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_PQ);
    params.alpha_bits = 0;

    params.layer_supports_edr = false;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(!r.edr);
    REQUIRE(r.cs_name == kCGColorSpaceDisplayP3);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_DISPLAY_P3);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params.display_info.wide_color = PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(!r.edr);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_709);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params = display_choose_defaults();
    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
    };
    params.allow_display_fallback = false;
    params.hint = &pl_color_space_srgb;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatBGR10A2Unorm);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_709);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    struct pl_color_space p3_sdr = {
        .primaries = PL_COLOR_PRIM_DISPLAY_P3,
        .transfer = PL_COLOR_TRC_SRGB,
    };
    params.hint = &p3_sdr;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.cs_name == kCGColorSpaceDisplayP3);
    REQUIRE(!r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_DISPLAY_P3);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    params = display_choose_defaults();
    params.allow_display_fallback = false;
    params.hint = &pl_color_space_hdr10;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.pixel_format == MTLPixelFormatBGR10A2Unorm);
    REQUIRE(r.cs_name == kCGColorSpaceITUR_2100_PQ);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_2020);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_PQ);

    // Explicit HDR metadata is preserved through the decision.
    struct pl_color_space hdr10_meta = pl_color_space_hdr10;
    hdr10_meta.hdr = pl_hdr_metadata_hdr10;
    params.hint = &hdr10_meta;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.hdr.max_luma > 0);
    REQUIRE(r.color_space.hdr.max_cll > 0);

    params = display_choose_defaults();
    params.display_info = (struct pl_metal_display_info) {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_UNSUPPORTED,
    };
    params.allow_display_fallback = false;
    params.hint = &pl_color_space_hdr10;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.cs_name == kCGColorSpaceITUR_2100_PQ);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_PQ);

    // Explicit HDR without layer EDR falls back to SDR (flagged).
    params.layer_supports_edr = false;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(!r.edr);
    REQUIRE(r.edr_unavailable);
    REQUIRE(r.cs_name == kCGColorSpaceSRGB);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);

    // Unsupported HDR primaries use extended linear fallback.
    struct pl_color_space odd_hdr = {
        .primaries = PL_COLOR_PRIM_ADOBE,
        .transfer = PL_COLOR_TRC_PQ,
    };
    params = display_choose_defaults();
    params.allow_display_fallback = false;
    params.hint = &odd_hdr;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.unsupported_hdr_primaries);
    REQUIRE(r.unsupported_primaries == PL_COLOR_PRIM_ADOBE);
    REQUIRE(r.pixel_format == MTLPixelFormatRGBA16Float);
    REQUIRE(r.cs_name == kCGColorSpaceExtendedLinearSRGB);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.primaries == PL_COLOR_PRIM_BT_709);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_LINEAR);
    REQUIRE(r.color_space.hdr.max_luma == 10000);

    params = display_choose_defaults();
    params.allow_display_fallback = false;
    params.hint = &pl_color_space_bt2020_hlg;
    mtl_sw_choose_config(&params, &r);
    REQUIRE(r.cs_name == kCGColorSpaceITUR_2100_HLG);
    REQUIRE(r.edr);
    REQUIRE(r.color_space.transfer == PL_COLOR_TRC_HLG);

    struct pl_metal_display_info info;
    memset(&info, 0xAA, sizeof(info));
    REQUIRE(!pl_metal_probe_display(0xFFFFFFFFu, &info));
    REQUIRE(info.wide_color == PL_METAL_DISPLAY_SUPPORT_UNKNOWN);
    REQUIRE(info.hdr == PL_METAL_DISPLAY_SUPPORT_UNKNOWN);
    REQUIRE(!pl_metal_probe_display(0, NULL));

    struct pl_metal_display_info main_info;
    const bool have_main = pl_metal_probe_display(0, &main_info);
    printf("metal: main display probe: %s (wide=%d hdr=%d)\n",
           have_main ? "found" : "none",
           (int) main_info.wide_color, (int) main_info.hdr);

    // Off-main-thread probe must not claim known HDR support.
    struct probe_thread_ctx tctx = {0};
    pthread_t thread;
    REQUIRE(pthread_create(&thread, NULL, probe_thread_fn, &tctx) == 0);
    REQUIRE(pthread_join(thread, NULL) == 0);
    REQUIRE(!tctx.ok || tctx.info.hdr == PL_METAL_DISPLAY_SUPPORT_UNKNOWN);
    if (tctx.ok) {
        // Incomplete off-main-thread probe keeps safe SDR fallback.
        struct mtl_sw_choose_params tparams = display_choose_defaults();
        tparams.display_info = tctx.info;
        mtl_sw_choose_config(&tparams, &r);
        REQUIRE(r.cs_name == kCGColorSpaceSRGB);
        REQUIRE(!r.edr);
        REQUIRE(r.color_space.transfer == PL_COLOR_TRC_SRGB);
    }

    printf("metal: display capability detection tests passed\n");
}

static void metal_swapchain_display_tests(pl_metal metal)
{
    struct pl_metal_display_info caps = {
        .wide_color = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
        .hdr = PL_METAL_DISPLAY_SUPPORT_SUPPORTED,
    };

    MetalConfigTestLayer *layer = [[MetalConfigTestLayer alloc] init];
    REQUIRE(layer);
    layer.drawableSize = CGSizeMake(16, 16);

    pl_swapchain sw = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .display_info = &caps));
    REQUIRE(sw);

    REQUIRE(layer.pixelFormat == MTLPixelFormatBGR10A2Unorm);
    require_layer_colorspace(layer, kCGColorSpaceITUR_2100_PQ);
    REQUIRE(layer.wantsExtendedDynamicRangeContent);
    REQUIRE(layer.EDRMetadata == nil);

    pl_swapchain_colorspace_hint(sw, &pl_color_space_srgb);
    REQUIRE(layer.pixelFormat == MTLPixelFormatBGR10A2Unorm);
    require_layer_colorspace(layer, kCGColorSpaceSRGB);
    REQUIRE(!layer.wantsExtendedDynamicRangeContent);
    REQUIRE(layer.EDRMetadata == nil);

    // NULL reset restores display fallback even if the prior hint
    // normalized to the same sRGB color space.
    NSUInteger colorspace_sets_before_reset = layer->colorspace_sets;
    pl_swapchain_colorspace_hint(sw, NULL);
    REQUIRE(layer.pixelFormat == MTLPixelFormatBGR10A2Unorm);
    require_layer_colorspace(layer, kCGColorSpaceITUR_2100_PQ);
    REQUIRE(layer.wantsExtendedDynamicRangeContent);
    REQUIRE(layer.EDRMetadata == nil);
    REQUIRE(layer->colorspace_sets > colorspace_sets_before_reset);

    NSUInteger colorspace_sets_after_reset = layer->colorspace_sets;
    NSUInteger metadata_sets_after_reset = layer->edr_metadata_sets;
    pl_swapchain_colorspace_hint(sw, NULL);
    REQUIRE(layer->colorspace_sets == colorspace_sets_after_reset);
    REQUIRE(layer->edr_metadata_sets == metadata_sets_after_reset);

    struct pl_swapchain_frame frame;
    if (pl_swapchain_start_frame(sw, &frame)) {
        REQUIRE(frame.fbo);
        REQUIRE(frame.color_space.primaries == PL_COLOR_PRIM_BT_2020);
        REQUIRE(frame.color_space.transfer == PL_COLOR_TRC_PQ);
        REQUIRE(pl_swapchain_submit_frame(sw));
        pl_swapchain_swap_buffers(sw);
    } else {
        printf("metal: no drawable for swapchain display fallback frame check\n");
    }

    // Metadata-only HDR change must still set CAEDRMetadata.
    struct pl_color_space hdr_meta = pl_color_space_hdr10;
    hdr_meta.hdr = pl_hdr_metadata_hdr10;
    NSUInteger metadata_sets_before = layer->edr_metadata_sets;
    pl_swapchain_colorspace_hint(sw, &hdr_meta);
    REQUIRE(layer.pixelFormat == MTLPixelFormatBGR10A2Unorm);
    require_layer_colorspace(layer, kCGColorSpaceITUR_2100_PQ);
    REQUIRE(layer.wantsExtendedDynamicRangeContent);
    REQUIRE(layer.EDRMetadata != nil);
    REQUIRE(layer->edr_metadata_sets > metadata_sets_before);

    // Reset to auto HDR must clear EDRMetadata.
    NSUInteger metadata_sets_before_reset = layer->edr_metadata_sets;
    pl_swapchain_colorspace_hint(sw, NULL);
    REQUIRE(layer.EDRMetadata == nil);
    REQUIRE(layer.wantsExtendedDynamicRangeContent);
    REQUIRE(layer->edr_metadata_sets > metadata_sets_before_reset);

    pl_swapchain_destroy(&sw);
    [layer release];
    printf("metal: swapchain display fallback/reset/EDR metadata tests ok\n");
}

static id<MTLTexture> metal_test_texture_device(id<MTLDevice> dev,
    MTLPixelFormat pf, int w, int h)
{
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.pixelFormat = pf;
    desc.width = (NSUInteger) w;
    desc.height = (NSUInteger) h;
    desc.depth = 1;
    desc.mipmapLevelCount = 1;
    desc.sampleCount = 1;
    desc.textureType = MTLTextureType2D;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    [desc release];
    return tex; // +1
}

static id<MTLTexture> metal_test_texture(pl_metal metal, MTLPixelFormat pf,
                                         int w, int h)
{
    return metal_test_texture_device((__bridge id<MTLDevice>) metal->device,
                                     pf, w, h);
}

static CVPixelBufferRef metal_test_pixel_buffer(int w, int h)
{
    CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 2, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks);
    if (!attrs)
        return NULL;
    CFDictionarySetValue(attrs, kCVPixelBufferMetalCompatibilityKey,
                         kCFBooleanTrue);
    CFDictionaryRef io_props = CFDictionaryCreate(kCFAllocatorDefault,
        NULL, NULL, 0, &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(attrs, kCVPixelBufferIOSurfacePropertiesKey,
                         io_props);
    CFRelease(io_props);
    CVPixelBufferRef pbuf = NULL;
    CVReturn err = CVPixelBufferCreate(kCFAllocatorDefault, w, h,
        kCVPixelFormatType_32BGRA, attrs, &pbuf);
    CFRelease(attrs);
    return err == kCVReturnSuccess ? pbuf : NULL;
}

static void metal_tex_cache_tests(pl_gpu gpu, pl_metal metal, pl_log log)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    pl_fmt r8 = pl_find_named_fmt(gpu, "r8");
    pl_fmt bgra8 = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(rgba8 && r8 && bgra8);

    id<MTLTexture> texA = metal_test_texture(metal, MTLPixelFormatRGBA8Unorm,
                                             4, 4);
    id<MTLTexture> texB = metal_test_texture(metal, MTLPixelFormatRGBA8Unorm,
                                             8, 8);
    id<MTLTexture> texC = metal_test_texture(metal, MTLPixelFormatRGBA8Unorm,
                                             4, 4);
    REQUIRE(texA && texB && texC);
    REQUIRE(texA.retainCount == 1);
    REQUIRE(texB.retainCount == 1);

    pl_metal_tex_cache cache = pl_metal_tex_cache_create(metal,
        pl_metal_tex_cache_params(.max_entries = 2));
    REQUIRE(cache);
    REQUIRE(!pl_metal_tex_cache_get(cache, NULL, rgba8, 4, 4));
    REQUIRE(!pl_metal_tex_cache_get(NULL, (__bridge void *) texA,
                                    rgba8, 4, 4));

    pl_tex a1 = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                       rgba8, 4, 4);
    REQUIRE(a1);
    REQUIRE(texA.retainCount == 2);
    pl_tex a2 = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                       rgba8, 4, 4);
    REQUIRE(a2 == a1);
    REQUIRE(texA.retainCount == 2);
    pl_metal_tex_cache_release(cache, a2);
    REQUIRE(texA.retainCount == 2);

    REQUIRE(!pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                    r8, 4, 4));
    REQUIRE(!pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                    rgba8, 8, 4));
    REQUIRE(!pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                    rgba8, 4, 8));
    pl_tex a3 = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                       rgba8, 4, 4);
    REQUIRE(a3 == a1);
    pl_metal_tex_cache_release(cache, a3);
    pl_metal_tex_cache_release(cache, a1);
    REQUIRE(texA.retainCount == 2); // cache still owns the wrapper

    pl_metal_tex_cache_release(cache, a1);
    pl_metal_tex_cache_release(cache, a1);
    REQUIRE(texA.retainCount == 2);
    pl_tex a_again = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                            rgba8, 4, 4);
    REQUIRE(a_again == a1);
    pl_metal_tex_cache wrong = pl_metal_tex_cache_create(metal, NULL);
    REQUIRE(wrong);
    pl_metal_tex_cache_release(wrong, a_again);
    pl_metal_tex_cache_release(NULL, a_again);
    REQUIRE(texA.retainCount == 2);
    pl_metal_tex_cache_release(cache, a_again);
    pl_metal_tex_cache_destroy(&wrong);

    pl_tex foreign = pl_tex_create(gpu, pl_tex_params(
        .w = 2, .h = 2, .format = rgba8, .sampleable = true));
    REQUIRE(foreign);
    pl_metal_tex_cache_release(cache, foreign);
    REQUIRE(foreign != NULL);
    pl_tex_destroy(gpu, &foreign);
    // Foreign-backend wrapper is rejected before private layout access.
    struct pl_tex_t foreign_backend = {
        .params = { .import_handle = PL_HANDLE_HOST_PTR },
    };
    pl_metal_tex_cache_release(cache, &foreign_backend);

    pl_tex a_hold = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                           rgba8, 4, 4);
    REQUIRE(a_hold == a1);
    pl_metal_tex_cache_clear(cache);
    REQUIRE(texA.retainCount == 2); // cleared, but acquired ref keeps it alive
    pl_tex a_new = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                          rgba8, 4, 4);
    REQUIRE(a_new && a_new != a_hold);
    REQUIRE(texA.retainCount == 3);
    pl_metal_tex_cache_clear(cache);
    pl_metal_tex_cache_release(cache, a_new);
    REQUIRE(texA.retainCount == 2);
    pl_metal_tex_cache_release(cache, a_hold);
    REQUIRE(texA.retainCount == 1);

    pl_tex a_final = pl_metal_tex_cache_get(cache, (__bridge void *) texA,
                                            rgba8, 4, 4);
    REQUIRE(a_final);
    pl_metal_tex_cache_release(cache, a_final);
    pl_metal_tex_cache_clear(cache);
    REQUIRE(texA.retainCount == 1);
    pl_metal_tex_cache_destroy(&cache);
    REQUIRE(!cache);

    // pl_tex_destroy() detaches wrapper; other acquired refs keep it alive.
    pl_metal_tex_cache dcache = pl_metal_tex_cache_create(metal,
        pl_metal_tex_cache_params(.max_entries = 2));
    REQUIRE(dcache);
    pl_tex d1 = pl_metal_tex_cache_get(dcache, (__bridge void *) texA,
                                       rgba8, 4, 4);
    pl_tex d2 = pl_metal_tex_cache_get(dcache, (__bridge void *) texA,
                                       rgba8, 4, 4);
    REQUIRE(d1 && d2 == d1);
    REQUIRE(texA.retainCount == 2);
    pl_tex_destroy(gpu, &d1);
    REQUIRE(!d1);
    REQUIRE(texA.retainCount == 2); // d2 still holds the old wrapper
    REQUIRE(d2->params.w == 4 && d2->params.h == 4);

    pl_tex dnew = pl_metal_tex_cache_get(dcache, (__bridge void *) texA,
                                         rgba8, 4, 4);
    REQUIRE(dnew && dnew != d2); // old entry was detached from the cache
    REQUIRE(texA.retainCount == 3);
    pl_metal_tex_cache_release(dcache, dnew);
    pl_metal_tex_cache_clear(dcache);
    REQUIRE(texA.retainCount == 2); // old detached wrapper still pinned by d2
    pl_tex_destroy(gpu, &d2);
    REQUIRE(!d2);
    REQUIRE(texA.retainCount == 1);

    pl_tex dsolo = pl_metal_tex_cache_get(dcache, (__bridge void *) texA,
                                          rgba8, 4, 4);
    REQUIRE(dsolo);
    REQUIRE(texA.retainCount == 2);
    pl_tex_destroy(gpu, &dsolo);
    REQUIRE(!dsolo);
    REQUIRE(texA.retainCount == 1);
    pl_metal_tex_cache_destroy(&dcache);
    REQUIRE(!dcache);

    // LRU eviction prefers unpinned entries even if they are newer.
    pl_metal_tex_cache evict = pl_metal_tex_cache_create(metal,
        pl_metal_tex_cache_params(.max_entries = 2));
    REQUIRE(evict);
    pl_tex p = pl_metal_tex_cache_get(evict, (__bridge void *) texA,
                                      rgba8, 4, 4);
    pl_tex u = pl_metal_tex_cache_get(evict, (__bridge void *) texB,
                                      rgba8, 8, 8);
    REQUIRE(p && u);
    pl_metal_tex_cache_release(evict, u); // B is now unpinned but newer than A
    pl_tex n = pl_metal_tex_cache_get(evict, (__bridge void *) texC,
                                      rgba8, 4, 4);
    REQUIRE(n);
    REQUIRE(texA.retainCount == 2); // pinned A stayed cached
    REQUIRE(texB.retainCount == 1); // unpinned B wrapper was evicted/freed
    REQUIRE(texC.retainCount == 2);
    pl_tex p2 = pl_metal_tex_cache_get(evict, (__bridge void *) texA,
                                       rgba8, 4, 4);
    REQUIRE(p2 == p);
    pl_metal_tex_cache_release(evict, p2);

    // If all entries are pinned, fall back to LRU detaching.
    pl_tex m = pl_metal_tex_cache_get(evict, (__bridge void *) texB,
                                      rgba8, 8, 8);
    REQUIRE(m);
    REQUIRE(texC.retainCount == 2); // detached C wrapper still alive via n
    REQUIRE(n->params.w == 4 && n->params.h == 4);
    REQUIRE(texB.retainCount == 2);
    // Destroy clears owners; pinned wrappers survive and release(NULL,
    // tex) frees them without touching the destroyed cache.
    pl_metal_tex_cache_destroy(&evict);
    REQUIRE(!evict);
    REQUIRE(texA.retainCount == 2);
    REQUIRE(texB.retainCount == 2);
    REQUIRE(texC.retainCount == 2);
    pl_metal_tex_cache_release(NULL, n);
    REQUIRE(texC.retainCount == 1);
    pl_metal_tex_cache_release(NULL, m);
    pl_metal_tex_cache_release(NULL, p);
    REQUIRE(texA.retainCount == 1);
    REQUIRE(texB.retainCount == 1);

    {
        id<MTLDevice> dev = (__bridge id<MTLDevice>) metal->device;
        pl_metal_tex_cache bad = pl_metal_tex_cache_create(metal,
            pl_metal_tex_cache_params(.max_entries = 2));
        REQUIRE(bad);

        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = 2;
        desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.width = 4;
        desc.height = 4;
        desc.depth = 1;
        desc.mipmapLevelCount = 1;
        desc.sampleCount = 1;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> arr = [dev newTextureWithDescriptor:desc];
        [desc release];
        REQUIRE(arr);
        REQUIRE(!pl_metal_tex_cache_get(bad, (__bridge void *) arr,
                                        rgba8, 4, 4));
        [arr release];

        desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType2D;
        desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.width = 4;
        desc.height = 4;
        desc.depth = 1;
        desc.mipmapLevelCount = 2;
        desc.sampleCount = 1;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> mips = [dev newTextureWithDescriptor:desc];
        [desc release];
        REQUIRE(mips);
        REQUIRE(!pl_metal_tex_cache_get(bad, (__bridge void *) mips,
                                        rgba8, 4, 4));
        [mips release];

        desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType3D;
        desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.width = 4;
        desc.height = 4;
        desc.depth = 2;
        desc.mipmapLevelCount = 1;
        desc.sampleCount = 1;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> vol = [dev newTextureWithDescriptor:desc];
        [desc release];
        REQUIRE(vol);
        REQUIRE(!pl_metal_tex_cache_get(bad, (__bridge void *) vol,
                                        rgba8, 4, 4));
        [vol release];

        pl_metal_tex_cache_destroy(&bad);
    }

    // CoreVideo helper pins only while acquired clients exist.
    {
        id<MTLDevice> dev = (__bridge id<MTLDevice>) metal->device;
        const int W = 8, H = 8;
        CVPixelBufferRef pbuf = metal_test_pixel_buffer(W, H);
        REQUIRE(pbuf);
        CVMetalTextureCacheRef cv_cache = NULL;
        CVReturn err = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, dev,
                                                 NULL, &cv_cache);
        REQUIRE(err == kCVReturnSuccess && cv_cache);
        CVMetalTextureRef cvtex = NULL;
        err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
            cv_cache, pbuf, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0, &cvtex);
        REQUIRE(err == kCVReturnSuccess && cvtex);
        id<MTLTexture> mtex = CVMetalTextureGetTexture(cvtex);
        REQUIRE(mtex);
        CVMetalTextureRef cvtex2 = NULL;
        err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
            cv_cache, pbuf, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0, &cvtex2);
        REQUIRE(err == kCVReturnSuccess && cvtex2);
        id<MTLTexture> mtex2 = CVMetalTextureGetTexture(cvtex2);
        REQUIRE(mtex2);

        pl_metal_tex_cache cv_store = pl_metal_tex_cache_create(metal,
            pl_metal_tex_cache_params(.max_entries = 4));
        REQUIRE(cv_store);
        CFIndex base = CFGetRetainCount(cvtex);
        CFIndex base2 = CFGetRetainCount(cvtex2);

        // Same CV ref hits share one retain; idle entry drops the pin.
        pl_tex cv1 = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(cv1);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_tex cv2 = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(cv2 == cv1);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, cv2);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, cv1);
        REQUIRE(CFGetRetainCount(cvtex) == base); // idle entry holds MTLTexture only

        pl_tex plain1 = pl_metal_tex_cache_get(cv_store,
            (__bridge void *) mtex, bgra8, W, H);
        REQUIRE(plain1 == cv1);
        REQUIRE(CFGetRetainCount(cvtex) == base);
        pl_tex cvc = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(cvc == plain1);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, plain1);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1); // cvc still needs pin
        pl_metal_tex_cache_release(cv_store, cvc);
        REQUIRE(CFGetRetainCount(cvtex) == base);

        pl_tex cvd = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        pl_tex plain2 = pl_metal_tex_cache_get(cv_store,
            (__bridge void *) mtex, bgra8, W, H);
        REQUIRE(cvd == plain2);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, cvd);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, plain2);
        REQUIRE(CFGetRetainCount(cvtex) == base);

        // Distinct CV refs on a hit keep both pins in use.
        if (mtex2 == mtex) {
            pl_tex m1 = pl_metal_tex_cache_get_corevideo(cv_store,
                (__bridge void *) cvtex, bgra8, W, H);
            pl_tex m2 = pl_metal_tex_cache_get_corevideo(cv_store,
                (__bridge void *) cvtex2, bgra8, W, H);
            REQUIRE(m1 == m2);
            REQUIRE(CFGetRetainCount(cvtex) == base + 1);
            REQUIRE(CFGetRetainCount(cvtex2) == base2 + 1);
            pl_metal_tex_cache_release(cv_store, m1);
            REQUIRE(CFGetRetainCount(cvtex) == base + 1);
            REQUIRE(CFGetRetainCount(cvtex2) == base2 + 1);
            pl_metal_tex_cache_release(cv_store, m2);
            REQUIRE(CFGetRetainCount(cvtex) == base);
            REQUIRE(CFGetRetainCount(cvtex2) == base2);
            printf("metal: mixed CVMetalTextureRef hit pins ok\n");
        } else {
            pl_tex m2 = pl_metal_tex_cache_get_corevideo(cv_store,
                (__bridge void *) cvtex2, bgra8, W, H);
            REQUIRE(m2 && m2 != cv1);
            REQUIRE(CFGetRetainCount(cvtex2) == base2 + 1);
            pl_metal_tex_cache_release(cv_store, m2);
            REQUIRE(CFGetRetainCount(cvtex2) == base2);
            printf("metal: distinct CVMetalTextureRef entries ok\n");
        }

        // pl_tex_destroy() releases the CV pin with the last acquired ref.
        pl_tex cvd1 = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        pl_tex cvd2 = pl_metal_tex_cache_get(cv_store,
            (__bridge void *) mtex, bgra8, W, H);
        REQUIRE(cvd1 == cvd2);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_tex_destroy(gpu, &cvd1);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1); // cvd2 still acquired
        REQUIRE(cvd2->params.w == W && cvd2->params.h == H);
        pl_tex_destroy(gpu, &cvd2);
        REQUIRE(CFGetRetainCount(cvtex) == base);
        pl_tex cvd3 = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(cvd3);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_tex_destroy(gpu, &cvd3);
        REQUIRE(CFGetRetainCount(cvtex) == base);

        // Clear detaches acquired wrapper; pin stays until release.
        pl_tex cv_clear = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_clear(cv_store);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(cv_store, cv_clear);
        REQUIRE(CFGetRetainCount(cvtex) == base);

        // Destroying a pinned CV cache: release(NULL, ...) drops the pin.
        pl_tex cv_hold = pl_metal_tex_cache_get_corevideo(cv_store,
            (__bridge void *) cvtex, bgra8, W, H);
        REQUIRE(cv_hold);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_destroy(&cv_store);
        REQUIRE(CFGetRetainCount(cvtex) == base + 1);
        pl_metal_tex_cache_release(NULL, cv_hold);
        REQUIRE(CFGetRetainCount(cvtex) == base);

        CFRelease(cvtex);
        CFRelease(cvtex2);
        CVMetalTextureCacheFlush(cv_cache, 0);
        CFRelease(cv_cache);
        CVPixelBufferRelease(pbuf);
    }

    // Cross-device textures are rejected by both entry points.
    {
        NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
        id<MTLDevice> main_dev = (__bridge id<MTLDevice>) metal->device;
        id<MTLDevice> other_dev = nil;
        for (id<MTLDevice> d in devices) {
            if (d != main_dev) {
                other_dev = d;
                break;
            }
        }
        if (other_dev) {
            id<MTLTexture> cross = metal_test_texture_device(other_dev,
                MTLPixelFormatRGBA8Unorm, 4, 4);
            REQUIRE(cross);
            pl_metal_tex_cache cross_cache = pl_metal_tex_cache_create(metal,
                pl_metal_tex_cache_params(.max_entries = 2));
            REQUIRE(cross_cache);
            REQUIRE(!pl_metal_tex_cache_get(cross_cache,
                (__bridge void *) cross, rgba8, 4, 4));

            const int W = 8, H = 8;
            CVPixelBufferRef pbuf = metal_test_pixel_buffer(W, H);
            REQUIRE(pbuf);
            CVMetalTextureCacheRef other_cv_cache = NULL;
            CVReturn err = CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL,
                other_dev, NULL, &other_cv_cache);
            REQUIRE(err == kCVReturnSuccess && other_cv_cache);
            CVMetalTextureRef other_cvtex = NULL;
            err = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                other_cv_cache, pbuf, NULL, MTLPixelFormatBGRA8Unorm, W, H, 0,
                &other_cvtex);
            REQUIRE(err == kCVReturnSuccess && other_cvtex);
            REQUIRE(!pl_metal_tex_cache_get_corevideo(cross_cache,
                (__bridge void *) other_cvtex, bgra8, W, H));

            CFRelease(other_cvtex);
            CVMetalTextureCacheFlush(other_cv_cache, 0);
            CFRelease(other_cv_cache);
            CVPixelBufferRelease(pbuf);
            [cross release];
            pl_metal_tex_cache_destroy(&cross_cache);
            printf("metal: cross-device texture rejection ok\n");
        } else {
            printf("metal: only one Metal device - cross-device test skipped\n");
        }
        [devices release];
    }

    // GPU teardown frees unpinned entries; pinned wrappers remain
    // releasable without a live gpu.
    {
        pl_metal m2 = pl_metal_create(log, pl_metal_params(
            .device = metal->device));
        REQUIRE(m2);
        pl_fmt m2_rgba8 = pl_find_named_fmt(m2->gpu, "rgba8");
        REQUIRE(m2_rgba8 && m2_rgba8 != rgba8);
        id<MTLTexture> texG1 = metal_test_texture(metal,
            MTLPixelFormatRGBA8Unorm, 4, 4);
        id<MTLTexture> texG2 = metal_test_texture(metal,
            MTLPixelFormatRGBA8Unorm, 4, 4);
        REQUIRE(texG1 && texG2);
        pl_metal_tex_cache gcache = pl_metal_tex_cache_create(m2,
            pl_metal_tex_cache_params(.max_entries = 2));
        REQUIRE(gcache);
        REQUIRE(!pl_metal_tex_cache_get(gcache, (__bridge void *) texG1,
                                        rgba8, 4, 4)); // format from other gpu
        pl_tex g_pin = pl_metal_tex_cache_get(gcache,
            (__bridge void *) texG1, m2_rgba8, 4, 4);
        REQUIRE(g_pin);
        pl_tex g_unpin = pl_metal_tex_cache_get(gcache,
            (__bridge void *) texG2, m2_rgba8, 4, 4);
        REQUIRE(g_unpin);
        pl_metal_tex_cache_release(gcache, g_unpin);
        REQUIRE(texG1.retainCount == 2);
        REQUIRE(texG2.retainCount == 2);

        pl_metal_destroy(&m2);
        REQUIRE(!m2);
        REQUIRE(texG2.retainCount == 1); // unpinned wrapper freed at teardown
        REQUIRE(texG1.retainCount == 2); // pinned wrapper survives to release
        // After teardown cache->gpu is NULL; get returns before format lookup.
        REQUIRE(!pl_metal_tex_cache_get(gcache, (__bridge void *) texG1,
                                        rgba8, 4, 4));
        pl_metal_tex_cache_clear(gcache);
        pl_metal_tex_cache_release(gcache, g_pin);
        REQUIRE(texG1.retainCount == 1);
        pl_metal_tex_cache_destroy(&gcache);
        REQUIRE(!gcache);
        [texG1 release];
        [texG2 release];
    }

    [texA release];
    [texB release];
    [texC release];
    printf("metal: external MTLTexture wrapper cache ok\n");
}

static void metal_error_classification_tests(void)
{
    @autoreleasepool {
        NSError *err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                          code:MTLCommandBufferErrorAccessRevoked
                                      userInfo:nil];
        REQUIRE(mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:MTLCommandBufferErrorNotPermitted
                             userInfo:nil];
        REQUIRE(mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:11 // MTLCommandBufferErrorDeviceRemoved
                             userInfo:nil];
        REQUIRE(mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:MTLCommandBufferErrorPageFault
                             userInfo:nil];
        REQUIRE(!mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:MTLCommandBufferErrorTimeout
                             userInfo:nil];
        REQUIRE(!mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:MTLCommandBufferErrorOutOfMemory
                             userInfo:nil];
        REQUIRE(!mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                 code:MTLCommandBufferErrorInvalidResource
                             userInfo:nil];
        REQUIRE(!mtl_test_cb_error_is_fatal((__bridge void *) err));
        err = [NSError errorWithDomain:@"other.domain"
                                 code:MTLCommandBufferErrorAccessRevoked
                             userInfo:nil];
        REQUIRE(!mtl_test_cb_error_is_fatal((__bridge void *) err));
        REQUIRE(!mtl_test_cb_error_is_fatal(NULL));
    }
    printf("metal: command-buffer NSError classification ok\n");
}

struct metal_hook_ctx {
    bool called;
    bool publish_error;
    bool publish_success;
};

static void metal_wait_count_hook(struct pl_gpu_metal *p, void *priv)
{
    (*(int *) priv)++;
}

static void metal_publish_hook(struct pl_gpu_metal *p, void *priv)
{
    struct metal_hook_ctx *ctx = priv;
    ctx->called = true;
    if (ctx->publish_error)
        mtl_test_publish_deferred_cb_error(p);
    if (ctx->publish_success)
        mtl_test_publish_deferred_cb_success(p);
}

struct metal_wait_gate {
    pthread_mutex_t lock;
    pthread_cond_t cond;
    bool entered;
    bool released;
    bool write_done;
    bool early;
    bool missed;
};

static void metal_wait_gate_hook(struct pl_gpu_metal *p, void *priv)
{
    struct metal_wait_gate *gate = priv;
    pthread_mutex_lock(&gate->lock);
    gate->entered = true;
    pthread_cond_broadcast(&gate->cond);
    while (!gate->released)
        pthread_cond_wait(&gate->cond, &gate->lock);
    pthread_mutex_unlock(&gate->lock);
    // Publish on the render thread; all GPU state mutations stay here.
    mtl_test_publish_deferred_cb_success(p);
}

static void *metal_wait_release_thread(void *priv)
{
    struct metal_wait_gate *gate = priv;
    pthread_mutex_lock(&gate->lock);
    while (!gate->entered && !gate->write_done)
        pthread_cond_wait(&gate->cond, &gate->lock);
    if (!gate->entered) {
        gate->missed = true;
    } else {
        if (gate->write_done)
            gate->early = true;
        gate->released = true;
    }
    pthread_cond_broadcast(&gate->cond);
    pthread_mutex_unlock(&gate->lock);
    return NULL;
}

static bool metal_wait_deferred_success(struct pl_gpu_metal *p)
{
    for (int i = 0; i < 100000; i++) {
        if (mtl_test_deferred_cb_success_ready(p))
            return true;
        usleep(50);
    }
    return false;
}

static bool metal_wait_deferred_error(struct pl_gpu_metal *p)
{
    for (int i = 0; i < 100000; i++) {
        if (mtl_test_deferred_cb_error_ready(p))
            return true;
        usleep(50);
    }
    return false;
}

static void metal_error_recovery_tests(pl_log log)
{
    enum { W = 8, H = 8 };
    metal_error_classification_tests();

    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for error-recovery test - skipping\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true,
    ));
    pl_tex tex_up = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .host_writable = true,
    ));
    REQUIRE(tex && tex_up);
    pl_pass pass = metal_simple_pass(gpu);
    REQUIRE(pass);
    pl_timer timer = pl_timer_create(gpu);
    REQUIRE(timer);

    uint8_t src[W * H * 4], out[W * H * 4];
    for (int i = 0; i < (int) sizeof(src); i++)
        src[i] = (uint8_t) (i * 11 + 5);
    pl_buf srcbuf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true,
        .host_readable = true,
    ));
    pl_buf stale = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true,
        .host_readable = true,
    ));
    REQUIRE(srcbuf && stale);
    pl_buf_write(gpu, srcbuf, 0, src, sizeof(src));

    static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
    struct pl_pass_run_params rp = {
        .pass = pass,
        .target = tex,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = { 0, 0, W, H },
        .scissors = { 0, 0, W, H },
        .timer = timer,
    };

    // No recovery is reported while the GPU is healthy, and the existing
    // entry point does not consume pending recovery status.
    bool recovered = true;
    REQUIRE(pl_metal_recover_ex(m, &recovered));
    REQUIRE(!recovered);
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_NONE);
    REQUIRE(pl_metal_recover(m));
    REQUIRE(pl_metal_recover_ex(m, &recovered));
    REQUIRE(!recovered);

    // Async recoverable error covers pass, upload callback, and copy.
    struct metal_cb_ctx cb = { 0 };
    mtl_test_inject_cb_error(p, 1);
    pl_pass_run(gpu, &rp);
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex_up, .buf = srcbuf,
        .callback = metal_cb_increment, .priv = &cb,
    )));
    pl_buf_copy(gpu, stale, 0, srcbuf, 0, sizeof(src));
    pl_gpu_flush(gpu);
    REQUIRE(cb.count == 0);

    // pl_metal_recover() waits/reconciles but leaves pending status intact.
    REQUIRE(pl_metal_recover(m));
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_RECOVERED);
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_NONE);
    REQUIRE(pl_metal_recover_ex(m, &recovered));
    REQUIRE(!recovered);
    REQUIRE(!pl_gpu_is_failed(gpu));
    pl_gpu_finish(gpu);
    // Failed command buffer still runs callback cleanup but no timer sample.
    REQUIRE(cb.count == 1);
    REQUIRE(pl_timer_query(gpu, timer) == 0);

    // Failed work is never reported successful; poll returns false for
    // zero/infinite timeouts, including after finish.
    memset(out, 0, sizeof(out));
    REQUIRE(!pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out)));
    REQUIRE(!pl_buf_read(gpu, stale, 0, out, sizeof(out)));
    REQUIRE(!pl_tex_poll(gpu, tex, 0));
    REQUIRE(!pl_tex_poll(gpu, tex, UINT64_MAX));
    REQUIRE(!pl_buf_poll(gpu, stale, 0));
    REQUIRE(!pl_buf_poll(gpu, stale, UINT64_MAX));
    REQUIRE(!pl_buf_poll(gpu, srcbuf, 0));
    REQUIRE(!pl_buf_poll(gpu, srcbuf, UINT64_MAX));

    pl_pass_run(gpu, &rp);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out)));
    REQUIRE(abs((int) out[0] - 64) <= 2);
    REQUIRE(abs((int) out[1] - 128) <= 2);
    REQUIRE(abs((int) out[2] - 191) <= 2);
    REQUIRE(out[3] == 255);
    // Failed generation stays failed despite event advance.
    REQUIRE(!pl_buf_read(gpu, stale, 0, out, sizeof(out)));
    REQUIRE(!pl_buf_poll(gpu, stale, 0));
    // Host overwrite reinitializes a failed-generation buffer.
    uint8_t fresh[W * H * 4];
    for (int i = 0; i < (int) sizeof(fresh); i++)
        fresh[i] = (uint8_t) (255 - i);
    pl_buf_write(gpu, stale, 0, fresh, sizeof(fresh));
    memset(out, 0, sizeof(out));
    REQUIRE(pl_buf_read(gpu, stale, 0, out, sizeof(out)));
    REQUIRE_MEMEQ(fresh, out, sizeof(fresh));
    pl_gpu_finish(gpu);
    REQUIRE(metal_wait_timer(gpu, timer) > 0);
    REQUIRE(!pl_gpu_is_failed(gpu));
    printf("metal: async command-buffer error recovery ok\n");

    // Sync failure observed by finish; next command buffer works.
    mtl_test_inject_cb_error(p, 1);
    pl_pass_run(gpu, &rp);
    pl_gpu_finish(gpu);
    REQUIRE(!pl_gpu_is_failed(gpu));
    REQUIRE(pl_metal_recover(m));
    REQUIRE(pl_metal_recover_ex(m, &recovered));
    REQUIRE(recovered);
    REQUIRE(pl_metal_recover_ex(m, &recovered));
    REQUIRE(!recovered);
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_NONE);
    REQUIRE(pl_timer_query(gpu, timer) == 0);
    REQUIRE(!pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out)));

    pl_pass_run(gpu, &rp);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out)));
    REQUIRE(abs((int) out[0] - 64) <= 2);
    REQUIRE(abs((int) out[1] - 128) <= 2);
    REQUIRE(abs((int) out[2] - 191) <= 2);
    REQUIRE(out[3] == 255);
    pl_gpu_finish(gpu);
    REQUIRE(metal_wait_timer(gpu, timer) > 0);
    REQUIRE(!pl_gpu_is_failed(gpu));
    printf("metal: sync command-buffer error recovery ok\n");

    // Race: a later success advances the shared event past a failed
    // generation before its error publishes; must not report completion.
    pl_tex tex_race = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true,
    ));
    pl_tex tex_later = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true,
    ));
    REQUIRE(tex_race && tex_later);
    struct pl_pass_run_params rp_race = rp;
    rp_race.target = tex_race;
    rp_race.timer = NULL;
    struct pl_pass_run_params rp_later = rp;
    rp_later.target = tex_later;
    rp_later.timer = NULL;

    mtl_test_inject_deferred_cb_error(p);
    pl_pass_run(gpu, &rp_race);
    pl_gpu_flush(gpu);
    REQUIRE(metal_wait_deferred_error(p));

    pl_pass_run(gpu, &rp_later);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex_later, .ptr = out)));
    REQUIRE(abs((int) out[0] - 64) <= 2);
    // Event advanced but failed generation's error unpublished: not complete.
    REQUIRE(pl_tex_poll(gpu, tex_race, 0));
    REQUIRE(!pl_gpu_is_failed(gpu));

    mtl_test_publish_deferred_cb_error(p);
    int wait_calls = 0;
    mtl_test_set_wait_hook(p, metal_wait_count_hook, &wait_calls);
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_RECOVERED);
    REQUIRE(wait_calls == 0);
    REQUIRE(pl_metal_take_recovery(m) == PL_METAL_RECOVERY_NONE);
    mtl_test_set_wait_hook(p, NULL, NULL);
    REQUIRE(pl_metal_recover(m));
    REQUIRE(!pl_gpu_is_failed(gpu));
    REQUIRE(!pl_tex_poll(gpu, tex_race, 0));
    REQUIRE(!pl_tex_poll(gpu, tex_race, UINT64_MAX));
    REQUIRE(!pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex_race, .ptr = out)));
    pl_pass_run(gpu, &rp_later);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex_later, .ptr = out)));
    REQUIRE(abs((int) out[0] - 64) <= 2);
    pl_gpu_finish(gpu);
    pl_tex_destroy(gpu, &tex_race);
    pl_tex_destroy(gpu, &tex_later);
    printf("metal: late completion-handler error ordering ok\n");

    // Discarding pending gen2 must not mark resources terminal while
    // committed gen1 (success held) still references them over failed gen0.
    {
        pl_tex tex_g0 = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        pl_tex tex_restore = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        pl_buf race_buf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf race_order = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf race_src1 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf race_src2 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex_g0 && tex_restore && race_buf && race_order &&
                race_src1 && race_src2);
        uint8_t data1[sizeof(src)], data2[sizeof(src)];
        for (int i = 0; i < (int) sizeof(src); i++) {
            data1[i] = (uint8_t) (i + 1);
            data2[i] = (uint8_t) (255 - i);
        }
        pl_buf_write(gpu, race_src1, 0, data1, sizeof(data1));
        pl_buf_write(gpu, race_src2, 0, data2, sizeof(data2));

        // gen0: committed error, publication held.
        mtl_test_inject_deferred_cb_error(p);
        pl_tex_clear(gpu, tex_g0, (float[4]) { 1.0f, 0.0f, 0.0f, 1.0f });
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_error(p));

        // gen1: committed success touching resources, publication held.
        mtl_test_inject_deferred_cb_success(p);
        pl_buf_copy(gpu, race_buf, 0, race_src1, 0, sizeof(src));
        pl_buf_copy(gpu, race_order, 0, race_src1, 0, sizeof(src));
        pl_tex_clear(gpu, tex_restore,
                     (float[4]) { 0.25f, 0.5f, 0.75f, 1.0f });
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_success(p));
        uint64_t gen1 = p->last_committed_gen;
        uint64_t gen2 = p->current_gen;

        // pending gen2 touches same resources; recovery discards it.
        pl_buf_copy(gpu, race_buf, 0, race_src2, 0, sizeof(src));
        pl_buf_copy(gpu, race_order, 0, race_src2, 0, sizeof(src));
        pl_tex_clear(gpu, tex_restore,
                     (float[4]) { 0.1f, 0.2f, 0.3f, 1.0f });

        // Publish gen0 error and flush: gen2 is dropped and resources
        // restore to committed gen1, not terminal sentinel.
        mtl_test_publish_deferred_cb_error(p);
        pl_gpu_flush(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        struct pl_buf_metal *rbp = PL_PRIV(race_buf);
        struct pl_buf_metal *rop = PL_PRIV(race_order);
        struct pl_tex_metal *trp = PL_PRIV(tex_restore);
        REQUIRE(rbp->last_gen == gen1 && gen1 != gen2);
        REQUIRE(rop->last_gen == gen1);
        REQUIRE(trp->last_gen == gen1);
        REQUIRE(rbp->last_gen != MTL_FAILED_GEN);
        REQUIRE(trp->last_gen != MTL_FAILED_GEN);
        REQUIRE(pl_buf_poll(gpu, race_buf, 0));   // still in use (gen1)
        REQUIRE(pl_buf_poll(gpu, race_order, 0));
        REQUIRE(pl_tex_poll(gpu, tex_restore, 0));

        // Write must wait for committed gen1; state mutations stay on the
        // render thread, helper only signals once wait hook is entered.
        uint8_t fresh_data[sizeof(src)];
        for (int i = 0; i < (int) sizeof(fresh_data); i++)
            fresh_data[i] = (uint8_t) (i * 3 + 17);
        struct metal_wait_gate gate = {
            .entered = false,
            .released = false,
            .write_done = false,
            .early = false,
            .missed = false,
        };
        REQUIRE(pthread_mutex_init(&gate.lock, NULL) == 0);
        REQUIRE(pthread_cond_init(&gate.cond, NULL) == 0);
        mtl_test_set_wait_hook(p, metal_wait_gate_hook, &gate);
        pthread_t th;
        REQUIRE(pthread_create(&th, NULL, metal_wait_release_thread,
                               &gate) == 0);
        pl_buf_write(gpu, race_buf, 0, fresh_data, sizeof(fresh_data));
        pthread_mutex_lock(&gate.lock);
        gate.write_done = true;
        bool entered = gate.entered;
        bool early = gate.early;
        bool missed = gate.missed;
        pthread_cond_broadcast(&gate.cond);
        pthread_mutex_unlock(&gate.lock);
        pthread_join(th, NULL);
        REQUIRE(entered);
        REQUIRE(!early);
        REQUIRE(!missed);
        REQUIRE(!pl_gpu_is_failed(gpu));
        pthread_cond_destroy(&gate.cond);
        pthread_mutex_destroy(&gate.lock);

        // race_buf has new data; race_order has gen1 (never pending gen2).
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, race_buf, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(fresh_data, out, sizeof(fresh_data));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, race_order, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(data1, out, sizeof(data1));
        REQUIRE(!pl_buf_poll(gpu, race_buf, 0));
        REQUIRE(!pl_tex_poll(gpu, tex_restore, 0));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex_restore, .ptr = out)));
        REQUIRE(abs((int) out[0] - 64) <= 2);
        REQUIRE(abs((int) out[1] - 128) <= 2);
        REQUIRE(abs((int) out[2] - 191) <= 2);
        REQUIRE(out[3] == 255);
        pl_gpu_finish(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        pl_buf_destroy(gpu, &race_src2);
        pl_buf_destroy(gpu, &race_src1);
        pl_buf_destroy(gpu, &race_order);
        pl_buf_destroy(gpu, &race_buf);
        pl_tex_destroy(gpu, &tex_restore);
        pl_tex_destroy(gpu, &tex_g0);
        printf("metal: discarded pending gen restores committed generation ok\n");
    }

    // Error during wait discards captured pending gen and restores the
    // committed gen; wait must re-evaluate the restored stamp, not fail it.
    {
        pl_tex tex_g0 = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        pl_buf wb_poll = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf wb_read = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf ws1 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf ws2 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex_g0 && wb_poll && wb_read && ws1 && ws2);
        uint8_t d1[sizeof(src)], d2[sizeof(src)];
        for (int i = 0; i < (int) sizeof(src); i++) {
            d1[i] = (uint8_t) (i * 5 + 3);
            d2[i] = (uint8_t) (200 - i);
        }
        pl_buf_write(gpu, ws1, 0, d1, sizeof(d1));
        pl_buf_write(gpu, ws2, 0, d2, sizeof(d2));

        // gen0: committed error (unpublished).
        mtl_test_inject_deferred_cb_error(p);
        pl_tex_clear(gpu, tex_g0, (float[4]) { 0.0f, 1.0f, 0.0f, 1.0f });
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_error(p));

        // gen1: committed success on both buffers, publication held.
        mtl_test_inject_deferred_cb_success(p);
        pl_buf_copy(gpu, wb_poll, 0, ws1, 0, sizeof(src));
        pl_buf_copy(gpu, wb_read, 0, ws1, 0, sizeof(src));
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_success(p));
        uint64_t gen1 = p->last_committed_gen;
        uint64_t gen2 = p->current_gen;

        // pending gen2 touches both buffers; recovery discards it.
        pl_buf_copy(gpu, wb_poll, 0, ws2, 0, sizeof(src));
        pl_buf_copy(gpu, wb_read, 0, ws2, 0, sizeof(src));

        // Poll captures gen2; publishing gen0 error during wait discards it
        // and restores wb_poll to gen1 (in use), not terminal failure.
        struct metal_hook_ctx hctx = { .publish_error = true };
        mtl_test_set_wait_hook(p, metal_publish_hook, &hctx);
        REQUIRE(pl_buf_poll(gpu, wb_poll, 1000000));
        REQUIRE(hctx.called);
        struct pl_buf_metal *wbp = PL_PRIV(wb_poll);
        struct pl_buf_metal *wbr = PL_PRIV(wb_read);
        REQUIRE(wbp->last_gen == gen1 && gen1 != gen2);
        REQUIRE(wbp->last_gen != MTL_FAILED_GEN);
        REQUIRE(wbr->last_gen == gen1);

        // Reading restored gen1 waits for publication and returns gen1 data.
        struct metal_hook_ctx rctx = { .publish_success = true };
        mtl_test_set_wait_hook(p, metal_publish_hook, &rctx);
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, wb_read, 0, out, sizeof(out)));
        REQUIRE(rctx.called);
        REQUIRE_MEMEQ(d1, out, sizeof(d1));

        REQUIRE(!pl_buf_poll(gpu, wb_poll, 0));
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, wb_poll, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(d1, out, sizeof(d1));
        pl_gpu_finish(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        pl_buf_destroy(gpu, &ws2);
        pl_buf_destroy(gpu, &ws1);
        pl_buf_destroy(gpu, &wb_read);
        pl_buf_destroy(gpu, &wb_poll);
        pl_tex_destroy(gpu, &tex_g0);
        printf("metal: restore during resource wait retries safely ok\n");
    }

    // Late error for older generation must not poison a resource whose
    // latest committed touch is a newer success.
    {
        pl_tex tex_g0 = pl_tex_create(gpu, pl_tex_params(
            .w = 4, .h = 4, .format = rgba8,
            .renderable = true, .blit_dst = true, .host_readable = true,
        ));
        pl_buf obuf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf os0 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        pl_buf os1 = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true, .host_readable = true,
        ));
        REQUIRE(tex_g0 && obuf && os0 && os1);
        uint8_t od0[sizeof(src)], od1[sizeof(src)];
        for (int i = 0; i < (int) sizeof(src); i++) {
            od0[i] = (uint8_t) (i + 9);
            od1[i] = (uint8_t) (i * 7 + 21);
        }
        pl_buf_write(gpu, os0, 0, od0, sizeof(od0));
        pl_buf_write(gpu, os1, 0, od1, sizeof(od1));

        mtl_test_inject_deferred_cb_error(p);
        pl_buf_copy(gpu, obuf, 0, os0, 0, sizeof(src));
        pl_tex_clear(gpu, tex_g0, (float[4]) { 0.0f, 0.0f, 1.0f, 1.0f });
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_error(p));
        uint64_t gen0 = p->last_committed_gen;

        mtl_test_inject_deferred_cb_success(p);
        pl_buf_copy(gpu, obuf, 0, os1, 0, sizeof(src));
        pl_gpu_flush(gpu);
        REQUIRE(metal_wait_deferred_success(p));
        uint64_t gen1 = p->last_committed_gen;
        struct pl_buf_metal *obp = PL_PRIV(obuf);
        REQUIRE(obp->last_gen == gen1 && gen1 != gen0);
        REQUIRE(obp->committed_gen == gen0);

        mtl_test_publish_deferred_cb_success(p);
        mtl_test_publish_deferred_cb_error(p);
        REQUIRE(pl_metal_recover(m));
        REQUIRE(!pl_gpu_is_failed(gpu));
        REQUIRE(obp->last_gen != MTL_FAILED_GEN);
        REQUIRE(obp->last_gen == gen1);
        memset(out, 0, sizeof(out));
        REQUIRE(pl_buf_read(gpu, obuf, 0, out, sizeof(out)));
        REQUIRE_MEMEQ(od1, out, sizeof(od1));
        pl_gpu_finish(gpu);
        pl_buf_destroy(gpu, &os1);
        pl_buf_destroy(gpu, &os0);
        pl_buf_destroy(gpu, &obuf);
        pl_tex_destroy(gpu, &tex_g0);
        printf("metal: stale committed_gen does not over-poison ok\n");
    }

    // Repeated recoveries keep failed-gen tracking bounded.
    pl_buf persist = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true,
        .host_readable = true,
    ));
    pl_buf persist_src = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src),
        .host_writable = true,
        .host_readable = true,
    ));
    REQUIRE(persist && persist_src);
    pl_buf_write(gpu, persist_src, 0, src, sizeof(src));
    pl_buf_copy(gpu, persist, 0, persist_src, 0, sizeof(src));
    pl_gpu_finish(gpu);

    pl_tex tex_first_fail = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true,
    ));
    pl_tex tex_loop = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true,
    ));
    REQUIRE(tex_first_fail && tex_loop);
    enum { RECOVERIES = 64 };
    for (int i = 0; i < RECOVERIES; i++) {
        struct pl_pass_run_params lr = rp;
        lr.target = i == 0 ? tex_first_fail : tex_loop;
        lr.timer = NULL;
        mtl_test_inject_cb_error(p, 1);
        pl_pass_run(gpu, &lr);
        pl_gpu_finish(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        REQUIRE(pl_metal_recover_ex(m, &recovered));
        REQUIRE(recovered);
        REQUIRE(pl_metal_recover_ex(m, &recovered));
        REQUIRE(!recovered);
    }
    REQUIRE(p->num_failed_gens <= MTL_FAILED_GEN_RING);
    REQUIRE(p->num_failed_gens == MTL_FAILED_GEN_RING);
    // Failed resource stays failed after its generation is evicted.
    REQUIRE(!pl_tex_poll(gpu, tex_first_fail, 0));
    REQUIRE(!pl_tex_poll(gpu, tex_first_fail, UINT64_MAX));
    REQUIRE(!pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex_first_fail, .ptr = out)));
    // Prior successful buffer is not falsely marked failed.
    memset(out, 0, sizeof(out));
    REQUIRE(pl_buf_read(gpu, persist, 0, out, sizeof(out)));
    REQUIRE_MEMEQ(src, out, sizeof(src));
    pl_pass_run(gpu, &rp);
    memset(out, 0, sizeof(out));
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = out)));
    REQUIRE(abs((int) out[0] - 64) <= 2);
    pl_gpu_finish(gpu);
    pl_tex_destroy(gpu, &tex_first_fail);
    pl_tex_destroy(gpu, &tex_loop);
    pl_buf_destroy(gpu, &persist_src);
    pl_buf_destroy(gpu, &persist);
    printf("metal: repeated recovery with bounded failed-gen tracking ok\n");

    // Fail committed frame, publish error after an uncommitted clear;
    // swap_buffers() must discard the frame instead of presenting.
    {
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.drawableSize = CGSizeMake(16, 16);
        pl_swapchain sw = pl_metal_create_swapchain(m,
            pl_metal_swapchain_params(.layer = (__bridge void *) layer));
        REQUIRE(sw);
        struct pl_swapchain_frame frame;
        if (pl_swapchain_start_frame(sw, &frame)) {
            mtl_test_inject_deferred_cb_error(p);
            pl_tex_clear(gpu, frame.fbo,
                         (float[4]) { 0.2f, 0.4f, 0.6f, 1.0f });
            pl_gpu_flush(gpu);
            REQUIRE(metal_wait_deferred_error(p));
            pl_tex_clear(gpu, frame.fbo,
                         (float[4]) { 0.6f, 0.4f, 0.2f, 1.0f });
            mtl_test_publish_deferred_cb_error(p);
            REQUIRE(pl_swapchain_submit_frame(sw));
            pl_swapchain_swap_buffers(sw);
            REQUIRE(!pl_gpu_is_failed(gpu));
            printf("metal: swapchain failed/discarded frame drop ok\n");
        } else {
            printf("metal: no swapchain drawable in headless mode - "
                   "failed-frame drop path not exercised\n");
        }
        pl_swapchain_destroy(&sw);
    }

    pl_buf_destroy(gpu, &srcbuf);
    pl_buf_destroy(gpu, &stale);
    pl_timer_destroy(gpu, &timer);
    pl_pass_destroy(gpu, &pass);
    pl_tex_destroy(gpu, &tex_up);
    pl_tex_destroy(gpu, &tex);
    pl_metal_destroy(&m);

    // Unrecoverable device error stays sticky across recover.
    pl_metal bad = pl_metal_create(log, NULL);
    REQUIRE(bad);
    pl_gpu bgpu = bad->gpu;
    struct pl_gpu_metal *bp = PL_PRIV(bgpu);
    pl_fmt brgba8 = pl_find_named_fmt(bgpu, "rgba8");
    REQUIRE(brgba8);
    pl_tex btex = pl_tex_create(bgpu, pl_tex_params(
        .w = 4, .h = 4, .format = brgba8,
        .renderable = true, .blit_dst = true, .host_readable = true,
    ));
    REQUIRE(btex);
    // First reconcile a recoverable error without consuming its status.
    mtl_test_inject_cb_error(bp, 1);
    pl_tex_clear(bgpu, btex, (float[4]) { 0.0f, 1.0f, 0.0f, 1.0f });
    pl_gpu_finish(bgpu);
    REQUIRE(!pl_gpu_is_failed(bgpu));

    mtl_test_inject_device_error(bp);
    pl_tex_clear(bgpu, btex, (float[4]) { 1.0f, 0.0f, 0.0f, 1.0f });
    pl_gpu_flush(bgpu);
    bool brecovered = true;
    // Unrecoverable failure keeps pending status untouched for later query.
    REQUIRE(!pl_metal_recover(bad));
    REQUIRE(pl_gpu_is_failed(bgpu));
    // Pending recoverable status must not mask unrecoverable FAILED.
    REQUIRE(pl_metal_take_recovery(bad) == PL_METAL_RECOVERY_FAILED);
    REQUIRE(pl_metal_take_recovery(bad) == PL_METAL_RECOVERY_FAILED);
    REQUIRE(!pl_metal_recover_ex(bad, &brecovered));
    REQUIRE(!brecovered);
    REQUIRE(!pl_metal_recover(bad));
    REQUIRE(pl_gpu_is_failed(bgpu));
    uint8_t badpx[4 * 4 * 4] = { 0 };
    REQUIRE(!pl_tex_download(bgpu, pl_tex_transfer_params(
        .tex = btex, .ptr = badpx)));
    pl_tex_destroy(bgpu, &btex);
    pl_metal_destroy(&bad);
    printf("metal: unrecoverable device failure stays failed ok\n");
}

static pl_pass metal_cache_raster_pass_ex(pl_gpu gpu, const char *target_name,
                                         const char *frag,
                                         const struct pl_blend_params *blend,
                                         bool load_target,
                                         enum pl_prim_type prim,
                                         size_t vertex_stride,
                                         size_t attr_offset)
{
    static const char *vert =
        "#version 450\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    struct pl_vertex_attrib attr = {
        .name = "pos",
        .fmt = pl_find_named_fmt(gpu, "rg32f"),
        .offset = attr_offset,
        .location = 0,
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_RASTER,
        .glsl_shader = frag,
        .vertex_shader = vert,
        .vertex_type = prim,
        .vertex_attribs = &attr,
        .num_vertex_attribs = 1,
        .vertex_stride = vertex_stride,
        .target_format = pl_find_named_fmt(gpu, target_name),
        .blend_params = blend,
        .load_target = load_target,
    ));
}

static pl_pass metal_cache_raster_pass(pl_gpu gpu, const char *target_name,
                                       const char *frag)
{
    return metal_cache_raster_pass_ex(gpu, target_name, frag, NULL, false,
                                      PL_PRIM_TRIANGLE_LIST,
                                      2 * sizeof(float), 0);
}

static const char *metal_cache_compute_shader =
    "#version 450\n"
    "layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;\n"
    "layout(set = 0, binding = 0) buffer Buf { vec4 v; };\n"
    "layout(push_constant) uniform PC { vec4 k; } pc;\n"
    "void main() { v = pc.k; }\n";

static pl_pass metal_cache_compute_pass_ex(pl_gpu gpu, const char *desc_name,
                                           size_t push_size,
                                           enum pl_desc_access access)
{
    struct pl_desc desc = {
        .name = desc_name,
        .type = PL_DESC_BUF_STORAGE,
        .binding = 0,
        .access = access,
    };
    return pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_COMPUTE,
        .glsl_shader = metal_cache_compute_shader,
        .push_constants_size = push_size,
        .descriptors = &desc,
        .num_descriptors = 1,
    ));
}

static pl_pass metal_cache_compute_pass(pl_gpu gpu, const char *desc_name)
{
    return metal_cache_compute_pass_ex(gpu, desc_name, 16,
                                       PL_DESC_ACCESS_READWRITE);
}

static void metal_cache_render_check(pl_gpu gpu, pl_pass pass,
                                     float r, float g, float b)
{
    enum { W = 4, H = 4 };
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    pl_tex target = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = rgba8,
        .renderable = true, .host_readable = true));
    REQUIRE(target);

    static const float verts[6] = { -1, -1, 3, -1, -1, 3 };
    pl_pass_run(gpu, pl_pass_run_params(
        .pass = pass,
        .target = target,
        .vertex_count = 3,
        .vertex_data = verts,
        .viewport = {0, 0, W, H},
        .scissors = {0, 0, W, H},
    ));

    uint8_t px[W * H * 4];
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = target, .ptr = px)));
    int er = (int) (r * 255.0f + 0.5f);
    int eg = (int) (g * 255.0f + 0.5f);
    int eb = (int) (b * 255.0f + 0.5f);
    for (int i = 0; i < W * H; i++) {
        const uint8_t *p = &px[i * 4];
        REQUIRE(abs((int) p[0] - er) <= 2);
        REQUIRE(abs((int) p[1] - eg) <= 2);
        REQUIRE(abs((int) p[2] - eb) <= 2);
        REQUIRE(p[3] == 255);
    }
    pl_gpu_finish(gpu);
    pl_tex_destroy(gpu, &target);
}

#define METAL_TEST_MAX_DIRS 64
static char metal_test_dirs[METAL_TEST_MAX_DIRS][PATH_MAX];
static int metal_test_num_dirs;
static bool metal_test_atexit_set;

static void metal_cache_remove_dir(const char *dir);

static void metal_cache_remove_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                continue;
            char path[PATH_MAX];
            int n = snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
            if (n > 0 && (size_t) n < sizeof(path))
                unlink(path);
        }
        closedir(d);
    }
    rmdir(dir);
}

static void metal_test_cleanup_dirs(void)
{
    for (int i = 0; i < metal_test_num_dirs; i++)
        metal_cache_remove_dir(metal_test_dirs[i]);
    metal_test_num_dirs = 0;
}

static bool metal_test_register_dir(const char *dir)
{
    if (metal_test_num_dirs >= METAL_TEST_MAX_DIRS ||
        strlen(dir) >= PATH_MAX)
        return false;
    strcpy(metal_test_dirs[metal_test_num_dirs++], dir);
    if (!metal_test_atexit_set) {
        atexit(metal_test_cleanup_dirs);
        metal_test_atexit_set = true;
    }
    return true;
}

static bool metal_cache_temp_dir(char *buf, size_t size, const char *tag)
{
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !tmp[0])
        tmp = "/tmp";
    size_t tlen = strlen(tmp);
    bool slash = tlen && tmp[tlen - 1] == '/';
    int n = snprintf(buf, size, "%s%s%s%s-XXXXXX", tmp,
                     slash ? "" : "/", "libplacebo-metal-", tag);
    if (n < 0 || (size_t) n >= size)
        return false;
    if (!mkdtemp(buf))
        return false;
    if (!metal_test_register_dir(buf)) {
        metal_cache_remove_dir(buf);
        return false;
    }
    return true;
}

static bool metal_cache_copy_file(const char *src, const char *dst)
{
    FILE *in = fopen(src, "rb");
    if (!in)
        return false;
    FILE *out = fopen(dst, "wb");
    if (!out) {
        fclose(in);
        return false;
    }
    char buf[16384];
    size_t n;
    bool ok = true;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
        if (fwrite(buf, 1, n, out) != n) {
            ok = false;
            break;
        }
    }
    if (ferror(in))
        ok = false;
    fclose(in);
    if (fclose(out) != 0)
        ok = false;
    if (chmod(dst, 0600) != 0)
        ok = false;
    return ok;
}

static bool metal_cache_files_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb");
    FILE *fb = fopen(b, "rb");
    if (!fa || !fb) {
        if (fa)
            fclose(fa);
        if (fb)
            fclose(fb);
        return false;
    }
    char ba[4096], bb[4096];
    bool ok = true;
    for (;;) {
        size_t na = fread(ba, 1, sizeof(ba), fa);
        size_t nb = fread(bb, 1, sizeof(bb), fb);
        if (na != nb || memcmp(ba, bb, na) != 0) {
            ok = false;
            break;
        }
        if (na == 0)
            break;
    }
    if (ferror(fa) || ferror(fb))
        ok = false;
    fclose(fa);
    fclose(fb);
    return ok;
}

static int metal_cache_count_dir_entries(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d)
        return -1;
    int count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") && strcmp(de->d_name, ".."))
            count++;
    }
    closedir(d);
    return count;
}

static int metal_cache_count_archives(const char *dir)
{
    static const char prefix[] = "libplacebo-metal-";
    DIR *d = opendir(dir);
    if (!d)
        return 0;
    int count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        size_t n = strlen(de->d_name);
        if (n > strlen(prefix) + strlen(".metallib") &&
            !strncmp(de->d_name, prefix, strlen(prefix)) &&
            !strcmp(de->d_name + n - strlen(".metallib"), ".metallib"))
            count++;
    }
    closedir(d);
    return count;
}

static pl_metal metal_cache_create_gpu(pl_log log, const char *archive_dir,
                                       pl_cache *out_cache)
{
    pl_metal metal = pl_metal_create(log, NULL);
    REQUIRE(metal);
    pl_cache cache = pl_cache_create(pl_cache_params( .log = metal->gpu->log ));
    REQUIRE(cache);
    pl_gpu_set_cache(metal->gpu, cache);
    mtl_pass_cache_set_archive_dir(metal->gpu, archive_dir);
    *out_cache = cache;
    return metal;
}

static void metal_shader_cache_tests(pl_log log)
{
    static const char *frag_a =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.25, 0.5, 0.75, 1.0); }\n";
    static const char *frag_b =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.5, 0.25, 0.75, 1.0); }\n";
    static const char *frag_c =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.1, 0.2, 0.3, 1.0); }\n";

    pl_cache cache;
    pl_metal metal = metal_cache_create_gpu(log, NULL, &cache);
    pl_gpu gpu = metal->gpu;
    struct pl_gpu_metal *mp = PL_PRIV(gpu);
    struct mtl_shader_cache_stats s;

    pl_pass a1 = metal_cache_raster_pass(gpu, "rgba8", frag_a);
    REQUIRE(a1);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 1, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 2, PRIu64);
    REQUIRE_CMP(s.stage_entries, ==, 2, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 1, PRIu64);
    REQUIRE_CMP(s.pipeline_misses, ==, 1, PRIu64);
    REQUIRE_CMP(s.pipeline_hits, ==, 0, PRIu64);
    REQUIRE(!s.archive_active);

    void *stage_lib = NULL, *stage_fn = NULL;
    REQUIRE(mtl_pass_cache_test_peek_stage(gpu, &stage_lib, &stage_fn));
    REQUIRE(stage_lib && stage_fn);
    NSObject *lib_obj = (__bridge NSObject *) stage_lib;
    NSObject *fn_obj = (__bridge NSObject *) stage_fn;
    [lib_obj retain]; // test sentinels
    [fn_obj retain];
    NSUInteger lib_rc_before = [lib_obj retainCount];
    NSUInteger fn_rc_before = [fn_obj retainCount];

    NSObject *pso1 = (__bridge NSObject *)
        ((struct pl_pass_metal *) PL_PRIV(a1))->render_pso;
    [pso1 retain]; // test sentinel
    NSUInteger rc_base = [pso1 retainCount]; // cache + pass + sentinel

    pl_pass a2 = metal_cache_raster_pass(gpu, "rgba8", frag_a);
    REQUIRE(a2);
    NSObject *pso2 = (__bridge NSObject *)
        ((struct pl_pass_metal *) PL_PRIV(a2))->render_pso;
    REQUIRE(pso1 == pso2);
    REQUIRE([pso1 retainCount] == rc_base + 1);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_hits, ==, 1, PRIu64);
    REQUIRE_CMP(s.pipeline_compiles, ==, 1, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 2, PRIu64);
    REQUIRE_CMP(s.stage_lookups, ==, 2, PRIu64);

    pl_pass_destroy(gpu, &a2);
    REQUIRE([pso1 retainCount] == rc_base);
    pl_pass_destroy(gpu, &a1);
    REQUIRE([pso1 retainCount] == rc_base - 1); // sentinel + cache

    // Runtime-only pass properties must not cause PSO cache misses.
    for (int i = 0; i < 4; i++) {
        pl_pass a = metal_cache_raster_pass_ex(gpu, "rgba8", frag_a, NULL,
                                               true, PL_PRIM_TRIANGLE_STRIP,
                                               2 * sizeof(float), 0);
        REQUIRE(a);
        REQUIRE((__bridge NSObject *)
            ((struct pl_pass_metal *) PL_PRIV(a))->render_pso == pso1);
        pl_pass_destroy(gpu, &a);
    }
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_hits, ==, 5, PRIu64);
    REQUIRE_CMP(s.pipeline_compiles, ==, 1, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 2, PRIu64);

    // Different target format misses pipeline but reuses stages.
    pl_pass b = metal_cache_raster_pass(gpu, "rgba16hf", frag_a);
    REQUIRE(b);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 2, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 2, PRIu64);
    REQUIRE_CMP(s.stage_hits, ==, 2, PRIu64);
    pl_pass_destroy(gpu, &b);

    // Shader source, blend state, and vertex layout key the pipeline.
    pl_pass c = metal_cache_raster_pass(gpu, "rgba8", frag_b);
    REQUIRE(c);
    pl_pass_destroy(gpu, &c);
    pl_pass blend = metal_cache_raster_pass_ex(gpu, "rgba8", frag_a,
        &pl_alpha_overlay, true, PL_PRIM_TRIANGLE_LIST,
        2 * sizeof(float), 0);
    REQUIRE(blend);
    pl_pass_destroy(gpu, &blend);
    pl_pass stride = metal_cache_raster_pass_ex(gpu, "rgba8", frag_a, NULL,
        false, PL_PRIM_TRIANGLE_LIST, 4 * sizeof(float), 0);
    REQUIRE(stride);
    pl_pass_destroy(gpu, &stride);
    pl_pass offset = metal_cache_raster_pass_ex(gpu, "rgba8", frag_a, NULL,
        false, PL_PRIM_TRIANGLE_LIST, 4 * sizeof(float), 4);
    REQUIRE(offset);
    pl_pass_destroy(gpu, &offset);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 6, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 3, PRIu64);

    // Compute pipeline key includes threadgroup size.
    pl_pass d1 = metal_cache_compute_pass(gpu, "buf");
    REQUIRE(d1);
    struct pl_pass_metal *dm = PL_PRIV(d1);
    REQUIRE(dm->compute_threads[0] == 2);
    REQUIRE(dm->compute_threads[1] == 1);
    REQUIRE(dm->compute_threads[2] == 1);
    pl_pass_destroy(gpu, &d1);
    pl_pass d2 = metal_cache_compute_pass(gpu, "buf");
    REQUIRE(d2);
    dm = PL_PRIV(d2);
    REQUIRE(dm->compute_threads[0] == 2);
    pl_pass_destroy(gpu, &d2);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 7, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 4, PRIu64);

    // Descriptor metadata and push-constant size key the stage.
    pl_pass d3 = metal_cache_compute_pass(gpu, "other_buf");
    REQUIRE(d3);
    pl_pass_destroy(gpu, &d3);
    pl_pass d4 = metal_cache_compute_pass_ex(gpu, "buf", 32,
                                             PL_DESC_ACCESS_READWRITE);
    REQUIRE(d4);
    pl_pass_destroy(gpu, &d4);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 9, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 6, PRIu64);

    // Bumping cache key version forces recompilation.
    mtl_pass_cache_set_key_version(gpu, 3);
    pl_pass v = metal_cache_raster_pass(gpu, "rgba8", frag_a);
    REQUIRE(v);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.key_version, ==, 3, PRIu64);
    REQUIRE_CMP(s.pipeline_compiles, ==, 10, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 8, PRIu64);
    pl_pass_destroy(gpu, &v);

    // Explicit invalidation drops entries and releases cached refs.
    mtl_pass_cache_invalidate(gpu);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.stage_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.invalidations, ==, 1, PRIu64);
    REQUIRE([pso1 retainCount] == 1);
    [pso1 release];
    REQUIRE([lib_obj retainCount] >= 1 &&
            [lib_obj retainCount] < lib_rc_before);
    REQUIRE([fn_obj retainCount] >= 1 &&
            [fn_obj retainCount] < fn_rc_before);
    [lib_obj release];
    [fn_obj release];
    pl_pass inv = metal_cache_raster_pass(gpu, "rgba8", frag_a);
    REQUIRE(inv);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 11, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 10, PRIu64);
    REQUIRE_CMP(s.stage_entries, ==, 2, PRIu64);
    pl_pass_destroy(gpu, &inv);

    // Async failure flag invalidates the cache on the render thread.
    atomic_store_explicit(&mp->cb_failed->failed, 1, memory_order_release);
    REQUIRE(!metal_wait_gen(mp, mp->current_gen + 1, 0));
    REQUIRE(mp->failed && mp->is_failed);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.stage_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.invalidations, ==, 2, PRIu64);
    pl_pass fail_pass = metal_cache_raster_pass(gpu, "rgba8", frag_a);
    REQUIRE(fail_pass);
    mtl_pass_cache_get_stats(gpu, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 12, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 12, PRIu64);
    pl_pass_destroy(gpu, &fail_pass);
    pl_metal_destroy(&metal);
    pl_cache_destroy(&cache);

    // Shrink LRU capacity to two entries for the test.
    pl_metal lru_metal = metal_cache_create_gpu(log, NULL, &cache);
    pl_gpu lru = lru_metal->gpu;
    mtl_pass_cache_set_capacity_for_test(lru, 2, 2);
    pl_pass la = metal_cache_raster_pass(lru, "rgba8", frag_a);
    REQUIRE(la);
    pl_pass_destroy(lru, &la);
    pl_pass lb = metal_cache_raster_pass(lru, "rgba8", frag_b);
    REQUIRE(lb);
    pl_pass_destroy(lru, &lb);
    // Touch A so B becomes the LRU entry.
    la = metal_cache_raster_pass(lru, "rgba8", frag_a);
    REQUIRE(la);
    pl_pass_destroy(lru, &la);
    pl_pass lc = metal_cache_raster_pass(lru, "rgba8", frag_c);
    REQUIRE(lc);
    pl_pass_destroy(lru, &lc);
    mtl_pass_cache_get_stats(lru, &s);
    REQUIRE_CMP(s.pipeline_capacity, ==, 2, PRIu64);
    REQUIRE_CMP(s.stage_capacity, ==, 2, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 2, PRIu64);
    REQUIRE_CMP(s.stage_entries, ==, 2, PRIu64);
    REQUIRE_CMP(s.pipeline_compiles, ==, 3, PRIu64);
    REQUIRE(s.evictions >= 2);
    lb = metal_cache_raster_pass(lru, "rgba8", frag_b);
    REQUIRE(lb);
    pl_pass_destroy(lru, &lb);
    mtl_pass_cache_get_stats(lru, &s);
    REQUIRE_CMP(s.pipeline_compiles, ==, 4, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 2, PRIu64);
    pl_metal_destroy(&lru_metal);
    pl_cache_destroy(&cache);

    // Entry-point rename failure aborts shader compilation.
    pl_metal rename_metal = metal_cache_create_gpu(log, NULL, &cache);
    mtl_pass_cache_test_fail_next_entry_rename(rename_metal->gpu);
    pl_pass bad_rename = metal_cache_raster_pass(rename_metal->gpu, "rgba8",
                                                frag_a);
    REQUIRE(!bad_rename);
    mtl_pass_cache_get_stats(rename_metal->gpu, &s);
    REQUIRE_CMP(s.stage_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.library_compiles, ==, 0, PRIu64);
    REQUIRE_CMP(s.pipeline_compiles, ==, 0, PRIu64);
    pl_pass good_rename = metal_cache_raster_pass(rename_metal->gpu, "rgba8",
                                                  frag_a);
    REQUIRE(good_rename);
    pl_pass_destroy(rename_metal->gpu, &good_rename);
    pl_metal_destroy(&rename_metal);
    pl_cache_destroy(&cache);
    printf("metal: compiled shader/pipeline cache tests ok\n");
}

static void metal_archive_cache_tests(pl_log log)
{
    static const char *frag_a =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.25, 0.5, 0.75, 1.0); }\n";
    static const char *frag_b =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.5, 0.25, 0.75, 1.0); }\n";

    char dir1[PATH_MAX], dir2[PATH_MAX];
    REQUIRE(metal_cache_temp_dir(dir1, sizeof(dir1), "archive-a"));
    REQUIRE(metal_cache_temp_dir(dir2, sizeof(dir2), "archive-b"));

    struct mtl_shader_cache_stats s;

    // Persistence, invalidation, and concurrent reopen.
    pl_cache c1;
    pl_metal m1 = metal_cache_create_gpu(log, dir1, &c1);
    pl_pass p1 = metal_cache_raster_pass(m1->gpu, "rgba8", frag_a);
    REQUIRE(p1);
    mtl_pass_cache_get_stats(m1->gpu, &s);
    REQUIRE(s.archive_active);
    REQUIRE(s.archive_adds >= 1);
    REQUIRE_CMP(s.archive_loads, ==, 0, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE_CMP(s.archive_saves, ==, 0, PRIu64);

    const char *path1_c = mtl_pass_cache_archive_path(m1->gpu);
    REQUIRE(path1_c);
    char *path1 = strdup(path1_c);
    REQUIRE(strstr(path1, dir1) != NULL);
    REQUIRE(strstr(path1, "libplacebo-metal-v2-k2-msl") != NULL);
    REQUIRE(strstr(path1, "-lang") != NULL);
    REQUIRE(strstr(path1, "-spvc") != NULL);
    REQUIRE(strstr(path1, "-os") != NULL);

    pl_pass p1_hit = metal_cache_raster_pass(m1->gpu, "rgba8", frag_a);
    REQUIRE(p1_hit);
    metal_cache_render_check(m1->gpu, p1_hit, 0.25f, 0.5f, 0.75f);
    pl_pass_destroy(m1->gpu, &p1_hit);
    pl_pass_destroy(m1->gpu, &p1);
    pl_pass p1_b = metal_cache_raster_pass(m1->gpu, "rgba8", frag_b);
    REQUIRE(p1_b);
    pl_pass_destroy(m1->gpu, &p1_b);
    pl_pass p1_c = metal_cache_compute_pass(m1->gpu, "buf");
    REQUIRE(p1_c);
    pl_pass_destroy(m1->gpu, &p1_c);
    mtl_pass_cache_get_stats(m1->gpu, &s);
    REQUIRE(s.archive_adds >= 3);

    // Invalidation preserves and serializes the dirty archive.
    mtl_pass_cache_invalidate(m1->gpu);
    mtl_pass_cache_get_stats(m1->gpu, &s);
    REQUIRE_CMP(s.stage_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.pipeline_entries, ==, 0, PRIu64);
    REQUIRE_CMP(s.invalidations, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_saves, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(s.archive_active);
    REQUIRE(access(path1, F_OK) == 0);
    struct stat st;
    REQUIRE(stat(path1, &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);
    REQUIRE(st.st_size > 0);
    char lockpath[PATH_MAX];
    int lock_len = snprintf(lockpath, sizeof(lockpath),
                            "%s/.libplacebo-metal.lock", dir1);
    REQUIRE(lock_len > 0 && (size_t) lock_len < sizeof(lockpath));
    REQUIRE(stat(lockpath, &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);
    pl_metal_destroy(&m1);
    pl_cache_destroy(&c1);

    // Two GPUs share an archive; an external writer changes the file and
    // both must skip saving rather than overwrite or delete it.
    pl_cache c2, c3, c4;
    pl_metal m2 = metal_cache_create_gpu(log, dir1, &c2);
    pl_metal m3 = metal_cache_create_gpu(log, dir1, &c3);
    pl_pass p2 = metal_cache_raster_pass(m2->gpu, "rgba8", frag_b);
    REQUIRE(p2);
    mtl_pass_cache_get_stats(m2->gpu, &s);
    REQUIRE(s.archive_active);
    REQUIRE_CMP(s.archive_loads, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(strcmp(mtl_pass_cache_archive_path(m2->gpu), path1) == 0);
    pl_pass p2_hit = metal_cache_raster_pass(m2->gpu, "rgba8", frag_b);
    REQUIRE(p2_hit);
    metal_cache_render_check(m2->gpu, p2_hit, 0.5f, 0.25f, 0.75f);
    pl_pass_destroy(m2->gpu, &p2_hit);
    pl_pass_destroy(m2->gpu, &p2);
    pl_pass p2_c = metal_cache_compute_pass(m2->gpu, "buf");
    REQUIRE(p2_c);
    pl_pass_destroy(m2->gpu, &p2_c);

    pl_pass p3 = metal_cache_raster_pass(m3->gpu, "rgba8", frag_a);
    REQUIRE(p3);
    mtl_pass_cache_get_stats(m3->gpu, &s);
    REQUIRE_CMP(s.archive_loads, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(strcmp(mtl_pass_cache_archive_path(m3->gpu), path1) == 0);
    pl_pass_destroy(m3->gpu, &p3);

    char backup[PATH_MAX];
    int backup_len = snprintf(backup, sizeof(backup), "%s/good.backup", dir1);
    REQUIRE(backup_len > 0 && (size_t) backup_len < sizeof(backup));
    REQUIRE(metal_cache_copy_file(path1, backup));

    FILE *ext = fopen(path1, "wb");
    REQUIRE(ext);
    REQUIRE(fwrite("external update", 1, 15, ext) == 15);
    fclose(ext);

    mtl_pass_cache_invalidate(m2->gpu);
    mtl_pass_cache_get_stats(m2->gpu, &s);
    REQUIRE_CMP(s.archive_saves, ==, 0, PRIu64);
    REQUIRE_CMP(s.archive_conflicts, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(stat(path1, &st) == 0 && st.st_size == 15);

    mtl_pass_cache_invalidate(m3->gpu);
    mtl_pass_cache_get_stats(m3->gpu, &s);
    REQUIRE_CMP(s.archive_saves, ==, 0, PRIu64);
    REQUIRE_CMP(s.archive_conflicts, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(stat(path1, &st) == 0 && st.st_size == 15);
    // Detach caches so destroy does not serialize over the external file.
    pl_gpu_set_cache(m2->gpu, NULL);
    pl_cache_destroy(&c2);
    pl_metal_destroy(&m2);
    pl_gpu_set_cache(m3->gpu, NULL);
    pl_cache_destroy(&c3);
    pl_metal_destroy(&m3);

    REQUIRE(rename(backup, path1) == 0);
    pl_metal m4 = metal_cache_create_gpu(log, dir1, &c4);
    pl_pass p4 = metal_cache_raster_pass(m4->gpu, "rgba8", frag_a);
    REQUIRE(p4);
    mtl_pass_cache_get_stats(m4->gpu, &s);
    REQUIRE_CMP(s.archive_loads, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(strcmp(mtl_pass_cache_archive_path(m4->gpu), path1) == 0);
    pl_pass_destroy(m4->gpu, &p4);
    pl_gpu_set_cache(m4->gpu, NULL);
    pl_cache_destroy(&c4);
    pl_metal_destroy(&m4);

    // Versioned identity, corrupt fallback, and pruning.
    pl_cache ca;
    pl_metal ma = metal_cache_create_gpu(log, dir2, &ca);
    pl_pass pa = metal_cache_raster_pass(ma->gpu, "rgba8", frag_a);
    REQUIRE(pa);
    pl_pass_destroy(ma->gpu, &pa);
    const char *patha_c = mtl_pass_cache_archive_path(ma->gpu);
    REQUIRE(patha_c);
    char *patha = strdup(patha_c);
    pl_metal_destroy(&ma);
    pl_cache_destroy(&ca);
    REQUIRE(access(patha, F_OK) == 0);
    REQUIRE(stat(patha, &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);
    off_t size_a = st.st_size;

    pl_cache cb;
    pl_metal mb = metal_cache_create_gpu(log, dir2, &cb);
    mtl_pass_cache_set_key_version(mb->gpu, 3);
    pl_pass pb = metal_cache_raster_pass(mb->gpu, "rgba8", frag_b);
    REQUIRE(pb);
    const char *pathb_c = mtl_pass_cache_archive_path(mb->gpu);
    REQUIRE(pathb_c);
    char *pathb = strdup(pathb_c);
    REQUIRE(strcmp(patha, pathb) != 0);
    pl_pass_destroy(mb->gpu, &pb);
    pl_metal_destroy(&mb);
    pl_cache_destroy(&cb);
    REQUIRE(access(pathb, F_OK) == 0);
    REQUIRE(stat(pathb, &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);

    FILE *fp = fopen(pathb, "wb");
    REQUIRE(fp);
    REQUIRE(fwrite("not a metal archive", 1, 19, fp) == 19);
    fclose(fp);
    for (int i = 0; i < 10; i++) {
        char dummy[PATH_MAX];
        int dummy_len = snprintf(dummy, sizeof(dummy),
                                 "%s/libplacebo-metal-old-%02d.metallib",
                                 dir2, i);
        REQUIRE(dummy_len > 0 && (size_t) dummy_len < sizeof(dummy));
        fp = fopen(dummy, "wb");
        REQUIRE(fp);
        REQUIRE(fwrite("dummy", 1, 5, fp) == 5);
        fclose(fp);
        chmod(dummy, 0600);
        struct timeval times[2] = { { 1, 0 }, { 1, 0 } };
        REQUIRE(utimes(dummy, times) == 0);
    }

    pl_cache cc;
    pl_metal mc = metal_cache_create_gpu(log, dir2, &cc);
    mtl_pass_cache_set_key_version(mc->gpu, 3);
    pl_pass pc = metal_cache_raster_pass(mc->gpu, "rgba8", frag_b);
    REQUIRE(pc);
    mtl_pass_cache_get_stats(mc->gpu, &s);
    REQUIRE(s.archive_active);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE_CMP(s.archive_loads, ==, 0, PRIu64);
    REQUIRE(strcmp(mtl_pass_cache_archive_path(mc->gpu), pathb) == 0);
    pl_pass_destroy(mc->gpu, &pc);

    mtl_pass_cache_invalidate(mc->gpu);
    mtl_pass_cache_get_stats(mc->gpu, &s);
    REQUIRE_CMP(s.archive_saves, ==, 1, PRIu64);
    REQUIRE(access(pathb, F_OK) == 0);
    REQUIRE(stat(pathb, &st) == 0);
    REQUIRE((st.st_mode & 0777) == 0600);
    REQUIRE(st.st_size > 19);
    // Corrupt fallback preserves the good archive; pruning stays bounded.
    REQUIRE(access(patha, F_OK) == 0);
    REQUIRE(stat(patha, &st) == 0);
    REQUIRE(st.st_size == size_a);
    REQUIRE(metal_cache_count_archives(dir2) <= 8);
    pl_gpu_set_cache(mc->gpu, NULL);
    pl_cache_destroy(&cc);
    pl_metal_destroy(&mc);

    pl_cache cd;
    pl_metal md = metal_cache_create_gpu(log, dir2, &cd);
    pl_pass pd = metal_cache_raster_pass(md->gpu, "rgba8", frag_a);
    REQUIRE(pd);
    mtl_pass_cache_get_stats(md->gpu, &s);
    REQUIRE_CMP(s.archive_loads, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    REQUIRE(strcmp(mtl_pass_cache_archive_path(md->gpu), patha) == 0);
    pl_pass_destroy(md->gpu, &pd);
    pl_gpu_set_cache(md->gpu, NULL);
    pl_cache_destroy(&cd);
    pl_metal_destroy(&md);

    free(path1);
    free(patha);
    free(pathb);
    metal_cache_remove_dir(dir1);
    metal_cache_remove_dir(dir2);
    printf("metal: archive persistence/corruption/pruning tests ok\n");
}

static void metal_archive_safety_tests(pl_log log)
{
    static const char *frag_a =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.25, 0.5, 0.75, 1.0); }\n";
    static const char *frag_b =
        "#version 450\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() { color = vec4(0.5, 0.25, 0.75, 1.0); }\n";
    struct mtl_shader_cache_stats s;
    char dir[PATH_MAX], backup[PATH_MAX], path_copy[PATH_MAX];
    struct stat st;

    // Tainted archives are never serialized.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "taint"));
    pl_cache cache;
    pl_metal metal = metal_cache_create_gpu(log, dir, &cache);
    pl_pass pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    const char *archive_path = mtl_pass_cache_archive_path(metal->gpu);
    REQUIRE(archive_path);
    REQUIRE(strlen(archive_path) < sizeof(path_copy));
    strcpy(path_copy, archive_path);
    mtl_pass_cache_invalidate(metal->gpu);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE_CMP(s.archive_saves, ==, 1, PRIu64);
    REQUIRE(access(path_copy, F_OK) == 0);
    int backup_len = snprintf(backup, sizeof(backup), "%s/good.backup", dir);
    REQUIRE(backup_len > 0 && (size_t) backup_len < sizeof(backup));
    REQUIRE(metal_cache_copy_file(path_copy, backup));
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);

    pl_metal metal2 = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal2->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal2->gpu, &pass);
    mtl_pass_cache_get_stats(metal2->gpu, &s);
    REQUIRE_CMP(s.archive_loads, ==, 1, PRIu64);
    REQUIRE_CMP(s.archive_errors, ==, 0, PRIu64);
    uint64_t adds_before = s.archive_adds;
    mtl_pass_cache_test_fail_next_archive_add(metal2->gpu);
    pass = metal_cache_raster_pass(metal2->gpu, "rgba8", frag_b);
    REQUIRE(pass);
    pl_pass_destroy(metal2->gpu, &pass);
    mtl_pass_cache_get_stats(metal2->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(mtl_pass_cache_archive_path(metal2->gpu) == NULL);
    REQUIRE_CMP(s.archive_adds, ==, adds_before, PRIu64);
    mtl_pass_cache_invalidate(metal2->gpu);
    mtl_pass_cache_get_stats(metal2->gpu, &s);
    REQUIRE_CMP(s.archive_saves, ==, 0, PRIu64);
    REQUIRE_CMP(s.archive_conflicts, ==, 0, PRIu64);
    REQUIRE(metal_cache_files_equal(path_copy, backup));
    // Keep cache attached through destroy to verify no teardown save.
    pl_metal_destroy(&metal2);
    REQUIRE(metal_cache_files_equal(path_copy, backup));
    pl_cache_destroy(&cache);
    metal_cache_remove_dir(dir);

    // Unsafe archive directory mode is rejected.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "badmode"));
    REQUIRE(chmod(dir, 0755) == 0);
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(mtl_pass_cache_archive_path(metal->gpu) == NULL);
    REQUIRE(metal_cache_count_dir_entries(dir) == 0);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    REQUIRE(chmod(dir, 0700) == 0);
    metal_cache_remove_dir(dir);

    // Unsafe PL_METAL_ARCHIVE_DIR environment values are rejected.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "envbad"));
    REQUIRE(chmod(dir, 0770) == 0);
    REQUIRE(setenv("PL_METAL_ARCHIVE_DIR", dir, 1) == 0);
    metal = pl_metal_create(log, NULL);
    REQUIRE(metal);
    cache = pl_cache_create(pl_cache_params( .log = metal->gpu->log ));
    REQUIRE(cache);
    pl_gpu_set_cache(metal->gpu, cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(metal_cache_count_dir_entries(dir) == 0);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    REQUIRE(chmod(dir, 0700) == 0);
    metal_cache_remove_dir(dir);

    char relname[128];
    snprintf(relname, sizeof(relname), "libplacebo-relative-%d", (int) getpid());
    REQUIRE(setenv("PL_METAL_ARCHIVE_DIR", relname, 1) == 0);
    metal = pl_metal_create(log, NULL);
    REQUIRE(metal);
    cache = pl_cache_create(pl_cache_params( .log = metal->gpu->log ));
    REQUIRE(cache);
    pl_gpu_set_cache(metal->gpu, cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(access(relname, F_OK) != 0);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    unsetenv("PL_METAL_ARCHIVE_DIR");

    // Symlinked archive directory is rejected.
    char parent[PATH_MAX], target[PATH_MAX], link[PATH_MAX];
    REQUIRE(metal_cache_temp_dir(parent, sizeof(parent), "symparent"));
    REQUIRE(metal_cache_temp_dir(target, sizeof(target), "symtarget"));
    int link_len = snprintf(link, sizeof(link), "%s/link", parent);
    REQUIRE(link_len > 0 && (size_t) link_len < sizeof(link));
    REQUIRE(symlink(target, link) == 0);
    metal = metal_cache_create_gpu(log, link, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(lstat(link, &st) == 0 && S_ISLNK(st.st_mode));
    REQUIRE(metal_cache_count_dir_entries(target) == 0);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    metal_cache_remove_dir(parent);
    metal_cache_remove_dir(target);

    // Symlinked archive file is rejected and untouched.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "symfile"));
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    archive_path = mtl_pass_cache_archive_path(metal->gpu);
    REQUIRE(archive_path && strlen(archive_path) < sizeof(path_copy));
    strcpy(path_copy, archive_path);
    mtl_pass_cache_invalidate(metal->gpu);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);

    char real_file[PATH_MAX];
    int real_len = snprintf(real_file, sizeof(real_file), "%s/real.bin", dir);
    REQUIRE(real_len > 0 && (size_t) real_len < sizeof(real_file));
    REQUIRE(metal_cache_copy_file(path_copy, real_file));
    REQUIRE(unlink(path_copy) == 0);
    REQUIRE(symlink(real_file, path_copy) == 0);
    REQUIRE(stat(real_file, &st) == 0);
    off_t real_size = st.st_size;
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(lstat(path_copy, &st) == 0 && S_ISLNK(st.st_mode));
    REQUIRE(stat(real_file, &st) == 0 && st.st_size == real_size);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    metal_cache_remove_dir(dir);

    // FIFO at archive path is rejected without blocking.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "fifo"));
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    archive_path = mtl_pass_cache_archive_path(metal->gpu);
    REQUIRE(archive_path && strlen(archive_path) < sizeof(path_copy));
    strcpy(path_copy, archive_path);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    REQUIRE(mkfifo(path_copy, 0600) == 0);
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(lstat(path_copy, &st) == 0 && S_ISFIFO(st.st_mode));
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    metal_cache_remove_dir(dir);

    // Existing archive with unsafe permissions is rejected.
    REQUIRE(metal_cache_temp_dir(dir, sizeof(dir), "filemode"));
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    archive_path = mtl_pass_cache_archive_path(metal->gpu);
    REQUIRE(archive_path && strlen(archive_path) < sizeof(path_copy));
    strcpy(path_copy, archive_path);
    mtl_pass_cache_invalidate(metal->gpu);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    REQUIRE(chmod(path_copy, 0644) == 0);
    metal = metal_cache_create_gpu(log, dir, &cache);
    pass = metal_cache_raster_pass(metal->gpu, "rgba8", frag_a);
    REQUIRE(pass);
    pl_pass_destroy(metal->gpu, &pass);
    mtl_pass_cache_get_stats(metal->gpu, &s);
    REQUIRE(s.archive_errors >= 1);
    REQUIRE(!s.archive_active);
    REQUIRE(stat(path_copy, &st) == 0 && (st.st_mode & 0777) == 0644);
    pl_gpu_set_cache(metal->gpu, NULL);
    pl_cache_destroy(&cache);
    pl_metal_destroy(&metal);
    metal_cache_remove_dir(dir);

    printf("metal: archive safety/security tests ok\n");
}

static void metal_partial_init_destroy_test(void)
{
    // Init-error teardown: destroy must unlock initialized locks first.
    struct pl_gpu_t *gpu = pl_zalloc_obj(NULL, gpu, struct pl_gpu_metal);
    REQUIRE(gpu);
    struct pl_gpu_metal *p = PL_PRIV(gpu);
    pl_mutex_init_type(&p->lock, PL_MUTEX_RECURSIVE);
    pl_mutex_init(&p->callback_lock);
    pl_mutex_init(&p->ops_lock);
    pl_assert(!pl_cond_init(&p->ops_cond));
    p->lock_depth = 0;
    p->active_ops = 0;
    mtl_gpu_destroy(gpu);
    printf("metal: partial-init destroy path ok\n");
}

// ---- thread-safety regression tests ---------------------------------------

#define METAL_TEST_THREADS 4

struct metal_mt_cb {
    pl_gpu gpu;
    _Atomic int expected;
    _Atomic int calls;
    _Atomic int active;
    _Atomic int overlaps;
    _Atomic int errors;
};

static void metal_mt_callback(void *priv)
{
    struct metal_mt_cb *cb = priv;
    if (atomic_fetch_add_explicit(&cb->active, 1, memory_order_acq_rel) != 0)
        atomic_fetch_add_explicit(&cb->overlaps, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&cb->calls, 1, memory_order_relaxed);
    // Callbacks run outside the GPU lock; re-enter the API.
    pl_buf tmp = pl_buf_create(cb->gpu, pl_buf_params(
        .size = 16, .host_writable = true, .host_readable = true));
    if (!tmp || pl_gpu_is_failed(cb->gpu))
        atomic_fetch_add_explicit(&cb->errors, 1, memory_order_relaxed);
    if (tmp)
        pl_buf_destroy(cb->gpu, &tmp);
    sched_yield();
    atomic_fetch_sub_explicit(&cb->active, 1, memory_order_acq_rel);
}

struct metal_resource_args {
    pl_gpu gpu;
    int id;
    int iters;
    struct metal_mt_cb *cb;
    _Atomic int *errors;
};

static void *metal_resource_worker(void *arg)
{
    struct metal_resource_args *a = arg;
    pl_fmt rgba8 = pl_find_named_fmt(a->gpu, "rgba8");
    enum { W = 8, H = 8, SIZE = W * H * 4 };

    for (int it = 0; it < a->iters; it++) {
        uint8_t src[SIZE], dst[SIZE];
        for (int i = 0; i < SIZE; i++)
            src[i] = (uint8_t) (a->id * 37 + it * 13 + i * 7);

        pl_tex tex = pl_tex_create(a->gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_writable = true, .blit_src = true));
        pl_tex dst_tex = pl_tex_create(a->gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .host_readable = true, .blit_dst = true));
        pl_buf buf = pl_buf_create(a->gpu, pl_buf_params(
            .size = SIZE, .host_writable = true, .host_readable = true));

        bool ok = tex && dst_tex && buf;
        if (ok) {
            pl_buf_write(a->gpu, buf, 0, src, SIZE);
            ok = pl_tex_upload(a->gpu, pl_tex_transfer_params(
                .tex = tex, .buf = buf,
                .callback = metal_mt_callback, .priv = a->cb));
            if (ok)
                atomic_fetch_add_explicit(&a->cb->expected, 1,
                                          memory_order_relaxed);
            // Destroy source while callback is pending.
            pl_buf_destroy(a->gpu, &buf);

            pl_tex_blit(a->gpu, pl_tex_blit_params(
                .src = tex, .dst = dst_tex,
                .src_rc = {0, 0, 0, W, H, 1},
                .dst_rc = {0, 0, 0, W, H, 1}));

            if (it & 1)
                pl_gpu_flush(a->gpu);
            (void) pl_tex_poll(a->gpu, dst_tex, 0);

            memset(dst, 0, sizeof(dst));
            bool got = pl_tex_download(a->gpu, pl_tex_transfer_params(
                .tex = dst_tex, .ptr = dst));
            if (!got || memcmp(src, dst, sizeof(src)) != 0)
                ok = false;
        }
        if (!ok)
            atomic_fetch_add_explicit(a->errors, 1, memory_order_relaxed);
        if (tex)
            pl_tex_destroy(a->gpu, &tex);
        if (dst_tex)
            pl_tex_destroy(a->gpu, &dst_tex);
        if (buf)
            pl_buf_destroy(a->gpu, &buf);
    }
    return NULL;
}

struct metal_pass_args {
    pl_gpu gpu;
    pl_pass pass;
    pl_timer shared_timer;
    int id;
    int iters;
    _Atomic int *errors;
};

static void *metal_pass_worker(void *arg)
{
    struct metal_pass_args *a = arg;
    static const float verts[6] = { -1, -1, 3, -1, -1, 3 };
    pl_fmt rgba8 = pl_find_named_fmt(a->gpu, "rgba8");
    enum { W = 8, H = 8 };

    for (int it = 0; it < a->iters; it++) {
        pl_tex target = pl_tex_create(a->gpu, pl_tex_params(
            .w = W, .h = H, .format = rgba8,
            .renderable = true, .host_readable = true));
        pl_timer local = (it & 1) ? pl_timer_create(a->gpu) : NULL;
        bool ok = target && (!(it & 1) || local);
        if (ok) {
            pl_pass_run(a->gpu, pl_pass_run_params(
                .pass = a->pass,
                .target = target,
                .vertex_count = 3,
                .vertex_data = verts,
                .viewport = {0, 0, W, H},
                .scissors = {0, 0, W, H},
                .timer = (it & 1) ? local : a->shared_timer));
            // Destroy local timers in flight; query shared timer concurrently.
            if (it & 1)
                pl_timer_destroy(a->gpu, &local);
            else
                (void) pl_timer_query(a->gpu, a->shared_timer);
            if (!(it % 3))
                pl_gpu_flush(a->gpu);

            uint8_t px[W * H * 4];
            bool got = pl_tex_download(a->gpu, pl_tex_transfer_params(
                .tex = target, .ptr = px));
            if (!got ||
                abs((int) px[0] - 64) > 2 || abs((int) px[1] - 128) > 2 ||
                abs((int) px[2] - 191) > 2 || px[3] != 255)
            {
                ok = false;
            }
        }
        if (!ok)
            atomic_fetch_add_explicit(a->errors, 1, memory_order_relaxed);
        if (local)
            pl_timer_destroy(a->gpu, &local);
        if (target)
            pl_tex_destroy(a->gpu, &target);
    }
    return NULL;
}

struct metal_sw_render_args {
    pl_swapchain sw;
    pl_gpu gpu;
    int iters;
    _Atomic int *frames;
    _Atomic int *errors;
};

static void *metal_sw_render_worker(void *arg)
{
    struct metal_sw_render_args *a = arg;
    for (int i = 0; i < a->iters; i++) {
        struct pl_swapchain_frame frame;
        if (!pl_swapchain_start_frame(a->sw, &frame)) {
            sched_yield();
            continue;
        }
        pl_tex_clear(a->gpu, frame.fbo, (float[4]) {0.1f, 0.2f, 0.3f, 1.0f});
        if (!pl_swapchain_submit_frame(a->sw)) {
            atomic_fetch_add_explicit(a->errors, 1, memory_order_relaxed);
            continue;
        }
        pl_swapchain_swap_buffers(a->sw);
        atomic_fetch_add_explicit(a->frames, 1, memory_order_relaxed);
    }
    return NULL;
}

struct metal_sw_hint_args {
    pl_swapchain sw;
    int depth;
    int iters;
    _Atomic int *errors;
};

static void *metal_sw_hint_worker(void *arg)
{
    struct metal_sw_hint_args *a = arg;
    for (int i = 0; i < a->iters; i++) {
        struct pl_color_space cs = (i & 1)
            ? pl_color_space_srgb
            : (struct pl_color_space) {
                .primaries = PL_COLOR_PRIM_DISPLAY_P3,
                .transfer = PL_COLOR_TRC_SRGB,
            };
        pl_swapchain_colorspace_hint(a->sw, &cs);
        if (pl_swapchain_latency(a->sw) != a->depth)
            atomic_fetch_add_explicit(a->errors, 1, memory_order_relaxed);
        sched_yield();
    }
    return NULL;
}

static void metal_thread_safety_tests(pl_gpu gpu, pl_metal metal)
{
    REQUIRE(gpu->limits.thread_safe);

    // Concurrent resources, transfers, callbacks and destroy ordering.
    {
        struct metal_mt_cb cb = { .gpu = gpu };
        _Atomic int errors = 0;
        pthread_t th[METAL_TEST_THREADS];
        struct metal_resource_args args[METAL_TEST_THREADS];
        for (int i = 0; i < METAL_TEST_THREADS; i++) {
            args[i] = (struct metal_resource_args) {
                .gpu = gpu, .id = i, .iters = 4,
                .cb = &cb, .errors = &errors,
            };
            REQUIRE(!pthread_create(&th[i], NULL, metal_resource_worker,
                                    &args[i]));
        }
        for (int i = 0; i < METAL_TEST_THREADS; i++)
            REQUIRE(!pthread_join(th[i], NULL));
        pl_gpu_finish(gpu);
        REQUIRE(atomic_load(&errors) == 0);
        REQUIRE(atomic_load(&cb.expected) == METAL_TEST_THREADS * 4);
        REQUIRE(atomic_load(&cb.calls) == atomic_load(&cb.expected));
        REQUIRE(atomic_load(&cb.overlaps) == 0);
        REQUIRE(atomic_load(&cb.errors) == 0);
        printf("metal: concurrent resource/callback stress ok\n");
    }

    // Concurrent pass runs and timer lifecycle.
    {
        pl_pass pass = metal_simple_pass(gpu);
        REQUIRE(pass);
        pl_timer shared_timer = pl_timer_create(gpu);
        REQUIRE(shared_timer);
        _Atomic int errors = 0;
        pthread_t th[METAL_TEST_THREADS];
        struct metal_pass_args args[METAL_TEST_THREADS];
        for (int i = 0; i < METAL_TEST_THREADS; i++) {
            args[i] = (struct metal_pass_args) {
                .gpu = gpu, .pass = pass, .shared_timer = shared_timer,
                .id = i, .iters = 4, .errors = &errors,
            };
            REQUIRE(!pthread_create(&th[i], NULL, metal_pass_worker,
                                    &args[i]));
        }
        for (int i = 0; i < METAL_TEST_THREADS; i++)
            REQUIRE(!pthread_join(th[i], NULL));
        pl_gpu_finish(gpu);
        REQUIRE(atomic_load(&errors) == 0);
        REQUIRE(metal_wait_timer(gpu, shared_timer) > 0);
        while (pl_timer_query(gpu, shared_timer))
            ;
        pl_timer_destroy(gpu, &shared_timer);
        pl_pass_destroy(gpu, &pass);
        printf("metal: concurrent pass/timer stress ok\n");
    }

    // Concurrent swapchain presentation and config queries.
    {
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.drawableSize = CGSizeMake(32, 32);
        pl_swapchain sw = pl_metal_create_swapchain(metal,
            pl_metal_swapchain_params(
                .layer = (__bridge void *) layer,
                .swapchain_depth = 2));
        REQUIRE(sw);

        _Atomic int frames = 0, errors = 0;
        pthread_t render_th, hint_th, hint2_th;
        struct metal_sw_render_args rargs = {
            .sw = sw, .gpu = gpu, .iters = 8,
            .frames = &frames, .errors = &errors,
        };
        struct metal_sw_hint_args hargs = {
            .sw = sw, .depth = 2, .iters = 64, .errors = &errors,
        };
        REQUIRE(!pthread_create(&render_th, NULL,
                                metal_sw_render_worker, &rargs));
        REQUIRE(!pthread_create(&hint_th, NULL,
                                metal_sw_hint_worker, &hargs));
        REQUIRE(!pthread_create(&hint2_th, NULL,
                                metal_sw_hint_worker, &hargs));
        REQUIRE(!pthread_join(render_th, NULL));
        REQUIRE(!pthread_join(hint_th, NULL));
        REQUIRE(!pthread_join(hint2_th, NULL));
        REQUIRE(atomic_load(&errors) == 0);
        pl_swapchain_destroy(&sw);
        printf("metal: concurrent swapchain stress ok (%d frames)\n",
               atomic_load(&frames));
    }
}


// ---- callback/teardown/swapchain regression tests -------------------------

static bool metal_wait_flag(pthread_mutex_t *mu, pthread_cond_t *cv,
                            _Atomic int *flag, int timeout_ms)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long) (timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(mu);
    while (!atomic_load_explicit(flag, memory_order_acquire)) {
        if (pthread_cond_timedwait(cv, mu, &ts) == ETIMEDOUT)
            break;
    }
    bool ok = atomic_load_explicit(flag, memory_order_acquire);
    pthread_mutex_unlock(mu);
    return ok;
}

static void metal_signal_flag(pthread_mutex_t *mu, pthread_cond_t *cv,
                              _Atomic int *flag)
{
    pthread_mutex_lock(mu);
    atomic_store_explicit(flag, 1, memory_order_release);
    pthread_cond_broadcast(cv);
    pthread_mutex_unlock(mu);
}

struct metal_blocking_cb {
    pl_gpu gpu;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic int callback_started;
    _Atomic int callback_done;
    _Atomic int worker_done;
    _Atomic int errors;
};

static void metal_blocking_cb_cb(void *priv)
{
    struct metal_blocking_cb *c = priv;
    metal_signal_flag(&c->mu, &c->cv, &c->callback_started);
    if (!metal_wait_flag(&c->mu, &c->cv, &c->worker_done, 5000))
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    atomic_store_explicit(&c->callback_done, 1, memory_order_release);
}

static void *metal_gpu_worker(void *arg)
{
    struct metal_blocking_cb *c = arg;
    if (!metal_wait_flag(&c->mu, &c->cv, &c->callback_started, 5000)) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        return NULL;
    }

    pl_buf buf = pl_buf_create(c->gpu, pl_buf_params(
        .size = 32, .host_writable = true, .host_readable = true));
    bool ok = buf != NULL;
    uint32_t in[8], out[8];
    for (int i = 0; i < 8; i++)
        in[i] = (uint32_t) (i * 17 + 3);
    if (ok) {
        pl_buf_write(c->gpu, buf, 0, in, sizeof(in));
        memset(out, 0, sizeof(out));
        ok = pl_buf_read(c->gpu, buf, 0, out, sizeof(out)) &&
             memcmp(in, out, sizeof(in)) == 0;
        pl_buf_destroy(c->gpu, &buf);
    }
    pl_gpu_flush(c->gpu);
    if (!ok)
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    metal_signal_flag(&c->mu, &c->cv, &c->worker_done);
    return NULL;
}

static void metal_callback_blocking_test(pl_gpu gpu)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = rgba8, .host_writable = true,
    ));
    REQUIRE(tex);
    uint8_t src[8 * 8 * 4];
    for (int i = 0; i < (int) sizeof(src); i++)
        src[i] = (uint8_t) i;
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src), .host_writable = true,
    ));
    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, src, sizeof(src));

    struct metal_blocking_cb c = {
        .gpu = gpu,
        .mu = PTHREAD_MUTEX_INITIALIZER,
        .cv = PTHREAD_COND_INITIALIZER,
    };
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_blocking_cb_cb, .priv = &c,
    )));
    pl_buf_destroy(gpu, &buf);

    pthread_t worker;
    REQUIRE(!pthread_create(&worker, NULL, metal_gpu_worker, &c));
    pl_gpu_finish(gpu);
    REQUIRE(!pthread_join(worker, NULL));

    REQUIRE(atomic_load(&c.callback_started) == 1);
    REQUIRE(atomic_load(&c.callback_done) == 1);
    REQUIRE(atomic_load(&c.worker_done) == 1);
    REQUIRE(atomic_load(&c.errors) == 0);
    REQUIRE(metal_wait_flag(&c.mu, &c.cv, &c.callback_done, 1000));
    pthread_cond_destroy(&c.cv);
    pthread_mutex_destroy(&c.mu);
    pl_tex_destroy(gpu, &tex);
    printf("metal: callback blocking on concurrent GPU work ok\n");
}

struct metal_reentry_ctx {
    pl_gpu gpu;
    pl_swapchain sw;
    pl_metal metal;
    _Atomic int calls;
    _Atomic int errors;
};

static void metal_reentry_cb(void *priv)
{
    struct metal_reentry_ctx *c = priv;
    atomic_fetch_add_explicit(&c->calls, 1, memory_order_relaxed);

    // Re-enter GPU work, flush and finish.
    pl_buf buf = pl_buf_create(c->gpu, pl_buf_params(
        .size = 16, .host_writable = true, .host_readable = true));
    if (!buf) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    } else {
        uint32_t in[4] = { 1, 2, 3, 4 }, out[4] = { 0 };
        pl_buf_write(c->gpu, buf, 0, in, sizeof(in));
        if (!pl_buf_read(c->gpu, buf, 0, out, sizeof(out)) ||
            memcmp(in, out, sizeof(in)) != 0)
        {
            atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        }
        pl_buf_destroy(c->gpu, &buf);
    }
    pl_gpu_flush(c->gpu);
    pl_gpu_finish(c->gpu);

    // Re-enter swapchain API.
    if (pl_swapchain_latency(c->sw) != 2)
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    struct pl_color_space cs = pl_color_space_srgb;
    pl_swapchain_colorspace_hint(c->sw, &cs);

    // Destruction is rejected; objects stay valid.
    pl_metal mcopy = c->metal;
    pl_metal_destroy(&mcopy);
    if (mcopy != c->metal)
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    pl_gpu_destroy(c->gpu);
    if (pl_gpu_is_failed(c->gpu) ||
        pl_find_named_fmt(c->gpu, "rgba8") == NULL)
    {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    }

    // API remains usable after rejected destruction.
    pl_buf again = pl_buf_create(c->gpu, pl_buf_params(
        .size = 8, .host_writable = true));
    if (!again) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    } else {
        pl_buf_destroy(c->gpu, &again);
    }
}

static void metal_callback_reentry_test(pl_gpu gpu, pl_metal metal)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = rgba8,
        .host_writable = true, .host_readable = true,
    ));
    REQUIRE(tex);

    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(16, 16);
    pl_swapchain sw = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    REQUIRE(sw);

    struct metal_reentry_ctx c = {
        .gpu = gpu, .sw = sw, .metal = metal,
    };
    uint8_t src[8 * 8 * 4], dst[8 * 8 * 4] = { 0 };
    for (int i = 0; i < (int) sizeof(src); i++)
        src[i] = (uint8_t) (i * 5 + 1);

    // Synchronous pointer upload callback.
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = src,
        .callback = metal_reentry_cb, .priv = &c,
    )));
    REQUIRE(atomic_load(&c.calls) == 1);

    // Pointer download callback is deferred.
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = tex, .ptr = dst,
        .callback = metal_reentry_cb, .priv = &c,
    )));
    pl_gpu_finish(gpu);
    REQUIRE(atomic_load(&c.calls) == 2);
    REQUIRE_MEMEQ(src, dst, sizeof(src));
    REQUIRE(atomic_load(&c.errors) == 0);

    pl_swapchain_destroy(&sw);
    pl_tex_destroy(gpu, &tex);
    printf("metal: callback GPU/finish/swapchain/destroy reentry ok\n");
}

struct metal_teardown_ctx {
    pl_gpu gpu;
    pl_metal metal;
    pl_tex tex;
    _Atomic int calls;
    _Atomic int rejected_work;
    _Atomic int rejected_destroy;
    _Atomic int errors;
};

static void metal_teardown_cb(void *priv)
{
    struct metal_teardown_ctx *c = priv;
    atomic_fetch_add_explicit(&c->calls, 1, memory_order_relaxed);

    // Status queries report FAILED during teardown but still consume any
    // pending recovered status.
    struct pl_gpu_metal *p = PL_PRIV(c->gpu);
    REQUIRE(p->recover_errors > p->recover_consumed);
    REQUIRE(pl_metal_take_recovery(c->metal) == PL_METAL_RECOVERY_FAILED);
    REQUIRE(p->recover_errors == p->recover_consumed);
    bool recovered = true;
    REQUIRE(!pl_metal_recover_ex(c->metal, &recovered));
    REQUIRE(!recovered);
    p->recover_errors++;
    REQUIRE(!pl_metal_recover(c->metal));
    REQUIRE(p->recover_errors != p->recover_consumed);
    recovered = false;
    REQUIRE(!pl_metal_recover_ex(c->metal, &recovered));
    REQUIRE(recovered);
    REQUIRE(p->recover_errors == p->recover_consumed);
    recovered = true;
    REQUIRE(!pl_metal_recover_ex(c->metal, &recovered));
    REQUIRE(!recovered);

    // New GPU work is rejected during teardown.
    pl_buf buf = pl_buf_create(c->gpu, pl_buf_params(
        .size = 16, .host_writable = true));
    if (buf) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        pl_buf_destroy(c->gpu, &buf);
    } else {
        atomic_fetch_add_explicit(&c->rejected_work, 1, memory_order_relaxed);
    }
    pl_tex tex = pl_tex_create(c->gpu, pl_tex_params(
        .w = 4, .h = 4, .format = pl_find_named_fmt(c->gpu, "rgba8"),
        .host_writable = true));
    if (tex) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        pl_tex_destroy(c->gpu, &tex);
    } else {
        atomic_fetch_add_explicit(&c->rejected_work, 1, memory_order_relaxed);
    }
    uint8_t pixels[4 * 4 * 4] = { 0 };
    if (pl_tex_upload(c->gpu, pl_tex_transfer_params(
            .tex = c->tex, .ptr = pixels,
            .callback = metal_teardown_cb, .priv = c)))
    {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&c->rejected_work, 1, memory_order_relaxed);
    }
    pl_gpu_flush(c->gpu);
    pl_gpu_finish(c->gpu);

    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(16, 16);
    pl_swapchain sw = pl_metal_create_swapchain(c->metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    if (sw) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        pl_swapchain_destroy(&sw);
    } else {
        atomic_fetch_add_explicit(&c->rejected_work, 1, memory_order_relaxed);
    }
    pl_fmt fx_fmt = pl_find_named_fmt(c->gpu, "rgba16hf");
    pl_metal_fx fx = fx_fmt ? pl_metal_fx_create(c->metal,
        pl_metal_fx_params(
            .input_w = 16, .input_h = 16,
            .output_w = 16, .output_h = 16,
            .input_format = fx_fmt, .output_format = fx_fmt,
        )) : NULL;
    if (fx) {
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
        pl_metal_fx_destroy(&fx);
    } else {
        atomic_fetch_add_explicit(&c->rejected_work, 1, memory_order_relaxed);
    }

    // Destroy attempts from teardown callback are rejected.
    pl_metal mcopy = c->metal;
    pl_metal_destroy(&mcopy);
    if (mcopy == c->metal)
        atomic_fetch_add_explicit(&c->rejected_destroy, 1, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    pl_gpu_destroy(c->gpu);
}

static void metal_teardown_reentry_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for teardown reentry test - skipping\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = rgba8, .host_writable = true,
    ));
    REQUIRE(tex);
    uint8_t src[8 * 8 * 4] = { 0 };
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src), .host_writable = true,
    ));
    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, src, sizeof(src));

    struct metal_teardown_ctx c = {
        .gpu = gpu, .metal = m, .tex = tex,
    };
    // Leave work pending to drain during pl_metal_destroy(), with a
    // recoverable error to observe a pending recovery status during teardown.
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_teardown_cb, .priv = &c,
    )));
    pl_buf_destroy(gpu, &buf);
    mtl_test_inject_cb_error(PL_PRIV(gpu), 1);

    pl_metal_destroy(&m);
    REQUIRE(m == NULL);
    REQUIRE(atomic_load(&c.calls) == 1);
    REQUIRE(atomic_load(&c.rejected_work) == 5);
    REQUIRE(atomic_load(&c.rejected_destroy) == 1);
    REQUIRE(atomic_load(&c.errors) == 0);
    printf("metal: teardown callback work/destroy rejection ok\n");
}

struct metal_sw_resize_args {
    pl_swapchain sw;
    int req_w, req_h;
    _Atomic int started;
    _Atomic int done;
    _Atomic int ok;
    _Atomic int out_w, out_h;
};

static void *metal_sw_resize_worker(void *arg)
{
    struct metal_sw_resize_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    int w = a->req_w, h = a->req_h;
    bool ok = pl_swapchain_resize(a->sw, &w, &h);
    atomic_store(&a->out_w, w);
    atomic_store(&a->out_h, h);
    atomic_store_explicit(&a->ok, ok, memory_order_relaxed);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

struct metal_sw_block_args {
    pl_swapchain sw;
    _Atomic int started;
    _Atomic int done;
};

static void *metal_sw_swap_worker(void *arg)
{
    struct metal_sw_block_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    pl_swapchain_swap_buffers(a->sw);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

struct metal_sw_start_args {
    pl_swapchain sw;
    pl_gpu gpu;
    _Atomic int started;
    _Atomic int done;
    _Atomic int ok;
};

static void *metal_sw_start_worker(void *arg)
{
    struct metal_sw_start_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    struct pl_swapchain_frame frame;
    bool ok = pl_swapchain_start_frame(a->sw, &frame);
    if (ok) {
        pl_tex_clear(a->gpu, frame.fbo, (float[4]) {0.4f, 0.5f, 0.6f, 1.0f});
        ok = pl_swapchain_submit_frame(a->sw);
        if (ok)
            pl_swapchain_swap_buffers(a->sw);
    }
    atomic_store_explicit(&a->ok, ok, memory_order_relaxed);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

static void metal_swapchain_lock_tests(pl_gpu gpu, pl_metal metal)
{
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    pl_swapchain sw = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    REQUIRE(sw);

    // Active frame blocks resize/swap_buffers until submit.
    struct pl_swapchain_frame frame;
    if (pl_swapchain_start_frame(sw, &frame)) {
        REQUIRE(frame.fbo);
        struct metal_sw_resize_args ra = {
            .sw = sw, .req_w = 48, .req_h = 64,
        };
        struct metal_sw_block_args sa = { .sw = sw };
        pthread_t rth, sth;
        REQUIRE(!pthread_create(&rth, NULL, metal_sw_resize_worker, &ra));
        REQUIRE(!pthread_create(&sth, NULL, metal_sw_swap_worker, &sa));
        // Wait for both threads to enter their blocking calls.
        for (int i = 0; i < 1000; i++) {
            if (atomic_load(&ra.started) && atomic_load(&sa.started))
                break;
            usleep(100);
        }
        usleep(50000);
        REQUIRE(!atomic_load(&ra.done));
        REQUIRE(!atomic_load(&sa.done));
        pl_tex_clear(gpu, frame.fbo, (float[4]) {0.1f, 0.2f, 0.3f, 1.0f});
        REQUIRE(pl_swapchain_submit_frame(sw));
        REQUIRE(!pthread_join(rth, NULL));
        REQUIRE(!pthread_join(sth, NULL));
        REQUIRE(atomic_load(&ra.ok));
        REQUIRE(atomic_load(&ra.out_w) > 0 && atomic_load(&ra.out_h) > 0);
        REQUIRE(atomic_load(&sa.done));
        pl_swapchain_swap_buffers(sw);
        printf("metal: swapchain lock pair blocks resize/swap ok (%dx%d)\n",
               atomic_load(&ra.out_w), atomic_load(&ra.out_h));
    } else {
        printf("metal: no drawable - skipping active-frame swapchain lock test\n");
    }

    // Cross-thread start waits for submit, then owns the lock pair.
    if (pl_swapchain_start_frame(sw, &frame)) {
        struct metal_sw_start_args sta = { .sw = sw, .gpu = gpu };
        pthread_t th;
        REQUIRE(!pthread_create(&th, NULL, metal_sw_start_worker, &sta));
        for (int i = 0; i < 1000 && !atomic_load(&sta.started); i++)
            usleep(100);
        usleep(50000);
        REQUIRE(!atomic_load(&sta.done));
        pl_tex_clear(gpu, frame.fbo, (float[4]) {0.2f, 0.3f, 0.4f, 1.0f});
        REQUIRE(pl_swapchain_submit_frame(sw));
        REQUIRE(!pthread_join(th, NULL));
        REQUIRE(atomic_load(&sta.ok));
        pl_swapchain_swap_buffers(sw);
        printf("metal: swapchain cross-thread start/submit/swap ok\n");
    } else {
        printf("metal: no drawable - skipping cross-thread swapchain test\n");
    }

    // Failed start_frame must release the lock.
    {
        CAMetalLayer *bad = [CAMetalLayer layer];
        bad.drawableSize = CGSizeMake(0, 0);
        pl_swapchain swb = pl_metal_create_swapchain(metal,
            pl_metal_swapchain_params(
                .layer = (__bridge void *) bad,
                .swapchain_depth = 2));
        REQUIRE(swb);
        struct pl_swapchain_frame bad_frame;
        bool started = pl_swapchain_start_frame(swb, &bad_frame);
        if (!started) {
            int w = 32, h = 32;
            REQUIRE(pl_swapchain_resize(swb, &w, &h));
        }
        pl_swapchain_destroy(&swb);
        printf("metal: failed-start swapchain lock release ok\n");
    }

    pl_swapchain_destroy(&sw);
}


struct metal_sw_wait_args {
    pl_swapchain sw;
    _Atomic int started;
    _Atomic int done;
};

static void *metal_sw_wait_worker(void *arg)
{
    struct metal_sw_wait_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    pl_swapchain_swap_buffers(a->sw);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

struct metal_sw_destroy_args {
    pl_swapchain sw;
    _Atomic int started;
    _Atomic int done;
};

static void *metal_sw_destroy_worker(void *arg)
{
    struct metal_sw_destroy_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    pl_swapchain_destroy(&a->sw);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

static void metal_swapchain_destroy_race_test(pl_gpu gpu, pl_metal metal)
{
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    pl_swapchain sw = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 1));
    REQUIRE(sw);

    struct pl_swapchain_frame frame;
    if (!pl_swapchain_start_frame(sw, &frame)) {
        printf("metal: no drawable - skipping swapchain destroy race test\n");
        pl_swapchain_destroy(&sw);
        return;
    }

    // Block the Metal queue so presentation stays in flight.
    id<MTLDevice> dev = (__bridge id<MTLDevice>) metal->device;
    id<MTLSharedEvent> blocker = [dev newSharedEvent];
    REQUIRE(blocker);
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) metal->queue;
    id<MTLCommandBuffer> block_cb = [[queue commandBuffer] retain];
    REQUIRE(block_cb);
    [block_cb encodeWaitForEvent:blocker value:1];
    [block_cb commit];

    pl_tex_clear(gpu, frame.fbo, (float[4]) {0.1f, 0.2f, 0.3f, 1.0f});
    REQUIRE(pl_swapchain_submit_frame(sw));

    enum { WAITERS = 3 };
    pthread_t wth[WAITERS];
    struct metal_sw_wait_args wargs[WAITERS];
    for (int i = 0; i < WAITERS; i++) {
        wargs[i] = (struct metal_sw_wait_args) { .sw = sw };
        REQUIRE(!pthread_create(&wth[i], NULL, metal_sw_wait_worker,
                                &wargs[i]));
    }
    for (int i = 0; i < WAITERS; i++) {
        for (int n = 0; n < 1000 && !atomic_load(&wargs[i].started); n++)
            usleep(100);
        REQUIRE(atomic_load(&wargs[i].started));
    }
    usleep(50000);
    for (int i = 0; i < WAITERS; i++)
        REQUIRE(!atomic_load(&wargs[i].done));

    struct metal_sw_destroy_args darg = { .sw = sw };
    pthread_t dth;
    REQUIRE(!pthread_create(&dth, NULL, metal_sw_destroy_worker, &darg));
    for (int n = 0; n < 1000 && !atomic_load(&darg.started); n++)
        usleep(100);
    REQUIRE(atomic_load(&darg.started));

    // Destroy wakes waiters immediately while frame is still in flight.
    bool waiters_done = false;
    for (int n = 0; n < 5000 && !waiters_done; n++) {
        waiters_done = true;
        for (int i = 0; i < WAITERS; i++)
            waiters_done &= atomic_load(&wargs[i].done) != 0;
        if (!waiters_done)
            usleep(1000);
    }
    REQUIRE(waiters_done);
    usleep(20000);
    REQUIRE(!atomic_load(&darg.done)); // still waiting for frame completion

    // Release queue so destroy can finish.
    blocker.signaledValue = 1;
    [block_cb waitUntilCompleted];
    REQUIRE(!pthread_join(dth, NULL));
    REQUIRE(atomic_load(&darg.done));
    for (int i = 0; i < WAITERS; i++)
        REQUIRE(!pthread_join(wth[i], NULL));

    [block_cb release];
    [blocker release];
    printf("metal: swapchain destroy/wake/waiters race ok\n");
}

struct metal_cb_frame_ctx {
    pl_gpu gpu;
    pl_swapchain sw;
    _Atomic int calls;
    _Atomic int rejected_start;
    _Atomic int rejected_submit;
    _Atomic int errors;
};

static void metal_cb_frame_cb(void *priv)
{
    struct metal_cb_frame_ctx *c = priv;
    int idx = atomic_fetch_add_explicit(&c->calls, 1, memory_order_relaxed);
    if (idx == 0) {
        // Re-entrant finish must not run the next callback inline.
        pl_gpu_finish(c->gpu);
        if (atomic_load(&c->calls) != 1)
            atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    }

    struct pl_swapchain_frame frame;
    if (pl_swapchain_start_frame(c->sw, &frame))
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&c->rejected_start, 1, memory_order_relaxed);
    if (pl_swapchain_submit_frame(c->sw))
        atomic_fetch_add_explicit(&c->errors, 1, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&c->rejected_submit, 1, memory_order_relaxed);
}

static void metal_callback_frame_state_test(pl_gpu gpu, pl_metal metal)
{
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    pl_swapchain sw = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    REQUIRE(sw);

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = rgba8, .host_writable = true,
    ));
    REQUIRE(tex);
    uint8_t src[8 * 8 * 4] = { 0 };
    struct metal_cb_frame_ctx c = { .gpu = gpu, .sw = sw };
    pl_buf bufs[2];
    for (int i = 0; i < 2; i++) {
        bufs[i] = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src), .host_writable = true,
        ));
        REQUIRE(bufs[i]);
        pl_buf_write(gpu, bufs[i], 0, src, sizeof(src));
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex, .buf = bufs[i],
            .callback = metal_cb_frame_cb, .priv = &c,
        )));
        pl_buf_destroy(gpu, &bufs[i]);
    }
    pl_gpu_finish(gpu);
    REQUIRE(atomic_load(&c.calls) == 2);
    REQUIRE(atomic_load(&c.rejected_start) == 2);
    REQUIRE(atomic_load(&c.rejected_submit) == 2);
    REQUIRE(atomic_load(&c.errors) == 0);

    // Callbacks did not leave a frame lock open.
    int w = 32, h = 32;
    REQUIRE(pl_swapchain_resize(sw, &w, &h));

    // Failed start_frame callback pump leaves no frame lock.
    CAMetalLayer *bad = [CAMetalLayer layer];
    bad.drawableSize = CGSizeZero;
    pl_swapchain swz = pl_metal_create_swapchain(metal,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) bad,
            .swapchain_depth = 2));
    REQUIRE(swz);
    struct metal_cb_frame_ctx zc = { .gpu = gpu, .sw = swz };
    struct pl_gpu_metal *gp = PL_PRIV(gpu);
    mtl_gpu_lock(gp);
    mtl_callback_add_ready(gpu, metal_cb_frame_cb, &zc);
    mtl_gpu_unlock(gp);
    struct pl_swapchain_frame bad_frame;
    REQUIRE(!pl_swapchain_start_frame(swz, &bad_frame));
    REQUIRE(atomic_load(&zc.calls) == 1);
    REQUIRE(atomic_load(&zc.rejected_start) == 1);
    REQUIRE(atomic_load(&zc.rejected_submit) == 1);
    REQUIRE(atomic_load(&zc.errors) == 0);
    w = 32;
    h = 32;
    REQUIRE(pl_swapchain_resize(swz, &w, &h));

    pl_swapchain_destroy(&swz);
    pl_swapchain_destroy(&sw);
    pl_tex_destroy(gpu, &tex);
    printf("metal: callback swapchain frame rejection/state ok\n");
}

struct metal_frame_cb_count {
    _Atomic int calls;
};

static void metal_frame_cb_increment(void *priv)
{
    struct metal_frame_cb_count *c = priv;
    atomic_fetch_add_explicit(&c->calls, 1, memory_order_relaxed);
}

static void metal_active_frame_destroy_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for active-frame destroy test\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8);
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    pl_swapchain sw = pl_metal_create_swapchain(m,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    REQUIRE(sw);

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = rgba8, .host_writable = true,
    ));
    REQUIRE(tex);
    uint8_t src[8 * 8 * 4] = { 0 };
    pl_buf buf = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(src), .host_writable = true,
    ));
    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, src, sizeof(src));
    struct metal_frame_cb_count cb = { 0 };
    REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
        .tex = tex, .buf = buf,
        .callback = metal_frame_cb_increment, .priv = &cb,
    )));
    pl_buf_destroy(gpu, &buf);

    struct pl_swapchain_frame frame;
    bool started = pl_swapchain_start_frame(sw, &frame);
    if (started) {
        // Active frame rejects GPU destruction despite pending callbacks.
        pl_metal_destroy(&m);
        REQUIRE(m != NULL);
        REQUIRE(pl_metal_get(gpu) == m);
        REQUIRE(!pl_gpu_destroy(gpu));
        REQUIRE(m && m->gpu == gpu);
        REQUIRE(pl_metal_get(gpu) == m);

        pl_tex_clear(gpu, frame.fbo, (float[4]) {0.2f, 0.3f, 0.4f, 1.0f});
        REQUIRE(pl_swapchain_submit_frame(sw));
        pl_swapchain_swap_buffers(sw);
    }
    pl_gpu_finish(gpu);
    REQUIRE(atomic_load(&cb.calls) == 1);
    pl_swapchain_destroy(&sw);
    pl_tex_destroy(gpu, &tex);

    // Swapchain destroy handles an active frame.
    {
        CAMetalLayer *l2 = [CAMetalLayer layer];
        l2.drawableSize = CGSizeMake(16, 16);
        pl_swapchain sw2 = pl_metal_create_swapchain(m,
            pl_metal_swapchain_params(
                .layer = (__bridge void *) l2,
                .swapchain_depth = 2));
        REQUIRE(sw2);
        struct pl_swapchain_frame f2;
        if (pl_swapchain_start_frame(sw2, &f2))
            REQUIRE(f2.fbo);
        pl_swapchain_destroy(&sw2);
    }
    pl_metal_destroy(&m);
    REQUIRE(m == NULL);
    printf("metal: active-frame destroy rejection ok\n");
}


@interface MetalBlockingLayer : CAMetalLayer
@end

static _Atomic int metal_block_layer_entered;
static _Atomic int metal_block_layer_release;
static _Atomic int metal_block_layer_reenter_destroy;
static _Atomic int metal_block_layer_reenter_rejected;
static _Atomic int metal_block_layer_reenter_done;
static pl_metal metal_block_layer_metal;

@implementation MetalBlockingLayer
- (void)setDevice:(id<MTLDevice>)device
{
    atomic_store_explicit(&metal_block_layer_entered, 1, memory_order_release);
    if (atomic_exchange_explicit(&metal_block_layer_reenter_destroy, 0,
                                 memory_order_acq_rel))
    {
        pl_metal mcopy = metal_block_layer_metal;
        pl_metal_destroy(&mcopy);
        if (mcopy == metal_block_layer_metal)
            atomic_store_explicit(&metal_block_layer_reenter_rejected, 1,
                                  memory_order_release);
        atomic_store_explicit(&metal_block_layer_reenter_done, 1,
                              memory_order_release);
    }
    while (!atomic_load_explicit(&metal_block_layer_release,
                                 memory_order_acquire))
    {
        usleep(1000);
    }
    [super setDevice:device];
}
@end

struct metal_frame_hold_args {
    pl_swapchain sw;
    pl_gpu gpu;
    _Atomic int started; // 1 = started, -1 = failed to start
    _Atomic int release;
    _Atomic int submitted;
};

static void *metal_frame_hold_worker(void *arg)
{
    struct metal_frame_hold_args *a = arg;
    struct pl_swapchain_frame frame;
    if (!pl_swapchain_start_frame(a->sw, &frame)) {
        atomic_store_explicit(&a->started, -1, memory_order_release);
        return NULL;
    }
    atomic_store_explicit(&a->started, 1, memory_order_release);
    while (!atomic_load_explicit(&a->release, memory_order_acquire))
        usleep(100);
    pl_tex_clear(a->gpu, frame.fbo, (float[4]) {0.1f, 0.5f, 0.9f, 1.0f});
    bool ok = pl_swapchain_submit_frame(a->sw);
    if (ok)
        pl_swapchain_swap_buffers(a->sw);
    atomic_store_explicit(&a->submitted, ok ? 1 : 0, memory_order_release);
    return NULL;
}

static void metal_cross_thread_frame_destroy_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for cross-thread frame test\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.drawableSize = CGSizeMake(32, 32);
    pl_swapchain sw = pl_metal_create_swapchain(m,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) layer,
            .swapchain_depth = 2));
    REQUIRE(sw);

    struct metal_frame_hold_args args = { .sw = sw, .gpu = gpu };
    pthread_t th;
    REQUIRE(!pthread_create(&th, NULL, metal_frame_hold_worker, &args));
    for (int i = 0; i < 5000 && !atomic_load(&args.started); i++)
        usleep(100);
    REQUIRE(atomic_load(&args.started) != 0);
    if (atomic_load(&args.started) < 0) {
        REQUIRE(!pthread_join(th, NULL));
        printf("metal: no drawable - skipping cross-thread frame test\n");
        pl_swapchain_destroy(&sw);
        pl_metal_destroy(&m);
        return;
    }

    // Active frame on another thread rejects destruction; objects stay valid.
    pl_metal mc = m;
    pl_metal_destroy(&mc);
    REQUIRE(mc == m);
    REQUIRE(pl_metal_get(gpu) == m);
    REQUIRE(!pl_gpu_destroy(gpu));
    REQUIRE(pl_metal_get(gpu) == m);

    atomic_store_explicit(&args.release, 1, memory_order_release);
    REQUIRE(!pthread_join(th, NULL));
    REQUIRE(atomic_load(&args.submitted) == 1);

    // After submit, destruction succeeds.
    pl_swapchain_destroy(&sw);
    pl_metal_destroy(&m);
    REQUIRE(m == NULL);
    printf("metal: cross-thread active-frame destroy rejection ok\n");
}

struct metal_sw_create_args {
    pl_metal metal;
    void *layer;
    _Atomic int started;
    _Atomic int done;
    _Atomic int ok;
    pl_swapchain sw;
};

static void *metal_sw_create_worker(void *arg)
{
    struct metal_sw_create_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    a->sw = pl_metal_create_swapchain(a->metal,
        pl_metal_swapchain_params(
            .layer = a->layer,
            .swapchain_depth = 2));
    atomic_store_explicit(&a->ok, a->sw != NULL, memory_order_relaxed);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

struct metal_destroy_call_args {
    pl_metal metal;
    _Atomic int started;
    _Atomic int done;
    _Atomic int destroyed;
};

static void *metal_destroy_call_worker(void *arg)
{
    struct metal_destroy_call_args *a = arg;
    atomic_store_explicit(&a->started, 1, memory_order_release);
    pl_metal_destroy(&a->metal);
    atomic_store_explicit(&a->destroyed, a->metal == NULL, memory_order_relaxed);
    atomic_store_explicit(&a->done, 1, memory_order_release);
    return NULL;
}

static void metal_creation_destroy_wait_test(pl_log log)
{
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for creation/destroy wait test\n");
        return;
    }
    pl_gpu gpu = m->gpu;

    // Hold a frame so destruction rejects after the creator finishes.
    CAMetalLayer *hold_layer = [CAMetalLayer layer];
    hold_layer.drawableSize = CGSizeMake(16, 16);
    pl_swapchain sw_hold = pl_metal_create_swapchain(m,
        pl_metal_swapchain_params(
            .layer = (__bridge void *) hold_layer,
            .swapchain_depth = 2));
    REQUIRE(sw_hold);
    struct pl_swapchain_frame hold_frame;
    bool holding = pl_swapchain_start_frame(sw_hold, &hold_frame);
    if (!holding) {
        printf("metal: no drawable - skipping creation/destroy wait test\n");
        pl_swapchain_destroy(&sw_hold);
        pl_metal_destroy(&m);
        return;
    }

    // Block create_swapchain; destroy must wait for the creation ref.
    atomic_store(&metal_block_layer_entered, 0);
    atomic_store(&metal_block_layer_release, 0);
    atomic_store(&metal_block_layer_reenter_destroy, 0);
    MetalBlockingLayer *block_layer = [MetalBlockingLayer layer];
    block_layer.drawableSize = CGSizeMake(16, 16);
    struct metal_sw_create_args ca = {
        .metal = m, .layer = (__bridge void *) block_layer,
    };
    pthread_t create_th;
    REQUIRE(!pthread_create(&create_th, NULL, metal_sw_create_worker, &ca));
    for (int i = 0; i < 5000 && !atomic_load(&metal_block_layer_entered); i++)
        usleep(100);
    REQUIRE(atomic_load(&metal_block_layer_entered));

    struct metal_destroy_call_args da = { .metal = m };
    pthread_t destroy_th;
    REQUIRE(!pthread_create(&destroy_th, NULL, metal_destroy_call_worker,
                            &da));
    for (int i = 0; i < 5000 && !atomic_load(&da.started); i++)
        usleep(100);
    REQUIRE(atomic_load(&da.started));
    usleep(50000);
    REQUIRE(!atomic_load(&da.done)); // waiting for active creator

    atomic_store(&metal_block_layer_release, 1);
    REQUIRE(!pthread_join(create_th, NULL));
    REQUIRE(atomic_load(&ca.ok));
    REQUIRE(ca.sw != NULL);

    // Destroy wakes after creation, then rejects for the active frame.
    REQUIRE(!pthread_join(destroy_th, NULL));
    REQUIRE(atomic_load(&da.done));
    REQUIRE(!atomic_load(&da.destroyed));
    REQUIRE(da.metal == m);
    REQUIRE(pl_metal_get(gpu) == m);
    pl_swapchain_destroy(&ca.sw);

    // Clean up held frame, then destroy.
    REQUIRE(pl_swapchain_submit_frame(sw_hold));
    pl_swapchain_swap_buffers(sw_hold);
    pl_swapchain_destroy(&sw_hold);
    pl_metal_destroy(&m);
    REQUIRE(m == NULL);
    printf("metal: destroy waits for swapchain creation operation ok\n");

    // FX creation during a waiting destroy keeps the GPU alive.
    pl_metal m2 = pl_metal_create(log, NULL);
    if (!m2) {
        printf("metal: no Metal device for FX create/destroy test\n");
        return;
    }
    pl_gpu gpu2 = m2->gpu;
    pl_fmt fx_fmt = pl_find_named_fmt(gpu2, "rgba16hf");
    REQUIRE(fx_fmt);

    REQUIRE(mtl_gpu_op_begin(gpu2)); // simulate in-flight creator/operation
    struct metal_destroy_call_args da2 = { .metal = m2 };
    pthread_t destroy_th2;
    REQUIRE(!pthread_create(&destroy_th2, NULL, metal_destroy_call_worker,
                            &da2));
    for (int i = 0; i < 5000 && !atomic_load(&da2.started); i++)
        usleep(100);
    REQUIRE(atomic_load(&da2.started));
    usleep(30000);
    REQUIRE(!atomic_load(&da2.done));

    pl_metal_fx fx = pl_metal_fx_create(m2,
        pl_metal_fx_params(
            .input_w = 16, .input_h = 16,
            .output_w = 16, .output_h = 16,
            .input_format = fx_fmt, .output_format = fx_fmt,
            .color = { .transfer = PL_COLOR_TRC_SRGB },
        ));
    mtl_gpu_op_end(gpu2);
    REQUIRE(!pthread_join(destroy_th2, NULL));
    if (!fx) {
        printf("metal: MetalFX unavailable - FX create/destroy skip\n");
        REQUIRE(atomic_load(&da2.done));
        REQUIRE(atomic_load(&da2.destroyed));
        REQUIRE(da2.metal == NULL);
        return;
    }
    REQUIRE(atomic_load(&da2.done));
    REQUIRE(!atomic_load(&da2.destroyed));
    REQUIRE(da2.metal == m2);
    REQUIRE(pl_metal_get(gpu2) == m2);

    pl_metal_fx_destroy(&fx);
    pl_metal_destroy(&m2);
    REQUIRE(m2 == NULL);
    printf("metal: destroy waits for FX creation operation ok\n");
}


static void metal_live_swapchain_destroy_test(pl_log log)
{
    // Concurrent swapchain creation and destroy (no active frame): destroy
    // waits for creation, then rejects because a live swapchain exists.
    pl_metal m = pl_metal_create(log, NULL);
    if (!m) {
        printf("metal: no Metal device for live-swapchain destroy test\n");
        return;
    }
    pl_gpu gpu = m->gpu;
    atomic_store(&metal_block_layer_entered, 0);
    atomic_store(&metal_block_layer_release, 0);
    atomic_store(&metal_block_layer_reenter_destroy, 0);
    MetalBlockingLayer *layer = [MetalBlockingLayer layer];
    layer.drawableSize = CGSizeMake(16, 16);
    struct metal_sw_create_args ca = {
        .metal = m, .layer = (__bridge void *) layer,
    };
    pthread_t create_th;
    REQUIRE(!pthread_create(&create_th, NULL, metal_sw_create_worker, &ca));
    for (int i = 0; i < 5000 && !atomic_load(&metal_block_layer_entered); i++)
        usleep(100);
    REQUIRE(atomic_load(&metal_block_layer_entered));

    struct metal_destroy_call_args da = { .metal = m };
    pthread_t destroy_th;
    REQUIRE(!pthread_create(&destroy_th, NULL, metal_destroy_call_worker,
                            &da));
    for (int i = 0; i < 5000 && !atomic_load(&da.started); i++)
        usleep(100);
    REQUIRE(atomic_load(&da.started));
    usleep(50000);
    REQUIRE(!atomic_load(&da.done));

    atomic_store(&metal_block_layer_release, 1);
    REQUIRE(!pthread_join(create_th, NULL));
    REQUIRE(atomic_load(&ca.ok));
    REQUIRE(ca.sw != NULL);
    REQUIRE(!pthread_join(destroy_th, NULL));
    REQUIRE(atomic_load(&da.done));
    REQUIRE(!atomic_load(&da.destroyed));
    REQUIRE(da.metal == m);
    REQUIRE(pl_metal_get(gpu) == m);

    pl_swapchain_destroy(&ca.sw);
    pl_metal_destroy(&m);
    REQUIRE(m == NULL);
    printf("metal: live swapchain rejects concurrent GPU destroy ok\n");

    // Reentrant destroy from inside an active operation must reject, not wait
    // on its own active_ops reference.
    pl_metal m2 = pl_metal_create(log, NULL);
    if (!m2) {
        printf("metal: no Metal device for reentrant destroy test\n");
        return;
    }
    gpu = m2->gpu;
    atomic_store(&metal_block_layer_entered, 0);
    atomic_store(&metal_block_layer_release, 0);
    atomic_store(&metal_block_layer_reenter_destroy, 1);
    atomic_store(&metal_block_layer_reenter_rejected, 0);
    atomic_store(&metal_block_layer_reenter_done, 0);
    metal_block_layer_metal = m2;
    MetalBlockingLayer *layer2 = [MetalBlockingLayer layer];
    layer2.drawableSize = CGSizeMake(16, 16);
    struct metal_sw_create_args ca2 = {
        .metal = m2, .layer = (__bridge void *) layer2,
    };
    pthread_t create_th2;
    REQUIRE(!pthread_create(&create_th2, NULL, metal_sw_create_worker, &ca2));
    for (int i = 0; i < 5000 && !atomic_load(&metal_block_layer_reenter_done); i++)
        usleep(100);
    REQUIRE(atomic_load(&metal_block_layer_reenter_done));
    REQUIRE(atomic_load(&metal_block_layer_reenter_rejected));
    REQUIRE(pl_metal_get(gpu) == m2);
    atomic_store(&metal_block_layer_release, 1);
    REQUIRE(!pthread_join(create_th2, NULL));
    REQUIRE(atomic_load(&ca2.ok));
    REQUIRE(ca2.sw != NULL);
    pl_swapchain_destroy(&ca2.sw);
    pl_metal_destroy(&m2);
    REQUIRE(m2 == NULL);
    metal_block_layer_metal = NULL;
    printf("metal: reentrant GPU destroy during active op rejected ok\n");
}

int main()
{
    pl_log log = pl_test_logger();

    // Pure capability/config tests need no GPU or SPIR-V compiler.
    metal_display_caps_tests();

    pl_metal metal = pl_metal_create(log, NULL);
    if (!metal) {
        // pl_metal_create needs an Apple7+ GPU and SPIR-V compiler.
        printf("no Metal device or SPIR-V compiler available — skipping\n");
        pl_log_destroy(&log);
        return SKIP;
    }
    pl_gpu gpu = metal->gpu;
    REQUIRE(gpu);
    REQUIRE(pl_metal_get(gpu) == metal);
    REQUIRE(metal->device);
    REQUIRE(metal->queue);

    // Format table survived pl_gpu_finalize() validation.
    REQUIRE(gpu->num_formats > 0);
    printf("metal: %d formats registered\n", gpu->num_formats);
    size_t max_texel = 0;
    for (int i = 0; i < gpu->num_formats; i++) {
        if (gpu->formats[i]->texel_size > max_texel)
            max_texel = gpu->formats[i]->texel_size;
    }
    REQUIRE(max_texel > 0);
    REQUIRE(gpu->limits.max_buffer_texels > 0);
    REQUIRE(gpu->limits.max_buffer_texels <=
            gpu->limits.max_buf_size / max_texel);

    REQUIRE(pl_find_named_fmt(gpu, "r8"));
    REQUIRE(pl_find_named_fmt(gpu, "rgba8"));
    REQUIRE(pl_find_named_fmt(gpu, "rgba16hf"));
    pl_fmt rgb10a2 = pl_find_named_fmt(gpu, "rgb10a2");
    pl_fmt bgr10a2 = pl_find_named_fmt(gpu, "bgr10a2");
    REQUIRE(rgb10a2);
    REQUIRE(bgr10a2);
    REQUIRE(bgr10a2->sample_order[0] == 2);
    REQUIRE(bgr10a2->sample_order[1] == 1);
    REQUIRE(bgr10a2->sample_order[2] == 0);
    REQUIRE(bgr10a2->caps & PL_FMT_CAP_RENDERABLE);
    REQUIRE(bgr10a2->caps & PL_FMT_CAP_BLITTABLE);
    REQUIRE(bgr10a2->caps & PL_FMT_CAP_STORABLE);
    REQUIRE(bgr10a2->glsl_format);
    REQUIRE(!(bgr10a2->caps & PL_FMT_CAP_TEXEL_UNIFORM));
    REQUIRE(!(bgr10a2->caps & PL_FMT_CAP_TEXEL_STORAGE));

    pl_fmt bgra8 = pl_find_named_fmt(gpu, "bgra8");
    REQUIRE(bgra8);
    REQUIRE(bgra8->caps & PL_FMT_CAP_STORABLE);
    REQUIRE(bgra8->glsl_format);
    REQUIRE(bgra8->caps & PL_FMT_CAP_TEXEL_UNIFORM);
    REQUIRE(!(bgra8->caps & PL_FMT_CAP_TEXEL_STORAGE));

    pl_fmt rgba8 = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(rgba8->caps & PL_FMT_CAP_SAMPLEABLE);
    REQUIRE(rgba8->caps & PL_FMT_CAP_RENDERABLE);
    REQUIRE(rgba8->caps & PL_FMT_CAP_LINEAR);

    {
        uint8_t src[256], dst[256];
        for (int i = 0; i < 256; i++)
            src[i] = (uint8_t) (i ^ 0x5a);
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = sizeof(src),
            .host_writable = true,
            .host_readable = true,
        ));
        REQUIRE(buf);
        pl_buf_write(gpu, buf, 0, src, sizeof(src));
        memset(dst, 0, sizeof(dst));
        REQUIRE(pl_buf_read(gpu, buf, 0, dst, sizeof(dst)));
        REQUIRE_MEMEQ(src, dst, sizeof(src));
        pl_buf_destroy(gpu, &buf);
        printf("metal: buffer round-trip ok\n");
    }

    {
        const int W = 4, H = 4;
        uint8_t src[W * H * 4], dst[W * H * 4];
        for (int i = 0; i < W * H * 4; i++)
            src[i] = (uint8_t) (i * 7 + 3);
        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H,
            .format = rgba8,
            .sampleable = true,
            .host_writable = true,
            .host_readable = true,
        ));
        REQUIRE(tex);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = tex,
            .ptr = src,
        )));
        memset(dst, 0, sizeof(dst));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = tex,
            .ptr = dst,
        )));
        REQUIRE_MEMEQ(src, dst, sizeof(src));
        pl_tex_destroy(gpu, &tex);
        printf("metal: texture round-trip ok\n");
    }

    {
        const int W = 8, H = 8;
        pl_tex target = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H,
            .format = rgba8,
            .renderable = true,
            .host_readable = true,
        ));
        REQUIRE(target);

        static const char *vert =
            "#version 450\n"
            "layout(location = 0) in vec2 pos;\n"
            "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
        static const char *frag =
            "#version 450\n"
            "layout(location = 0) out vec4 color;\n"
            "void main() { color = vec4(0.25, 0.5, 0.75, 1.0); }\n";

        struct pl_vertex_attrib attr = {
            .name = "pos",
            .fmt = pl_find_named_fmt(gpu, "rg32f"),
            .offset = 0,
            .location = 0,
        };
        pl_pass pass = pl_pass_create(gpu, pl_pass_params(
            .type = PL_PASS_RASTER,
            .glsl_shader = frag,
            .vertex_shader = vert,
            .vertex_type = PL_PRIM_TRIANGLE_LIST,
            .vertex_attribs = &attr,
            .num_vertex_attribs = 1,
            .vertex_stride = 2 * sizeof(float),
            .target_format = rgba8,
        ));
        REQUIRE(pass);
        printf("metal: render pass created (GLSL→MSL→PSO ok)\n");

        pl_timer timer = pl_timer_create(gpu);
        REQUIRE(timer);

        // Oversized triangle covers the full [-1,1] clip square.
        static const float verts[6] = { -1, -1,  3, -1,  -1, 3 };
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = pass,
            .target = target,
            .vertex_count = 3,
            .vertex_data = verts,
            .viewport = {0, 0, W, H},
            .scissors = {0, 0, W, H},
            .timer = timer,
        ));

        uint8_t px[W * H * 4];
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = target, .ptr = px,
        )));

        // Completion handler publishes timing asynchronously after finish;
        // drain with a bounded poll.
        pl_gpu_finish(gpu);
        uint64_t gpu_ns = 0;
        for (int i = 0; i < 10000 && !gpu_ns; i++)
            gpu_ns = pl_timer_query(gpu, timer);
        printf("metal: render pass GPU time = %llu ns\n",
               (unsigned long long) gpu_ns);
        REQUIRE(gpu_ns > 0);
        REQUIRE(pl_timer_query(gpu, timer) == 0);
        pl_timer_destroy(gpu, &timer);
        printf("metal: rendered pixel[0] = (%d,%d,%d,%d) expect ~(64,128,191,255)\n",
               px[0], px[1], px[2], px[3]);
        REQUIRE(abs((int) px[0] - 64)  <= 2);
        REQUIRE(abs((int) px[1] - 128) <= 2);
        REQUIRE(abs((int) px[2] - 191) <= 2);
        REQUIRE(px[3] == 255);

        pl_pass_destroy(gpu, &pass);
        pl_tex_destroy(gpu, &target);
        printf("metal: render round-trip ok\n");
    }

    {
        const int W = 4, H = 4;
        uint8_t src[W * H * 4], dst[W * H * 4];
        for (int i = 0; i < W * H * 4; i++)
            src[i] = (uint8_t) (i * 3 + 11);
        pl_tex exp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H,
            .format = rgba8,
            .export_handle = PL_HANDLE_MTL_TEX,
            .sampleable = true,
            .renderable = true,
            .blit_src = true,
            .blit_dst = true,
            .host_writable = true,
            .host_readable = true,
        ));
        REQUIRE(exp);
        REQUIRE(exp->shared_mem.handle.handle);
        REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
            .tex = exp, .ptr = src,
        )));
        pl_tex imp = pl_tex_create(gpu, pl_tex_params(
            .w = W, .h = H,
            .format = rgba8,
            .import_handle = PL_HANDLE_MTL_TEX,
            .sampleable = true,
            .host_readable = true,
            .shared_mem = exp->shared_mem,
        ));
        REQUIRE(imp);
        REQUIRE(imp->shared_mem.handle.handle == exp->shared_mem.handle.handle);
        memset(dst, 0, sizeof(dst));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
            .tex = imp, .ptr = dst,
        )));
        REQUIRE_MEMEQ(src, dst, sizeof(src));
        pl_tex_destroy(gpu, &imp);
        pl_tex wrapped = pl_metal_wrap_tex(metal, exp->shared_mem.handle.handle);
        REQUIRE(wrapped);
        REQUIRE(wrapped->params.renderable);
        pl_tex_destroy(gpu, &wrapped);
        pl_tex_destroy(gpu, &exp);
        printf("metal: MTL_TEX export/import round-trip ok\n");
    }

    metal_tex_cache_tests(gpu, metal, log);

    {
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.drawableSize = CGSizeMake(16, 16);
        pl_swapchain sw = pl_metal_create_swapchain(metal,
            pl_metal_swapchain_params(.layer = (__bridge void *) layer));
        REQUIRE(sw);

        struct pl_swapchain_frame frame;
        if (pl_swapchain_start_frame(sw, &frame)) {
            REQUIRE(frame.fbo);
            REQUIRE(frame.fbo->params.w == 16);
            REQUIRE(frame.fbo->params.h == 16);
            REQUIRE(frame.fbo->params.renderable);
            printf("metal: swapchain frame %dx%d fmt=%s\n",
                   frame.fbo->params.w, frame.fbo->params.h,
                   frame.fbo->params.format->name);
            pl_tex_clear(gpu, frame.fbo, (float[4]){0.1f, 0.2f, 0.3f, 1.0f});
            REQUIRE(pl_swapchain_submit_frame(sw));
            pl_swapchain_swap_buffers(sw);
            printf("metal: swapchain start→clear→submit→swap ok\n");
        } else {
            printf("metal: no drawable in headless mode — swapchain plumbing built\n");
        }
        pl_swapchain_destroy(&sw);
    }

    metal_present_feedback_seam_tests();
    metal_present_feedback_swapchain_tests(metal);

    metal_swapchain_display_tests(metal);

    metal_queue_param_test(log, metal);

    metal_fx_tests(gpu);

    metal_import_dimensional_tests(gpu);

    metal_iosurface_tests(gpu);

    metal_vertex_format_tests(gpu);

    metal_readwrite_tests(gpu);

    metal_workgroup_limit_tests(gpu);

    metal_timer_tests(gpu);
    metal_per_pass_timer_tests(gpu);
    metal_upload_timer_tests(gpu);

    metal_upload_tests(gpu);

    metal_upload_trim_tests(gpu);
    metal_upload_trim_completion_test(log);

    metal_texel_buffer_tests(gpu);

    metal_blit_1d_3d_tests(gpu);

    metal_callback_tests(gpu);
    metal_nonblocking_wait_tests(gpu);
    metal_cmd_buffer_fail_test(log);
    metal_callback_destroy_test(log);

    // ---- multithreaded/teardown regression tests ----
    metal_thread_safety_tests(gpu, metal);
    metal_callback_blocking_test(gpu);
    metal_callback_reentry_test(gpu, metal);
    metal_partial_init_destroy_test();
    metal_teardown_reentry_test(log);
    metal_swapchain_lock_tests(gpu, metal);
    metal_swapchain_destroy_race_test(gpu, metal);
    metal_callback_frame_state_test(gpu, metal);
    metal_active_frame_destroy_test(log);
    metal_cross_thread_frame_destroy_test(log);
    metal_creation_destroy_wait_test(log);
    metal_live_swapchain_destroy_test(log);

    // ---- recoverable command-buffer errors and fatal failures ----
    metal_error_recovery_tests(log);

    metal_shader_cache_tests(log);
    metal_archive_cache_tests(log);
    metal_archive_safety_tests(log);

    printf("metal: --- running libplacebo gpu test suite ---\n");
    pl_buffer_tests(gpu);
    printf("metal: pl_buffer_tests passed\n");
    pl_texture_tests(gpu);
    printf("metal: pl_texture_tests passed\n");
    gpu_shader_tests(gpu);
    printf("metal: gpu_shader_tests passed\n");

    metal_cached_limit_failure_test(log);

    pl_metal_destroy(&metal);
    pl_log_destroy(&log);
    return 0;
}
