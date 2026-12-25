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

/* Metal GPU backend — format table.
 * Maps MTLPixelFormat/MTLVertexFormat → pl_fmt. Per-format private holds both
 * formats. Capabilities are queried from the device where possible.
 */

#import <Metal/Metal.h>
#import <TargetConditionals.h>

#include "gpu.h"

struct mtl_fmt_desc {
    const char       *name;
    MTLPixelFormat    mtl;
    MTLVertexFormat   vtx;
    enum pl_fmt_type  type;
    int               num_comp;
    int               size;
    int               bits[4];   // component_depth / host_bits
    int               order[4];  // sample_order
};

#define IDX(...)  { __VA_ARGS__ }
#define BITS(...) { __VA_ARGS__ }

#define FMT(_name, _mtl, _vtx, _type, num, size, bits, order) \
    { _name, MTLPixelFormat##_mtl, MTLVertexFormat##_vtx, PL_FMT_##_type, \
      num, size, bits, order }

#define REGFMT(name, mtl, vtx, type, num, bits) \
    FMT(name, mtl, vtx, type, num, (num) * (bits) / 8, \
        BITS(bits, bits, bits, bits), IDX(0, 1, 2, 3))

static const struct mtl_fmt_desc mtl_fmts[] = {
    // 8-bit UNORM
    REGFMT("r8",    R8Unorm,    UCharNormalized,       UNORM, 1,  8),
    REGFMT("rg8",   RG8Unorm,   UChar2Normalized,      UNORM, 2,  8),
    REGFMT("rgba8", RGBA8Unorm, UChar4Normalized,      UNORM, 4,  8),
    FMT("bgra8",    BGRA8Unorm, UChar4Normalized_BGRA, UNORM, 4, 4,
        BITS(8, 8, 8, 8), IDX(2, 1, 0, 3)),

    // 16-bit UNORM
    REGFMT("r16",    R16Unorm,     UShortNormalized,  UNORM, 1, 16),
    REGFMT("rg16",   RG16Unorm,    UShort2Normalized, UNORM, 2, 16),
    REGFMT("rgba16", RGBA16Unorm,  UShort4Normalized, UNORM, 4, 16),

    // Signed normalized formats
    REGFMT("r8s",     R8Snorm,     CharNormalized,    SNORM, 1,  8),
    REGFMT("rg8s",    RG8Snorm,    Char2Normalized,   SNORM, 2,  8),
    REGFMT("rgba8s",  RGBA8Snorm,  Char4Normalized,   SNORM, 4,  8),
    REGFMT("r16s",    R16Snorm,    ShortNormalized,   SNORM, 1, 16),
    REGFMT("rg16s",   RG16Snorm,   Short2Normalized,  SNORM, 2, 16),
    REGFMT("rgba16s", RGBA16Snorm, Short4Normalized,  SNORM, 4, 16),

    // 16-bit half float (native host representation)
    REGFMT("r16hf",    R16Float,    Half,  FLOAT, 1, 16),
    REGFMT("rg16hf",   RG16Float,   Half2, FLOAT, 2, 16),
    REGFMT("rgba16hf", RGBA16Float, Half4, FLOAT, 4, 16),

    // 32-bit float
    REGFMT("r32f",    R32Float,    Float,  FLOAT, 1, 32),
    REGFMT("rg32f",   RG32Float,   Float2, FLOAT, 2, 32),
    REGFMT("rgb32f",  Invalid,     Float3, FLOAT, 3, 32),
    REGFMT("rgba32f", RGBA32Float, Float4, FLOAT, 4, 32),

    // Unsigned integer formats
    REGFMT("r8u",     R8Uint,     UChar,   UINT, 1,  8),
    REGFMT("rg8u",    RG8Uint,    UChar2,  UINT, 2,  8),
    REGFMT("rgba8u",  RGBA8Uint,  UChar4,  UINT, 4,  8),
    REGFMT("r16u",    R16Uint,    UShort,  UINT, 1, 16),
    REGFMT("rg16u",   RG16Uint,   UShort2, UINT, 2, 16),
    REGFMT("rgba16u", RGBA16Uint, UShort4, UINT, 4, 16),
    REGFMT("r32u",    R32Uint,    UInt,    UINT, 1, 32),
    REGFMT("rg32u",   RG32Uint,   UInt2,   UINT, 2, 32),
    REGFMT("rgb32u",  Invalid,    UInt3,   UINT, 3, 32),
    REGFMT("rgba32u", RGBA32Uint, UInt4,   UINT, 4, 32),

    // Signed integer formats
    REGFMT("r8i",     R8Sint,     Char,   SINT, 1,  8),
    REGFMT("rg8i",    RG8Sint,    Char2,  SINT, 2,  8),
    REGFMT("rgba8i",  RGBA8Sint,  Char4,  SINT, 4,  8),
    REGFMT("r16i",    R16Sint,    Short,  SINT, 1, 16),
    REGFMT("rg16i",   RG16Sint,   Short2, SINT, 2, 16),
    REGFMT("rgba16i", RGBA16Sint, Short4, SINT, 4, 16),
    REGFMT("r32i",    R32Sint,    Int,    SINT, 1, 32),
    REGFMT("rg32i",   RG32Sint,   Int2,   SINT, 2, 32),
    REGFMT("rgb32i",  Invalid,    Int3,   SINT, 3, 32),
    REGFMT("rgba32i", RGBA32Sint, Int4,   SINT, 4, 32),

    // Packed formats
    FMT("rgb10a2",  RGB10A2Unorm,  Invalid, UNORM, 4, 4,
        BITS(10, 10, 10, 2), IDX(0, 1, 2, 3)),
    FMT("bgr10a2",  BGR10A2Unorm,  Invalid, UNORM, 4, 4,
        BITS(10, 10, 10, 2), IDX(2, 1, 0, 3)),
    FMT("rgb10a2u", RGB10A2Uint,   Invalid, UINT,  4, 4,
        BITS(10, 10, 10, 2), IDX(0, 1, 2, 3)),
    FMT("rg11b10f", RG11B10Float,  Invalid, FLOAT, 3, 4,
        BITS(11, 11, 10, 0), IDX(0, 1, 2, 0)),
};

#undef FMT
#undef REGFMT
#undef BITS
#undef IDX

// Formats Metal explicitly guarantees `read_write` access for, per the
// device's readWriteTextureSupport tier.
static bool mtl_fmt_is_readwrite(MTLPixelFormat fmt, MTLReadWriteTextureTier tier)
{
    switch (fmt) {
    case MTLPixelFormatR32Float:
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatR32Sint:
        return tier >= MTLReadWriteTextureTier1;
    case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRGBA32Uint:
    case MTLPixelFormatRGBA32Sint:
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatR8Sint:
        return tier >= MTLReadWriteTextureTier2;
    default:
        return false;
    }
}

// Some pixel formats have limited texture-buffer support on Metal.
static bool mtl_fmt_texel_buffer_supported(MTLPixelFormat fmt,
                                           MTLTextureUsage usage)
{
    if (fmt == MTLPixelFormatBGR10A2Unorm)
        return false;
    if (fmt == MTLPixelFormatBGRA8Unorm &&
        (usage & MTLTextureUsageShaderWrite))
    {
        return false;
    }
    return true;
}

// Probe whether the device can back a texture-buffer view of this format with
// the given usage, so format caps only advertise validated combinations.
static bool mtl_probe_texel_buffer(id<MTLDevice> dev, MTLPixelFormat pixel_format,
                                   size_t texel_size, MTLTextureUsage usage)
{
    if (!dev || pixel_format == MTLPixelFormatInvalid || !texel_size)
        return false;
    if (!mtl_fmt_texel_buffer_supported(pixel_format, usage))
        return false;

    NSUInteger gran = [dev minimumTextureBufferAlignmentForPixelFormat:pixel_format];
    size_t align = PL_MAX((size_t) 4, texel_size);
    if (gran)
        align = pl_lcm(align, (size_t) gran);

    size_t bytes = (size_t) 64 * texel_size;
    bytes = ((bytes + align - 1) / align) * align;
    NSUInteger row_bytes = (NSUInteger) bytes;
    NSUInteger width = (NSUInteger) (bytes / texel_size);

    const MTLResourceOptions options[] = {
        MTLResourceStorageModeShared,
        MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined,
    };

    for (size_t o = 0; o < PL_ARRAY_SIZE(options); o++) {
        id<MTLBuffer> buf = [dev newBufferWithLength:row_bytes
                                             options:options[o]];
        if (!buf)
            return false;

        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        td.textureType = MTLTextureTypeTextureBuffer;
        td.pixelFormat = pixel_format;
        td.width = width;
        td.height = 1;
        td.depth = 1;
        td.mipmapLevelCount = 1;
        td.sampleCount = 1;
        td.arrayLength = 1;
        td.resourceOptions = buf.resourceOptions;
        td.usage = usage;
        id<MTLTexture> tex = [buf newTextureWithDescriptor:td
                                                    offset:0
                                               bytesPerRow:row_bytes];
        bool ok = tex != nil;
        [tex release];
        [td release];
        [buf release];
        if (!ok)
            return false;
    }

    return true;
}

size_t mtl_max_texel_size(void)
{
    size_t max = 1;
    for (size_t i = 0; i < PL_ARRAY_SIZE(mtl_fmts); i++) {
        if ((size_t) mtl_fmts[i].size > max)
            max = (size_t) mtl_fmts[i].size;
    }
    return max;
}

static uint64_t fmt_name_hash(const char *name)
{
    uint64_t h = UINT64_C(1469598103934665603);
    for (const unsigned char *p = (const unsigned char *) name; *p; p++) {
        h ^= *p;
        h *= UINT64_C(1099511628211);
    }
    return h;
}

void mtl_setup_formats(struct pl_gpu_t *gpu)
{
    id<MTLDevice> dev = mtl_device(gpu);
    MTLReadWriteTextureTier rw_tier =
        dev ? dev.readWriteTextureSupport : MTLReadWriteTextureTierNone;
    bool float32_filter = dev ? dev.supports32BitFloatFiltering : false;
    bool has_compute = gpu->glsl.compute;

    for (size_t i = 0; i < PL_ARRAY_SIZE(mtl_fmts); i++) {
        const struct mtl_fmt_desc *d = &mtl_fmts[i];
        struct pl_fmt_t *fmt = pl_alloc_obj(gpu, fmt, struct mtl_format_priv);
        struct mtl_format_priv *fp = PL_PRIV(fmt);
        fp->mtl = d->mtl;
        fp->vtx = d->vtx;

        bool vertex_only = d->mtl == MTLPixelFormatInvalid;

        fmt->name = d->name;
        fmt->signature = d->mtl != MTLPixelFormatInvalid
                       ? (uint64_t) d->mtl
                       : fmt_name_hash(d->name) | (UINT64_C(1) << 63);
        fmt->type = d->type;
        fmt->num_components = d->num_comp;
        fmt->internal_size = d->size;
        fmt->texel_size = d->size;
        fmt->texel_align = d->size;
        for (int c = 0; c < d->num_comp; c++) {
            fmt->component_depth[c] = d->bits[c];
            fmt->host_bits[c] = d->bits[c];
            fmt->sample_order[c] = d->order[c];
        }

        enum pl_fmt_caps caps = 0;
        if (vertex_only) {
            if (d->vtx != MTLVertexFormatInvalid)
                caps |= PL_FMT_CAP_VERTEX;
        } else {
            caps |= PL_FMT_CAP_SAMPLEABLE;
            bool float32 = d->type == PL_FMT_FLOAT && d->bits[0] == 32;
            if (d->type != PL_FMT_UINT && d->type != PL_FMT_SINT &&
                (!float32 || float32_filter))
            {
                caps |= PL_FMT_CAP_LINEAR;
            }
            if (d->type == PL_FMT_UNORM || d->type == PL_FMT_SNORM ||
                d->type == PL_FMT_FLOAT)
            {
                caps |= PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLENDABLE;
            }
            if ((caps & PL_FMT_CAP_SAMPLEABLE) &&
                (caps & PL_FMT_CAP_RENDERABLE))
            {
                caps |= PL_FMT_CAP_BLITTABLE;
            }
            if (has_compute)
                caps |= PL_FMT_CAP_STORABLE;
            caps |= PL_FMT_CAP_HOST_READABLE;
            if (d->vtx != MTLVertexFormatInvalid)
                caps |= PL_FMT_CAP_VERTEX;
        }
        fmt->caps = caps;

        fmt->glsl_type = pl_var_glsl_type_name(pl_var_from_fmt(fmt, ""));
        pl_assert(fmt->glsl_type);
        fmt->glsl_format = pl_fmt_glsl_format(fmt, fmt->num_components);
        if (!fmt->glsl_format && !vertex_only) {
            // Metal samples/writes logical channel order independent of the
            // memory swizzle, so swizzled formats can use the GLSL format
            // qualifier of their ordered equivalent.
            struct pl_fmt_t ordered = *fmt;
            for (int c = 0; c < fmt->num_components; c++) {
                ordered.component_depth[fmt->sample_order[c]] = fmt->component_depth[c];
                ordered.sample_order[c] = c;
            }
            fmt->glsl_format = pl_fmt_glsl_format(&ordered, fmt->num_components);
        }
        if ((fmt->caps & PL_FMT_CAP_STORABLE) && !fmt->glsl_format)
            fmt->caps &= ~PL_FMT_CAP_STORABLE;
        if ((fmt->caps & PL_FMT_CAP_STORABLE) &&
            mtl_fmt_is_readwrite(d->mtl, rw_tier))
        {
            fmt->caps |= PL_FMT_CAP_READWRITE;
        }
        if (!(fmt->caps & PL_FMT_CAP_SAMPLEABLE))
            fmt->caps &= ~PL_FMT_CAP_LINEAR;
        if (!(fmt->caps & PL_FMT_CAP_STORABLE))
            fmt->caps &= ~PL_FMT_CAP_READWRITE;
        if (!vertex_only) {
            if (mtl_probe_texel_buffer(dev, d->mtl, d->size,
                                       MTLTextureUsageShaderRead))
            {
                fmt->caps |= PL_FMT_CAP_TEXEL_UNIFORM;
            }
            if ((fmt->caps & PL_FMT_CAP_STORABLE) &&
                mtl_probe_texel_buffer(dev, d->mtl, d->size,
                                       MTLTextureUsageShaderRead |
                                       MTLTextureUsageShaderWrite))
            {
                fmt->caps |= PL_FMT_CAP_TEXEL_STORAGE;
            }
        }
        if (fmt->caps & PL_FMT_CAP_SAMPLEABLE)
            fmt->gatherable = true;

        fmt->fourcc = pl_fmt_fourcc(fmt);
        if (!fmt->caps) {
            pl_free(fmt);
            continue;
        }
        PL_ARRAY_APPEND_RAW(gpu, gpu->formats, gpu->num_formats, fmt);
    }

    PL_INFO(gpu, "Registered %d Metal formats", gpu->num_formats);
}
