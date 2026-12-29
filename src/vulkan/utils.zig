const media = @import("media");
const vk = media.vk;
const h264 = media.codecs.h264;
const PixelFormat = media.PixelFormat;

/// Returns the visible picture of a frame, in luma samples of its image.
pub fn visibleRect(frame: *const media.VideoFrame) vk.Rect2D {
    const crop = frame.crop;
    return .{
        .offset = .{ .x = @intCast(crop.left), .y = @intCast(crop.top) },
        .extent = .{
            .width = frame.width - crop.left - crop.right,
            .height = frame.height - crop.top - crop.bottom,
        },
    };
}

pub fn chromaExtent(desc: PixelFormat.Descriptor, extent: vk.Extent2D) vk.Extent2D {
    return .{
        .width = @divCeil(extent.width, @as(u32, 1) << desc.log2_chroma_w),
        .height = @divCeil(extent.height, @as(u32, 1) << desc.log2_chroma_h),
    };
}

pub fn chromaRect(desc: PixelFormat.Descriptor, rect: vk.Rect2D) vk.Rect2D {
    return .{
        .offset = .{ .x = rect.offset.x >> desc.log2_chroma_w, .y = rect.offset.y >> desc.log2_chroma_h },
        .extent = chromaExtent(desc, rect.extent),
    };
}

pub fn planeAspect(plane: u2) vk.ImageAspectFlags {
    return switch (plane) {
        0 => .{ .plane_0 = true },
        1 => .{ .plane_1 = true },
        2 => .{ .plane_2 = true },
        3 => unreachable,
    };
}

/// Returns the format of a view of one plane, or `.undefined` if the plane doesn't exist.
///
/// Luma and planar chroma planes are single-component (`r8_unorm`, `r10x6_unorm_pack16`, ...),
/// the interleaved chroma plane of a semi-planar format has two (`r8g8_unorm`, ...).
/// Use it with `planeAspect(plane)` as the view's aspect.
pub fn planeFormat(pixel_format: PixelFormat, plane: u2) vk.Format {
    const desc = pixel_format.descriptor();
    if (desc.layout == .interleaved or plane >= desc.planeCount()) return .undefined;

    const two_components = desc.layout == .semi_planar and plane == 1;
    return switch (desc.bit_depth_minus8) {
        0 => if (two_components) .r8g8_unorm else .r8_unorm,
        // Vulkan has 10 and 12-bit plane formats only with the samples in the high bits.
        2 => if (!desc.msb_aligned) .undefined else if (two_components) .r10x6g10x6_unorm_2pack16 else .r10x6_unorm_pack16,
        4 => if (!desc.msb_aligned) .undefined else if (two_components) .r12x4g12x4_unorm_2pack16 else .r12x4_unorm_pack16,
        8 => if (two_components) .r16g16_unorm else .r16_unorm,
        else => .undefined,
    };
}

pub fn getMemoryIndex(mem_props: *const vk.PhysicalDeviceMemoryProperties, mem_req: vk.MemoryRequirements, preferences: []const u32) ?u32 {
    var bits = mem_req.memory_type_bits;
    var prefer_id: usize = preferences.len;
    var found_index: ?u32 = null;

    while (bits != 0) {
        const index = @ctz(bits);
        const mem_property = mem_props.memory_types[index].property_flags.toInt();
        for (0..preferences.len) |i| if (mem_property & preferences[i] == preferences[i]) {
            if (i < prefer_id) {
                prefer_id = i;
                found_index = index;
                break;
            }
        };

        bits &= bits - 1;
    }

    return found_index;
}

pub fn h264ProfileFromSps(sps: *const h264.Sps) struct { vk.VideoDecodeH264ProfileInfoKHR, vk.VideoProfileInfoKHR } {
    const chroma_subsampling = switch (sps.chroma_format_idc) {
        .monochrome => vk.VideoChromaSubsamplingFlagsKHR{ .monochrome_khr = true },
        .yuv420 => vk.VideoChromaSubsamplingFlagsKHR{ .@"420_khr" = true },
        .yuv422 => vk.VideoChromaSubsamplingFlagsKHR{ .@"422_khr" = true },
        .yuv444 => vk.VideoChromaSubsamplingFlagsKHR{ .@"444_khr" = true },
    };

    const h264_profile_info: vk.VideoDecodeH264ProfileInfoKHR = .{
        .std_profile_idc = @fromBackingInt(@backingInt(sps.profile_idc)),
        .picture_layout = .{ .interlaced_interleaved_lines_khr = !sps.flags.frame_mbs_only_flag },
    };

    const profile: vk.VideoProfileInfoKHR = .{
        .video_codec_operation = .{ .decode_h264_khr = true },
        .chroma_subsampling = chroma_subsampling,
        .luma_bit_depth = .{
            .@"8_khr" = sps.bit_depth_luma_minus8 == 0,
            .@"10_khr" = sps.bit_depth_luma_minus8 == 2,
            .@"12_khr" = sps.bit_depth_luma_minus8 == 4,
        },
        .chroma_bit_depth = .{
            .@"8_khr" = sps.bit_depth_chroma_minus8 == 0,
            .@"10_khr" = sps.bit_depth_chroma_minus8 == 2,
            .@"12_khr" = sps.bit_depth_chroma_minus8 == 4,
        },
        .p_next = null,
    };

    return .{ h264_profile_info, profile };
}

/// Returns the pixel format of a multi-planar Vulkan format, or `.unknown`.
pub fn getPixelFormat(format: vk.Format) PixelFormat {
    inline for (format_table) |entry| if (entry[0] == format) return entry[1];
    return .unknown;
}

/// Returns the multi-planar Vulkan format of a pixel format, or `.undefined` if Vulkan has none.
///
/// A view with this format covers the whole image; sample it through a `VkSamplerYcbcrConversion`.
pub fn getVkFormat(pixel_format: PixelFormat) vk.Format {
    inline for (format_table) |entry| if (entry[1] == pixel_format) return entry[0];
    return .undefined;
}

// Shared by getPixelFormat and getVkFormat so both directions stay in step.
const format_table = [_]struct { vk.Format, PixelFormat }{
    .{ .g8_b8r8_2plane_420_unorm, .nv12 },
    .{ .g8_b8r8_2plane_422_unorm, .nv16 },
    .{ .g8_b8r8_2plane_444_unorm, .nv24 },
    .{ .g8_b8_r8_3plane_420_unorm, .yuv420p },
    .{ .g8_b8_r8_3plane_422_unorm, .yuv422p },
    .{ .g8_b8_r8_3plane_444_unorm, .yuv444p },
    .{ .g10x6_b10x6r10x6_2plane_420_unorm_3pack16, .p010 },
    .{ .g10x6_b10x6r10x6_2plane_422_unorm_3pack16, .p210 },
    .{ .g10x6_b10x6r10x6_2plane_444_unorm_3pack16, .p410 },
    .{ .g12x4_b12x4r12x4_2plane_420_unorm_3pack16, .p012 },
    .{ .g12x4_b12x4r12x4_2plane_422_unorm_3pack16, .p212 },
    .{ .g12x4_b12x4r12x4_2plane_444_unorm_3pack16, .p412 },
    .{ .g16_b16r16_2plane_420_unorm, .p016 },
    .{ .g16_b16r16_2plane_422_unorm, .p216 },
    .{ .g16_b16r16_2plane_444_unorm, .p416 },
    .{ .g10x6_b10x6_r10x6_3plane_420_unorm_3pack16, .yuv420p10msb },
    .{ .g10x6_b10x6_r10x6_3plane_422_unorm_3pack16, .yuv422p10msb },
    .{ .g10x6_b10x6_r10x6_3plane_444_unorm_3pack16, .yuv444p10msb },
    .{ .g12x4_b12x4_r12x4_3plane_420_unorm_3pack16, .yuv420p12msb },
    .{ .g12x4_b12x4_r12x4_3plane_422_unorm_3pack16, .yuv422p12msb },
    .{ .g12x4_b12x4_r12x4_3plane_444_unorm_3pack16, .yuv444p12msb },
    .{ .g16_b16_r16_3plane_420_unorm, .yuv420p16 },
    .{ .g16_b16_r16_3plane_422_unorm, .yuv422p16 },
    .{ .g16_b16_r16_3plane_444_unorm, .yuv444p16 },
};

test "getVkFormat is the inverse of getPixelFormat" {
    const std = @import("std");
    inline for (format_table) |entry| {
        try std.testing.expectEqual(entry[0], getVkFormat(getPixelFormat(entry[0])));
    }
    try std.testing.expectEqual(vk.Format.undefined, getVkFormat(.unknown));
}

test "planeFormat" {
    const std = @import("std");
    try std.testing.expectEqual(vk.Format.r8_unorm, planeFormat(.nv12, 0));
    try std.testing.expectEqual(vk.Format.r8g8_unorm, planeFormat(.nv12, 1));
    try std.testing.expectEqual(vk.Format.undefined, planeFormat(.nv12, 2));
    try std.testing.expectEqual(vk.Format.r10x6g10x6_unorm_2pack16, planeFormat(.p010, 1));
    try std.testing.expectEqual(vk.Format.r12x4_unorm_pack16, planeFormat(.yuv420p12msb, 2));
    try std.testing.expectEqual(vk.Format.undefined, planeFormat(.yuv420p10, 0));
}

test "visibleRect: removes the crop from every edge" {
    const std = @import("std");
    var frame: media.VideoFrame = .unset;
    frame.width = 352;
    frame.height = 288;
    frame.crop = .{ .top = 8, .left = 16, .bottom = 24, .right = 32 };
    const rect = visibleRect(&frame);
    try std.testing.expectEqual(vk.Offset2D{ .x = 16, .y = 8 }, rect.offset);
    try std.testing.expectEqual(vk.Extent2D{ .width = 304, .height = 256 }, rect.extent);
}
