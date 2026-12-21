//! A video image owned by a codec's image pool, with a timeline semaphore that orders its GPU uses.
//!
//! Every user of a frame, the codec included, follows this contract:
//! - wait on `semaphoreWaitInfo` with the stages of your first access to the image;
//! - start the barrier before that access from the same stages, with no source access, and
//!   `layout` as the old layout;
//! - signal `semaphoreSignalInfo` with the stages of every access you made (`.all_commands` if unsure);
//! - call `markSubmitted` right after the submit.
//!
//! A frame can then be released before your GPU work on it has finished.
//! At most 32 frames can be held at once: the pool returns `error.NoFreeImage` past that.
//! A frame is single-owner and must not be shared between threads.

const std = @import("std");
const vk = @import("vulkan");
const utils = @import("utils.zig");
const ImagePool = @import("image_pool.zig");
const PixelFormat = @import("media").PixelFormat;

const Frame = @This();

pub const no_pts: i64 = std.math.minInt(i64);

pub const subresource_range = vk.ImageSubresourceRange{
    .aspect_mask = .{ .color = true },
    .base_array_layer = 0,
    .base_mip_level = 0,
    .layer_count = 1,
    .level_count = 1,
};

image: vk.Image,
format: PixelFormat,
extent: vk.Extent2D,
visible_rect: vk.Rect2D,
layout: vk.ImageLayout,
sem: vk.Semaphore,
sem_value: u64,
pts: i64,
pool: *ImagePool,
index: u32,

pub const unset: Frame = .{
    .image = .null,
    .format = .unknown,
    .extent = .{ .width = 0, .height = 0 },
    .visible_rect = undefined,
    .layout = .undefined,
    .sem = .null,
    .sem_value = 0,
    .pts = no_pts,
    .pool = undefined,
    .index = 0,
};

pub const InitConfig = struct {
    format: *const vk.VideoFormatPropertiesKHR,
    extent: vk.Extent2D,
    visible_rect: vk.Rect2D,
    usage: vk.ImageUsageFlags,
    profile: *const vk.VideoProfileInfoKHR,
    queue_families: []const u32,
    pool: *ImagePool,
    index: u32,
};

pub fn init(vdev: vk.DeviceProxy, config: InitConfig) !Frame {
    const image = try vdev.createImage(&.{
        .image_type = config.format.image_type,
        .format = config.format.format,
        .tiling = config.format.image_tiling,
        .flags = config.format.image_create_flags,
        .extent = .{ .width = config.extent.width, .height = config.extent.height, .depth = 1 },
        .usage = config.usage,
        .sharing_mode = .concurrent,
        .queue_family_index_count = @intCast(config.queue_families.len),
        .p_queue_family_indices = config.queue_families.ptr,
        .mip_levels = 1,
        .array_layers = 1,
        .initial_layout = .undefined,
        .samples = .{ .@"1" = true },
        .p_next = &vk.VideoProfileListInfoKHR{ .profile_count = 1, .p_profiles = config.profile[0..1] },
    }, null);
    errdefer vdev.destroyImage(image, null);

    const sem = try vdev.createSemaphore(&.{ .p_next = &vk.SemaphoreTypeCreateInfo{
        .semaphore_type = .timeline,
        .initial_value = 0,
    } }, null);

    return .{
        .image = image,
        .format = utils.getPixelFormat(config.format.format),
        .extent = config.extent,
        .visible_rect = config.visible_rect,
        .layout = .undefined,
        .sem = sem,
        .sem_value = 0,
        .pts = no_pts,
        .pool = config.pool,
        .index = config.index,
    };
}

pub fn deinit(frame: *Frame, vdev: vk.DeviceProxy) void {
    if (frame.image == .null) return;
    vdev.destroySemaphore(frame.sem, null);
    vdev.destroyImage(frame.image, null);
    frame.* = .unset;
}

/// Returns the frame to its pool.
pub fn release(frame: *Frame) void {
    frame.pool.release(frame.index);
}

pub fn semaphoreWaitInfo(frame: *const Frame, stage_mask: vk.PipelineStageFlags2) vk.SemaphoreSubmitInfo {
    return .{
        .semaphore = frame.sem,
        .value = frame.sem_value,
        .stage_mask = stage_mask,
        .device_index = 0,
    };
}

pub fn semaphoreSignalInfo(frame: *const Frame, stage_mask: vk.PipelineStageFlags2) vk.SemaphoreSubmitInfo {
    return .{
        .semaphore = frame.sem,
        .value = frame.sem_value + 1,
        .stage_mask = stage_mask,
        .device_index = 0,
    };
}

pub fn markSubmitted(frame: *Frame, layout: vk.ImageLayout) void {
    frame.sem_value += 1;
    frame.layout = layout;
}

pub fn toCopyMemoryBarrier(frame: *Frame) vk.ImageMemoryBarrier2 {
    const barrier = vk.ImageMemoryBarrier2{
        .image = frame.image,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .old_layout = .undefined,
        .new_layout = .transfer_dst_optimal,
        .src_stage_mask = .{ .copy = true, .video_decode_khr = true },
        .src_access_mask = .{},
        .dst_stage_mask = .{ .copy = true },
        .dst_access_mask = .{ .transfer_write = true },
        .subresource_range = subresource_range,
    };

    frame.layout = .transfer_dst_optimal;
    return barrier;
}

/// Gets the frame size in bytes.
pub fn getSize(frame: *const Frame) u32 {
    const y = frame.visible_rect.extent;
    const uv = frame.getUVVisibleRect().extent;
    const bytes_per_sample: u8 = frame.format.descriptor().bytesPerSample();
    return (y.width * y.height + 2 * uv.width * uv.height) * bytes_per_sample;
}

pub fn getUVVisibleRect(frame: *const Frame) vk.Rect2D {
    const format_info = frame.format.descriptor();
    return utils.chromaRect(format_info, frame.visible_rect);
}
