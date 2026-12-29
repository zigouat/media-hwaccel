const std = @import("std");
const media = @import("media");
const vk = media.vk;
const media_hwaccel = @import("media_hwaccel");

const FrameDumper = @This();
const Io = std.Io;
const utils = media_hwaccel.vulkan.utils;
const Device = media_hwaccel.vulkan.Device;
const Frame = media.VideoFrame;
const Buffer = media_hwaccel.vulkan.Buffer;

device: *const Device,
dir: ?Io.Dir,
counter: u32,
pool: vk.CommandPool,
cmd: vk.CommandBuffer,
fence: vk.Fence,
buffer: Buffer,
capacity: u64,

pub fn init(frame_dumper: *FrameDumper, io: Io, device: *const Device, path: ?[]const u8) !void {
    const vdev = device.dev_proxy;
    frame_dumper.device = device;
    frame_dumper.buffer = .unset;
    frame_dumper.capacity = 0;

    frame_dumper.counter = 0;
    frame_dumper.dir = if (path) |p| try Io.Dir.cwd().createDirPathOpen(io, p, .{}) else null;
    errdefer if (frame_dumper.dir) |dir| dir.close(io);

    frame_dumper.pool = try vdev.createCommandPool(&.{
        .queue_family_index = device.transfer_queue_family,
        .flags = .{ .reset_command_buffer = true },
    }, null);
    errdefer vdev.destroyCommandPool(frame_dumper.pool, null);

    var cmds: [1]vk.CommandBuffer = undefined;
    try vdev.allocateCommandBuffers(&.{ .command_pool = frame_dumper.pool, .level = .primary, .command_buffer_count = 1 }, &cmds);
    frame_dumper.cmd = cmds[0];
    frame_dumper.fence = try vdev.createFence(&.{}, null);
}

pub fn deinit(frame_dumper: *FrameDumper, io: Io) void {
    const vdev = frame_dumper.device.dev_proxy;
    frame_dumper.releaseBuffer();
    vdev.destroyFence(frame_dumper.fence, null);
    vdev.destroyCommandPool(frame_dumper.pool, null);
    if (frame_dumper.dir) |dir| dir.close(io);
}

pub fn dump(frame_dumper: *FrameDumper, io: Io, frame: *const Frame) !void {
    const dir = frame_dumper.dir orelse return error.NoOutputDirectory;
    const data = try frame_dumper.readback(io, frame);

    var name_buf: [32]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_buf, "frame_{d:0>6}.{s}", .{ frame_dumper.counter, @tagName(frame.pixel_format) });
    try dir.writeFile(io, .{ .sub_path = name, .data = data });
    frame_dumper.counter += 1;
}

/// Copies the visible picture of a frame to host memory, planes tightly packed.
///
/// The data is valid until the next readback.
pub fn readback(frame_dumper: *FrameDumper, io: Io, frame: *const Frame) ![]const u8 {
    const vdev = frame_dumper.device.dev_proxy;

    const visible = utils.visibleRect(frame).extent;
    const layout = try Frame.calcFrameSize(frame.pixel_format, visible.width, visible.height, .@"1");
    var size: u64 = 0;
    for (layout.sizes) |plane_size| size += plane_size;
    try frame_dumper.ensureCapacity(size);

    try frame_dumper.submitCopy(io, frame, layout.sizes[0..3]);
    _ = try vdev.waitForFences(&.{frame_dumper.fence}, .true, std.math.maxInt(u64));
    try vdev.resetFences(&.{frame_dumper.fence});

    try frame_dumper.buffer.invalidate(vdev, 0, size);
    return frame_dumper.buffer.mapped[0..size];
}

fn submitCopy(frame_dumper: *FrameDumper, io: Io, frame: *const Frame, plane_sizes: *const [3]usize) !void {
    const vdev = frame_dumper.device.dev_proxy;
    const data = frame.dataAs(.vulkan);
    const format_desc = frame.pixel_format.descriptor();
    const rect = utils.visibleRect(frame);
    const uv_rect = utils.chromaRect(format_desc, rect);
    const regions = [3]vk.BufferImageCopy2{
        planeRegion(.{ .plane_0 = true }, 0, rect),
        planeRegion(.{ .plane_1 = true }, plane_sizes[0], uv_rect),
        planeRegion(.{ .plane_2 = true }, plane_sizes[0] + plane_sizes[1], uv_rect),
    };

    try data.lock(io);
    defer data.unlock(io);

    const cmd = frame_dumper.cmd;
    try vdev.beginCommandBuffer(cmd, &.{ .flags = .{ .one_time_submit = true } });

    vdev.cmdPipelineBarrier2(cmd, &.{
        .image_memory_barrier_count = 1,
        .p_image_memory_barriers = &.{.{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{},
            .dst_stage_mask = .{ .copy = true },
            .dst_access_mask = .{ .transfer_read = true },
            .old_layout = data.layout,
            .new_layout = .transfer_src_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = data.image,
            .subresource_range = .{ .aspect_mask = .{ .color = true }, .base_mip_level = 0, .level_count = 1, .base_array_layer = 0, .layer_count = 1 },
        }},
    });

    vdev.cmdCopyImageToBuffer2(cmd, &.{
        .src_image = data.image,
        .src_image_layout = .transfer_src_optimal,
        .dst_buffer = frame_dumper.buffer.buffer,
        .region_count = format_desc.planeCount(),
        .p_regions = &regions,
    });

    vdev.cmdPipelineBarrier2(cmd, &.{
        .buffer_memory_barrier_count = 1,
        .p_buffer_memory_barriers = &.{.{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .host = true },
            .dst_access_mask = .{ .host_read = true },
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .buffer = frame_dumper.buffer.buffer,
            .offset = 0,
            .size = vk.WHOLE_SIZE,
        }},
    });

    try vdev.endCommandBuffer(cmd);

    try vdev.queueSubmit2(frame_dumper.device.transfer_queue, &.{.{
        .wait_semaphore_info_count = 1,
        .p_wait_semaphore_infos = &.{data.semaphoreWaitInfo(.{ .copy = true })},
        .command_buffer_info_count = 1,
        .p_command_buffer_infos = &.{.{ .command_buffer = cmd, .device_mask = 0 }},
        .signal_semaphore_info_count = 1,
        .p_signal_semaphore_infos = &.{data.semaphoreSignalInfo(.{ .copy = true })},
    }}, frame_dumper.fence);
    data.markSubmitted(.transfer_src_optimal);
}

fn ensureCapacity(frame_dumper: *FrameDumper, size: u64) !void {
    if (size <= frame_dumper.capacity) return;
    const device = frame_dumper.device;
    const vdev = device.dev_proxy;
    frame_dumper.buffer.deinit(vdev);

    // Cached memory makes host reads fast; fall back to whatever host-visible memory exists.
    const mem_prefs = [_]u32{
        (vk.MemoryPropertyFlags{ .host_visible = true, .host_coherent = true, .host_cached = true }).toInt(),
        (vk.MemoryPropertyFlags{ .host_visible = true, .host_cached = true }).toInt(),
        (vk.MemoryPropertyFlags{ .host_visible = true }).toInt(),
    };
    frame_dumper.buffer = try .init(vdev, Buffer.InitConfig{
        .size = size,
        .usage = .{ .transfer_dst = true },
        .memory_preferences = &mem_prefs,
        .memory_properties = &device.mem_props,
        .non_coherent_atom_size = device.non_coherent_atom_size,
    });
    frame_dumper.capacity = size;
}

fn releaseBuffer(frame_dumper: *FrameDumper) void {
    const vdev = frame_dumper.device.dev_proxy;
    frame_dumper.buffer.deinit(vdev);
    frame_dumper.capacity = 0;
}

fn planeRegion(aspect: vk.ImageAspectFlags, offset: u64, rect: vk.Rect2D) vk.BufferImageCopy2 {
    return .{
        .buffer_offset = offset,
        .buffer_row_length = 0,
        .buffer_image_height = 0,
        .image_subresource = .{ .aspect_mask = aspect, .mip_level = 0, .base_array_layer = 0, .layer_count = 1 },
        .image_offset = .{ .x = rect.offset.x, .y = rect.offset.y, .z = 0 },
        .image_extent = .{ .width = rect.extent.width, .height = rect.extent.height, .depth = 1 },
    };
}
