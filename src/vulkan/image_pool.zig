//! A pool of images handed out as reference-counted `VideoFrame`.

const std = @import("std");
const media = @import("media");
const utils = @import("utils.zig");
const Device = @import("device.zig");

const ImagePool = @This();
const vk = media.vk;
const Frame = media.VideoFrame;

const max_entries = 32;

pub const subresource_range = vk.ImageSubresourceRange{
    .aspect_mask = .{ .color = true },
    .base_array_layer = 0,
    .base_mip_level = 0,
    .layer_count = 1,
    .level_count = 1,
};

device: *const Device,
entries: [max_entries]Entry,
mask: std.atomic.Value(u32),
/// Entries created with a previous configuration, destroyed once they are no longer held.
retired_mask: u32,
format: vk.VideoFormatPropertiesKHR,
extent: vk.Extent2D,
crop: Frame.Crop,
profile: vk.VideoProfileInfoKHR,
usage: vk.ImageUsageFlags,
queue_families: [16]u32,
queue_count: u8,

pub const InitConfig = struct {
    device: *const Device,
    usage: vk.ImageUsageFlags,
    queue_families: []const u32,
    image: ImageConfig,
};

pub const ImageConfig = struct {
    format: vk.VideoFormatPropertiesKHR,
    extent: vk.Extent2D,
    crop: Frame.Crop,
    profile: vk.VideoProfileInfoKHR,
};

pub const unset: ImagePool = .{
    .device = undefined,
    .entries = @splat(.unset),
    .mask = .init(std.math.maxInt(u32)),
    .retired_mask = 0,
    .format = undefined,
    .extent = undefined,
    .crop = .unset,
    .profile = undefined,
    .usage = undefined,
    .queue_families = @splat(0),
    .queue_count = 0,
};

pub const Entry = struct {
    frame_buffer: Frame.Buffer,
    mem: vk.DeviceMemory,
    view: vk.ImageView,

    const unset: Entry = .{ .frame_buffer = .unset, .mem = .null, .view = .null };

    fn isUnset(entry: *const Entry) bool {
        return entry.frame_buffer.data == .none;
    }

    fn deinit(entry: *Entry, device: *const Device) void {
        if (entry.isUnset()) return;
        const vdev = device.dev_proxy;
        const data = &entry.frame_buffer.data.vulkan;
        _ = vdev.waitSemaphores(&.{
            .semaphore_count = 1,
            .p_semaphores = &.{data.sem},
            .p_values = &.{data.sem_value},
        }, std.math.maxInt(u64)) catch {};

        vdev.destroyImageView(entry.view, null);
        vdev.destroySemaphore(data.sem, null);
        vdev.destroyImage(data.image, null);
        vdev.freeMemory(entry.mem, null);
        entry.* = .unset;
    }
};

pub fn init(config: InitConfig) ImagePool {
    std.debug.assert(config.queue_families.len <= 16);

    var pool: ImagePool = .{
        .device = config.device,
        .entries = @splat(.unset),
        .mask = .init(0),
        .retired_mask = 0,
        .format = config.image.format,
        .extent = config.image.extent,
        .crop = config.image.crop,
        .profile = config.image.profile,
        .usage = config.usage,
        .queue_families = @splat(0),
        .queue_count = @intCast(config.queue_families.len),
    };

    @memcpy(pool.queue_families[0..config.queue_families.len], config.queue_families);
    return pool;
}

/// Changes the configuration of the images.
///
/// Frames already handed out stay valid until their last `unref`.
pub fn reset(pool: *ImagePool, image: ImageConfig) void {
    pool.retired_mask = std.math.maxInt(u32);
    pool.destroyRetired();

    pool.format = image.format;
    pool.extent = image.extent;
    pool.crop = image.crop;
    pool.profile = image.profile;
}

pub fn deinit(pool: *ImagePool) void {
    for (&pool.entries) |*entry| entry.deinit(pool.device);
    pool.mask = .init(0);
    pool.retired_mask = 0;
}

/// Acquires a free frame from the pool.
///
/// Fails with `error.Exhaused` when all the images are held.
pub fn acquire(pool: *ImagePool) !Frame {
    pool.destroyRetired();

    // An entry released since `destroyRetired` still has the previous configuration: skip it.
    // Acquire ordering: the last user of an entry may have updated it from another thread.
    const idx = @ctz(~(pool.mask.load(.acquire) | pool.retired_mask));
    if (idx >= pool.entries.len) return error.Exhausted;
    const entry = &pool.entries[idx];
    if (entry.isUnset()) try pool.createEntry(entry);

    entry.frame_buffer.ref_count = .init(1);
    _ = pool.mask.fetchOr(entryBit(idx), .monotonic);
    return .{
        .width = pool.extent.width,
        .height = pool.extent.height,
        .crop = pool.crop,
        .pixel_format = utils.getPixelFormat(pool.format.format),
        .pts = media.no_pts,
        .buffer = &entry.frame_buffer,
        .strides = @splat(0),
    };
}

/// Returns the view of the whole image of a frame acquired from a pool.
pub fn getImageView(frame: *const Frame) vk.ImageView {
    const entry: *const Entry = @fieldParentPtr("frame_buffer", frame.buffer);
    return entry.view;
}

pub fn isUnset(pool: *const ImagePool) bool {
    return pool.queue_count == 0;
}

fn createEntry(pool: *ImagePool, entry: *Entry) !void {
    const vdev = pool.device.dev_proxy;

    const image = try vdev.createImage(&.{
        .image_type = pool.format.image_type,
        .format = pool.format.format,
        .tiling = pool.format.image_tiling,
        .flags = pool.format.image_create_flags,
        .extent = .{ .width = pool.extent.width, .height = pool.extent.height, .depth = 1 },
        .usage = pool.usage,
        .sharing_mode = .concurrent,
        .queue_family_index_count = pool.queue_count,
        .p_queue_family_indices = &pool.queue_families,
        .mip_levels = 1,
        .array_layers = 1,
        .initial_layout = .undefined,
        .samples = .{ .@"1" = true },
        .p_next = &vk.VideoProfileListInfoKHR{ .profile_count = 1, .p_profiles = &.{pool.profile} },
    }, null);
    errdefer vdev.destroyImage(image, null);

    const sem = try vdev.createSemaphore(&.{
        .p_next = &vk.SemaphoreTypeCreateInfo{ .semaphore_type = .timeline, .initial_value = 0 },
    }, null);
    errdefer vdev.destroySemaphore(sem, null);

    const mem_reqs = vdev.getImageMemoryRequirements(image);
    const mem_preferences = &.{(vk.MemoryPropertyFlags{ .device_local = true }).toInt()};
    const mem_index = utils.getMemoryIndex(&pool.device.mem_props, mem_reqs, mem_preferences) orelse
        return error.NoDeviceLocalMemory;

    const mem = try vdev.allocateMemory(&.{ .allocation_size = mem_reqs.size, .memory_type_index = mem_index }, null);
    errdefer vdev.freeMemory(mem, null);
    try vdev.bindImageMemory(image, mem, 0);

    const view = try vdev.createImageView(&.{
        .view_type = .@"2d",
        .components = pool.format.component_mapping,
        .subresource_range = subresource_range,
        .image = image,
        .format = pool.format.format,
    }, null);

    entry.* = .{
        .frame_buffer = .{
            .ctx = pool,
            .release = release,
            .data = .{ .vulkan = .{
                .image = image,
                .sem = sem,
                .sem_value = 0,
                .format = pool.format.format,
                .layout = .undefined,
                .mutex = .init,
                .extent = pool.extent,
            } },
            .ref_count = .init(0),
        },
        .mem = mem,
        .view = view,
    };
}

fn release(ctx: ?*anyopaque, buffer: *Frame.Buffer) void {
    const pool: *ImagePool = @ptrCast(@alignCast(ctx.?));
    const entry: *Entry = @fieldParentPtr("frame_buffer", buffer);
    const bit = entryBit(entry - &pool.entries[0]);
    const previous = pool.mask.fetchAnd(~bit, .release);
    std.debug.assert(previous & bit != 0);
}

fn destroyRetired(pool: *ImagePool) void {
    var free = pool.retired_mask & ~pool.mask.load(.acquire);
    pool.retired_mask &= ~free;
    while (free != 0) : (free &= free - 1) pool.entries[@ctz(free)].deinit(pool.device);
}

fn entryBit(index: usize) u32 {
    return @as(u32, 1) << @intCast(index);
}

const testing = std.testing;

// Marks every image as created, without a device.
fn initTestPool(pool: *ImagePool) void {
    pool.* = .unset;
    pool.mask = .init(0);
    pool.format.format = .g8_b8r8_2plane_420_unorm;
    pool.extent = .{ .width = 1920, .height = 1088 };
    pool.crop = .{ .top = 0, .left = 0, .bottom = 8, .right = 0 };
    for (&pool.entries) |*entry| {
        entry.frame_buffer.data = .{ .vulkan = .unset };
        entry.frame_buffer.ctx = pool;
        entry.frame_buffer.release = release;
    }
}

test "ImagePool.acquire: acquire a frame from the pool" {
    var pool: ImagePool = undefined;
    initTestPool(&pool);
    var frame = try pool.acquire();
    try testing.expectEqual(&pool.entries[0].frame_buffer, frame.buffer);
    try testing.expectEqual(1088, frame.height);
    try testing.expectEqual(8, frame.crop.bottom);
    try testing.expectEqual(media.PixelFormat.nv12, frame.pixel_format);
    try testing.expectEqual(0b1, pool.mask.raw);

    var frame2 = try pool.acquire();
    try testing.expectEqual(0b11, pool.mask.raw);

    _ = try pool.acquire();
    try testing.expectEqual(0b111, pool.mask.raw);

    frame2.unref();
    try testing.expectEqual(0b101, pool.mask.raw);
    frame.unref();
    try testing.expectEqual(0b100, pool.mask.raw);
}

test "ImagePool.acquire: returns error.Exhausted when pool is full" {
    var pool: ImagePool = undefined;
    initTestPool(&pool);
    for (0..pool.entries.len) |_| _ = try pool.acquire();
    try testing.expectEqual(pool.entries.len, @popCount(pool.mask.raw));
    try testing.expectError(error.Exhausted, pool.acquire());
}

test "ImagePool: an image is reused only after the last unref" {
    var pool: ImagePool = undefined;
    initTestPool(&pool);
    var frame = try pool.acquire();
    var copy = frame.retain();
    const frame_buffer = frame.buffer;

    frame.unref();
    var other = try pool.acquire();
    try testing.expect(other.buffer != frame_buffer);

    copy.unref();
    var reused = try pool.acquire();
    try testing.expectEqual(frame_buffer, reused.buffer);
    reused.unref();
    other.unref();
}

test "ImagePool.reset: a held image is retired until its last unref" {
    var pool: ImagePool = undefined;
    initTestPool(&pool);
    // Entries that were never created need no device to be destroyed.
    for (pool.entries[1..]) |*entry| entry.* = .unset;
    var frame = try pool.acquire();

    pool.reset(.{
        .format = pool.format,
        .extent = .{ .width = 176, .height = 144 },
        .crop = .unset,
        .profile = undefined,
    });
    try testing.expectEqual(0b1, pool.retired_mask);
    try testing.expectEqual(1920, frame.width);
    try testing.expect(!pool.entries[0].isUnset());

    frame.unref();
    try testing.expectEqual(0, pool.mask.raw);
    try testing.expectEqual(0b1, pool.retired_mask);
}

test "ImagePool: last unref from any thread" {
    const thread_count = 4;
    var pool: ImagePool = undefined;
    initTestPool(&pool);

    const run = struct {
        fn call(frames: *[max_entries]Frame) void {
            for (frames) |*frame| frame.unref();
        }
    }.call;

    for (0..100) |_| {
        var frames: [thread_count][max_entries]Frame = undefined;
        for (&frames[0]) |*frame| frame.* = try pool.acquire();
        for (frames[1..]) |*copies| for (copies, &frames[0]) |*copy, *frame| {
            copy.* = frame.retain();
        };

        var threads: [thread_count]std.Thread = undefined;
        for (&threads, &frames) |*thread, *copies| thread.* = try std.Thread.spawn(.{}, run, .{copies});
        for (threads) |thread| thread.join();
        try testing.expectEqual(0, pool.mask.load(.acquire));
    }
}
