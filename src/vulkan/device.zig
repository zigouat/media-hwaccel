const std = @import("std");
const vk = @import("vulkan");

const Device = @This();

const max_extensions = 8;

vki: *const vk.InstanceWrapper,
pdev: vk.PhysicalDevice,
mem_props: vk.PhysicalDeviceMemoryProperties,
non_coherent_atom_size: u64,
dev: vk.DeviceWrapper,
dev_proxy: vk.DeviceProxy,
decode_queue: vk.Queue,
decode_queue_family: u8,
transfer_queue: vk.Queue,
transfer_queue_family: u8,

pub const Codecs = packed struct(u8) {
    h264_decode: bool = false,
    _: u7 = 0,
};

pub const Queue = struct { family: u8, index: u8 };

pub const QueueFamily = struct { family: u8, count: u8 };

pub const QueueFamilies = struct { decode: QueueFamily, transfer: QueueFamily };

pub const Requirements = struct {
    api_version: u32,
    extensions: [max_extensions][*:0]const u8,
    extension_count: u8,
    features12: vk.PhysicalDeviceVulkan12Features,
    features13: vk.PhysicalDeviceVulkan13Features,

    pub fn extensionNames(requirements: *const Requirements) []const [*:0]const u8 {
        return requirements.extensions[0..requirements.extension_count];
    }

    fn addExtension(requirements: *Requirements, name: [*:0]const u8) void {
        for (requirements.extensionNames()) |existing| {
            if (std.mem.orderZ(u8, existing, name) == .eq) return;
        }
        requirements.extensions[requirements.extension_count] = name;
        requirements.extension_count += 1;
    }
};

pub const InitConfig = struct {
    vki: *const vk.InstanceWrapper,
    pdev: vk.PhysicalDevice,
    vk_device: vk.Device,
    decode_queue: Queue,
    transfer_queue: Queue,
};

pub fn init(device: *Device, config: InitConfig) void {
    device.* = .{
        .vki = config.vki,
        .pdev = config.pdev,
        .mem_props = config.vki.getPhysicalDeviceMemoryProperties(config.pdev),
        .non_coherent_atom_size = config.vki.getPhysicalDeviceProperties(config.pdev).limits.non_coherent_atom_size,
        .dev = vk.DeviceWrapper.load(config.vk_device, config.vki.dispatch.vkGetDeviceProcAddr.?),
        .dev_proxy = undefined,
        .decode_queue = undefined,
        .decode_queue_family = config.decode_queue.family,
        .transfer_queue = undefined,
        .transfer_queue_family = config.transfer_queue.family,
    };
    device.dev_proxy = vk.DeviceProxy.init(config.vk_device, &device.dev);
    device.decode_queue = device.dev_proxy.getDeviceQueue2(&.{ .queue_family_index = config.decode_queue.family, .queue_index = config.decode_queue.index });
    device.transfer_queue = device.dev_proxy.getDeviceQueue2(&.{ .queue_family_index = config.transfer_queue.family, .queue_index = config.transfer_queue.index });
}

pub fn findQueueFamilies(allocator: std.mem.Allocator, vki: *const vk.InstanceWrapper, pdev: vk.PhysicalDevice, codecs: Codecs) !QueueFamilies {
    var count: u32 = 0;
    vki.getPhysicalDeviceQueueFamilyProperties2(pdev, &count, null);
    const families = try allocator.alloc(vk.QueueFamilyProperties2, count);
    defer allocator.free(families);

    const video = try allocator.alloc(vk.QueueFamilyVideoPropertiesKHR, count);
    defer allocator.free(video);

    for (video, families) |*v, *f| {
        v.* = .{ .video_codec_operations = .{} };
        f.* = .{ .p_next = v, .queue_family_properties = undefined };
    }
    vki.getPhysicalDeviceQueueFamilyProperties2(pdev, &count, families.ptr);

    const codec_ops: vk.VideoCodecOperationFlagsKHR = .{ .decode_h264_khr = codecs.h264_decode };

    var decode: ?QueueFamily = null;
    var transfer: ?QueueFamily = null;
    var transfer_only = false;
    for (families, video, 0..) |family, v, index| {
        const props = family.queue_family_properties;
        const flags = props.queue_flags;
        const entry: QueueFamily = .{ .family = @intCast(index), .count = @intCast(props.queue_count) };

        if (decode == null and flags.video_decode_khr and v.video_codec_operations.contains(codec_ops)) decode = entry;

        if (flags.transfer and !flags.video_decode_khr and !flags.video_encode_khr) {
            const is_transfer_only = !flags.graphics and !flags.compute;
            if (transfer == null or (is_transfer_only and !transfer_only)) {
                transfer = entry;
                transfer_only = is_transfer_only;
            }
        }
    }

    return .{
        .decode = decode orelse return error.NoDecodeQueue,
        .transfer = transfer orelse return error.NoTransferQueue,
    };
}

pub fn getRequirements(codecs: Codecs) Requirements {
    var requirements: Requirements = .{
        .api_version = @bitCast(vk.API_VERSION_1_3),
        .extensions = undefined,
        .extension_count = 0,
        .features12 = .{ .timeline_semaphore = .true },
        .features13 = .{ .synchronization_2 = .true },
    };

    if (codecs.h264_decode) {
        requirements.addExtension(vk.device_extensions.khr_video_queue.name);
        requirements.addExtension(vk.device_extensions.khr_video_decode_queue.name);
        requirements.addExtension(vk.device_extensions.khr_video_decode_h_264.name);
    }

    return requirements;
}
