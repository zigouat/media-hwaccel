//! A Vulkan device with the video and transfer queues the codecs need.
//!
//! Codecs keep a pointer to the device: it must outlive them.

const std = @import("std");
const builtin = @import("builtin");
const vk = @import("media").vk;

const Device = @This();

const max_extensions = 8;
const max_queue_families = 16;
pub const max_physical_devices = 8;

const vulkan_lib_name = switch (builtin.os.tag) {
    .windows => "vulkan-1.dll",
    .macos => "libvulkan.1.dylib",
    else => "libvulkan.so.1",
};

extern "kernel32" fn LoadLibraryA(name: [*:0]const u8) callconv(.winapi) ?std.os.windows.HMODULE;
extern "kernel32" fn GetProcAddress(module: std.os.windows.HMODULE, name: [*:0]const u8) callconv(.winapi) ?*const anyopaque;

instance: vk.Instance,
vki: vk.InstanceWrapper,
pdev: vk.PhysicalDevice,
mem_props: vk.PhysicalDeviceMemoryProperties,
non_coherent_atom_size: u64,
dev: vk.DeviceWrapper,
dev_proxy: vk.DeviceProxy,
decode_queue: vk.Queue,
decode_queue_family: u8,
transfer_queue: vk.Queue,
transfer_queue_family: u8,

/// A physical device with the properties needed to select it and its queue families.
pub const PhysicalDevice = struct {
    dev: vk.PhysicalDevice,
    props: vk.PhysicalDeviceProperties,
    queue_families: [max_queue_families]QueueFamilyProps,
    queue_family_count: u8,

    pub const QueueFamilyProps = struct {
        flags: vk.QueueFlags,
        count: u8,
        video_codec_operations: vk.VideoCodecOperationFlagsKHR,
    };

    pub fn init(vki: *const vk.InstanceWrapper, pdev: vk.PhysicalDevice) PhysicalDevice {
        var video: [max_queue_families]vk.QueueFamilyVideoPropertiesKHR = undefined;
        var families: [max_queue_families]vk.QueueFamilyProperties2 = undefined;
        for (&video, &families) |*v, *f| {
            v.* = .{ .video_codec_operations = .{} };
            f.* = .{ .p_next = v, .queue_family_properties = undefined };
        }

        var count: u32 = 0;
        vki.getPhysicalDeviceQueueFamilyProperties2(pdev, &count, null);
        count = @min(count, max_queue_families);
        vki.getPhysicalDeviceQueueFamilyProperties2(pdev, &count, &families);

        var physical_device: PhysicalDevice = .{
            .dev = pdev,
            .props = vki.getPhysicalDeviceProperties(pdev),
            .queue_families = undefined,
            .queue_family_count = @intCast(count),
        };

        for (physical_device.queue_families[0..count], families[0..count], video[0..count]) |*q, f, v| {
            q.* = .{
                .flags = f.queue_family_properties.queue_flags,
                .count = @intCast(@min(f.queue_family_properties.queue_count, std.math.maxInt(u8))),
                .video_codec_operations = v.video_codec_operations,
            };
        }
        return physical_device;
    }

    /// Returns the queue families, indexed by queue family index.
    pub fn queueFamilies(physical_device: *const PhysicalDevice) []const QueueFamilyProps {
        return physical_device.queue_families[0..physical_device.queue_family_count];
    }
};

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
    instance: vk.Instance,
    vki: vk.InstanceWrapper,
    pdev: vk.PhysicalDevice,
    vk_device: vk.Device,
    decode_queue: Queue,
    transfer_queue: Queue,
};

pub const CreateConfig = struct {
    codecs: Codecs,
};

/// Creates a vulkan instance and device.
///
/// The instance is owned by the device, call `destroy` to free the resources.
pub fn create(device: *Device, config: CreateConfig) !void {
    const get_proc = try loadGetInstanceProcAddr();

    const vkb = vk.BaseWrapper.load(get_proc);
    const instance = try vkb.createInstance(&.{
        .p_application_info = &.{
            .api_version = vk.API_VERSION_1_3.toU32(),
            .application_version = 0,
            .engine_version = 0,
        },
    }, null);

    const vki = vk.InstanceWrapper.load(instance, get_proc);
    const instance_proxy = vk.InstanceProxy.init(instance, &vki);
    errdefer instance_proxy.destroyInstance(null);

    var physical_devices_buffer: [max_physical_devices]PhysicalDevice = undefined;
    const physical_devices = try listPhysicalDevices(&vki, instance, &physical_devices_buffer);

    const idx, const families = try findSuitableDevice(physical_devices, config.codecs);
    const pdev = physical_devices[idx].dev;
    const decode_family = families.decode.family;
    const transfer_family = families.transfer.family;
    var requirements = Device.getRequirements(config.codecs);
    requirements.features12.p_next = &requirements.features13;
    const extension_names = requirements.extensionNames();

    const vk_device = try vki.createDevice(pdev, &.{
        .p_next = &requirements.features12,
        .queue_create_info_count = 2,
        .p_queue_create_infos = &[_]vk.DeviceQueueCreateInfo{
            .{ .queue_family_index = decode_family, .queue_count = 1, .p_queue_priorities = &.{1.0} },
            .{ .queue_family_index = transfer_family, .queue_count = 1, .p_queue_priorities = &.{1.0} },
        },
        .enabled_extension_count = @intCast(extension_names.len),
        .pp_enabled_extension_names = extension_names.ptr,
    }, null);

    device.init(.{
        .instance = instance,
        .vki = vki,
        .pdev = pdev,
        .vk_device = vk_device,
        .decode_queue = .{ .family = decode_family, .index = 0 },
        .transfer_queue = .{ .family = transfer_family, .index = 0 },
    });
}

/// Destroys the device and instance made by `create`.
///
/// Not for a device set up with `init`: its instance and device belong to the caller.
pub fn destroy(device: *Device) void {
    device.dev_proxy.destroyDevice(null);
    device.vki.destroyInstance(device.instance, null);
}

/// Initializes a device with the given configuration.
///
/// The instance and device are not owned by the device, they must be destroyed separately.
pub fn init(device: *Device, config: InitConfig) void {
    device.* = .{
        .instance = config.instance,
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

pub fn findQueueFamilies(physical_device: *const PhysicalDevice, codecs: Codecs) !QueueFamilies {
    const codec_ops: vk.VideoCodecOperationFlagsKHR = .{ .decode_h264_khr = codecs.h264_decode };

    var decode: ?QueueFamily = null;
    var transfer: ?QueueFamily = null;
    var transfer_only = false;
    for (physical_device.queueFamilies(), 0..) |family, index| {
        const flags = family.flags;
        const entry: QueueFamily = .{ .family = @intCast(index), .count = family.count };

        if (decode == null and flags.video_decode_khr and family.video_codec_operations.contains(codec_ops)) decode = entry;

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
        .api_version = vk.API_VERSION_1_3.toU32(),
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

pub fn listPhysicalDevices(vki: *const vk.InstanceWrapper, instance: vk.Instance, devices: []PhysicalDevice) ![]PhysicalDevice {
    var handles: [max_physical_devices]vk.PhysicalDevice = undefined;
    var count: u32 = @intCast(@min(devices.len, max_physical_devices));

    // Result may be `.incomplete` which means more devices exist.
    _ = try vki.enumeratePhysicalDevices(instance, &count, &handles);

    for (devices[0..count], handles[0..count]) |*physical_device, handle| physical_device.* = .init(vki, handle);
    return devices[0..count];
}

fn loadGetInstanceProcAddr() !vk.PfnGetInstanceProcAddr {
    if (builtin.os.tag == .windows) {
        const module = LoadLibraryA(vulkan_lib_name) orelse return error.NoVulkan;
        const proc = GetProcAddress(module, "vkGetInstanceProcAddr") orelse return error.NoVulkan;
        return @ptrCast(proc);
    }

    var lib = try std.DynLib.open(vulkan_lib_name);
    return lib.lookup(vk.PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse error.NoVulkan;
}

fn findSuitableDevice(devices: []const PhysicalDevice, codecs: Codecs) !struct { usize, QueueFamilies } {
    var best: ?struct { usize, QueueFamilies } = null;

    for (devices, 0..) |*pdev, idx| {
        if (pdev.props.api_version < vk.API_VERSION_1_3.toU32()) continue;
        const queues = findQueueFamilies(pdev, codecs) catch continue;

        if (best == null or pdev.props.device_type == .discrete_gpu) best = .{ idx, queues };
        if (devices[best.?.@"0"].props.device_type == .discrete_gpu) return .{ idx, queues };
    }

    return best orelse error.NoSuitableDevice;
}
