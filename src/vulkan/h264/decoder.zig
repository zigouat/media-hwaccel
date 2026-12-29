//! H.264 decoder on Vulkan Video.
//!
//! - The decoder keeps a pointer to its `Device`, which must outlive it.
//! - Everything obtained from the decoder (frames, image views, GPU work on them) must be released
//!   or finished before `deinit`, which destroys every pool image, held or not.
//! - Teardown never fails: `deinit` returns `void` and may block on the GPU.

const std = @import("std");
const media = @import("media");
const vk = media.vk;
const utils = @import("../utils.zig");
const Device = @import("../device.zig");
const Buffer = @import("../buffer.zig");
const h264 = media.codecs.h264;
const ImagePool = @import("../image_pool.zig");

pub const no_pts = media.no_pts;

const Decoder = @This();
const Frame = media.VideoFrame;

const ring_size = 4;
const bitstream_region_size = 256 * 1024;

allocator: std.mem.Allocator,
dev: *const Device,
vdev: vk.DeviceProxy,
command_pool: vk.CommandPool,
// [0..ring_size] used for decode command buffers, [ring_size..ring_size*2] used for transfer command buffers
command_buffers: [ring_size * 2]vk.CommandBuffer,
cmd_buffer_sem: [ring_size * 2]u64,
cmd_buffer_idx: std.math.IntFittingRange(0, ring_size - 1),
transfer_cmd_buffer_idx: std.math.IntFittingRange(0, ring_size - 1),
session: Session,
reset_params: bool,
// H264 state
sps_params: [32][]const u8,
pps_params: std.AutoHashMapUnmanaged(u8, h264.Pps),
sps_updated: u32, // mask of updated SPS IDs
dpb: h264.DPB,
poc_decoder: h264.PocDecoder,
access_unit: AccessUnit,
pending_access_unit: PendingAccessUnit,

frame_usage: vk.ImageUsageFlags,
image_pool: ImagePool,
timeline_sem: vk.Semaphore,
sem_value: u64,

/// Yields decoded frames in display order. Returned by `decode` and `flush`.
pub const Iterator = struct {
    dec: *Decoder,

    pub fn init(dec: *Decoder) Iterator {
        return Iterator{ .dec = dec };
    }

    /// Returns the next frame, or `null` once drained.
    ///
    /// The caller owns one reference to the frame, and its storage is always `vulkan`.
    /// See `VideoFrame.VulkanData` for how to access it on the GPU.
    pub fn next(it: *Iterator) !?Frame {
        const dec = it.dec;
        const dpb = &dec.dpb;
        const oldest = blk: {
            while (true) break :blk dpb.nextOutput(&dec.session.sps) orelse {
                if (try it.decodePending()) continue;
                return null;
            };
        };

        var frame: Frame = undefined;
        if (dec.session.caps.decode_flags.dpb_and_output_distinct_khr) {
            frame = dec.session.dst_images[oldest].?;
            dec.session.dst_images[oldest] = null;
        } else {
            frame = try it.dec.image_pool.acquire();
            errdefer frame.unref();

            const cmd_buffer_idx = @as(usize, ring_size) + dec.transfer_cmd_buffer_idx;
            const cmd_buffer = try dec.beginCommandBuffer(cmd_buffer_idx);
            dec.enqueueCopyCommands(cmd_buffer, &it.dec.session.dpb_images, oldest, &frame);
            try dec.submit(.{ .cmd_buffer_idx = cmd_buffer_idx, .stage = .{ .copy = true }, .frame = &frame });
            dec.transfer_cmd_buffer_idx +%= 1;
        }

        dec.dpb.markOutputDone(oldest);
        frame.pts = dpb.slots[oldest].pts;
        return frame;
    }

    fn decodePending(it: *Iterator) !bool {
        const dec = it.dec;
        if (dec.pending_access_unit.data.len == 0) return false;
        errdefer dec.pending_access_unit = .none;

        const consumed = try dec.decodeInternal(dec.pending_access_unit.data, dec.pending_access_unit.pts);
        if (consumed) it.dec.pending_access_unit = .none;
        return true;
    }
};

pub const InitConfig = struct {
    device: *const Device,
    /// Image usage added to the output frames.
    frame_usage: vk.ImageUsageFlags = .{},
};

pub const InitError = error{ OutOfHostMemory, OutOfDeviceMemory, Unknown };

/// Creates a decoder on `config.device`.
///
/// The video session is created on the first IDR.
pub fn init(allocator: std.mem.Allocator, config: InitConfig) InitError!Decoder {
    var dec: Decoder = .{
        .allocator = allocator,
        .dev = config.device,
        .vdev = config.device.dev_proxy,
        .session = Session.unset,
        .command_buffers = undefined,
        .command_pool = .null,
        .timeline_sem = .null,
        .sem_value = 0,
        .reset_params = false,
        .cmd_buffer_sem = @splat(0),
        .cmd_buffer_idx = 0,
        .transfer_cmd_buffer_idx = 0,
        .frame_usage = config.frame_usage,
        .image_pool = .unset,
        .dpb = h264.DPB.unset,
        .poc_decoder = .init,
        .access_unit = .init,
        .sps_params = @splat(&.{}),
        .pps_params = .empty,
        .sps_updated = 0,
        .pending_access_unit = .none,
    };
    try dec.initDevice();
    return dec;
}

pub fn deinit(dec: *Decoder) void {
    const allocator = dec.allocator;
    dec.access_unit.deinit(allocator);
    for (dec.sps_params) |sps_bytes| allocator.free(sps_bytes);
    dec.pps_params.deinit(allocator);
    dec.deinitSession();
    dec.image_pool.deinit();
    dec.deinitDevice();
}

/// Decodes an access unit.
///
/// The returned iterator yields zero or more frames in display order and must be fully drained
/// before calling `decode` again (checked in safe builds only).
/// `access_unit` must stay alive until the iterator is drained: when the DPB is full, it is kept
/// and decoded during the drain.
/// `pts` is opaque to the decoder: it is carried to the frame decoded from this access unit (`frame.pts`).
/// Pass `no_pts` when the access unit has no timestamp.
pub fn decode(dec: *Decoder, access_unit: []const u8, pts: i64) !Iterator {
    std.debug.assert(dec.pending_access_unit.data.len == 0);

    if (!try dec.decodeInternal(access_unit, pts)) dec.pending_access_unit = .{ .data = access_unit, .pts = pts };
    return Iterator{ .dec = dec };
}

/// Outputs the pictures still held in the DPB, at the end of the stream.
///
/// Drain the iterator before calling `decode` again.
pub fn flush(dec: *Decoder) Iterator {
    dec.dpb.flush();
    return .init(dec);
}

const Caps = struct {
    flags: vk.VideoCapabilityFlagsKHR,
    min_bitstream_buffer_offset_alignment: u64,
    min_bitstream_buffer_size_alignment: u64,
    picture_access_granularity: vk.Extent2D,
    min_coded_extent: vk.Extent2D,
    max_coded_extent: vk.Extent2D,
    max_dpb_slots: u32,
    max_active_reference_pictures: u32,
    std_header_version: vk.ExtensionProperties,
    decode_flags: vk.VideoDecodeCapabilityFlagsKHR,
    max_level_idc: vk.StdVideoH264LevelIdc,
    field_offset_granularity: vk.Offset2D,
    dpb_formats: []const vk.VideoFormatPropertiesKHR,
    dst_formats: []const vk.VideoFormatPropertiesKHR,

    fn init() Caps {
        var caps: Caps = undefined;
        caps.dpb_formats = &.{};
        caps.dst_formats = &.{};
        return caps;
    }

    fn deinit(caps: *Caps, allocator: std.mem.Allocator) void {
        allocator.free(caps.dpb_formats);
        allocator.free(caps.dst_formats);
        caps.* = .init();
    }

    fn query(allocator: std.mem.Allocator, device: *const Device, profile: *const vk.VideoProfileInfoKHR, frame_usage: vk.ImageUsageFlags) !Caps {
        var h264_caps: vk.VideoDecodeH264CapabilitiesKHR = .{
            .max_level_idc = .invalid,
            .field_offset_granularity = .{ .x = 0, .y = 0 },
        };
        var decode_caps: vk.VideoDecodeCapabilitiesKHR = .{ .flags = .{}, .p_next = &h264_caps };
        var video_caps: vk.VideoCapabilitiesKHR = undefined;
        video_caps.s_type = .video_capabilities_khr;
        video_caps.p_next = &decode_caps;
        try device.vki.getPhysicalDeviceVideoCapabilitiesKHR(device.pdev, profile, &video_caps);

        const img_usage = vk.ImageUsageFlags{
            .video_decode_dpb_khr = true,
            .video_decode_dst_khr = decode_caps.flags.dpb_and_output_coincide_khr,
            .transfer_src = decode_caps.flags.dpb_and_output_coincide_khr,
        };
        const dpb_formats = try getSupportedVideoFormats(allocator, device, img_usage, profile);
        errdefer allocator.free(dpb_formats);

        const dst_formats = if (decode_caps.flags.dpb_and_output_distinct_khr)
            getSupportedVideoFormats(allocator, device, frame_usage, profile) catch |err| switch (err) {
                error.NoSupportedVideoFormats, error.ImageUsageNotSupportedKHR => return error.UnsupportedFrameUsage,
                else => return err,
            }
        else
            &.{};

        return .{
            .flags = video_caps.flags,
            .min_bitstream_buffer_offset_alignment = video_caps.min_bitstream_buffer_offset_alignment,
            .min_bitstream_buffer_size_alignment = video_caps.min_bitstream_buffer_size_alignment,
            .picture_access_granularity = video_caps.picture_access_granularity,
            .min_coded_extent = video_caps.min_coded_extent,
            .max_coded_extent = video_caps.max_coded_extent,
            .max_dpb_slots = video_caps.max_dpb_slots,
            .max_active_reference_pictures = video_caps.max_active_reference_pictures,
            .std_header_version = video_caps.std_header_version,
            .decode_flags = decode_caps.flags,
            .max_level_idc = h264_caps.max_level_idc,
            .field_offset_granularity = h264_caps.field_offset_granularity,
            .dpb_formats = dpb_formats,
            .dst_formats = dst_formats,
        };
    }

    fn getSupportedVideoFormats(allocator: std.mem.Allocator, device: *const Device, usage: vk.ImageUsageFlags, profile: *const vk.VideoProfileInfoKHR) ![]vk.VideoFormatPropertiesKHR {
        var count: u32 = 0;
        const video_format_info: vk.PhysicalDeviceVideoFormatInfoKHR = .{
            .image_usage = usage,
            .p_next = &vk.VideoProfileListInfoKHR{ .profile_count = 1, .p_profiles = &.{profile.*} },
        };
        _ = try device.vki.getPhysicalDeviceVideoFormatPropertiesKHR(device.pdev, &video_format_info, &count, null);
        if (count == 0) return error.NoSupportedVideoFormats;

        const video_formats = try allocator.alloc(vk.VideoFormatPropertiesKHR, count);
        @memset(video_formats, vk.VideoFormatPropertiesKHR{
            .component_mapping = undefined,
            .format = .undefined,
            .image_create_flags = .{},
            .image_tiling = .optimal,
            .image_type = .@"2d",
            .image_usage_flags = .{},
        });
        errdefer allocator.free(video_formats);

        _ = try device.vki.getPhysicalDeviceVideoFormatPropertiesKHR(device.pdev, &video_format_info, &count, video_formats.ptr);
        return video_formats;
    }
};

const Session = struct {
    profile: vk.VideoProfileInfoKHR,
    h264_profile: vk.VideoDecodeH264ProfileInfoKHR,
    v_session: vk.VideoSessionKHR,
    params: vk.VideoSessionParametersKHR,
    binds: []vk.DeviceMemory,
    dpb_format_idx: u8,
    dst_format_idx: u8,
    caps: Caps,
    buffer: Buffer,
    region_size: u64,
    dpb_images: Image,
    /// Used in distinct mode where dpb and dst images are not the same
    dst_images: [h264.DPB.max_entries]?Frame,
    ref_slots: std.MultiArrayList(VkRefSlot),
    sps: h264.Sps,

    const unset: Session = .{
        .v_session = .null,
        .params = .null,
        .profile = undefined,
        .h264_profile = undefined,
        .binds = &.{},
        .dpb_format_idx = 0,
        .dst_format_idx = 0,
        .caps = .init(),
        .buffer = Buffer.unset,
        .region_size = 0,
        .dpb_images = .unset,
        .dst_images = @splat(null),
        .ref_slots = .empty,
        .sps = undefined,
    };

    const SessionInitConfig = struct {
        dev: *const Device,
        caps: Caps,
        sps: *const h264.Sps,
        pps_params: *const std.AutoHashMapUnmanaged(u8, h264.Pps),
        dpb_size: u8,
        region_size: u64,
    };

    fn init(session: *Session, allocator: std.mem.Allocator, config: SessionInitConfig) !void {
        errdefer session.deinit(allocator, config.dev);

        session.caps = config.caps;
        session.dpb_format_idx = try selectBestFormat(config.caps.dpb_formats);
        session.dst_format_idx = if (config.caps.decode_flags.dpb_and_output_distinct_khr) try selectBestFormat(config.caps.dst_formats) else 0;
        session.sps = config.sps.*;
        session.dst_images = @splat(null);
        session.region_size = session.alignRegionSize(config.region_size);
        session.h264_profile, session.profile = utils.h264ProfileFromSps(config.sps);
        session.profile.p_next = &session.h264_profile;

        try session.createVideoSession(allocator, config);
        session.params = try session.createParameterSets(allocator, config.dev.dev_proxy, config.pps_params);
        session.buffer = try session.createBuffer(config.dev, session.region_size);
        try session.createDpbImages(allocator, config);
    }

    fn deinit(session: *Session, allocator: std.mem.Allocator, device: *const Device) void {
        session.dpb_images.deinit(device.dev_proxy);
        for (&session.dst_images) |maybe_image| {
            var image = maybe_image orelse continue;
            image.unref();
        }
        session.dst_images = @splat(null);

        session.caps.deinit(allocator);
        session.buffer.deinit(device.dev_proxy);
        session.ref_slots.clearAndFree(allocator);

        if (session.v_session != .null) {
            for (session.binds) |bind| device.dev_proxy.freeMemory(bind, null);
            allocator.free(session.binds);
            session.binds = &.{};

            if (session.params != .null) device.dev_proxy.destroyVideoSessionParametersKHR(session.params, null);
            session.params = .null;

            device.dev_proxy.destroyVideoSessionKHR(session.v_session, null);
            session.v_session = .null;
        }
    }

    fn isUnset(session: *const Session) bool {
        return session.v_session == .null;
    }

    fn writeAccessUnit(session: *const Session, device: *const Device, access_unit: *const AccessUnit, au_data: []const u8, region: u32) !void {
        try writeBitstream(&session.buffer, device.dev_proxy, .{
            .offset = session.bitstreamOffset(region),
            .region_size = session.region_size,
            .size_alignment = session.caps.min_bitstream_buffer_size_alignment,
        }, access_unit, au_data);
    }

    fn bitstreamOffset(session: *const Session, region: u32) u64 {
        return region * session.region_size;
    }

    // Returns the active references followed by the setup slot entry (slot_index = -1).
    fn buildReferenceSlots(
        session: *Session,
        allocator: std.mem.Allocator,
        dpb: *const h264.DPB,
        setup_slot_index: u32,
        setup_resource: vk.VideoPictureResourceInfoKHR,
        sps: *const h264.Sps,
    ) !VkRefSlot.Slice {
        var mask = dpb.ref_mask & ~dpb.non_existing;
        try session.ref_slots.resize(allocator, @popCount(mask) + 1);
        const refs = session.ref_slots.slice();

        var ref_count: usize = 0;
        while (mask != 0) : (ref_count += 1) {
            const slot_index = @ctz(mask);
            mask &= mask - 1;
            VkRefSlot.init(refs, ref_count, &session.dpb_images, &dpb.slots[slot_index], slot_index, sps);
        }

        const pic_resource = &refs.items(.pic_resource)[ref_count];
        pic_resource.* = setup_resource;
        refs.items(.slot_info)[ref_count] = .{ .slot_index = -1, .p_picture_resource = pic_resource };
        refs.items(.image_barrier)[ref_count] = session.dpb_images.toImageBarrier(.decode, setup_slot_index);

        return refs.subslice(0, ref_count + 1);
    }

    fn createVideoSession(session: *Session, allocator: std.mem.Allocator, config: SessionInitConfig) !void {
        const dpb_format = session.getSelectedDpbFormat();
        const dst_format = session.getSelectedDstFormat();

        session.v_session = try config.dev.dev_proxy.createVideoSessionKHR(&.{
            .queue_family_index = config.dev.decode_queue_family,
            .p_video_profile = &session.profile,
            .picture_format = dst_format.format,
            .reference_picture_format = dpb_format.format,
            .max_coded_extent = .{ .width = config.sps.getCodedWidth(), .height = config.sps.getCodedHeight() },
            .max_dpb_slots = config.dpb_size,
            .max_active_reference_pictures = @max(1, config.sps.max_num_ref_frames),
            .p_std_header_version = &config.caps.std_header_version,
        }, null);

        var count: u32 = 0;
        _ = try config.dev.dev_proxy.getVideoSessionMemoryRequirementsKHR(session.v_session, &count, null);

        const mem_reqs = try allocator.alloc(vk.VideoSessionMemoryRequirementsKHR, count);
        defer allocator.free(mem_reqs);
        @memset(mem_reqs, vk.VideoSessionMemoryRequirementsKHR{ .memory_bind_index = 0, .memory_requirements = undefined });

        _ = try config.dev.dev_proxy.getVideoSessionMemoryRequirementsKHR(session.v_session, &count, mem_reqs.ptr);

        session.binds = try allocator.alloc(vk.DeviceMemory, mem_reqs.len);
        @memset(session.binds, .null);

        const mem_preferences = &.{(vk.MemoryPropertyFlags{ .device_local = true }).toInt()};
        for (mem_reqs, session.binds) |*req, *bind| {
            const index = utils.getMemoryIndex(&config.dev.mem_props, req.memory_requirements, mem_preferences) orelse
                @ctz(req.memory_requirements.memory_type_bits);
            bind.* = try config.dev.dev_proxy.allocateMemory(&.{ .allocation_size = req.memory_requirements.size, .memory_type_index = index }, null);
        }

        const infos = try allocator.alloc(vk.BindVideoSessionMemoryInfoKHR, mem_reqs.len);
        defer allocator.free(infos);

        for (mem_reqs, infos, session.binds) |*req, *info, *bind| {
            info.* = .{
                .memory = bind.*,
                .memory_offset = 0,
                .memory_bind_index = req.memory_bind_index,
                .memory_size = req.memory_requirements.size,
            };
        }
        try config.dev.dev_proxy.bindVideoSessionMemoryKHR(session.v_session, infos);
    }

    fn createParameterSets(
        session: *Session,
        allocator: std.mem.Allocator,
        vdev: vk.DeviceProxy,
        pps_params: *const std.AutoHashMapUnmanaged(u8, h264.Pps),
    ) !vk.VideoSessionParametersKHR {
        const sps = &session.sps;

        var v_hrd: vk.StdVideoH264HrdParameters = undefined;
        const p_hrd: ?*const vk.StdVideoH264HrdParameters = if (sps.vui_parameters) |*vui| blk: {
            const hrd = if (vui.flags.nal_hrd_parameters_present_flag)
                &vui.nal_hrd_parameters
            else if (vui.flags.vcl_hrd_parameters_present_flag)
                &vui.vcl_hrd_parameters
            else
                break :blk null;
            v_hrd = vkHrdParameters(hrd);
            break :blk &v_hrd;
        } else null;

        const v_sps = vk.StdVideoH264SequenceParameterSet{
            .seq_parameter_set_id = sps.seq_parameter_set_id,
            .profile_idc = @fromBackingInt(@backingInt(sps.profile_idc)),
            .level_idc = vkLevel(sps.level_idc),
            .bit_depth_chroma_minus_8 = sps.bit_depth_chroma_minus8,
            .bit_depth_luma_minus_8 = sps.bit_depth_luma_minus8,
            .chroma_format_idc = @fromBackingInt(@backingInt(sps.chroma_format_idc)),
            .flags = .{
                .constraint_set_0_flag = sps.constraint_set_flags.constraint_set0_flag,
                .constraint_set_1_flag = sps.constraint_set_flags.constraint_set1_flag,
                .constraint_set_2_flag = sps.constraint_set_flags.constraint_set2_flag,
                .constraint_set_3_flag = sps.constraint_set_flags.constraint_set3_flag,
                .constraint_set_4_flag = sps.constraint_set_flags.constraint_set4_flag,
                .constraint_set_5_flag = sps.constraint_set_flags.constraint_set5_flag,
                .frame_cropping_flag = !std.meta.eql(sps.frame_crop, h264.Sps.Rect.zero),
                .frame_mbs_only_flag = sps.flags.frame_mbs_only_flag,
                .qpprime_y_zero_transform_bypass_flag = sps.flags.qpprime_y_zero_transform_bypass_flag,
                .direct_8x8_inference_flag = sps.flags.direct_8x8_inference_flag,
                .gaps_in_frame_num_value_allowed_flag = sps.flags.gaps_in_frame_num_value_allowed_flag,
                .separate_colour_plane_flag = sps.flags.separate_colour_plane_flag,
                .mb_adaptive_frame_field_flag = sps.flags.mb_adaptive_frame_field_flag,
                .delta_pic_order_always_zero_flag = sps.flags.delta_pic_order_always_zero_flag,
                .seq_scaling_matrix_present_flag = sps.flags.seq_scaling_matrix_present_flag,
                .vui_parameters_present_flag = sps.vui_parameters != null,
            },
            .frame_crop_bottom_offset = sps.frame_crop.bottom,
            .frame_crop_left_offset = sps.frame_crop.left,
            .frame_crop_right_offset = sps.frame_crop.right,
            .frame_crop_top_offset = sps.frame_crop.top,
            .max_num_ref_frames = sps.max_num_ref_frames,
            .log_2_max_pic_order_cnt_lsb_minus_4 = sps.log2_max_pic_order_cnt_lsb_minus4,
            .log_2_max_frame_num_minus_4 = sps.log2_max_frame_num_minus4,
            .pic_order_cnt_type = @fromBackingInt(sps.pic_order_cnt_type),
            .pic_width_in_mbs_minus_1 = sps.pic_width_in_mbs_minus1,
            .pic_height_in_map_units_minus_1 = sps.pic_height_in_map_units_minus1,
            .num_ref_frames_in_pic_order_cnt_cycle = sps.pic_order_cnt_type1.num_ref_frames_in_pic_order_cnt_cycle,
            .offset_for_non_ref_pic = sps.pic_order_cnt_type1.offset_for_non_ref_pic,
            .offset_for_top_to_bottom_field = sps.pic_order_cnt_type1.offset_for_top_to_bottom_field,
            .p_offset_for_ref_frame = sps.pic_order_cnt_type1.offset_for_ref_frame[0..sps.pic_order_cnt_type1.num_ref_frames_in_pic_order_cnt_cycle].ptr,
            .p_sequence_parameter_set_vui = if (sps.vui_parameters) |vui| &vk.StdVideoH264SequenceParameterSetVui{
                .flags = .{
                    .aspect_ratio_info_present_flag = vui.flags.aspect_ratio_info_present_flag,
                    .overscan_info_present_flag = vui.flags.overscan_info_present_flag,
                    .video_signal_type_present_flag = vui.flags.video_signal_type_present_flag,
                    .chroma_loc_info_present_flag = vui.flags.chroma_loc_info_present_flag,
                    .bitstream_restriction_flag = vui.flags.bitstream_restriction_flag,
                    .color_description_present_flag = vui.flags.colour_description_present_flag,
                    .fixed_frame_rate_flag = vui.flags.fixed_frame_rate_flag,
                    .nal_hrd_parameters_present_flag = vui.flags.nal_hrd_parameters_present_flag,
                    .overscan_appropriate_flag = vui.flags.overscan_appropriate_flag,
                    .timing_info_present_flag = vui.flags.timing_info_present_flag,
                    .vcl_hrd_parameters_present_flag = vui.flags.vcl_hrd_parameters_present_flag,
                    .video_full_range_flag = vui.flags.video_full_range_flag,
                },
                .aspect_ratio_idc = @fromBackingInt(@backingInt(vui.aspect_ratio_idc)),
                .chroma_sample_loc_type_bottom_field = vui.chroma_sample_loc_type_bottom_field,
                .chroma_sample_loc_type_top_field = vui.chroma_sample_loc_type_top_field,
                .colour_primaries = @backingInt(vui.colour_primaries),
                .matrix_coefficients = @backingInt(vui.matrix_coefficients),
                .max_dec_frame_buffering = sps.max_dec_frame_buffering,
                .max_num_reorder_frames = sps.max_num_reorder_frames,
                .num_units_in_tick = vui.num_units_in_tick,
                .time_scale = vui.time_scale,
                .sar_width = vui.sar_width,
                .sar_height = vui.sar_height,
                .transfer_characteristics = @backingInt(vui.transfer_characteristics),
                .video_format = @backingInt(vui.video_format),
                .reserved_1 = 0,
                .p_hrd_parameters = p_hrd,
            } else null,
            .p_scaling_lists = if (sps.flags.seq_scaling_matrix_present_flag) &vk.StdVideoH264ScalingLists{
                .scaling_list_4x4 = sps.scaling_lists.scaling_list_4x4,
                .scaling_list_8x8 = sps.scaling_lists.scaling_list_8x8,
                .scaling_list_present_mask = sps.scaling_lists.scaling_list_present_mask,
                .use_default_scaling_matrix_mask = sps.scaling_lists.use_default_scaling_matrix_mask,
            } else null,
            .reserved_1 = 0,
            .reserved_2 = 0,
        };

        var pps_count: u32 = 0;
        var pps_it = pps_params.valueIterator();
        while (pps_it.next()) |pps| if (pps.seq_parameter_set_id == sps.seq_parameter_set_id) {
            pps_count += 1;
        };

        const v_pps = try allocator.alloc(vk.StdVideoH264PictureParameterSet, pps_count);
        defer allocator.free(v_pps);
        const v_scaling_lists = try allocator.alloc(vk.StdVideoH264ScalingLists, pps_count);
        defer allocator.free(v_scaling_lists);

        var pps_index: usize = 0;
        pps_it = pps_params.valueIterator();
        while (pps_it.next()) |pps| {
            if (pps.seq_parameter_set_id != sps.seq_parameter_set_id) continue;
            v_pps[pps_index] = vkPps(pps, &v_scaling_lists[pps_index]);
            pps_index += 1;
        }

        return try vdev.createVideoSessionParametersKHR(&.{
            .video_session = session.v_session,
            .p_next = &vk.VideoDecodeH264SessionParametersCreateInfoKHR{
                .max_std_sps_count = 1,
                .max_std_pps_count = 256,
                .p_parameters_add_info = &.{
                    .std_sps_count = 1,
                    .std_pps_count = pps_count,
                    .p_std_sp_ss = &.{v_sps},
                    .p_std_pp_ss = v_pps.ptr,
                },
            },
        }, null);
    }

    fn resizeBuffer(session: *Session, device: *const Device, new_region_size: u64) !void {
        const region_size = session.alignRegionSize(new_region_size);
        const new_buffer = try session.createBuffer(device, region_size);
        session.buffer.deinit(device.dev_proxy);
        session.buffer = new_buffer;
        session.region_size = region_size;
    }

    fn alignRegionSize(session: *const Session, size: u64) u64 {
        const alignment = @max(session.caps.min_bitstream_buffer_offset_alignment, session.caps.min_bitstream_buffer_size_alignment);
        return std.mem.alignForward(u64, size, alignment);
    }

    // An access unit can't reasonably be larger than twice the raw picture (8-bit 4:2:0: 384 bytes per macroblock).
    fn maxAccessUnitSize(session: *const Session) u64 {
        const raw_size = @as(u64, session.sps.getCodedWidth()) * session.sps.getCodedHeight() * 3 / 2;
        return 2 * raw_size;
    }

    fn createBuffer(session: *const Session, device: *const Device, region_size: u64) !Buffer {
        const mem_preferences = &.{
            (vk.MemoryPropertyFlags{ .host_visible = true, .host_coherent = true, .device_local = true }).toInt(),
            (vk.MemoryPropertyFlags{ .host_visible = true, .host_coherent = true }).toInt(),
            (vk.MemoryPropertyFlags{ .host_visible = true }).toInt(),
        };

        return .init(device.dev_proxy, .{
            .usage = .{ .video_decode_src_khr = true },
            .next = &vk.VideoProfileListInfoKHR{ .p_profiles = &.{session.profile}, .profile_count = 1 },
            .size = region_size * ring_size,
            .memory_properties = &device.mem_props,
            .memory_preferences = mem_preferences,
            .non_coherent_atom_size = device.non_coherent_atom_size,
        });
    }

    fn createDpbImages(session: *Session, allocator: std.mem.Allocator, config: SessionInitConfig) !void {
        try session.ref_slots.ensureTotalCapacity(allocator, config.dpb_size);

        const dpb_format = session.getSelectedDpbFormat();
        const image = &session.dpb_images;
        image.image = try config.dev.dev_proxy.createImage(&.{
            .image_type = dpb_format.image_type,
            .format = dpb_format.format,
            .tiling = dpb_format.image_tiling,
            .flags = dpb_format.image_create_flags,
            .extent = .{
                .width = config.sps.getCodedWidth(),
                .height = config.sps.getCodedHeight(),
                .depth = 1,
            },
            .usage = .{
                .video_decode_dst_khr = session.caps.decode_flags.dpb_and_output_coincide_khr,
                .video_decode_dpb_khr = true,
                .transfer_src = session.caps.decode_flags.dpb_and_output_coincide_khr,
            },
            .sharing_mode = .exclusive,
            .mip_levels = 1,
            .array_layers = config.dpb_size,
            .initial_layout = .undefined,
            .samples = .{ .@"1" = true },
            .p_next = &vk.VideoProfileListInfoKHR{ .p_profiles = &.{session.profile}, .profile_count = 1 },
        }, null);

        const mem_reqs = config.dev.dev_proxy.getImageMemoryRequirements(image.image);
        const mem_preferences = &.{(vk.MemoryPropertyFlags{ .device_local = true }).toInt()};
        const index = utils.getMemoryIndex(&config.dev.mem_props, mem_reqs, mem_preferences) orelse return error.NoDeviceLocalMemory;

        image.memory = try config.dev.dev_proxy.allocateMemory(&.{
            .allocation_size = mem_reqs.size,
            .memory_type_index = index,
        }, null);
        try config.dev.dev_proxy.bindImageMemory(image.image, image.memory, 0);

        image.view = try config.dev.dev_proxy.createImageView(&.{
            .view_type = .@"2d_array",
            .components = dpb_format.component_mapping,
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .base_array_layer = 0,
                .base_mip_level = 0,
                .layer_count = config.dpb_size,
                .level_count = 1,
            },
            .image = image.image,
            .format = dpb_format.format,
        }, null);
    }

    fn resetParameterSets(
        session: *Session,
        allocator: std.mem.Allocator,
        vdev: vk.DeviceProxy,
        pps_params: *const std.AutoHashMapUnmanaged(u8, h264.Pps),
    ) !void {
        const new_params = try session.createParameterSets(allocator, vdev, pps_params);
        if (session.params != .null) vdev.destroyVideoSessionParametersKHR(session.params, null);
        session.params = new_params;
    }

    fn selectBestFormat(formats: []const vk.VideoFormatPropertiesKHR) !u8 {
        var index: ?u8 = null;
        for (formats, 0..) |f, idx| {
            if (utils.getPixelFormat(f.format) == .unknown) continue;
            if (f.image_tiling == .optimal) return @intCast(idx);
            index = index orelse @intCast(idx);
        }

        return index orelse error.UnsupportedFormat;
    }

    fn getSelectedDpbFormat(session: *const Session) vk.VideoFormatPropertiesKHR {
        return session.caps.dpb_formats[session.dpb_format_idx];
    }

    fn getSelectedDstFormat(session: *const Session) vk.VideoFormatPropertiesKHR {
        return if (session.caps.decode_flags.dpb_and_output_coincide_khr)
            session.caps.dpb_formats[session.dpb_format_idx]
        else
            session.caps.dst_formats[session.dst_format_idx];
    }

    fn releaseOutputFramesExcept(session: *Session, except: usize) void {
        for (&session.dst_images, 0..) |dst_image, idx| {
            if (idx == except) continue;
            var image = dst_image orelse continue;
            image.unref();
            session.dst_images[idx] = null;
        }
    }
};

const BitstreamRegion = struct {
    offset: u64,
    region_size: u64,
    size_alignment: u64,
};

// Copies the slices of `access_unit` into `dest` of the bitstream buffer, each prefixed by a start code.
fn writeBitstream(
    buffer: *const Buffer,
    vdev: vk.DeviceProxy,
    dest: BitstreamRegion,
    access_unit: *const AccessUnit,
    au_data: []const u8,
) !void {
    const region = buffer.mapped[dest.offset..][0..dest.region_size];
    const aligned_size = std.mem.alignForward(u64, access_unit.total_slice_size, dest.size_alignment);
    if (aligned_size > region.len) return error.BufferTooSmall;

    for (access_unit.slice_lens.items, access_unit.slice_offsets.items) |slice, dest_offset| {
        const offset, const size = slice;
        @memcpy(region[dest_offset..][0..3], &[_]u8{ 0, 0, 1 });
        @memcpy(region[dest_offset + 3 ..][0..size], au_data[offset .. offset + size]);
    }

    @memset(region[access_unit.total_slice_size..aligned_size], 0);
    try buffer.flush(vdev, dest.offset, aligned_size);
}

const Image = struct {
    image: vk.Image,
    memory: vk.DeviceMemory,
    view: vk.ImageView,
    stage: [h264.DPB.max_entries]Stage,

    const Stage = enum {
        none,
        decode,
        transfer,

        fn toLayout(stage: Stage) vk.ImageLayout {
            return switch (stage) {
                .none => .undefined,
                .decode => .video_decode_dpb_khr,
                .transfer => .transfer_src_optimal,
            };
        }

        fn accessMask(stage: Stage) vk.AccessFlags2 {
            return switch (stage) {
                .none => .{},
                .decode => .{ .video_decode_write_khr = true, .video_decode_read_khr = true },
                .transfer => .{ .transfer_read = true },
            };
        }

        fn stageMask(stage: Stage) vk.PipelineStageFlags2 {
            return switch (stage) {
                .none => .{},
                .decode => .{ .video_decode_khr = true },
                .transfer => .{ .copy = true },
            };
        }
    };

    const unset: Image = .{ .image = .null, .memory = .null, .view = .null, .stage = @splat(.none) };

    fn deinit(image: *Image, vdev: vk.DeviceProxy) void {
        if (image.view != .null) vdev.destroyImageView(image.view, null);
        if (image.memory != .null) vdev.freeMemory(image.memory, null);
        if (image.image != .null) vdev.destroyImage(image.image, null);
        image.* = Image.unset;
    }

    fn toImageBarrier(image: *Image, dst_stage: Stage, index: usize) vk.ImageMemoryBarrier2 {
        const barrier = vk.ImageMemoryBarrier2{
            .image = image.image,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .old_layout = image.stage[index].toLayout(),
            .new_layout = dst_stage.toLayout(),
            .dst_access_mask = dst_stage.accessMask(),
            .dst_stage_mask = dst_stage.stageMask(),
            .src_access_mask = image.stage[index].accessMask(),
            .src_stage_mask = image.stage[index].stageMask(),
            .subresource_range = .{
                .aspect_mask = .{ .color = true },
                .base_array_layer = @intCast(index),
                .base_mip_level = 0,
                .layer_count = 1,
                .level_count = 1,
            },
        };

        image.stage[index] = dst_stage;
        return barrier;
    }
};

const VkRefSlot = struct {
    slot_info: vk.VideoReferenceSlotInfoKHR,
    dpb_info: vk.VideoDecodeH264DpbSlotInfoKHR,
    h264_ref_info: vk.StdVideoDecodeH264ReferenceInfo,
    pic_resource: vk.VideoPictureResourceInfoKHR,
    image_barrier: vk.ImageMemoryBarrier2,

    const Slice = std.MultiArrayList(VkRefSlot).Slice;

    fn init(slice: VkRefSlot.Slice, i: usize, image: *Image, slot: *const h264.DPB.Slot, slot_index: u32, sps: *const h264.Sps) void {
        const h264_ref_info = &slice.items(.h264_ref_info)[i];
        h264_ref_info.* = .{
            .flags = .{ .used_for_long_term_reference = slot.long_ref },
            .frame_num = if (slot.long_ref) slot.long_term_idx else slot.frame_num,
            .pic_order_cnt = slot.poc,
            .reserved = 0,
        };

        const dpb_info = &slice.items(.dpb_info)[i];
        dpb_info.* = vk.VideoDecodeH264DpbSlotInfoKHR{ .p_std_reference_info = h264_ref_info };

        const pic_resource = &slice.items(.pic_resource)[i];
        pic_resource.* = vk.VideoPictureResourceInfoKHR{
            .base_array_layer = slot_index,
            .coded_extent = .{ .width = sps.getCodedWidth(), .height = sps.getCodedHeight() },
            .coded_offset = .{ .x = 0, .y = 0 },
            .image_view_binding = image.view,
        };

        slice.items(.slot_info)[i] = .{
            .slot_index = @bitCast(slot_index),
            .p_next = dpb_info,
            .p_picture_resource = pic_resource,
        };

        slice.items(.image_barrier)[i] = image.toImageBarrier(.decode, slot_index);
    }
};

const AccessUnit = struct {
    slice: h264.Slice,
    slice_lens: std.ArrayList(struct { u32, u32 }),
    // Slice offset on destination buffers including start codes.
    slice_offsets: std.ArrayList(u32),
    total_slice_size: u32,

    const init = AccessUnit{
        .slice = undefined,
        .slice_lens = .empty,
        .slice_offsets = .empty,
        .total_slice_size = 0,
    };

    fn deinit(access_unit: *AccessUnit, allocator: std.mem.Allocator) void {
        access_unit.slice_lens.deinit(allocator);
        access_unit.slice_offsets.deinit(allocator);
    }

    fn reset(access_unit: *AccessUnit) void {
        access_unit.slice = undefined;
        access_unit.slice_lens.clearRetainingCapacity();
        access_unit.slice_offsets.clearRetainingCapacity();
        access_unit.total_slice_size = 0;
    }
};

const PictureDecodeInfo = struct {
    pic_res_info: vk.VideoPictureResourceInfoKHR,
    dst_pic_res_info: vk.VideoPictureResourceInfoKHR,
    setup_slot_std_pic_info: vk.StdVideoDecodeH264ReferenceInfo,
    setup_slot_dpb: vk.VideoDecodeH264DpbSlotInfoKHR,
    setup_slot: vk.VideoReferenceSlotInfoKHR,
    std_pic_info: vk.StdVideoDecodeH264PictureInfo,
    pic_info: vk.VideoDecodeH264PictureInfoKHR,

    fn fill(
        decode_info: *PictureDecodeInfo,
        au: *const AccessUnit,
        sps: *const h264.Sps,
        dpb_image: *const Image,
        dst_image_view: ?vk.ImageView,
        slot: *const h264.DPB.Slot,
        slot_index: u32,
    ) void {
        decode_info.pic_res_info = .{
            .base_array_layer = slot_index,
            .coded_extent = .{ .width = sps.getCodedWidth(), .height = sps.getCodedHeight() },
            .coded_offset = .{ .x = 0, .y = 0 },
            .image_view_binding = dpb_image.view,
        };

        decode_info.dst_pic_res_info = vk.VideoPictureResourceInfoKHR{
            .base_array_layer = if (dst_image_view != null) 0 else slot_index,
            .coded_extent = .{ .width = sps.getCodedWidth(), .height = sps.getCodedHeight() },
            .coded_offset = .{ .x = 0, .y = 0 },
            .image_view_binding = dst_image_view orelse dpb_image.view,
        };

        decode_info.setup_slot_std_pic_info = .{
            .flags = .{
                .top_field_flag = au.slice.flags.field_pic_flag and au.slice.flags.bottom_field_flag == false,
                .bottom_field_flag = au.slice.flags.bottom_field_flag,
                .used_for_long_term_reference = au.slice.nal_header.nal_type == .idr and au.slice.flags.long_term_reference_flag,
            },
            .frame_num = slot.frame_num,
            .pic_order_cnt = slot.poc,
            .reserved = 0,
        };

        decode_info.setup_slot_dpb = .{ .p_std_reference_info = &decode_info.setup_slot_std_pic_info };
        decode_info.setup_slot = .{ .slot_index = @bitCast(slot_index), .p_picture_resource = &decode_info.pic_res_info, .p_next = &decode_info.setup_slot_dpb };

        decode_info.std_pic_info = .{
            .flags = .{
                .is_intra = au.slice.nal_header.nal_type == .idr,
                .idr_pic_flag = au.slice.nal_header.nal_type == .idr,
                .field_pic_flag = au.slice.flags.field_pic_flag,
                .is_reference = au.slice.nal_header.ref_idc != 0,
            },
            .frame_num = au.slice.frame_num,
            .idr_pic_id = au.slice.idr_pic_id,
            .pic_order_cnt = slot.poc,
            .pic_parameter_set_id = au.slice.pic_parameter_set_id,
            .seq_parameter_set_id = sps.seq_parameter_set_id,
            .reserved_1 = 0,
            .reserved_2 = 0,
        };

        decode_info.pic_info = .{
            .slice_count = @intCast(au.slice_offsets.items.len),
            .p_slice_offsets = au.slice_offsets.items.ptr,
            .p_std_picture_info = &decode_info.std_pic_info,
        };
    }
};

const PendingAccessUnit = struct {
    data: []const u8,
    pts: i64,

    const none: PendingAccessUnit = .{ .data = &.{}, .pts = no_pts };
};

fn decodeInternal(dec: *Decoder, access_unit: []const u8, pts: i64) !bool {
    const allocator = dec.allocator;

    try dec.parseAccessUnit(allocator, access_unit);
    defer dec.access_unit.reset();

    const au = &dec.access_unit;
    const is_idr = au.slice.nal_header.nal_type == .idr;
    const reset_session = dec.resetSession(au) catch |err| switch (err) {
        error.FlushNeeded => return false,
        else => |e| return e,
    };
    const sps = &dec.session.sps;
    dec.dpb.checkGaps(&au.slice, sps) catch |err| switch (err) {
        error.NoFreeSlot => return false,
    };

    try dec.ensureBitstreamCapacity(au.total_slice_size);

    if (au.slice.nal_header.nal_type.isKeyframe()) dec.dpb.ref_mask = 0;
    const slot_index = dec.dpb.acquireSlot() orelse return false;
    const slot = &dec.dpb.slots[slot_index];

    const dst_frame = try dec.getOutputFrame(slot_index);
    errdefer if (dst_frame) |f| dec.releaseOutputFrame(f, slot_index);

    const command_buffer = try dec.beginCommandBuffer(dec.cmd_buffer_idx);
    errdefer dec.vdev.resetCommandBuffer(command_buffer, .{}) catch {};
    try dec.session.writeAccessUnit(dec.dev, au, access_unit, dec.cmd_buffer_idx);

    var poc_decoder = dec.poc_decoder;
    slot.poc = poc_decoder.next(sps, &au.slice);
    slot.frame_num = au.slice.frame_num;
    slot.long_ref = au.slice.nal_header.nal_type == .idr and au.slice.flags.long_term_reference_flag;
    slot.pts = pts;

    var decode_info: PictureDecodeInfo = undefined;
    const dst_image_view = if (dst_frame) |f| ImagePool.getImageView(f) else null;
    decode_info.fill(au, sps, &dec.session.dpb_images, dst_image_view, slot, slot_index);

    const ref_slots = try dec.session.buildReferenceSlots(allocator, &dec.dpb, slot_index, decode_info.pic_res_info, sps);
    dec.enqueueDecodeCommands(command_buffer, &decode_info, ref_slots, reset_session, dst_frame);
    try dec.submit(.{ .cmd_buffer_idx = dec.cmd_buffer_idx, .stage = .{ .video_decode_khr = true }, .frame = dst_frame });

    if (is_idr and au.slice.flags.no_output_of_prior_pics_flag) {
        dec.dpb.output_mask = 0;
        dec.session.releaseOutputFramesExcept(slot_index);
    } else if (is_idr or au.slice.flags.memory_management_control_operation_5) dec.dpb.flush();
    dec.dpb.markReference(slot_index, &au.slice, sps);
    dec.dpb.markOutput(slot_index);
    dec.poc_decoder = poc_decoder;
    dec.cmd_buffer_idx +%= 1;

    return true;
}

fn resetSession(dec: *Decoder, au: *const AccessUnit) !bool {
    const is_idr = au.slice.nal_header.nal_type == .idr;
    const pps = dec.pps_params.getPtr(au.slice.pic_parameter_set_id).?;
    var reset_session = is_idr and (dec.session.isUnset() or pps.seq_parameter_set_id != dec.session.sps.seq_parameter_set_id or
        ((dec.sps_updated & @as(u32, 1) << @intCast(pps.seq_parameter_set_id))) != 0);

    const old_region_size = if (dec.session.isUnset()) bitstream_region_size else dec.session.region_size;
    if (reset_session) {
        if (au.slice.flags.no_output_of_prior_pics_flag) dec.dpb.output_mask = 0;
        if (dec.dpb.output_mask != 0) {
            dec.dpb.flush();
            return error.FlushNeeded;
        }
        dec.deinitSession();
        dec.sps_updated = 0;
    }

    reset_session = dec.session.isUnset();
    if (reset_session) {
        const active_sps = try h264.Sps.parse(dec.sps_params[pps.seq_parameter_set_id]);
        const dpb_size = 1 + @max(active_sps.max_dec_frame_buffering, active_sps.max_num_ref_frames);
        try dec.initVideoSession(dec.allocator, &active_sps, dpb_size, old_region_size);
        dec.dpb = .init(dpb_size);
        dec.reset_params = false;
    }

    if (dec.reset_params) {
        try dec.waitForInflightDecodes();
        try dec.session.resetParameterSets(dec.allocator, dec.vdev, &dec.pps_params);
        dec.reset_params = false;
    }

    return reset_session;
}

fn initDevice(dec: *Decoder) !void {
    dec.command_pool = try dec.vdev.createCommandPool(&.{
        .queue_family_index = dec.dev.decode_queue_family,
        .flags = .{ .reset_command_buffer = true },
    }, null);
    errdefer dec.vdev.destroyCommandPool(dec.command_pool, null);

    try dec.vdev.allocateCommandBuffers(&.{
        .command_buffer_count = dec.command_buffers.len,
        .command_pool = dec.command_pool,
        .level = .primary,
    }, &dec.command_buffers);
    errdefer dec.vdev.freeCommandBuffers(dec.command_pool, &dec.command_buffers);

    dec.timeline_sem = try dec.vdev.createSemaphore(&.{ .p_next = &vk.SemaphoreTypeCreateInfo{
        .semaphore_type = .timeline,
        .initial_value = 0,
    } }, null);
}

fn deinitDevice(dec: *Decoder) void {
    dec.vdev.destroySemaphore(dec.timeline_sem, null);
    dec.vdev.freeCommandBuffers(dec.command_pool, &dec.command_buffers);
    dec.vdev.destroyCommandPool(dec.command_pool, null);
}

fn parseAccessUnit(dec: *Decoder, allocator: std.mem.Allocator, au_data: []const u8) !void {
    const access_unit = &dec.access_unit;
    errdefer access_unit.reset();

    var reader = std.Io.Reader.fixed(au_data);
    var it = try h264.NalIterator.init(&reader);
    var first_slice = false;

    while (try it.next()) |part| {
        const nal = part.nal_part;
        const nal_header = h264.NalHeader.fromByte(nal[0]);
        switch (nal_header.nal_type) {
            .sps => try dec.storeSps(allocator, nal[1..]),
            .pps => {
                const sps = try dec.parseStoredSps(try h264.Pps.getSpsId(nal[1..]));
                try dec.storePps(allocator, &sps, nal[1..]);
            },
            .non_idr, .idr => {
                if (!first_slice) {
                    const pps_id = try h264.Slice.getPpsId(nal);
                    const pps = dec.pps_params.getPtr(pps_id) orelse return error.MissingPps;

                    var parsed_sps: h264.Sps = undefined;
                    const sps = try dec.activeSps(nal_header.nal_type == .idr, pps.seq_parameter_set_id, &parsed_sps);

                    access_unit.slice = try h264.Slice.parse(nal, pps, sps);
                    if (access_unit.slice.flags.field_pic_flag) return error.FieldPicturesNotSupported;
                    first_slice = true;
                }

                const size: u32 = @intCast(nal.len);
                const offset: u32 = @intCast(nal.ptr - au_data.ptr);
                try access_unit.slice_lens.append(allocator, .{ offset, size });
                try access_unit.slice_offsets.append(allocator, access_unit.total_slice_size);
                access_unit.total_slice_size += @intCast(nal.len + 3);
            },
            else => {},
        }
    }

    if (!first_slice) return error.InvalidAccessUnit;
}

fn storeSps(dec: *Decoder, allocator: std.mem.Allocator, rbsp: []const u8) !void {
    const sps_bytes = std.mem.trimEnd(u8, rbsp, &.{0});
    const sps_id = (try h264.Sps.parse(sps_bytes)).seq_parameter_set_id;
    if (std.mem.eql(u8, dec.sps_params[sps_id], sps_bytes)) return;

    const copy = try allocator.dupe(u8, sps_bytes);
    allocator.free(dec.sps_params[sps_id]);
    dec.sps_params[sps_id] = copy;
    dec.sps_updated |= @as(u32, 1) << @intCast(sps_id);
}

fn storePps(dec: *Decoder, allocator: std.mem.Allocator, sps: *const h264.Sps, rbsp: []const u8) !void {
    const pps = try h264.Pps.parse(rbsp, sps);
    const entry = try dec.pps_params.getOrPut(allocator, pps.pic_parameter_set_id);
    if (entry.found_existing and std.meta.eql(entry.value_ptr.*, pps)) return;
    entry.value_ptr.* = pps;
    dec.reset_params = true;
}

fn activeSps(dec: *Decoder, is_idr: bool, sps_id: u8, parsed_sps: *h264.Sps) !*const h264.Sps {
    if (!dec.session.isUnset()) {
        const unchanged = sps_id == dec.session.sps.seq_parameter_set_id and dec.sps_updated & (@as(u32, 1) << @intCast(sps_id)) == 0;
        if (!is_idr or unchanged) return &dec.session.sps;
    }
    parsed_sps.* = try dec.parseStoredSps(sps_id);
    return parsed_sps;
}

fn parseStoredSps(dec: *const Decoder, sps_id: u8) !h264.Sps {
    if (sps_id >= dec.sps_params.len or dec.sps_params[sps_id].len == 0) return error.MissingSps;
    return h264.Sps.parse(dec.sps_params[sps_id]);
}

fn initVideoSession(dec: *Decoder, allocator: std.mem.Allocator, sps: *const h264.Sps, dpb_size: u8, region_size: u64) !void {
    const caps = try dec.getCapabilities(sps);
    if (dpb_size > caps.max_dpb_slots or sps.max_num_ref_frames > caps.max_active_reference_pictures) {
        return error.UnsupportedStream;
    }

    try Session.init(&dec.session, allocator, .{
        .dev = dec.dev,
        .caps = caps,
        .pps_params = &dec.pps_params,
        .sps = sps,
        .dpb_size = dpb_size,
        .region_size = region_size,
    });

    const crop = sps.getCropOffsets();
    const extent = vk.Extent2D{ .width = sps.getCodedWidth(), .height = sps.getCodedHeight() };

    const image_config = ImagePool.ImageConfig{
        .format = dec.session.getSelectedDstFormat(),
        .extent = extent,
        .crop = .{
            .top = crop.y,
            .left = crop.x,
            .bottom = extent.height - crop.y - sps.getHeight(),
            .right = extent.width - crop.x - sps.getWidth(),
        },
        .profile = dec.session.profile,
    };

    if (!caps.decode_flags.dpb_and_output_distinct_khr) try dec.checkFrameFormat(&image_config.format);

    if (dec.image_pool.isUnset()) {
        dec.image_pool = .init(.{
            .device = dec.dev,
            .usage = dec.frameUsage(),
            .queue_families = &.{ dec.dev.decode_queue_family, dec.dev.transfer_queue_family },
            .image = image_config,
        });
    } else dec.image_pool.reset(image_config);
}

fn deinitSession(dec: *Decoder) void {
    if (dec.session.isUnset()) return;
    dec.waitForInflightDecodes() catch {};
    dec.session.deinit(dec.allocator, dec.dev);
}

fn getCapabilities(dec: *Decoder, sps: *const h264.Sps) !Caps {
    var h264_profile, var profile = utils.h264ProfileFromSps(sps);
    profile.p_next = &h264_profile;
    return .query(dec.allocator, dec.dev, &profile, dec.frameUsage());
}

fn frameUsage(dec: *const Decoder) vk.ImageUsageFlags {
    return dec.frame_usage.merge(.{ .video_decode_dst_khr = true, .transfer_dst = true });
}

fn checkFrameFormat(dec: *const Decoder, format: *const vk.VideoFormatPropertiesKHR) !void {
    var props: vk.ImageFormatProperties2 = .{ .image_format_properties = undefined };
    dec.dev.vki.getPhysicalDeviceImageFormatProperties2(dec.dev.pdev, &.{
        .format = format.format,
        .type = format.image_type,
        .tiling = format.image_tiling,
        .usage = dec.frameUsage(),
        .flags = format.image_create_flags,
        .p_next = &vk.VideoProfileListInfoKHR{ .profile_count = 1, .p_profiles = &.{dec.session.profile} },
    }, &props) catch |err| switch (err) {
        error.FormatNotSupported, error.ImageUsageNotSupportedKHR => return error.UnsupportedFrameUsage,
        else => return err,
    };
}

fn getOutputFrame(dec: *Decoder, slot_index: u32) !?*Frame {
    if (!dec.session.caps.decode_flags.dpb_and_output_distinct_khr) return null;
    dec.session.dst_images[slot_index] = try dec.image_pool.acquire();
    return &dec.session.dst_images[slot_index].?;
}

fn releaseOutputFrame(dec: *Decoder, frame: *Frame, slot_index: u32) void {
    frame.unref();
    dec.session.dst_images[slot_index] = null;
}

fn ensureBitstreamCapacity(dec: *Decoder, size: u64) !void {
    const session = &dec.session;
    if (session.alignRegionSize(size) <= session.region_size) return;
    if (size > session.maxAccessUnitSize()) return error.AccessUnitTooLarge;

    try dec.waitForInflightDecodes();
    try session.resizeBuffer(dec.dev, @max(2 * session.region_size, size));
}

fn beginCommandBuffer(dec: *Decoder, index: usize) !vk.CommandBuffer {
    _ = try dec.vdev.waitSemaphores(&.{
        .semaphore_count = 1,
        .p_semaphores = &.{dec.timeline_sem},
        .p_values = &.{dec.cmd_buffer_sem[index]},
    }, std.math.maxInt(u64));

    const cmd_buffer = dec.command_buffers[index];
    try dec.vdev.beginCommandBuffer(cmd_buffer, &.{ .flags = .{ .one_time_submit = true } });
    return cmd_buffer;
}

fn enqueueDecodeCommands(
    dec: *Decoder,
    command_buffer: vk.CommandBuffer,
    decode_info: *const PictureDecodeInfo,
    slice: VkRefSlot.Slice,
    reset_session: bool,
    dst_frame: ?*Frame,
) void {
    dec.vdev.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = @intCast(slice.len),
        .p_image_memory_barriers = slice.items(.image_barrier).ptr,
    });

    if (dst_frame) |frame| {
        const data = frame.dataAs(.vulkan);
        dec.vdev.cmdPipelineBarrier2(command_buffer, &.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = &.{.{
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .old_layout = data.layout,
                .new_layout = .video_decode_dst_khr,
                .src_stage_mask = .{ .video_decode_khr = true },
                .src_access_mask = .{},
                .dst_stage_mask = .{ .video_decode_khr = true },
                .dst_access_mask = .{ .video_decode_write_khr = true },
                .image = data.image,
                .subresource_range = ImagePool.subresource_range,
            }},
        });
        data.layout = .video_decode_dst_khr;
    }

    dec.vdev.cmdBeginVideoCodingKHR(command_buffer, &.{
        .video_session = dec.session.v_session,
        .reference_slot_count = @intCast(slice.len),
        .p_reference_slots = slice.items(.slot_info).ptr,
        .video_session_parameters = dec.session.params,
    });

    if (reset_session) dec.vdev.cmdControlVideoCodingKHR(command_buffer, &.{ .flags = .{ .reset_khr = true } });

    dec.vdev.cmdDecodeVideoKHR(command_buffer, &.{
        .src_buffer = dec.session.buffer.buffer,
        .src_buffer_offset = dec.session.bitstreamOffset(dec.cmd_buffer_idx),
        .src_buffer_range = std.mem.alignForward(u64, dec.access_unit.total_slice_size, dec.session.caps.min_bitstream_buffer_size_alignment),
        .dst_picture_resource = decode_info.dst_pic_res_info,
        .p_setup_reference_slot = &decode_info.setup_slot,
        .reference_slot_count = @intCast(slice.len - 1),
        .p_reference_slots = slice.items(.slot_info)[0 .. slice.len - 1].ptr,
        .p_next = &decode_info.pic_info,
    });
    dec.vdev.cmdEndVideoCodingKHR(command_buffer, &.{});
}

fn enqueueCopyCommands(dec: *Decoder, command_buffer: vk.CommandBuffer, src_image: *Image, slot_index: u32, dst_frame: *const Frame) void {
    const sps = &dec.session.sps;
    const dst_image = dst_frame.dataAs(.vulkan);

    dec.vdev.cmdPipelineBarrier2(command_buffer, &.{
        .image_memory_barrier_count = 2,
        .p_image_memory_barriers = &.{
            src_image.toImageBarrier(.transfer, slot_index),
            .{
                .image = dst_image.image,
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .old_layout = .undefined,
                .new_layout = .transfer_dst_optimal,
                .src_stage_mask = .{ .copy = true, .video_decode_khr = true },
                .src_access_mask = .{},
                .dst_stage_mask = .{ .copy = true },
                .dst_access_mask = .{ .transfer_write = true },
                .subresource_range = ImagePool.subresource_range,
            },
        },
    });
    dst_image.layout = .transfer_dst_optimal;

    const w = sps.getCodedWidth();
    const h = sps.getCodedHeight();
    const format_info = dst_frame.pixel_format.descriptor();
    const y: vk.Extent2D = .{ .width = w, .height = h };
    const uv = utils.chromaExtent(format_info, y);
    const regions = [3]vk.ImageCopy2{
        planeCopy(0, y, slot_index),
        planeCopy(1, uv, slot_index),
        planeCopy(2, uv, slot_index),
    };

    dec.vdev.cmdCopyImage2(command_buffer, &.{
        .dst_image = dst_image.image,
        .dst_image_layout = dst_image.layout,
        .region_count = format_info.planeCount(),
        .p_regions = &regions,
        .src_image = src_image.image,
        .src_image_layout = src_image.stage[slot_index].toLayout(),
    });
}

fn planeCopy(plane: u2, extent: vk.Extent2D, slot_index: u32) vk.ImageCopy2 {
    const aspect = utils.planeAspect(plane);
    return .{
        .dst_offset = .{ .x = 0, .y = 0, .z = 0 },
        .extent = .{ .width = extent.width, .height = extent.height, .depth = 1 },
        .src_offset = .{ .x = 0, .y = 0, .z = 0 },
        .dst_subresource = .{ .aspect_mask = aspect, .base_array_layer = 0, .layer_count = 1, .mip_level = 0 },
        .src_subresource = .{ .aspect_mask = aspect, .base_array_layer = slot_index, .layer_count = 1, .mip_level = 0 },
    };
}

const SubmitConfig = struct {
    cmd_buffer_idx: usize,
    stage: vk.PipelineStageFlags2,
    frame: ?*const Frame,
};

fn submit(dec: *Decoder, config: SubmitConfig) !void {
    const command_buffer = dec.command_buffers[config.cmd_buffer_idx];
    const stage = config.stage;
    const frame = config.frame;
    const vulkan_data = if (frame) |f| f.dataAs(.vulkan) else null;
    try dec.vdev.endCommandBuffer(command_buffer);

    const cmd_buffer_sem_submit_info = vk.SemaphoreSubmitInfo{
        .device_index = 0,
        .semaphore = dec.timeline_sem,
        .value = dec.sem_value + 1,
        .stage_mask = .{ .all_commands = true },
    };

    const submit_info = vk.SubmitInfo2{
        .command_buffer_info_count = 1,
        .p_command_buffer_infos = &.{.{ .command_buffer = command_buffer, .device_mask = 0 }},
        .wait_semaphore_info_count = if (frame != null) 1 else 0,
        .p_wait_semaphore_infos = if (vulkan_data) |vd| &.{vd.semaphoreWaitInfo(stage)} else null,
        .signal_semaphore_info_count = if (frame != null) 2 else 1,
        .p_signal_semaphore_infos = if (vulkan_data) |vd|
            &.{ cmd_buffer_sem_submit_info, vd.semaphoreSignalInfo(stage) }
        else
            &.{cmd_buffer_sem_submit_info},
    };
    try dec.vdev.queueSubmit2(dec.dev.decode_queue, &.{submit_info}, .null);

    if (vulkan_data) |vd| vd.markSubmitted(vd.layout);
    dec.cmd_buffer_sem[config.cmd_buffer_idx] = dec.sem_value + 1;
    dec.sem_value += 1;
}

fn waitForInflightDecodes(dec: *Decoder) !void {
    _ = try dec.vdev.waitSemaphores(&.{
        .semaphore_count = 1,
        .p_semaphores = &.{dec.timeline_sem},
        .p_values = &.{dec.sem_value},
    }, std.math.maxInt(u64));
}

fn vkLevel(level: h264.LevelIdc) vk.StdVideoH264LevelIdc {
    return switch (level) {
        .@"1" => .@"1_0",
        .@"1.1" => .@"1_1",
        .@"1.2" => .@"1_2",
        .@"1.3" => .@"1_3",
        .@"2" => .@"2_0",
        .@"2.1" => .@"2_1",
        .@"2.2" => .@"2_2",
        .@"3" => .@"3_0",
        .@"3.1" => .@"3_1",
        .@"3.2" => .@"3_2",
        .@"4" => .@"4_0",
        .@"4.1" => .@"4_1",
        .@"4.2" => .@"4_2",
        .@"5" => .@"5_0",
        .@"5.1" => .@"5_1",
        .@"5.2" => .@"5_2",
        .@"6" => .@"6_0",
        .@"6.1" => .@"6_1",
        .@"6.2" => .@"6_2",
        _ => .invalid,
    };
}

fn vkPps(pps: *const h264.Pps, scaling_lists: *vk.StdVideoH264ScalingLists) vk.StdVideoH264PictureParameterSet {
    scaling_lists.* = .{
        .scaling_list_4x4 = pps.scaling_lists.scaling_list_4x4,
        .scaling_list_8x8 = pps.scaling_lists.scaling_list_8x8,
        .scaling_list_present_mask = pps.scaling_lists.scaling_list_present_mask,
        .use_default_scaling_matrix_mask = pps.scaling_lists.use_default_scaling_matrix_mask,
    };

    return .{
        .flags = .{
            .bottom_field_pic_order_in_frame_present_flag = pps.flags.bottom_field_pic_order_in_frame_present_flag,
            .constrained_intra_pred_flag = pps.flags.constrained_intra_pred_flag,
            .deblocking_filter_control_present_flag = pps.flags.deblocking_filter_control_present_flag,
            .entropy_coding_mode_flag = pps.flags.entropy_coding_mode_flag,
            .redundant_pic_cnt_present_flag = pps.flags.redundant_pic_cnt_present_flag,
            .transform_8x8_mode_flag = pps.flags.transform_8x8_mode_flag,
            .weighted_pred_flag = pps.flags.weighted_pred_flag,
            .pic_scaling_matrix_present_flag = pps.flags.pic_scaling_matrix_present_flag,
        },
        .chroma_qp_index_offset = pps.chroma_qp_index_offset,
        .num_ref_idx_l_0_default_active_minus_1 = pps.num_ref_idx_l0_default_active_minus1,
        .num_ref_idx_l_1_default_active_minus_1 = pps.num_ref_idx_l1_default_active_minus1,
        .pic_init_qp_minus_26 = pps.pic_init_qp_minus26,
        .pic_init_qs_minus_26 = pps.pic_init_qs_minus26,
        .pic_parameter_set_id = pps.pic_parameter_set_id,
        .second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset,
        .seq_parameter_set_id = pps.seq_parameter_set_id,
        .weighted_bipred_idc = @fromBackingInt(@backingInt(pps.weighted_bipred_idc)),
        .p_scaling_lists = if (pps.flags.pic_scaling_matrix_present_flag) scaling_lists else null,
    };
}

fn vkHrdParameters(hrd: *const h264.Sps.VuiParameters.HrdParameters) vk.StdVideoH264HrdParameters {
    var v_hrd: vk.StdVideoH264HrdParameters = .{
        .cpb_cnt_minus_1 = hrd.cpb_cnt_minus1,
        .bit_rate_scale = hrd.bit_rate_scale,
        .cpb_size_scale = hrd.cpb_size_scale,
        .reserved_1 = 0,
        .bit_rate_value_minus_1 = hrd.bit_rate_value_minus1,
        .cpb_size_value_minus_1 = hrd.cpb_size_value_minus1,
        .cbr_flag = undefined,
        .initial_cpb_removal_delay_length_minus_1 = hrd.initial_cpb_removal_delay_length_minus1,
        .cpb_removal_delay_length_minus_1 = hrd.cpb_removal_delay_length_minus1,
        .dpb_output_delay_length_minus_1 = hrd.dpb_output_delay_length_minus1,
        .time_offset_length = hrd.time_offset_length,
    };
    for (&v_hrd.cbr_flag, 0..) |*flag, i| flag.* = @intCast(hrd.cbr_flags >> @intCast(i) & 1);
    return v_hrd;
}
