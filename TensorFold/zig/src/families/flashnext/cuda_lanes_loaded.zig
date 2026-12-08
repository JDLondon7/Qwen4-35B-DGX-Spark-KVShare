//! What Flash Next's load hands the native CUDA server, as native/cuda.zig reads it.
const lanes = @import("lanes");
const be = lanes.backend;

/// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
pub const Loaded = struct {
    vision: ?*@import("cuda_images.zig").Vision = null,
    backend: be.Backend,
    facts: lanes.Model,
    rows: u32,
    prompt_rows: u32,
    /// Device bytes a stream allocates: its caches (with the head, its cache and window); TF_KV_SHARE: a lane's fixed.
    stream_bytes: usize,
    /// Every stream allocates its own sequence; none rides on the engine's.
    free_streams: u32 = 0,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null,
    learns: ?*anyopaque = null,
    learn_bytes: usize = 0,
    /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
    target: *anyopaque,
    /// Whether our own glue runs (no captured set given, or one without this family's entry points).
    own_glue: bool = true,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
    /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
    layout: ?@import("core").kv_pool.Layout = null,
    /// TF_KV_SHARE: the engine's own stream a pool lane too, so the plan sets its window aside as pages, none idle.
    engine_paged: bool = false,
    /// TF_KV_SHARE as the load decided it: the host keeps prompts through the family's store only when on.
    kv_share: @import("cuda_lanes_share.zig").Decision = .cannot,
};
