//! Family startup kept separate from the request lifecycle.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const ranks = @import("cuda_rank_engine.zig");
const config = @import("cuda_config.zig");
const Glue = @import("cuda_glue.zig").Glue;
const images = @import("cuda_images.zig");
pub fn open(comptime F: type, gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: F.Options) !F.Loaded {
    try @import("env_validate.zig").startup();
    if (o.vision) |v| try @import("qwen_vision").media.checkLimits(v);
    // --vision on a checkpoint without a tower refuses by name (core's gate) before a stream or a weight loads
    if (o.vision != null) _ = try @import("engine_api").visionGate(true, try @import("qwen_vision").Settings.read(gpa, io, dir) != null);
    var load_cache = @import("core").checkpoint.cache.Load.begin(io, o.tp > 1);
    defer load_cache.deinit();
    const Cuda = F.Cuda;
    const round_streams = 32;

    if (o.context > prompt.max_tokens) return error.ContextOverWindow;
    if (o.segments != 1) return error.UnsupportedOption;
    if (o.tp != 1 and o.tp != 2 and o.tp != 4) return error.FlashNextRanksOverTwo;
    if (o.rank >= o.tp) return error.BadRank;
    const page_tokens = try @import("cuda_kv_lanes.zig").paging();
    // TF_KV_SHARE, decided once: refused by name on ranks, without pages or with in-pass keeps; off without a cache
    const decision = try @import("cuda_lanes_share.zig").decide(try @import("core").kv_prompts.sharing(), page_tokens, o.tp, o.prompt_cache_gib, @import("cuda_lanes_snap.zig").keepInPassSet());
    const share = decision == .on;
    // refused before the stream, the glue or a captured set loads: the largest pass, wider at --parallel 1 on one rank
    const chunk = try @import("cuda_chunk.zig").soloRows(try prompt.chunkRows(), o.one_stream and o.tp == 1);
    _ = try @import("cuda_modelopt_threads.zig").configured(); // TF_FLASHNEXT_LOAD_THREADS, refused before any load
    const checked = try config.read(gpa, io, dir);
    const mode = checked.mode;
    if (captured != null and !@import("cuda_widths.zig").capturedServes(checked.widths)) {
        std.log.err("flashnext: config.json's num_experts_per_tok is {d}; a captured kernel set routes top-10 only", .{checked.widths.top_k});
        return error.FlashNextWidthsOnCapturedGlue;
    }
    if (o.tp != 1 and mode != .modelopt and mode != .tfq3) return error.FlashNextRanksNeedModelopt;
    if (o.tp != 1 and captured != null) return error.FlashNextRanksOnCapturedGlue;
    if (o.slide and (mode != .affine or o.tp != 1)) return error.UnsupportedLearningFormat;
    if (o.slide and captured != null) return error.TrainingOnCapturedGlue;
    if (page_tokens > 0 and (o.slide or captured != null)) return error.FlashNextPagesUnsupported;
    // Pending DeltaNet rows work on TP1, TP2, and TP4 via per-head (_h8/_h4) log kernels.
    const Draft = @import("cuda_mtp_draft.zig").Draft;
    const late_fits = true;
    if (Draft.lateWanted() == true and !late_fits) return error.FlashNextKeepLateUnsupported;
    const heads_mod = @import("cuda_heads.zig");
    heads_mod.kv8 = o.kv8;
    heads_mod.pooled_fp8 = o.kv8 and (@import("sys").environment.read(bool, "TF_FLASHNEXT_POOLED_FP8", true) catch true);
    Draft.late_on = (Draft.lateWanted() orelse true) and late_fits;
    const driver: *cuda.Driver = @constCast(ctx.d);
    const own = try gpa.create(Cuda);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .context = o.context, .engine = undefined, .glue = undefined, .stream = undefined, .logits = undefined, .device = ctx.device, .io = io };
    // fixed-size lane buffers reused across streams (cuda_lane_parts.zig; TF_FLASHNEXT_LANE_PARTS=0: allocate each)
    own.parts.on = try @import("sys").environment.read(bool, "TF_FLASHNEXT_LANE_PARTS", true);
    own.stream = try cuda.Stream.init(driver, true);
    errdefer own.stream.deinit();
    own.glue = try Glue.loadWith(driver, o.kv8);
    errdefer own.glue.deinit();
    // a captured set replaces our glue, for comparison, when it holds every entry point this engine launches
    if (captured) |kernels| own.set = try F.comparison(gpa, io, driver, ctx, kernels, o.drafts);
    errdefer if (own.set) |*x| x.deinit();
    if (o.tp > 1) {
        var id = try ranks.identityWorld(gpa, io, dir, o.context, chunk, o.tp, o.kv8);
        id.mtp = @intFromBool(o.drafts);
        if (o.vision) |v| {
            try @import("qwen_vision").media.checkLimits(v);
            id.image_tokens = v.image_tokens;
            id.max_images = v.max_images;
        }
        own.ranks = try ranks.Session.initWorld(gpa, io, o.master orelse "127.0.0.1", o.master_port, o.tp, o.rank, id, ranks.linkWait());
    }
    errdefer if (own.ranks) |r| {
        r.poison();
        r.deinit();
    };
    own.engine = try prompt.Engine.initRank(gpa, io, driver, &own.stream, dir, o.tp, o.rank);
    errdefer own.engine.deinit();
    if (o.slide and own.engine.loop_adapter != null) return error.UnsupportedLoopOption;
    own.engine.chunk = chunk;
    if (own.ranks) |r| {
        r.engine = own.engine;
        r.kv = &own.kv;
        own.engine.collective = &r.collective;
        try r.afterLoad(io, ctx, own.stream);
    }
    const e = own.engine;
    if (e.chunk != e.busy_chunk) std.log.info("flashnext: prompt passes of {d} rows, {d} while another stream decodes", .{ e.chunk, e.busy_chunk });
    if (o.vision) |limits| {
        if (own.set != null) return error.VisionCapturedSetUnsupported;
        own.vision = try images.Vision.load(gpa, io, driver, own.stream, dir, limits, o.rank, own.glue.f.prep_media, own.glue.f.pool_media, own.glue.f.prep_media_paged, own.glue.f.pool_media_paged);
        own.engine.image_factory = own.vision;
    }
    errdefer if (own.vision) |v| v.deinit();
    // the pass's scratch for a full chunk, once for the engine (every prompt, window, round and head pass)
    const s_init = try own.engine.reserve(@max(@min(o.context, own.engine.chunk), if (o.slide) @as(usize, @import("cuda_train.zig").pack_rows) else 0));
    if (own.ranks) |r| {
        const wt_ = @import("cuda_prompt_wt.zig");
        r.collective.registerBuffer(s_init.branch, s_init.cap * wt_.dims * 2);
        if (s_init.head_local != 0 and s_init.head_rows > 0) r.collective.registerBuffer(s_init.head_local, s_init.head_rows * prompt.vocabulary);
        r.collective.registerBuffer(s_init.y, (s_init.cap * s_init.slots + s_init.slots) * wt_.dims * 4);
        r.collective.initIpc(driver, own.engine.batch_k.batch);
    }
    // the MTP head unless --no-drafts (TF_FLASHNEXT_DRAFTS and _CONFIDENCE: the chain's rule, 6 and -0.4)
    if (o.drafts and (o.tp == 1 or o.rank == 0)) {
        own.head = try mtp.Head.init(gpa, io, driver, &own.stream, dir, e.widths);
        const drafts = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS", mtp.default_depth);
        own.depth = @max(1, @min(mtp.max_chain, drafts));
        const greedy = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS_GREEDY", mtp.default_depth_greedy);
        own.depth_greedy = @max(1, @min(mtp.max_chain, greedy));
        own.confidence = try @import("sys").environment.read(f64, "TF_FLASHNEXT_CONFIDENCE", mtp.default_confidence);
    }
    errdefer if (own.head) |h| h.deinit();
    // TF_FLASHNEXT_WINDOW_CHECK=1: the boot self-check measures the copied rows against their one-token steps
    const check = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_CHECK", false);
    const runs = check and own.head != null and o.drafts and o.tp == 1;
    mtp.sizeWindow(runs); // every window buffer from here on, the check's first: the shipped rows unless it runs
    var proved: ?usize = null;
    if (runs) {
        const tri = own.tri();
        proved = @import("cuda_mtp_check.zig").probeServed(@TypeOf(tri), gpa, driver, &own.stream, tri, own.engine, own.head.?) catch |err| blk: {
            std.log.warn("flashnext: the window self-check did not run ({s}); copy windows stay at {d} rows", .{ @errorName(err), mtp.base_rows });
            break :blk null;
        };
    }
    mtp.serveWindow(check, proved);
    if (mtp.window() > mtp.base_rows) std.log.info("flashnext: serving {d}-row copy windows after the self-check", .{mtp.window()});
    @import("cuda_prompt_wt.zig").dropPageCache(gpa, io, dir, e.ngram.files.items);
    const window = @min(o.context + mtp.bufferRows(), prompt.max_tokens);
    // and an attention block's block scores at the window (64 MiB at 262,144 tokens)
    _ = try own.engine.reserveScores(window, @min(o.context, own.engine.chunk));
    // a shared round's or a shared verify's scores: up to a drafting round's rows (facts' batch_rows)
    own.logits = try cuda.DeviceBuffer.alloc(driver, @max(round_streams, mtp.round_rows) * prompt.vocabulary * 2);
    errdefer own.logits.free();
    own.lanes = .empty;
    own.next = 0;
    if (o.slide) own.lay = try @import("cuda_slide.zig").layoutOf(gpa, io, dir);
    const own_seq_bytes = try prompt.seqBytesPaged(window, try @import("cuda_pages.zig").pageTest(), own.engine.heads);
    var stream_bytes = own_seq_bytes;
    if (own.head) |h| {
        stream_bytes += mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads);
    } else if (o.drafts and o.tp > 1) stream_bytes += mtp.Draft.bytes(window, 1, own.engine.chunk, own.engine.heads);
    if (o.vision) |v| stream_bytes += @as(usize, v.image_tokens) * @import("cuda_prompt_wt.zig").dims * 2 + 16 * o.context;
    if (page_tokens > 0) {
        const kvl = @import("cuda_kv_lanes.zig");
        // Keep identical kv.Layout across all TP ranks (all ranks plan the same pool lanes & pages).
        const draft_n: usize = if (own.head) |h| h.ids.len else if (o.drafts and o.tp > 1) 79591 else 0;
        own.kv.head = if (draft_n > 0) .{ .draft_n = draft_n, .rows = own.engine.chunk } else null;
        const head_bytes = if (own.head) |h| mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads) else if (o.drafts and o.tp > 1) mtp.Draft.bytes(window, 1, own.engine.chunk, own.engine.heads) else 0;
        const l = kvl.layoutOf(o.context, page_tokens, own.kv.head, stream_bytes - own_seq_bytes - head_bytes, own.engine.heads);
        own.kv.layout = if (share) kvl.ownStates(l) else l; // TF_KV_SHARE: each lane's states its own, none in the pool
        own.kv.share = share;
    }
    if (own.ranks) |r| try load_cache.finishAfter(.{ r, std.math.maxInt(u64) }, ranks.Session.room) else load_cache.finish();
    // the weights are in: the n-gram table into the page cache behind them, so the first prompt finds its rows in RAM
    own.engine.ngram.warm();
    var facts = own.facts();
    if (own.head != null) facts.draft_kv = .{ .bytes = 2 * @import("cuda_seq_bytes.zig").kvBytes(window, .full), .dtype = if (o.kv8) .fp8 else .bf16, .scope = .stream_limit };
    return .{
        .layout = own.kv.layout,
        .engine_paged = share,
        .kv_share = decision,
        .vision = own.vision,
        .backend = own.backend(),
        .facts = facts,
        .rows = if (own.head != null) @intCast(mtp.window()) else 2,
        .prompt_rows = @intCast(own.engine.chunk),
        .stream_bytes = if (share) own.kv.layout.?.fixed_bytes else stream_bytes, // shared: the engine's own lane's
        .ctx = own,
        .deinit = F.release,
        .learns = if (o.slide) own else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").memory() else 0,
        .target = own,
        .own_glue = own.set == null,
        .follow = if (o.rank != 0) F.follow else null,
    };
}

/// A captured set must provide every launch before it can replace the owned glue.
pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool, entries: []const []const u8, head_entries: []const []const u8) !?cuda.aot.Set {
    var set = try cuda.aot.Set.load(gpa, io, driver, ctx.device, dir);
    const holds = for (entries) |name| {
        if (!set.has(name)) break false;
    } else for (head_entries) |name| {
        if (drafts and !set.has(name)) break false;
    } else true;
    if (holds) return set;
    set.deinit();
    std.log.info("flashnext: the captured set at {s} lacks Flash Next's kernels; its own glue runs", .{dir});
    return null;
}

test "a bad TF_FLASHNEXT_CHUNK, _CHUNK_SOLO or TF_FLASHNEXT_LOAD_THREADS is refused at load before the loader takes a stream, a module or a buffer" {
    const env = @import("sys").env;
    // every driver entry point undefined: the refusal must come before the first call
    var driver: cuda.Driver = undefined;
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    // a chunk the table refuses is named at startup, so it never reaches the reader's own BadChunk
    for ([_]struct { [*:0]const u8, [*:0]const u8, anyerror }{ .{ "TF_FLASHNEXT_CHUNK", "0", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "16385", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK", "4k", error.InvalidEnvironment }, .{ "TF_FLASHNEXT_CHUNK_SOLO", "1024", error.BadChunk }, .{ "TF_FLASHNEXT_LOAD_THREADS", "0", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "33", error.BadLoadThreads }, .{ "TF_FLASHNEXT_LOAD_THREADS", "8x", error.BadLoadThreads } }) |bad| {
        _ = env.setenv(bad[0], bad[1], 1);
        defer _ = env.unsetenv(bad[0]);
        try std.testing.expectError(bad[2], @import("cuda_launch.zig").native.open(std.testing.allocator, std.testing.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = true }));
    }
}

test "Flash Next share: TF_KV_SHARE on ranks, without pages or with in-pass keeps is refused at load, before any read" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const names = [_][*:0]const u8{ "TF_KV_SHARE", "TF_FLASHNEXT_KV_PAGES", "TF_FLASHNEXT_KEEP_INPASS" };
    var before: [names.len]?[:0]u8 = .{ null, null, null };
    defer {
        for (names, before) |n, b| {
            if (b) |v| {
                _ = env.setenv(n, v, 1);
                t.allocator.free(v);
            } else _ = env.unsetenv(n);
        }
    }
    for (names, &before) |n, *b| b.* = if (std.c.getenv(n)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    var driver: cuda.Driver = undefined; // every driver entry point undefined: the refusal comes before the first call
    const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
    const Case = struct { share: ?[*:0]const u8, pages: ?[*:0]const u8, tp: usize, cache: ?f64 = null, in_pass: ?[*:0]const u8 = null, refused: ?anyerror };
    for ([_]Case{
        .{ .share = "4", .pages = null, .tp = 1, .refused = error.FlashNextShareNeedsPages },
        .{ .share = "4", .pages = null, .tp = 1, .cache = 0, .refused = error.FlashNextShareNeedsPages },
        .{ .share = "4", .pages = "256", .tp = 2, .refused = error.FlashNextShareOnRanks },
        .{ .share = "4", .pages = null, .tp = 2, .refused = error.FlashNextShareOnRanks },
        .{ .share = null, .pages = "256", .tp = 2, .refused = null },
        .{ .share = "4", .pages = "256", .tp = 1, .refused = null },
        .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "1", .refused = error.FlashNextShareInPass },
        .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "0", .refused = null },
        .{ .share = "4", .pages = "256", .tp = 1, .in_pass = "1", .cache = 0, .refused = null }, // off: nothing to keep
        .{ .share = null, .pages = "256", .tp = 1, .in_pass = "1", .refused = null },
    }) |c| {
        for (names, [_]?[*:0]const u8{ c.share, c.pages, c.in_pass }) |n, v| _ = if (v) |x| env.setenv(n, x, 1) else env.unsetenv(n);
        const got = @import("cuda_launch.zig").native.open(t.allocator, t.io, &ctx, "no-such-checkpoint", null, .{ .context = 4096, .drafts = false, .tp = c.tp, .prompt_cache_gib = c.cache });
        if (c.refused) |e| try t.expectError(e, got) else try t.expect(if (got) |_| false else |e| e != error.FlashNextShareOnRanks and e != error.FlashNextShareNeedsPages and e != error.FlashNextShareInPass);
    }
}
