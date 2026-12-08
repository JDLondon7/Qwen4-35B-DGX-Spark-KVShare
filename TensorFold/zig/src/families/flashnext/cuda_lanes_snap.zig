//! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig), called with the lane namespace's target.
const std = @import("std");
const lanes = @import("lanes");
const snap = @import("cuda_snap.zig");
const parts = @import("cuda_batch_state.zig");

/// Marks inside a chunk kept without cutting the pass (TF_FLASHNEXT_KEEP_INPASS=0: cut there), read once at load.
pub fn keepInPass() bool {
    return keepInPassSet() orelse true;
}

/// TF_FLASHNEXT_KEEP_INPASS as set (null: unset); the startup check refused every malformed value already.
pub fn keepInPassSet() ?bool {
    return @import("sys").environment.read(?bool, "TF_FLASHNEXT_KEEP_INPASS", null) catch null;
}

pub fn Snaps(comptime Cuda: type) type {
    return struct {
        const share = @import("cuda_lanes_share.zig").Share(Cuda);

        /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
        pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
            if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
            if (to - from == 1) return .{ old[1], ids[to - 1] };
            return old;
        }

        /// The chunk's stop: the first cache mark in [at, stop0) it cannot keep on the way; kept ones into `marks`.
        pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
            var n: usize = 0;
            const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
            // TF_KV_SHARE: its states keep in pool pages, never a pass's buffer, so the pass stops at each of its marks
            const shared = self.kv.share;
            const inpass = forms.in_pass and self.ranks == null and l.seq.media == null and forms.gdn_fused and !shared;
            for (if (shared) l.shared.marks else s.reuse.marks) |m| if (m > at and m < stop0) {
                if (inpass and n < parts.max_marks) {
                    if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), l.draft != null, l.seq.heads)) |p| {
                        l.prepared[n] = p;
                        marks[n] = .{ .at = m, .base = p.buf.ptr };
                        n += 1;
                        continue;
                    } else |_| {} // no room for it now: the pass stops at the mark as before
                }
                return .{ .stop = m, .kept = n };
            };
            return .{ .stop = stop0, .kept = n };
        }

        /// The pass stands at `stop`: TF_KV_SHARE's store keeps it at a mark; else the cache's hook at its marks.
        pub fn reached(self: *Cuda, s: *lanes.Stream, l: anytype, stop: usize, last: bool) !void {
            if (self.kv.share) return share.reached(self, s, l, stop, last);
            if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
        }

        /// After the pass: each kept state finished (its attention rows), then offered to the cache (save takes it).
        pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
            for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, if (l.draft) |*d| d else null, p.?);
            try self.stream.synchronize();
            if (s.reuse.hook) |k| for (marks) |m| k.at(k.ptr, s, @intCast(m.at));
        }

        /// The kept states a chunk prepared that the cache did not take.
        pub fn dropPrepared(self: *Cuda, l: anytype) void {
            for (&l.prepared) |*p| if (p.*) |x| {
                snap.drop(self.gpa, self.stream, x);
                p.* = null;
            };
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            if (of(ptr).kv.share) return share.bytes(of(ptr));
            return snap.bytes(at, of(ptr).head != null, of(ptr).engine.heads);
        }

        /// The owner stream's state, its prompt pass standing at `at` (a drafting stream's with the head's rows).
        pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const self = of(ptr);
            if (self.kv.share) return try share.save(self, owner orelse return error.NoStream, at);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
            for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                p.* = null;
                return x;
            };
            if (l.seq.fed != at) return error.NotAtMark;
            // pending DeltaNet rows into the states first: a snapshot holds them as they stand
            if (l.draft) |*d| try self.ops().flushLate(&l.seq, d);
            if (self.ranks) |r| return try r.save(&l.seq, if (l.draft) |*d| d else null);
            return try snap.save(self.gpa, self.engine.driver, self.stream, &l.seq, if (l.draft) |*d| d else null);
        }

        /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
        pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize, shared: *const @import("cuda_lanes_share.zig").Begun) !void {
            if (self.kv.share) return share.resumeAt(self, s, l, shared); // TF_KV_SHARE: the store's state, not reuse's
            const saved = s.reuse.saved orelse return;
            const kept: *snap.Snap = @ptrCast(@alignCast(saved));
            if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                s.reuse_failed = true;
            } else if (if (self.ranks) |r| r.restore(&l.seq, if (l.draft) |*d| d else null, kept) else snap.restore(self.stream, &l.seq, if (l.draft) |*d| d else null, kept)) |_| {
                l.filled = kept.at;
                s.cached = @intCast(kept.at);
            } else |err| switch (err) {
                error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                else => return err,
            }
        }

        pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
            const self = of(ptr);
            if (self.kv.share) { // TF_KV_SHARE: put in once the lane holds the adopted pages (share.resumeAt)
                const o: *@import("cuda_lanes_share.zig").Owner = @ptrCast(@alignCast(owner orelse return error.NoStream));
                o.pending = @ptrCast(@alignCast(saved));
                return;
            }
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            if (self.ranks) |r| return r.restore(&l.seq, if (l.draft) |*d| d else null, @ptrCast(@alignCast(saved)));
            try snap.restore(self.stream, &l.seq, if (l.draft) |*d| d else null, @ptrCast(@alignCast(saved)));
        }

        pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
            const self = of(ptr);
            if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
            if (self.kv.share) return share.drop(self, @ptrCast(@alignCast(saved)));
            snap.drop(self.gpa, self.stream, @ptrCast(@alignCast(saved)));
        }
    };
}
