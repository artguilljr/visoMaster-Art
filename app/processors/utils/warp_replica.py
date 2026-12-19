"""Opt-in routing for one additional LivePortrait reconstruction session.

All calls are made while the model manager's lock is held. Inference itself
uses the existing per-session lock and shared/exclusive inference gate.
"""

WARP_MODEL = "LivePortraitWarpingSpade"
WARP_REPLICA = "LivePortraitWarpingSpadeReplica"
_GIB = 1024 ** 3


class WarpReplicaRouter:
    def __init__(self, enabled):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.ready = False
        self.attempted = False
        self.use_replica_next = True

    def select(self, primary, models, free_bytes, load, discard):
        if not self.enabled or not self.ready:
            return primary
        replica = models.get(WARP_REPLICA)
        if replica is None and not self.attempted:
            self.attempted = True
            try:
                if free_bytes() < 4 * _GIB:
                    print("[PERF] Warp replica skipped: less than 4 GiB free VRAM")
                    return primary
                replica = load()
                if replica is not None and free_bytes() < 2 * _GIB:
                    # Drop the local reference before removing the cached copy.
                    replica = None
                    discard()
                    print("[PERF] Warp replica discarded: less than 2 GiB free VRAM")
                    return primary
                if replica is not None:
                    print("[PERF] Two independent warp sessions enabled")
                else:
                    print("[PERF] Warp replica unavailable; keeping one session")
            except Exception as exc:
                replica = None
                discard()
                print(f"[PERF] Warp replica unavailable: {exc}")
                return primary
        if replica is None:
            return primary
        # Alternate assignments to distribute queued calls across two sessions.
        # Each session still serializes its own inference calls.
        selected = replica if self.use_replica_next else primary
        self.use_replica_next = not self.use_replica_next
        return selected
