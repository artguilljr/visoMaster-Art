"""Opt-in routing for one additional LivePortrait reconstruction session.

All calls are made while the model manager's lock is held. Inference itself
uses the existing per-session lock and shared/exclusive inference gate.
"""

WARP_MODEL = "LivePortraitWarpingSpade"
WARP_REPLICA = "LivePortraitWarpingSpadeReplica"
WARP_CONTROL = "WarpSessionsSelection"
STANDARD = "Standard (1)"
PERFORMANCE = "High Performance (2)"


def requested_sessions(control, override=None):
    if override in ("1", "2"):
        return int(override)
    return 2 if control.get(WARP_CONTROL, STANDARD) == PERFORMANCE else 1
_GIB = 1024 ** 3


class WarpReplicaRouter:
    def __init__(self, enabled):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.ready = False
        self.attempted = False
        self.use_replica_next = True

    def select(self, primary, models, free_bytes, load, discard, *, minimum_before=4, minimum_after=2):
        if not self.enabled or not self.ready:
            return primary
        replica = models.get(WARP_REPLICA)
        if replica is None and not self.attempted:
            self.attempted = True
            try:
                if free_bytes() < minimum_before * _GIB:
                    print(f"[PERF] Warp replica skipped: less than {minimum_before} GiB memory available")
                    return primary
                replica = load()
                if replica is not None and free_bytes() < minimum_after * _GIB:
                    # Drop the local reference before removing the cached copy.
                    replica = None
                    discard()
                    print(f"[PERF] Warp replica discarded: less than {minimum_after} GiB memory available")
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
