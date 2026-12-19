# Maintaining the Windows fork

The launcher updates the checked-out branch from its configured Git origin, not
the branch remembered in portable.cfg. Normal updates are fast-forward only:
local commits, tracked edits and divergent histories are not discarded. The
branch selector lists existing local branches. Explicit repair and rollback
remain separate operations with their own confirmations.

The launcher script is taken from the installed branch's scripts/Start_Portable.bat,
not the original project's release download. Copy that script over the root
Start_Portable.bat after backing up the old one; the existing shortcut is unchanged.
Fresh installations from this script clone artguilljr/visoMaster-Art into the
same VisoMaster-Fusion directory.

## Upstream integration

- origin: https://github.com/artguilljr/visoMaster-Art.git
- upstream: https://github.com/VisoMasterFusion/VisoMaster-Fusion.git

The launcher never automatically merges upstream. On a clean development
checkout, add the upstream remote if missing, fetch it, compare the intended
upstream branch against the fork, and integrate on a separate review branch.
Resolve conflicts while preserving the CUDA and CoreML adaptations. Run tests,
compare output quality and throughput on both platforms, then merge reviewed
changes into the appropriate fork branch. Keep the Mac fork's development
branch separate; portable Windows launcher changes do not apply to Mac.

As of 2026-12-18, upstream main f2d6f5ebe190b631ee5c8972332083cf7f8a3e72
is an ancestor of the Windows optimization commit 24686a4. Upstream dev could
not be compared through the GitHub connector; a local upstream fetch is needed
before making any claim about its integration status.
