"""Non-destructive Git update policy shared by launcher actions."""

def require_git(run, args):
    result = run(args, capture=True)
    if result is None or result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip() if result else "Git did not respond")
    return result.stdout.strip()


def active_branch(run):
    return require_git(run, ["symbolic-ref", "--short", "HEAD"])


def origin_status(run):
    branch = active_branch(run)
    require_git(run, ["fetch", "origin", f"refs/heads/{branch}:refs/remotes/origin/{branch}"])
    counts = require_git(run, ["rev-list", "--left-right", "--count", f"HEAD...refs/remotes/origin/{branch}"])
    ahead, behind = map(int, counts.split())
    return "diverged" if ahead and behind else "ahead" if ahead else "behind" if behind else "up_to_date"


def update_active_branch(run):
    branch = active_branch(run)
    if require_git(run, ["status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeError("Tracked local changes detected. Commit or stash them before updating.")
    status = origin_status(run)
    if status in ("ahead", "diverged"):
        raise RuntimeError("Local commits differ from origin. Review them before updating.")
    if status == "behind":
        if active_branch(run) != branch:
            raise RuntimeError("Active branch changed during update.")
        require_git(run, ["merge", "--ff-only", f"refs/remotes/origin/{branch}"])
    return branch


def switch_local_branch(run, branch):
    if require_git(run, ["status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeError("Tracked local changes detected. Commit or stash them before switching.")
    require_git(run, ["switch", "--no-guess", branch])
    return active_branch(run)
