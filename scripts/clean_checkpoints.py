"""Remove intermediate step checkpoints under trained_models/checkpoints/.

Usage:
    python scripts/clean_checkpoints.py --dry-run
    python scripts/clean_checkpoints.py --keep-last 3
    python scripts/clean_checkpoints.py
"""

import argparse
import shutil
from pathlib import Path

from balancia_mujoco import PROJECT_ROOT


def clean_checkpoints(checkpoints_dir: Path, keep_last: int = 0, dry_run: bool = False) -> int:
    """Delete old checkpoint files/dirs, optionally keeping the newest N items."""
    if not checkpoints_dir.exists():
        print(f"No checkpoints directory at {checkpoints_dir}")
        return 0

    items = sorted(checkpoints_dir.iterdir(), key=lambda p: p.stat().st_mtime)
    to_remove = items[: len(items) - keep_last] if keep_last > 0 else items

    for item in to_remove:
        if dry_run:
            print(f"[dry-run] Would remove {item.name}")
            continue
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)

    action = "Would remove" if dry_run else "Removed"
    print(f"{action} {len(to_remove)} checkpoint(s) in {checkpoints_dir} (kept {len(items) - len(to_remove)}).")
    return len(to_remove)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean intermediate PPO checkpoint files.")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=PROJECT_ROOT / "trained_models" / "checkpoints",
        help="Directory containing checkpoint files.",
    )
    parser.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="Number of most recently modified checkpoints to keep (default: 0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be deleted without deleting anything.",
    )
    args = parser.parse_args()
    clean_checkpoints(args.checkpoints_dir, keep_last=max(args.keep_last, 0), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
