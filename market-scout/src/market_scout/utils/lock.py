"""Process concurrency guard using OS-level file locking."""

import os
from pathlib import Path
from typing import Optional

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class ProcessLock:
    """Enterprise file lock ensuring only one instance runs per project workspace."""

    def __init__(self, lock_file_path: Optional[Path] = None):
        if lock_file_path is None:
            lock_file_path = Path(".market_scout.lock")
        self.lock_file_path = lock_file_path
        self._fd: Optional[int] = None

    def acquire(self) -> bool:
        """
        Attempt to acquire non-blocking exclusive lock.
        Returns:
            True if lock acquired, False if another instance is currently executing.
        """
        if self._fd is not None:
            return False
        fd = None
        try:
            self.lock_file_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.lock_file_path, os.O_CREAT | os.O_RDWR, 0o644)
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            return True
        except OSError:
            if fd is not None:
                os.close(fd)
            return False

    def release(self) -> None:
        """Release lock and clean up file descriptor."""
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                if os.name == "nt":
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                # Keep the same file for waiting processes.
                os.close(fd)

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError(
                f"Another Market Scout instance is already executing (Lock file active: {self.lock_file_path}). "
                "Exiting safely to prevent duplicate runs and rate-limit contention."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
