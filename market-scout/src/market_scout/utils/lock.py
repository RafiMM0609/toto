"""Process concurrency guard using OS-level file locking."""

import os
import sys
import fcntl
from pathlib import Path
from typing import Optional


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
        try:
            self.lock_file_path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.lock_file_path), os.O_CREAT | os.O_RDWR, 0o644)
            # Try to acquire an exclusive non-blocking lock
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Write current PID into lock file
            os.ftruncate(self._fd, 0)
            os.write(self._fd, f"{os.getpid()}\n".encode("utf-8"))
            return True
        except (BlockingIOError, OSError):
            return False

    def release(self) -> None:
        """Release lock and clean up file descriptor."""
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                os.close(self._fd)
            except OSError:
                pass
            finally:
                self._fd = None
                if self.lock_file_path.is_file():
                    try:
                        self.lock_file_path.unlink()
                    except OSError:
                        pass

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError(
                f"Another Market Scout instance is already executing (Lock file active: {self.lock_file_path}). "
                "Exiting safely to prevent duplicate runs and rate-limit contention."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
