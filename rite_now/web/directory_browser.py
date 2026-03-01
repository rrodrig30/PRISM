"""
Server-side directory browser for DICOM study selection.

Provides secure, validated directory navigation with DICOM file detection
and recent folder tracking. Prevents directory traversal attacks by
restricting navigation to configured root paths.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from rite_now.core.config import config
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class DirectoryBrowser:
    """
    Secure server-side directory browser for DICOM study selection.

    Features:
    - Breadcrumb navigation from configured root paths
    - DICOM file count preview for each directory
    - Recent folder tracking (persisted to file)
    - Directory traversal attack prevention
    - CT study detection heuristics

    Attributes:
        max_recent: Maximum number of recent folders to track.
        recent_file: Path to JSON file storing recent folders.
    """

    def __init__(self, max_recent: int = 10):
        """
        Initialize directory browser.

        Args:
            max_recent: Maximum number of recent folders to track (default from config).
        """
        self.max_recent = max_recent or config.GUI_MAX_RECENT_FOLDERS
        self.recent_file = config.DATA_DIR / "recent_folders.json"
        self._recent_folders: Optional[List[str]] = None

    def get_root_paths(self) -> List[str]:
        """
        Get configured DICOM root paths.

        Returns:
            List of absolute path strings for allowed root directories.
        """
        return [str(Path(p).resolve()) for p in config.DICOM_ROOT_PATHS]

    def list_directory(self, path: Path) -> Dict:
        """
        List contents of a directory with DICOM metadata.

        Args:
            path: Directory path to list.

        Returns:
            Dictionary containing:
            - entries: List of {name, is_dir, dicom_count, size, path}
            - parent_path: Path to parent directory (or None if at root)
            - current_path: Absolute path of current directory
            - breadcrumbs: List of {name, path} for breadcrumb navigation

        Raises:
            PermissionError: If path is outside allowed roots.
            FileNotFoundError: If path does not exist.
            NotADirectoryError: If path is not a directory.
        """
        # Resolve and validate path
        abs_path = path.resolve()

        # Security check: ensure path is within allowed roots
        if not self._is_path_allowed(abs_path):
            logger.warning(f"Attempted access to restricted path: {abs_path}")
            raise PermissionError(f"Access denied: {abs_path}")

        if not abs_path.exists():
            raise FileNotFoundError(f"Path does not exist: {abs_path}")

        if not abs_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {abs_path}")

        # Count DICOM files in the current directory itself
        current_dir_dicom_count = self._count_dicom_files(abs_path)

        # List directory entries (directories only — this is a directory browser)
        entries = []
        try:
            for item in sorted(abs_path.iterdir(), key=lambda x: x.name.lower()):
                if not item.is_dir():
                    continue

                # Count DICOM files recursively in subdirectory
                dicom_count = self._count_dicom_files_recursive(item, max_depth=3)
                is_likely_ct = self._is_likely_ct_directory(item, dicom_count)

                entry = {
                    "name": item.name,
                    "path": str(item),
                    "is_dir": True,
                    "dicom_count": dicom_count,
                    "has_dicom": dicom_count > 0,
                    "is_likely_ct": is_likely_ct,
                    "is_ct": is_likely_ct,
                    "size": None,
                }

                entries.append(entry)

        except PermissionError:
            logger.warning(f"Permission denied reading directory: {abs_path}")
            raise

        # Compute parent path
        parent_path = None
        if abs_path != abs_path.parent:
            parent_abs = abs_path.parent
            if self._is_path_allowed(parent_abs):
                parent_path = str(parent_abs)

        # Build breadcrumbs
        breadcrumbs = self._build_breadcrumbs(abs_path)

        return {
            "current_path": str(abs_path),
            "parent_path": parent_path,
            "entries": entries,
            "breadcrumbs": breadcrumbs,
            "entry_count": len(entries),
            "current_dir_dicom_count": current_dir_dicom_count,
            "current_dir_has_dicom": current_dir_dicom_count > 0,
        }

    def _is_path_allowed(self, path: Path) -> bool:
        """
        Check if path is within or is an ancestor of allowed root directories.

        Allows browsing both inside roots and parent directories leading to them
        (for breadcrumb navigation).

        Args:
            path: Path to validate.

        Returns:
            True if path is within or is an ancestor of any configured root path.
        """
        abs_path = path.resolve()
        root_paths = [Path(p).resolve() for p in config.DICOM_ROOT_PATHS]

        for root in root_paths:
            try:
                # Check if abs_path is a child of root
                abs_path.relative_to(root)
                return True
            except ValueError:
                pass
            try:
                # Check if abs_path is an ancestor of root (for breadcrumb navigation)
                root.relative_to(abs_path)
                return True
            except ValueError:
                continue

        return False

    def _count_dicom_files(self, directory: Path, max_scan: int = 50) -> int:
        """
        Count DICOM files in a directory (quick scan).

        Args:
            directory: Directory to scan.
            max_scan: Maximum files to scan before returning estimate.

        Returns:
            Number of DICOM files found (or estimate if large directory).
        """
        if not directory.is_dir():
            return 0

        count = 0
        total_files = 0

        try:
            for item in directory.iterdir():
                if item.is_file():
                    total_files += 1

                    # Quick DICOM detection
                    if self._is_likely_dicom_file(item):
                        count += 1

                    # Limit scan for performance
                    if total_files >= max_scan:
                        # Extrapolate if we hit scan limit
                        if count > 0:
                            try:
                                all_files = sum(1 for _ in directory.iterdir() if _.is_file())
                                return int(count * all_files / total_files)
                            except Exception:
                                return count
                        break

        except PermissionError:
            return 0

        return count

    def _count_dicom_files_recursive(
        self, directory: Path, max_depth: int = 3, _depth: int = 0
    ) -> int:
        """
        Recursively count DICOM files in a directory tree.

        Scans subdirectories up to max_depth levels deep, with aggressive
        early termination to keep browsing responsive. Returns a lower-bound
        estimate, not an exact count.

        Args:
            directory: Root directory to scan.
            max_depth: Maximum recursion depth.
            _depth: Internal depth counter.

        Returns:
            Number of DICOM files found (lower-bound estimate).
        """
        if _depth > max_depth or not directory.is_dir():
            return 0

        count = 0
        files_checked = 0
        try:
            for item in directory.iterdir():
                if item.is_file():
                    files_checked += 1
                    if self._is_likely_dicom_file(item):
                        count += 1
                        # At depth > 0, finding any DICOM is enough
                        if _depth > 0:
                            return count
                    # Limit file checks per directory for speed
                    if files_checked >= 20:
                        break
                elif item.is_dir() and _depth < max_depth:
                    count += self._count_dicom_files_recursive(
                        item, max_depth, _depth + 1
                    )
                    # Once we know DICOM exists below, stop scanning siblings
                    if count > 0 and _depth > 0:
                        return count
        except PermissionError:
            pass

        return count

    def _is_likely_dicom_file(self, path: Path) -> bool:
        """
        Quick heuristic check if file is likely DICOM.

        Uses a combination of extension check, naming convention check,
        and magic byte verification, ordered from fastest to slowest.

        Args:
            path: File path to check.

        Returns:
            True if file appears to be DICOM.
        """
        name = path.name

        # Check extension (fastest)
        if path.suffix.lower() in (".dcm", ".dicom", ".ima"):
            return True

        # Common extensionless DICOM naming: IN??????, IM??????, CT??????
        if (
            len(name) >= 4
            and not path.suffix
            and name[:2] in ("IN", "IM", "CT", "MR")
            and name[2:].isdigit()
        ):
            return True

        # Magic byte check (slowest — reads file)
        try:
            size = path.stat().st_size
            if size < 132:
                return False
            with open(path, "rb") as f:
                f.seek(128)
                magic = f.read(4)
                return magic == b"DICM"
        except (OSError, IOError):
            return False

    def _is_likely_ct_directory(self, path: Path, dicom_count: int) -> bool:
        """
        Heuristic to determine if directory likely contains CT study.

        Args:
            path: Directory path.
            dicom_count: Number of DICOM files found.

        Returns:
            True if directory appears to contain CT data.
        """
        # Threshold: CT studies typically have 50+ slices
        if dicom_count < 20:
            return False

        # Check for CT-related keywords in directory name
        name_lower = path.name.lower()
        ct_keywords = ["ct", "abdomen", "kidney", "renal", "pelvis", "chest"]

        for keyword in ct_keywords:
            if keyword in name_lower:
                return True

        return dicom_count >= 50

    def _build_breadcrumbs(self, path: Path) -> List[Dict[str, str]]:
        """
        Build breadcrumb navigation list.

        Args:
            path: Current directory path.

        Returns:
            List of {name, path} dictionaries for each level from root to current.
        """
        breadcrumbs = []
        abs_path = path.resolve()

        # Find which root this path is under
        root_paths = [Path(p).resolve() for p in config.DICOM_ROOT_PATHS]
        matching_root = None

        for root in root_paths:
            try:
                abs_path.relative_to(root)
                matching_root = root
                break
            except ValueError:
                continue

        if matching_root is None:
            # Path is not under any root - just return current path
            return [{"name": abs_path.name or str(abs_path), "path": str(abs_path)}]

        # Build path from root to current
        parts = []
        current = abs_path
        while current != matching_root and current != current.parent:
            parts.append(current)
            current = current.parent

        parts.append(matching_root)
        parts.reverse()

        # Convert to breadcrumb dicts
        for i, part in enumerate(parts):
            breadcrumbs.append({
                "name": part.name if part.name else str(part),
                "path": str(part),
                "is_root": i == 0,
            })

        return breadcrumbs

    def get_recent_folders(self) -> List[str]:
        """
        Get list of recently accessed folders.

        Returns:
            List of absolute path strings, most recent first.
        """
        if self._recent_folders is None:
            self._load_recent_folders()

        return self._recent_folders or []

    def add_recent_folder(self, path: str) -> None:
        """
        Add a folder to recent list.

        Args:
            path: Absolute path to folder.
        """
        if self._recent_folders is None:
            self._load_recent_folders()

        abs_path = str(Path(path).resolve())

        # Remove if already present
        if abs_path in self._recent_folders:
            self._recent_folders.remove(abs_path)

        # Add to front
        self._recent_folders.insert(0, abs_path)

        # Trim to max length
        self._recent_folders = self._recent_folders[: self.max_recent]

        # Save to file
        self._save_recent_folders()

    def _load_recent_folders(self) -> None:
        """Load recent folders from JSON file."""
        try:
            if self.recent_file.exists():
                with open(self.recent_file, "r") as f:
                    data = json.load(f)
                    self._recent_folders = data.get("folders", [])
            else:
                self._recent_folders = []

        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load recent folders: {e}")
            self._recent_folders = []

    def _save_recent_folders(self) -> None:
        """Save recent folders to JSON file."""
        try:
            self.recent_file.parent.mkdir(parents=True, exist_ok=True)

            with open(self.recent_file, "w") as f:
                json.dump({"folders": self._recent_folders}, f, indent=2)

        except OSError as e:
            logger.warning(f"Failed to save recent folders: {e}")

    def clear_recent_folders(self) -> None:
        """Clear the recent folders list."""
        self._recent_folders = []
        self._save_recent_folders()


# Export main class
__all__ = ["DirectoryBrowser"]
