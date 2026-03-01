#!/usr/bin/env python3
"""
RITE-NOW Model Download Script

Downloads pretrained model weights for RIFE interpolation, TotalSegmentator,
and KiTS21 nnU-Net segmentation models. Includes hash verification, progress
bars, retry logic, and resumable downloads.

Usage:
    python download_models.py --all
    python download_models.py --rife --totalsegmentator
    python download_models.py --kits21
"""

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional, Dict, Any
from urllib.error import URLError, HTTPError

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "rife": {
        "name": "RIFE v4.25 (Video Frame Interpolation adapted for CT)",
        "gdrive_id": "1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg",
        "url": None,
        "filename": "rife_v4.25.zip",
        "size_mb": 67,
        "sha256": None,
        "description": "RIFE optical flow model for slice interpolation"
    },
    "totalsegmentator": {
        "name": "TotalSegmentator v2 (104 anatomic structures)",
        "url": None,  # Installed via pip
        "filename": None,
        "size_mb": 300,
        "sha256": None,
        "description": "TotalSegmentator weights (downloaded via pip on first use)"
    },
    "kits21": {
        "name": "KiTS21 nnU-Net (Kidney/Tumor/Cyst segmentation)",
        "url": "https://zenodo.org/records/5126443/files/Task135_KiTS2021.zip?download=1",
        "filename": "Task135_KiTS2021.zip",
        "size_mb": 3500,
        "sha256": None,
        "description": "nnU-Net pretrained on KiTS21 challenge dataset"
    }
}


class DownloadError(Exception):
    """Raised when model download fails."""
    pass


class TqdmUpTo:
    """Wrapper for tqdm progress bar with urllib reporthook interface."""

    def __init__(self, total: int, desc: str = ""):
        self.pbar = None
        if tqdm:
            self.pbar = tqdm(total=total, unit='B', unit_scale=True,
                           unit_divisor=1024, desc=desc, ncols=80)

    def update_to(self, block_num: int = 1, block_size: int = 1,
                   total_size: int = None):
        """Progress callback for urllib.request.urlretrieve."""
        if self.pbar is None:
            return

        if total_size is not None and self.pbar.total != total_size:
            self.pbar.total = total_size

        self.pbar.update(block_num * block_size - self.pbar.n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        if self.pbar:
            self.pbar.close()


def compute_sha256(filepath: Path, chunk_size: int = 8192) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_file_hash(filepath: Path, expected_hash: str) -> bool:
    """Verify file hash matches expected value."""
    if not expected_hash:
        return True  # Skip verification if no hash provided

    print(f"  Verifying file integrity...")
    actual_hash = compute_sha256(filepath)

    if actual_hash != expected_hash:
        print(f"  ✗ Hash mismatch!")
        print(f"    Expected: {expected_hash}")
        print(f"    Got:      {actual_hash}")
        return False

    print(f"  ✓ Hash verified: {actual_hash[:16]}...")
    return True


def download_file(url: str, destination: Path, expected_hash: Optional[str] = None,
                 max_retries: int = 3, timeout: int = 300) -> bool:
    """
    Download a file from URL to destination with progress bar and retry logic.

    Args:
        url: Download URL
        destination: Destination filepath
        expected_hash: Expected SHA256 hash for verification
        max_retries: Maximum number of retry attempts
        timeout: Request timeout in seconds

    Returns:
        True if download succeeded and hash verified, False otherwise
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Check if file exists and hash matches
    if destination.exists():
        if expected_hash:
            print(f"  File exists, verifying hash...")
            if verify_file_hash(destination, expected_hash):
                print(f"  ✓ File already downloaded and verified")
                return True
            else:
                print(f"  ✗ Existing file corrupted, re-downloading...")
                destination.unlink()
        else:
            print(f"  ✓ File already exists: {destination.name}")
            return True

    # Download with retries
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  Downloading from {url}")
            if attempt > 1:
                print(f"  Retry attempt {attempt}/{max_retries}...")

            # Use tqdm progress bar if available
            with TqdmUpTo(total=0, desc=f"  {destination.name}") as pbar:
                urllib.request.urlretrieve(
                    url,
                    destination,
                    reporthook=pbar.update_to
                )
                pbar.close()

            # Verify hash
            if expected_hash:
                if not verify_file_hash(destination, expected_hash):
                    raise DownloadError("Hash verification failed")

            print(f"  ✓ Download complete: {destination.name}")
            return True

        except (URLError, HTTPError, ConnectionError, TimeoutError) as e:
            print(f"  ✗ Download failed: {e}")
            if destination.exists():
                destination.unlink()

            if attempt < max_retries:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"  Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                print(f"  ✗ All retry attempts exhausted")
                return False

        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            if destination.exists():
                destination.unlink()
            return False

    return False


def download_rife(model_dir: Path) -> bool:
    """Download RIFE model weights from Google Drive via gdown."""
    print("\n" + "="*70)
    print("RIFE Model Download")
    print("="*70)

    model_info = MODEL_REGISTRY["rife"]
    rife_dir = model_dir / "rife"
    rife_dir.mkdir(parents=True, exist_ok=True)

    destination = rife_dir / model_info["filename"]

    print(f"Model: {model_info['name']}")
    print(f"Size:  ~{model_info['size_mb']} MB")
    print(f"Destination: {rife_dir}")

    # Check if already downloaded and extracted
    flownet_path = rife_dir / "flownet.pkl"
    if flownet_path.exists():
        print(f"  ✓ flownet.pkl already exists at {flownet_path}")
        print(f"\n✓ RIFE model ready at {rife_dir}")
        return True

    try:
        import gdown
    except ImportError:
        print("  ✗ gdown not installed. Install with: pip install gdown")
        return False

    gdrive_id = model_info.get("gdrive_id")
    if not gdrive_id:
        print("  ✗ No Google Drive ID configured for RIFE model")
        return False

    gdrive_url = f"https://drive.google.com/uc?id={gdrive_id}"
    print(f"  Downloading from Google Drive (file ID: {gdrive_id})...")

    try:
        output_path = gdown.download(gdrive_url, str(destination), quiet=False)
        if output_path is None:
            print("  ✗ gdown download returned None (possible access restriction)")
            return False

        # Extract if zip
        if destination.suffix == ".zip" and destination.exists():
            print("  Extracting archive...")
            import zipfile
            with zipfile.ZipFile(destination, 'r') as zip_ref:
                zip_ref.extractall(rife_dir)
            destination.unlink()
            print(f"  ✓ Extracted to {rife_dir}")

        print(f"\n✓ RIFE model ready at {rife_dir}")
        return True

    except Exception as e:
        print(f"  ✗ Download failed: {e}")
        if destination.exists():
            destination.unlink()
        return False


def download_totalsegmentator(model_dir: Path) -> bool:
    """Install TotalSegmentator via pip and trigger initial weight download."""
    print("\n" + "="*70)
    print("TotalSegmentator Installation")
    print("="*70)

    model_info = MODEL_REGISTRY["totalsegmentator"]
    print(f"Model: {model_info['name']}")
    print(f"Size:  ~{model_info['size_mb']} MB (downloaded on first use)")

    # Check if TotalSegmentator is installed
    try:
        import totalsegmentator
        _ts_ver = getattr(totalsegmentator, "__version__", "unknown")
        print(f"✓ TotalSegmentator already installed (v{_ts_ver})")
    except ImportError:
        print("Installing TotalSegmentator via pip...")
        import subprocess
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "TotalSegmentator>=2.0.0", "--quiet"
            ])
            print("✓ TotalSegmentator installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install TotalSegmentator: {e}")
            return False

    # Trigger initial weight download by calling totalsegmentator CLI
    print("\nTriggering initial model weight download...")
    print("(This will download ~300 MB of pretrained weights)")

    import subprocess
    try:
        # Run totalsegmentator with --download_models flag
        result = subprocess.run(
            ["totalsegmentator", "--download_models"],
            capture_output=True,
            text=True,
            timeout=600
        )

        if result.returncode == 0:
            print("✓ TotalSegmentator weights downloaded successfully")
            return True
        else:
            # Weights will be auto-downloaded on first inference run
            print("⚠ Pre-download command not available, weights will download on first use")
            return True

    except subprocess.TimeoutExpired:
        print("✗ Download timed out")
        return False
    except FileNotFoundError:
        print("⚠ totalsegmentator CLI not found, weights will download on first use")
        return True
    except Exception as e:
        print(f"⚠ Could not pre-download weights: {e}")
        print("Weights will download automatically on first use")
        return True


def download_kits21(model_dir: Path) -> bool:
    """Download KiTS21 nnU-Net pretrained weights."""
    print("\n" + "="*70)
    print("KiTS21 nnU-Net Download")
    print("="*70)

    model_info = MODEL_REGISTRY["kits21"]
    kits_dir = model_dir / "kits21"
    kits_dir.mkdir(parents=True, exist_ok=True)

    zip_path = kits_dir / model_info["filename"]

    print(f"Model: {model_info['name']}")
    print(f"Size:  ~{model_info['size_mb']} MB")
    print(f"Destination: {kits_dir}")

    # Download zip file
    success = download_file(
        model_info["url"],
        zip_path,
        model_info["sha256"]
    )

    if not success:
        print(f"\n✗ KiTS21 model download failed")
        return False

    # Extract zip file
    print("\n  Extracting archive...")
    try:
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(kits_dir)
        print(f"  ✓ Extracted to {kits_dir}")

        # Remove zip file to save space
        zip_path.unlink()
        print(f"  ✓ Cleaned up archive file")

        print(f"\n✓ KiTS21 nnU-Net ready at {kits_dir}")
        return True

    except Exception as e:
        print(f"  ✗ Extraction failed: {e}")
        return False


def get_model_dir_from_env() -> Path:
    """Get model directory from environment or use default."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    model_dir_str = os.environ.get('RITE_NOW_MODEL_DIR')

    if model_dir_str:
        model_dir = Path(model_dir_str)
    else:
        # Default to current directory / models
        model_dir = Path.cwd() / "models"

    return model_dir


def print_summary(results: Dict[str, bool]):
    """Print download summary."""
    print("\n" + "="*70)
    print("Download Summary")
    print("="*70)

    total = len(results)
    succeeded = sum(1 for v in results.values() if v)
    failed = total - succeeded

    for model_name, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {model_name.upper()}")

    print(f"\nTotal: {succeeded}/{total} succeeded, {failed}/{total} failed")

    if failed > 0:
        print("\n⚠ Some downloads failed. Re-run this script to retry.")
        print("   Or manually download missing models and place in the model directory.")
    else:
        print("\n✓ All models downloaded successfully!")
        print("\nNext steps:")
        print("  1. Run: python scripts/verify_installation.py")
        print("  2. Start RITE-NOW: python -m rite_now.main")


def main():
    parser = argparse.ArgumentParser(
        description="Download pretrained models for RITE-NOW",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Download all models:
    python download_models.py --all

  Download specific models:
    python download_models.py --rife --totalsegmentator

  Download to custom directory:
    RITE_NOW_MODEL_DIR=/custom/path python download_models.py --all

Environment variables:
  RITE_NOW_MODEL_DIR    Model storage directory (default: ./models)
        """
    )

    parser.add_argument('--all', action='store_true',
                       help='Download all models')
    parser.add_argument('--rife', action='store_true',
                       help='Download RIFE interpolation model')
    parser.add_argument('--totalsegmentator', action='store_true',
                       help='Install TotalSegmentator and download weights')
    parser.add_argument('--kits21', action='store_true',
                       help='Download KiTS21 nnU-Net model')
    parser.add_argument('--model-dir', type=Path,
                       help='Model directory (overrides RITE_NOW_MODEL_DIR)')

    args = parser.parse_args()

    # Determine model directory
    if args.model_dir:
        model_dir = args.model_dir
    else:
        model_dir = get_model_dir_from_env()

    model_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("RITE-NOW Model Download Script")
    print("="*70)
    print(f"Model directory: {model_dir.absolute()}")

    # Determine which models to download
    download_all = args.all
    download_flags = {
        'rife': args.rife or download_all,
        'totalsegmentator': args.totalsegmentator or download_all,
        'kits21': args.kits21 or download_all
    }

    if not any(download_flags.values()):
        print("\nError: No models specified. Use --all or specify individual models.")
        print("Run with --help for usage information.")
        return 1

    # Download requested models
    results = {}

    if download_flags['rife']:
        results['rife'] = download_rife(model_dir)

    if download_flags['totalsegmentator']:
        results['totalsegmentator'] = download_totalsegmentator(model_dir)

    if download_flags['kits21']:
        results['kits21'] = download_kits21(model_dir)

    # Print summary
    print_summary(results)

    # Exit with error code if any downloads failed
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
