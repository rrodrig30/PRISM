#!/usr/bin/env python3
"""
RITE-NOW Installation Verification Script

Performs comprehensive post-installation checks to verify that all dependencies,
models, GPU access, and configuration are properly set up.

Usage:
    python verify_installation.py
    python verify_installation.py --quick
"""

import argparse
import os
import socket
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any


class CheckResult:
    """Result of a verification check."""

    def __init__(self, name: str, passed: bool, message: str = "",
                 warning: bool = False, details: List[str] = None):
        self.name = name
        self.passed = passed
        self.message = message
        self.warning = warning
        self.details = details or []

    def __str__(self) -> str:
        if self.passed:
            status = "✓" if not self.warning else "⚠"
            color = "\033[92m" if not self.warning else "\033[93m"
        else:
            status = "✗"
            color = "\033[91m"

        reset = "\033[0m"
        line = f"{color}{status}{reset} {self.name}"

        if self.message:
            line += f": {self.message}"

        return line


class VerificationSuite:
    """Suite of installation verification checks."""

    def __init__(self, quick_mode: bool = False):
        self.quick_mode = quick_mode
        self.results: List[CheckResult] = []

    def add_result(self, result: CheckResult):
        """Add a check result and print it."""
        self.results.append(result)
        print(f"  {result}")
        if result.details:
            for detail in result.details:
                print(f"    {detail}")

    def check_python_version(self):
        """Verify Python version >= 3.9."""
        print("\n[Python Environment]")

        version = sys.version_info
        version_str = f"{version.major}.{version.minor}.{version.micro}"

        if version.major == 3 and version.minor >= 11:
            self.add_result(CheckResult(
                "Python version",
                True,
                f"{version_str} (satisfies >= 3.11)"
            ))
        elif version.major == 3 and version.minor >= 9:
            self.add_result(CheckResult(
                "Python version",
                True,
                f"{version_str} (3.9+ supported with compatibility fixes)",
                warning=True
            ))
        else:
            self.add_result(CheckResult(
                "Python version",
                False,
                f"{version_str} (requires >= 3.9)"
            ))

    def check_required_packages(self):
        """Check all required packages are importable."""
        print("\n[Required Packages]")

        packages = {
            'torch': 'PyTorch',
            'torchvision': 'TorchVision',
            'SimpleITK': 'SimpleITK',
            'pydicom': 'pydicom',
            'nibabel': 'nibabel',
            'fastapi': 'FastAPI',
            'uvicorn': 'Uvicorn',
            'pyvista': 'PyVista',
            'vtk': 'VTK',
            'scipy': 'SciPy',
            'numpy': 'NumPy',
            'skimage': 'scikit-image',
            'pynvml': 'pynvml',
            'dotenv': 'python-dotenv',
            'jinja2': 'Jinja2',
            'websockets': 'websockets',
            'aiosqlite': 'aiosqlite'
        }

        for module_name, package_name in packages.items():
            try:
                module = __import__(module_name)
                version = getattr(module, '__version__', 'unknown')
                self.add_result(CheckResult(
                    package_name,
                    True,
                    f"v{version}"
                ))
            except ImportError as e:
                self.add_result(CheckResult(
                    package_name,
                    False,
                    f"not installed ({e})"
                ))

    def check_cuda_availability(self):
        """Check CUDA and GPU availability."""
        print("\n[GPU & CUDA]")

        try:
            import torch

            # CUDA availability
            cuda_available = torch.cuda.is_available()
            if cuda_available:
                cuda_version = torch.version.cuda
                self.add_result(CheckResult(
                    "CUDA availability",
                    True,
                    f"CUDA {cuda_version} detected"
                ))

                # GPU count and info
                gpu_count = torch.cuda.device_count()
                self.add_result(CheckResult(
                    "GPU count",
                    True,
                    f"{gpu_count} device(s) available"
                ))

                # GPU details
                for i in range(gpu_count):
                    props = torch.cuda.get_device_properties(i)
                    vram_gb = props.total_memory / (1024 ** 3)
                    details = [
                        f"Name: {props.name}",
                        f"VRAM: {vram_gb:.1f} GB",
                        f"Compute: {props.major}.{props.minor}",
                        f"Multi-processors: {props.multi_processor_count}"
                    ]

                    # Check VRAM adequacy
                    if vram_gb < 8:
                        self.add_result(CheckResult(
                            f"GPU {i}",
                            True,
                            f"{props.name} ({vram_gb:.1f} GB)",
                            warning=True,
                            details=details + ["⚠ Less than 8 GB VRAM, may struggle with large volumes"]
                        ))
                    else:
                        self.add_result(CheckResult(
                            f"GPU {i}",
                            True,
                            f"{props.name} ({vram_gb:.1f} GB)",
                            details=details
                        ))

            else:
                self.add_result(CheckResult(
                    "CUDA availability",
                    False,
                    "No CUDA devices detected (CPU-only mode)"
                ))

        except ImportError:
            self.add_result(CheckResult(
                "PyTorch",
                False,
                "PyTorch not installed, cannot check CUDA"
            ))

    def check_model_files(self):
        """Check that model files exist."""
        print("\n[Model Files]")

        # Get model directory from environment
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        model_dir_str = os.environ.get('RITE_NOW_MODEL_DIR')
        if model_dir_str:
            model_dir = Path(model_dir_str)
        else:
            model_dir = Path.cwd() / "models"

        # Check RIFE model
        rife_path = model_dir / "rife" / "train_log" / "flownet.pkl"
        if rife_path.exists():
            size_mb = rife_path.stat().st_size / (1024 * 1024)
            self.add_result(CheckResult(
                "RIFE model",
                True,
                f"Found ({size_mb:.1f} MB)"
            ))
        else:
            self.add_result(CheckResult(
                "RIFE model",
                False,
                f"Not found at {rife_path}"
            ))

        # Check TotalSegmentator
        try:
            import totalsegmentator
            ts_version = getattr(totalsegmentator, '__version__', 'unknown')
            self.add_result(CheckResult(
                "TotalSegmentator",
                True,
                f"Installed (v{ts_version})"
            ))
        except ImportError:
            self.add_result(CheckResult(
                "TotalSegmentator",
                False,
                "Not installed"
            ))

        # Check KiTS21 model (optional)
        kits21_path = model_dir / "kits21"
        if kits21_path.exists() and any(kits21_path.iterdir()):
            self.add_result(CheckResult(
                "KiTS21 nnU-Net",
                True,
                "Found (optional)"
            ))
        else:
            self.add_result(CheckResult(
                "KiTS21 nnU-Net",
                True,
                "Not found (optional)",
                warning=True
            ))

    def check_environment_file(self):
        """Check .env file exists and is valid."""
        print("\n[Configuration]")

        env_path = Path.cwd() / ".env"

        if env_path.exists():
            self.add_result(CheckResult(
                ".env file",
                True,
                f"Found at {env_path}"
            ))

            # Load and check key variables
            try:
                from dotenv import dotenv_values
                config = dotenv_values(env_path)

                required_vars = [
                    'RITE_NOW_DATA_DIR',
                    'RITE_NOW_MODEL_DIR',
                    'RITE_NOW_PORT'
                ]

                for var in required_vars:
                    if var in config and config[var]:
                        self.add_result(CheckResult(
                            f"  {var}",
                            True,
                            config[var]
                        ))
                    else:
                        self.add_result(CheckResult(
                            f"  {var}",
                            False,
                            "Not set in .env"
                        ))

            except Exception as e:
                self.add_result(CheckResult(
                    ".env parsing",
                    False,
                    f"Error reading .env: {e}"
                ))
        else:
            self.add_result(CheckResult(
                ".env file",
                False,
                f"Not found at {env_path}. Copy from .env.example"
            ))

    def check_data_directories(self):
        """Check data directory structure exists."""
        print("\n[Data Directories]")

        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        data_dir_str = os.environ.get('RITE_NOW_DATA_DIR')
        if not data_dir_str:
            self.add_result(CheckResult(
                "Data directory",
                False,
                "RITE_NOW_DATA_DIR not set in environment"
            ))
            return

        data_dir = Path(data_dir_str)

        required_subdirs = ['studies', 'models', 'cache', 'metrics']

        if data_dir.exists():
            self.add_result(CheckResult(
                "Data directory",
                True,
                f"{data_dir}"
            ))

            for subdir in required_subdirs:
                subdir_path = data_dir / subdir
                if subdir_path.exists():
                    self.add_result(CheckResult(
                        f"  {subdir}/",
                        True,
                        "exists"
                    ))
                else:
                    # Create missing subdirectories
                    try:
                        subdir_path.mkdir(parents=True, exist_ok=True)
                        self.add_result(CheckResult(
                            f"  {subdir}/",
                            True,
                            "created"
                        ))
                    except Exception as e:
                        self.add_result(CheckResult(
                            f"  {subdir}/",
                            False,
                            f"could not create: {e}"
                        ))
        else:
            # Try to create data directory
            try:
                data_dir.mkdir(parents=True, exist_ok=True)
                self.add_result(CheckResult(
                    "Data directory",
                    True,
                    f"Created at {data_dir}"
                ))

                # Create subdirectories
                for subdir in required_subdirs:
                    (data_dir / subdir).mkdir(exist_ok=True)

            except Exception as e:
                self.add_result(CheckResult(
                    "Data directory",
                    False,
                    f"Could not create {data_dir}: {e}"
                ))

    def check_port_availability(self):
        """Check if the configured port is available."""
        print("\n[Network]")

        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        port = int(os.environ.get('RITE_NOW_PORT', 8080))
        host = os.environ.get('RITE_NOW_HOST', '127.0.0.1')

        try:
            # Try to bind to the port
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
                self.add_result(CheckResult(
                    f"Port {port}",
                    True,
                    f"Available on {host}"
                ))
        except OSError as e:
            # Port in use is only a warning — RITE-NOW may already be running
            self.add_result(CheckResult(
                f"Port {port}",
                True,
                f"In use (RITE-NOW may already be running)",
                warning=True
            ))

    def run_all_checks(self):
        """Run all verification checks."""
        print("="*70)
        print("RITE-NOW Installation Verification")
        print("="*70)

        self.check_python_version()
        self.check_required_packages()
        self.check_cuda_availability()
        self.check_model_files()
        self.check_environment_file()
        self.check_data_directories()
        self.check_port_availability()

    def print_summary(self):
        """Print verification summary."""
        print("\n" + "="*70)
        print("Verification Summary")
        print("="*70)

        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed and not r.warning)
        warnings = sum(1 for r in self.results if r.warning)
        failed = sum(1 for r in self.results if not r.passed)

        print(f"Total checks: {total}")
        print(f"  ✓ Passed:   {passed}")
        print(f"  ⚠ Warnings: {warnings}")
        print(f"  ✗ Failed:   {failed}")

        if failed == 0 and warnings == 0:
            print("\n✓ All checks passed! RITE-NOW is ready to use.")
            print("\nNext steps:")
            print("  1. Start the application: python -m rite_now.main")
            print("  2. Open browser to: http://127.0.0.1:8080")
            return 0
        elif failed == 0:
            print("\n⚠ All critical checks passed, but there are warnings.")
            print("RITE-NOW should work, but some features may be limited.")
            return 0
        else:
            print("\n✗ Some checks failed. Please address the issues above.")
            print("\nCommon fixes:")
            print("  - Install missing packages: pip install -r requirements.txt")
            print("  - Download models: python scripts/download_models.py --all")
            print("  - Create .env file: cp .env.example .env")
            print("  - Check CUDA installation: nvidia-smi")
            return 1


def main():
    parser = argparse.ArgumentParser(
        description="Verify RITE-NOW installation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--quick', action='store_true',
                       help='Quick check (skip detailed GPU info)')

    args = parser.parse_args()

    suite = VerificationSuite(quick_mode=args.quick)
    suite.run_all_checks()
    return suite.print_summary()


if __name__ == "__main__":
    sys.exit(main())
