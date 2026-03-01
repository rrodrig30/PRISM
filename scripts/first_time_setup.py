#!/usr/bin/env python3
"""
RITE-NOW Interactive First-Time Setup

Interactive wizard for configuring RITE-NOW on first installation.
Checks system requirements, prompts for configuration, downloads models,
and verifies the installation.

Usage:
    python scripts/first_time_setup.py
"""

import os
import sys
import shutil
import signal
import subprocess
from pathlib import Path
from typing import List, Optional, Dict


class SetupWizard:
    """Interactive setup wizard for RITE-NOW."""

    def __init__(self):
        self.config: Dict[str, str] = {}
        self.interrupted = False

        # Register Ctrl+C handler
        signal.signal(signal.SIGINT, self.handle_interrupt)

    def handle_interrupt(self, signum, frame):
        """Handle Ctrl+C gracefully."""
        print("\n\n⚠ Setup interrupted by user")
        print("Run this script again to complete setup.")
        self.interrupted = True
        sys.exit(1)

    def print_header(self, title: str):
        """Print section header."""
        print("\n" + "="*70)
        print(title)
        print("="*70)

    def print_step(self, step: int, total: int, title: str):
        """Print step header."""
        print(f"\n[Step {step}/{total}] {title}")
        print("-" * 70)

    def prompt_yes_no(self, question: str, default: bool = True) -> bool:
        """Prompt for yes/no answer."""
        default_str = "Y/n" if default else "y/N"
        while True:
            response = input(f"{question} [{default_str}] ").strip().lower()
            if not response:
                return default
            if response in ['y', 'yes']:
                return True
            if response in ['n', 'no']:
                return False
            print("Please answer 'y' or 'n'")

    def prompt_path(self, question: str, default: str = "",
                   must_exist: bool = False, create_if_missing: bool = True) -> str:
        """Prompt for filesystem path."""
        while True:
            response = input(f"{question}\n  [{default}]: ").strip()
            path_str = response if response else default

            if not path_str:
                print("Path cannot be empty")
                continue

            path = Path(path_str).expanduser().resolve()

            if must_exist and not path.exists():
                print(f"✗ Path does not exist: {path}")
                if self.prompt_yes_no("Try again?", default=True):
                    continue
                else:
                    return ""

            if create_if_missing and not path.exists():
                if self.prompt_yes_no(f"Create directory {path}?", default=True):
                    try:
                        path.mkdir(parents=True, exist_ok=True)
                        print(f"✓ Created {path}")
                    except Exception as e:
                        print(f"✗ Failed to create directory: {e}")
                        continue
                else:
                    continue

            return str(path)

    def prompt_choice(self, question: str, choices: List[str],
                     default: Optional[str] = None) -> str:
        """Prompt for choice from list."""
        print(f"\n{question}")
        for i, choice in enumerate(choices, 1):
            default_marker = " (default)" if choice == default else ""
            print(f"  {i}. {choice}{default_marker}")

        while True:
            response = input(f"Enter choice [1-{len(choices)}]: ").strip()

            if not response and default:
                return default

            try:
                choice_idx = int(response) - 1
                if 0 <= choice_idx < len(choices):
                    return choices[choice_idx]
            except ValueError:
                pass

            print(f"Please enter a number between 1 and {len(choices)}")

    def check_system_requirements(self):
        """Check system requirements."""
        self.print_step(1, 7, "System Requirements Check")

        # Python version
        version = sys.version_info
        print(f"Python version: {version.major}.{version.minor}.{version.micro}")

        if version.major < 3 or (version.major == 3 and version.minor < 9):
            print("✗ Python 3.9 or higher is required")
            return False

        if version.minor < 11:
            print("⚠ Python 3.11+ recommended (3.9 supported with compatibility fixes)")
        else:
            print("✓ Python version satisfies requirements")

        # Check available disk space
        try:
            stat = shutil.disk_usage(Path.cwd())
            free_gb = stat.free / (1024 ** 3)
            print(f"Available disk space: {free_gb:.1f} GB")

            if free_gb < 10:
                print("⚠ Less than 10 GB free (may be insufficient for models and data)")
                if not self.prompt_yes_no("Continue anyway?", default=False):
                    return False
            else:
                print("✓ Sufficient disk space available")
        except Exception as e:
            print(f"⚠ Could not check disk space: {e}")

        # Check RAM
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total / (1024 ** 3)
            print(f"System RAM: {ram_gb:.1f} GB")

            if ram_gb < 16:
                print("⚠ Less than 16 GB RAM (may struggle with large volumes)")
            else:
                print("✓ Sufficient RAM available")
        except ImportError:
            print("⚠ Could not check RAM (psutil not installed)")

        # Check CUDA/GPU
        print("\nChecking GPU availability...")
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            if result.returncode == 0:
                print("✓ NVIDIA GPU detected")
                # Parse GPU info
                lines = result.stdout.split('\n')
                for line in lines:
                    if 'CUDA Version' in line:
                        print(f"  {line.strip()}")
                        break
            else:
                print("⚠ nvidia-smi command failed")
                self.config['RITE_NOW_FORCE_CPU'] = 'true'
        except FileNotFoundError:
            print("⚠ NVIDIA GPU not detected (nvidia-smi not found)")
            print("  RITE-NOW will run in CPU-only mode (much slower)")
            self.config['RITE_NOW_FORCE_CPU'] = 'true'

        return True

    def configure_data_directory(self):
        """Configure data directory path."""
        self.print_step(2, 7, "Data Directory Configuration")

        print("RITE-NOW stores processed studies, models, and cache data.")
        print("Choose a location with sufficient free space (recommended: 100+ GB).")

        default_path = str(Path.home() / "rite_now_data")

        data_dir = self.prompt_path(
            "Enter data directory path:",
            default=default_path,
            must_exist=False,
            create_if_missing=True
        )

        if data_dir:
            self.config['RITE_NOW_DATA_DIR'] = data_dir
            self.config['RITE_NOW_MONITOR_METRICS_DIR'] = str(Path(data_dir) / "metrics")
            print(f"✓ Data directory: {data_dir}")

            # Model directory — allow separate path (e.g. for symlinked models)
            default_model_dir = str(Path(data_dir) / "models")
            model_dir = self.prompt_path(
                "Enter model directory path:",
                default=default_model_dir,
                must_exist=False,
                create_if_missing=True
            )
            self.config['RITE_NOW_MODEL_DIR'] = model_dir or default_model_dir
            print(f"✓ Model directory: {self.config['RITE_NOW_MODEL_DIR']}")
        else:
            return False

        return True

    def configure_dicom_paths(self):
        """Configure DICOM root paths."""
        self.print_step(3, 7, "DICOM Study Locations")

        print("Specify one or more root directories where DICOM studies are stored.")
        print("These will be accessible via the built-in directory browser.")
        print("Leave blank to skip (you can add paths later in .env).")

        dicom_paths = []
        while True:
            path = self.prompt_path(
                f"\nDICOM root path #{len(dicom_paths) + 1} (or press Enter to finish):",
                default="",
                must_exist=True,
                create_if_missing=False
            )

            if not path:
                break

            dicom_paths.append(path)
            print(f"✓ Added: {path}")

            if not self.prompt_yes_no("Add another path?", default=False):
                break

        if dicom_paths:
            self.config['RITE_NOW_DICOM_ROOT_PATHS'] = ','.join(dicom_paths)
            print(f"✓ Configured {len(dicom_paths)} DICOM root path(s)")
        else:
            print("⚠ No DICOM paths configured")

        return True

    def configure_gpu(self):
        """Configure GPU device selection."""
        self.print_step(4, 7, "GPU Configuration")

        if self.config.get('RITE_NOW_FORCE_CPU') == 'true':
            print("No GPU detected, skipping GPU configuration")
            return True

        # Try to detect available GPUs
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                print(f"Detected {gpu_count} CUDA device(s):")

                gpu_info = []
                for i in range(gpu_count):
                    props = torch.cuda.get_device_properties(i)
                    vram_gb = props.total_memory / (1024 ** 3)
                    gpu_info.append(f"GPU {i}: {props.name} ({vram_gb:.1f} GB)")
                    print(f"  {i}: {props.name} ({vram_gb:.1f} GB VRAM)")

                if gpu_count > 1:
                    device_choices = [str(i) for i in range(gpu_count)]
                    selected = self.prompt_choice(
                        "Select GPU device to use:",
                        device_choices,
                        default="0"
                    )
                    self.config['RITE_NOW_GPU_DEVICE'] = selected
                else:
                    self.config['RITE_NOW_GPU_DEVICE'] = "0"

                print(f"✓ Using GPU {self.config['RITE_NOW_GPU_DEVICE']}")
            else:
                print("⚠ PyTorch installed but CUDA not available")
                self.config['RITE_NOW_FORCE_CPU'] = 'true'
        except ImportError:
            print("⚠ PyTorch not installed yet (will be installed in next step)")
            self.config['RITE_NOW_GPU_DEVICE'] = "0"

        return True

    def configure_network(self):
        """Configure network settings."""
        self.print_step(5, 7, "Network Configuration")

        print("RITE-NOW runs as a web server. Configure host and port.")

        # Host
        if self.prompt_yes_no("Allow access from other machines on the network?", default=False):
            self.config['RITE_NOW_HOST'] = '0.0.0.0'
            print("✓ Server will bind to 0.0.0.0 (accessible from network)")
        else:
            self.config['RITE_NOW_HOST'] = '127.0.0.1'
            print("✓ Server will bind to 127.0.0.1 (localhost only)")

        # Port
        default_port = "8080"
        port = input(f"Port [{default_port}]: ").strip()
        self.config['RITE_NOW_PORT'] = port if port else default_port

        print(f"✓ Server will listen on {self.config['RITE_NOW_HOST']}:{self.config['RITE_NOW_PORT']}")

        return True

    def generate_env_file(self):
        """Generate .env file from configuration."""
        self.print_step(6, 7, "Generating Configuration File")

        env_path = Path.cwd() / ".env"

        if env_path.exists():
            print(f"⚠ .env file already exists at {env_path}")
            if not self.prompt_yes_no("Overwrite existing .env?", default=False):
                print("Keeping existing .env file")
                return True

        # Load template
        template_path = Path.cwd() / ".env.example"
        if not template_path.exists():
            print(f"✗ Template file not found: {template_path}")
            return False

        print("Writing configuration to .env...")

        with open(template_path, 'r') as f:
            template_lines = f.readlines()

        # Update template with user configuration
        with open(env_path, 'w') as f:
            for line in template_lines:
                # Check if this line sets a variable we configured
                written = False
                for key, value in self.config.items():
                    if line.startswith(f"{key}="):
                        f.write(f"{key}={value}\n")
                        written = True
                        break

                if not written:
                    f.write(line)

        print(f"✓ Configuration saved to {env_path}")

        # Create data directory structure
        data_dir = Path(self.config.get('RITE_NOW_DATA_DIR', './data'))
        for subdir in ['studies', 'models', 'cache', 'metrics', 'logs']:
            (data_dir / subdir).mkdir(parents=True, exist_ok=True)

        print(f"✓ Created data directory structure at {data_dir}")

        return True

    def download_models(self):
        """Download pretrained models."""
        self.print_step(7, 7, "Model Download")

        print("RITE-NOW requires pretrained model weights (~850 MB total):")
        print("  - RIFE interpolation model (~67 MB)")
        print("  - TotalSegmentator segmentation (~300 MB)")
        print("  - KiTS21 nnU-Net (optional, ~485 MB)")

        if not self.prompt_yes_no("Download models now?", default=True):
            print("⚠ Skipping model download")
            print("  Run later: python scripts/download_models.py --all")
            return True

        # Run download script
        print("\nStarting model download...")
        try:
            result = subprocess.run(
                [sys.executable, "scripts/download_models.py", "--all"],
                cwd=Path.cwd()
            )

            if result.returncode == 0:
                print("✓ Models downloaded successfully")
                return True
            else:
                print("✗ Model download failed")
                print("  You can retry later with: python scripts/download_models.py --all")
                return False

        except Exception as e:
            print(f"✗ Error running download script: {e}")
            return False

    def verify_installation(self):
        """Run installation verification."""
        self.print_header("Installation Verification")

        print("Running comprehensive verification checks...")

        try:
            result = subprocess.run(
                [sys.executable, "scripts/verify_installation.py"],
                cwd=Path.cwd()
            )

            return result.returncode == 0

        except Exception as e:
            print(f"✗ Error running verification: {e}")
            return False

    def print_summary(self, success: bool):
        """Print setup summary."""
        self.print_header("Setup Complete!" if success else "Setup Finished with Issues")

        if success:
            print("\n✓ RITE-NOW is ready to use!")
            print("\nConfiguration:")
            print(f"  Data directory: {self.config.get('RITE_NOW_DATA_DIR', 'default')}")
            print(f"  Server address: http://{self.config.get('RITE_NOW_HOST', '127.0.0.1')}:{self.config.get('RITE_NOW_PORT', '8080')}")

            if self.config.get('RITE_NOW_DICOM_ROOT_PATHS'):
                print(f"  DICOM paths: {len(self.config['RITE_NOW_DICOM_ROOT_PATHS'].split(','))} configured")

            print("\nNext steps:")
            print("  1. Activate virtual environment:")
            print("     source .venv/bin/activate")
            print("\n  2. Start RITE-NOW:")
            print("     bash scripts/start.sh")
            print("     or: python -m rite_now.main")
            print(f"\n  3. Open browser to:")
            print(f"     http://{self.config.get('RITE_NOW_HOST', '127.0.0.1')}:{self.config.get('RITE_NOW_PORT', '8080')}")
        else:
            print("\n⚠ Setup completed with issues")
            print("Review the messages above and address any problems.")
            print("\nYou can:")
            print("  - Re-run this setup script")
            print("  - Manually edit the .env file")
            print("  - Run verification: python scripts/verify_installation.py")

    def run(self):
        """Run the interactive setup wizard."""
        self.print_header("RITE-NOW Interactive Setup Wizard")

        print("\nThis wizard will guide you through configuring RITE-NOW.")
        print("You can press Ctrl+C at any time to exit.")

        if not self.prompt_yes_no("\nReady to begin?", default=True):
            print("Setup cancelled.")
            return 1

        # Run setup steps
        steps = [
            self.check_system_requirements,
            self.configure_data_directory,
            self.configure_dicom_paths,
            self.configure_gpu,
            self.configure_network,
            self.generate_env_file,
            self.download_models,
        ]

        for step in steps:
            if not step():
                print("\n✗ Setup step failed")
                if not self.prompt_yes_no("Continue anyway?", default=False):
                    return 1

        # Final verification
        verification_passed = self.verify_installation()

        # Print summary
        self.print_summary(verification_passed)

        return 0 if verification_passed else 1


def main():
    wizard = SetupWizard()
    return wizard.run()


if __name__ == "__main__":
    sys.exit(main())
