#!/bin/bash
set -e

#
# RITE-NOW Environment Setup Script
#
# First-time setup for RITE-NOW medical imaging application.
# Checks system requirements, creates virtual environment, installs dependencies,
# downloads models, and verifies installation.
#
# Usage:
#   bash scripts/setup_environment.sh
#

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
print_header() {
    echo ""
    echo "======================================================================"
    echo "$1"
    echo "======================================================================"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check Python version
check_python_version() {
    print_header "Checking Python Version"

    if ! command_exists python3; then
        print_error "Python 3 is not installed"
        print_info "Install Python 3.11 or higher and try again"
        exit 1
    fi

    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
    PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

    print_info "Found Python $PYTHON_VERSION"

    if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 9 ]); then
        print_error "Python 3.9 or higher is required (found $PYTHON_VERSION)"
        exit 1
    fi

    if [ "$PYTHON_MINOR" -lt 11 ]; then
        print_warning "Python 3.11+ recommended, found $PYTHON_VERSION (supported with compatibility fixes)"
    else
        print_success "Python version satisfies requirements (>= 3.11)"
    fi
}

# Check for NVIDIA GPU and CUDA
check_gpu() {
    print_header "Checking GPU and CUDA"

    if command_exists nvidia-smi; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)
        if [ $? -eq 0 ]; then
            print_success "NVIDIA GPU detected:"
            echo "$GPU_INFO" | while IFS= read -r line; do
                print_info "  $line"
            done

            CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
            if [ -n "$CUDA_VERSION" ]; then
                print_success "CUDA version: $CUDA_VERSION"

                # Check if CUDA version is >= 11.8
                CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
                CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)

                if [ "$CUDA_MAJOR" -lt 11 ] || ([ "$CUDA_MAJOR" -eq 11 ] && [ "$CUDA_MINOR" -lt 8 ]); then
                    print_warning "CUDA 11.8+ recommended (found $CUDA_VERSION)"
                    print_info "Some GPU operations may not work optimally"
                fi
            fi
        else
            print_warning "nvidia-smi found but returned an error"
            print_info "GPU support may be unavailable"
        fi
    else
        print_warning "NVIDIA GPU not detected (nvidia-smi not found)"
        print_info "RITE-NOW will run in CPU-only mode (much slower)"
        read -p "Continue without GPU support? [y/N] " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
}

# Create virtual environment
setup_virtualenv() {
    print_header "Setting Up Virtual Environment"

    VENV_DIR=".venv"

    if [ -d "$VENV_DIR" ]; then
        print_info "Virtual environment already exists at $VENV_DIR"
        read -p "Recreate virtual environment? [y/N] " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_info "Removing existing virtual environment..."
            rm -rf "$VENV_DIR"
        else
            print_success "Using existing virtual environment"
            return 0
        fi
    fi

    print_info "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"

    if [ $? -ne 0 ]; then
        print_error "Failed to create virtual environment"
        print_info "Try: sudo apt-get install python3-venv (Debian/Ubuntu)"
        print_info "Or: brew install python3 (macOS)"
        exit 1
    fi

    print_success "Virtual environment created at $VENV_DIR"

    # Activate virtual environment
    print_info "Activating virtual environment..."
    source "$VENV_DIR/bin/activate"

    # Upgrade pip
    print_info "Upgrading pip..."
    python -m pip install --upgrade pip setuptools wheel --quiet

    print_success "Virtual environment ready"
}

# Install requirements
install_requirements() {
    print_header "Installing Python Dependencies"

    if [ ! -f "requirements.txt" ]; then
        print_error "requirements.txt not found"
        exit 1
    fi

    print_info "Installing packages from requirements.txt..."
    print_info "This may take several minutes..."

    pip install -r requirements.txt

    if [ $? -ne 0 ]; then
        print_error "Failed to install requirements"
        print_info "Check the error messages above and try again"
        exit 1
    fi

    print_success "All dependencies installed successfully"
}

# Create .env file from template
setup_env_file() {
    print_header "Setting Up Configuration"

    if [ -f ".env" ]; then
        print_info ".env file already exists"
        read -p "Overwrite with .env.example? [y/N] " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_success "Keeping existing .env file"
            return 0
        fi
    fi

    if [ ! -f ".env.example" ]; then
        print_error ".env.example not found"
        exit 1
    fi

    print_info "Creating .env from .env.example..."
    cp .env.example .env

    print_success ".env file created"
    print_warning "Edit .env to customize paths and settings for your system"
}

# Create data directory structure
setup_data_directories() {
    print_header "Creating Data Directory Structure"

    # Get data directory from .env or use default
    if [ -f ".env" ]; then
        DATA_DIR=$(grep "^RITE_NOW_DATA_DIR=" .env | cut -d= -f2)
    fi

    if [ -z "$DATA_DIR" ]; then
        DATA_DIR="./data"
        print_info "Using default data directory: $DATA_DIR"
    else
        print_info "Using data directory: $DATA_DIR"
    fi

    # Create main data directory
    mkdir -p "$DATA_DIR"

    # Create subdirectories
    SUBDIRS=("studies" "models" "cache" "metrics" "logs")

    for subdir in "${SUBDIRS[@]}"; do
        mkdir -p "$DATA_DIR/$subdir"
        print_success "Created $DATA_DIR/$subdir/"
    done

    print_success "Data directory structure ready"
}

# Download models
download_models() {
    print_header "Downloading Pretrained Models"

    print_info "This will download ~850 MB of model weights"
    print_info "Downloads include:"
    print_info "  - RIFE interpolation model (~67 MB)"
    print_info "  - TotalSegmentator weights (~300 MB)"
    print_info "  - KiTS21 nnU-Net model (~485 MB)"
    echo ""

    read -p "Download all models now? [Y/n] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        python scripts/download_models.py --all

        if [ $? -ne 0 ]; then
            print_error "Model download failed"
            print_info "You can retry later with: python scripts/download_models.py --all"
            return 1
        fi

        print_success "Models downloaded successfully"
    else
        print_warning "Skipping model download"
        print_info "Run later with: python scripts/download_models.py --all"
    fi
}

# Verify installation
verify_installation() {
    print_header "Verifying Installation"

    python scripts/verify_installation.py

    VERIFY_RESULT=$?

    if [ $VERIFY_RESULT -eq 0 ]; then
        print_success "Installation verification passed"
        return 0
    else
        print_error "Installation verification failed"
        print_info "Review the errors above and fix any issues"
        return 1
    fi
}

# Print completion message
print_completion() {
    print_header "Setup Complete!"

    echo ""
    print_success "RITE-NOW environment is ready"
    echo ""
    echo "Next steps:"
    echo ""
    echo "  1. Activate the virtual environment:"
    echo "     ${BLUE}source .venv/bin/activate${NC}"
    echo ""
    echo "  2. Review and customize configuration:"
    echo "     ${BLUE}nano .env${NC}"
    echo ""
    echo "  3. Start RITE-NOW:"
    echo "     ${BLUE}bash scripts/start.sh${NC}"
    echo "     or: ${BLUE}python -m rite_now.main${NC}"
    echo ""
    echo "  4. Open browser to:"
    echo "     ${BLUE}http://127.0.0.1:8080${NC}"
    echo ""
    echo "For help:"
    echo "  - Documentation: README.md"
    echo "  - Verify setup: python scripts/verify_installation.py"
    echo "  - Download models: python scripts/download_models.py --all"
    echo ""
}

# Main setup flow
main() {
    print_header "RITE-NOW Environment Setup"
    print_info "This script will set up your RITE-NOW development environment"
    echo ""

    # Change to script directory
    cd "$(dirname "$0")/.."

    # Run setup steps
    check_python_version
    check_gpu
    setup_virtualenv
    install_requirements
    setup_env_file
    setup_data_directories
    download_models
    verify_installation

    VERIFY_RESULT=$?

    # Print completion message
    print_completion

    if [ $VERIFY_RESULT -ne 0 ]; then
        print_warning "Setup completed with warnings"
        print_info "Address verification issues before running RITE-NOW"
        exit 1
    fi

    exit 0
}

# Run main function
main
