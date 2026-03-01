"""
RITE-NOW Segmentation Engine

Automated kidney segmentation using published pretrained models.
Supports TotalSegmentator v2 and KiTS21 nnU-Net backends.
"""

import time
from pathlib import Path
from typing import Dict, Tuple, Optional, Callable

import numpy as np
import torch

from rite_now.core.config import config as app_config
from rite_now.core.logging import get_logger
from rite_now.core.exceptions import SegmentationError
from rite_now.db.models import SegmentationResult
from rite_now.utils.gpu_manager import GPUManager

logger = get_logger(__name__)


class SegmentationEngine:
    """
    Automated kidney segmentation using published pretrained models.

    Supported backends:
      1. TotalSegmentator v2 — default; segments 104 structures including
         bilateral kidneys, renal arteries/veins, aorta, IVC.
         Installed via pip; weights auto-downloaded on first use.

      2. KiTS21 nnU-Net — optional refinement; specifically trained for
         kidney + tumor + cyst segmentation.
         Requires manual weight download via scripts/download_models.py.

    Both models perform best on isotropic or near-isotropic volumes,
    so interpolation should precede segmentation in the pipeline.
    """

    MODELS = {
        'totalsegmentator': {
            'labels': {
                1: 'kidney_left',
                2: 'kidney_right',
                3: 'renal_artery_left',
                4: 'renal_artery_right',
                5: 'renal_vein_left',
                6: 'renal_vein_right',
                7: 'aorta',
                8: 'inferior_vena_cava'
            },
            'description': 'TotalSegmentator v2 — 104 anatomic structures'
        },
        'kits21': {
            'labels': {
                1: 'kidney',
                2: 'tumor',
                3: 'cyst'
            },
            'description': 'KiTS21 nnU-Net — kidney/tumor/cyst specific'
        }
    }

    def __init__(self, model_dir: Path, device: Optional[str] = None):
        """
        Initialize segmentation engine.

        Args:
            model_dir: Directory containing model weights
            device: GPU device string (e.g., 'cuda:0'). If None, uses config.
        """
        self.config = app_config
        self.model_dir = Path(model_dir)

        if device is None:
            gpu_manager = GPUManager()
            self.device = str(gpu_manager.get_device())
        else:
            self.device = device

        self._loaded_models = {}
        logger.info(f"SegmentationEngine initialized with device: {self.device}")

    async def segment(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        model_name: str = 'totalsegmentator',
        progress_callback: Optional[Callable] = None
    ) -> SegmentationResult:
        """
        Run segmentation on input volume.

        Args:
            volume: 3D numpy array (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            model_name: 'totalsegmentator' or 'kits21'
            progress_callback: Optional async callable for progress updates

        Returns:
            SegmentationResult with mask, labels, and confidence scores

        Raises:
            SegmentationError: If model is unknown or inference fails
        """
        start_time = time.time()

        if model_name not in self.MODELS:
            raise SegmentationError(
                f"Unknown model: {model_name}. "
                f"Available models: {list(self.MODELS.keys())}"
            )

        logger.info(
            f"Starting segmentation with {model_name} on volume shape {volume.shape}"
        )

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=10,
                message=f'Loading {model_name}...'
            )

        # Route to appropriate backend
        if model_name == 'totalsegmentator':
            mask, confidence = await self._run_totalsegmentator(
                volume, spacing, progress_callback
            )
        elif model_name == 'kits21':
            mask, confidence = await self._run_kits21(
                volume, spacing, progress_callback
            )
        else:
            raise SegmentationError(f"Model {model_name} not implemented")

        # Extract only kidney-relevant labels
        kidney_mask = self._extract_kidney_labels(mask, model_name)

        duration = time.time() - start_time
        logger.info(
            f"Segmentation complete in {duration:.2f}s. "
            f"Found {len(confidence)} labels."
        )

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=100,
                message='Segmentation complete'
            )

        return SegmentationResult(
            mask=kidney_mask,
            labels=self.MODELS[model_name]['labels'],
            confidence=confidence,
            model_name=model_name,
            processing_time=duration
        )

    async def _run_totalsegmentator(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        progress_callback: Optional[Callable]
    ) -> Tuple[np.ndarray, Dict[int, float]]:
        """
        Execute TotalSegmentator inference.

        Args:
            volume: Input volume (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            progress_callback: Progress callback function

        Returns:
            Tuple of (segmentation_mask, confidence_dict)

        Raises:
            SegmentationError: If TotalSegmentator is not installed or fails
        """
        try:
            from totalsegmentator.python_api import totalsegmentator
            import nibabel as nib
            import tempfile
        except ImportError as e:
            raise SegmentationError(
                "TotalSegmentator not installed. "
                "Run: pip install TotalSegmentator"
            ) from e

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=30,
                message='Running TotalSegmentator inference...'
            )

        # TotalSegmentator expects nibabel Nifti1Image with proper affine
        # Affine: diagonal matrix with spacing values
        # SimpleITK/nibabel convention: (X, Y, Z) but numpy is (Z, Y, X)
        affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
        nifti_input = nib.Nifti1Image(volume.astype(np.float32), affine)

        # Run inference with TotalSegmentator
        fast_mode = self.config.SEG_FAST_MODE

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                logger.info(
                    f"TotalSegmentator inference: fast_mode={fast_mode}, "
                    f"device={self.device}"
                )

                # TotalSegmentator expects 'gpu', 'gpu:X', or 'cpu'
                if 'cuda' in self.device:
                    ts_device = self.device.replace('cuda', 'gpu')
                else:
                    ts_device = 'cpu'

                output = totalsegmentator(
                    nifti_input,
                    output=tmpdir,
                    task='total',
                    fast=fast_mode,
                    device=ts_device,
                    quiet=True
                )

                mask = np.asarray(output.dataobj).astype(np.int16)

            except Exception as e:
                logger.error(f"TotalSegmentator inference failed: {e}")
                raise SegmentationError(
                    f"TotalSegmentator inference failed: {e}"
                ) from e

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=80,
                message='Computing confidence scores...'
            )

        # Compute per-label confidence scores
        # Simplified heuristic: based on voxel count relative to expected volumes
        confidence = {}
        for label_id in self.MODELS['totalsegmentator']['labels']:
            voxel_count = np.sum(mask == label_id)
            # Heuristic: kidney ~150-200 mL = ~150,000-200,000 voxels at 1mm³
            # Scale confidence by fraction of typical volume
            expected_voxels = {
                1: 150000,  # kidney_left
                2: 150000,  # kidney_right
                3: 5000,    # renal_artery_left
                4: 5000,    # renal_artery_right
                5: 8000,    # renal_vein_left
                6: 8000,    # renal_vein_right
                7: 50000,   # aorta
                8: 40000,   # IVC
            }

            expected = expected_voxels.get(label_id, 10000)
            confidence[label_id] = min(1.0, float(voxel_count) / expected)

            if voxel_count > 0:
                logger.debug(
                    f"Label {label_id} "
                    f"({self.MODELS['totalsegmentator']['labels'][label_id]}): "
                    f"{voxel_count} voxels, confidence={confidence[label_id]:.3f}"
                )

        return mask, confidence

    async def _run_kits21(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        progress_callback: Optional[Callable]
    ) -> Tuple[np.ndarray, Dict[int, float]]:
        """
        Execute KiTS21 nnU-Net inference.

        Supports both nnU-Net V1 (model_final_checkpoint.model files) and
        V2 (checkpoint_final.pth files) model formats. Auto-detects the
        format based on directory structure.

        Args:
            volume: Input volume (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            progress_callback: Progress callback function

        Returns:
            Tuple of (segmentation_mask, confidence_dict)

        Raises:
            SegmentationError: If nnU-Net is not installed or model not found
        """
        # Check for model weights
        kits21_base = self.model_dir / 'kits21'
        if not kits21_base.exists():
            raise SegmentationError(
                f"KiTS21 model not found at {kits21_base}. "
                f"Run: python scripts/download_models.py --kits21"
            )

        # Auto-detect model format: V1 or V2
        # V1 structure: kits21/3d_fullres/Task135_KiTS2021/<trainer>/fold_X/model_final_checkpoint.model
        # V2 structure: kits21/dataset.json + plans.json + fold_X/checkpoint_final.pth
        v1_model_dir = self._find_v1_model_dir(kits21_base)

        if v1_model_dir is not None:
            mask = await self._run_kits21_v1(
                volume, spacing, v1_model_dir, progress_callback
            )
        else:
            mask = await self._run_kits21_v2(
                volume, spacing, kits21_base, progress_callback
            )

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=80,
                message='Computing confidence scores...'
            )

        # Compute confidence scores
        confidence = {}
        for label_id in self.MODELS['kits21']['labels']:
            voxel_count = np.sum(mask == label_id)
            expected_voxels = {
                1: 300000,  # kidney (both combined)
                2: 20000,   # tumor
                3: 5000,    # cyst
            }

            expected = expected_voxels.get(label_id, 10000)
            confidence[label_id] = min(1.0, float(voxel_count) / expected)

            if voxel_count > 0:
                logger.debug(
                    f"Label {label_id} "
                    f"({self.MODELS['kits21']['labels'][label_id]}): "
                    f"{voxel_count} voxels, confidence={confidence[label_id]:.3f}"
                )

        return mask, confidence

    def _find_v1_model_dir(self, base_dir: Path) -> Optional[Path]:
        """
        Search for nnU-Net V1 model directory within the base directory.

        Looks for the standard V1 directory structure with plans.pkl and
        model_final_checkpoint.model files.

        Args:
            base_dir: Base directory to search (e.g., models/kits21)

        Returns:
            Path to the trainer directory if V1 format found, None otherwise
        """
        # Check common V1 paths: 3d_fullres or 3d_cascade_fullres
        for config_name in ['3d_fullres', '3d_cascade_fullres', '3d_lowres']:
            config_dir = base_dir / config_name
            if not config_dir.exists():
                continue

            # Look for Task135_KiTS2021 or similar task dirs
            for task_dir in sorted(config_dir.iterdir()):
                if not task_dir.is_dir():
                    continue

                # Look for trainer directories (e.g., nnUNetTrainerV2__nnUNetPlansv2.1)
                for trainer_dir in sorted(task_dir.iterdir()):
                    if not trainer_dir.is_dir():
                        continue

                    plans_pkl = trainer_dir / 'plans.pkl'
                    fold0_model = trainer_dir / 'fold_0' / 'model_final_checkpoint.model'

                    if plans_pkl.exists() and fold0_model.exists():
                        logger.info(
                            f"Found nnU-Net V1 model at {trainer_dir}"
                        )
                        return trainer_dir

        return None

    async def _run_kits21_v1(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        model_dir: Path,
        progress_callback: Optional[Callable]
    ) -> np.ndarray:
        """
        Run KiTS21 inference using nnU-Net V1 format models.

        Uses nnunet V1's predict_from_folder with temporary NIfTI I/O.
        Patches torch.load for PyTorch 2.6+ compatibility.

        Args:
            volume: Input volume (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            model_dir: Path to nnU-Net V1 trainer directory
            progress_callback: Progress callback function

        Returns:
            Segmentation mask as int16 array

        Raises:
            SegmentationError: If nnunet V1 is not installed or inference fails
        """
        try:
            from nnunet.inference.predict import predict_from_folder
            from nnunet.training.model_restore import load_model_and_checkpoint_files
        except ImportError as e:
            raise SegmentationError(
                "nnunet V1 not installed (required for V1-format KiTS21 models). "
                "Run: pip install nnunet"
            ) from e

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=30,
                message='Loading KiTS21 nnU-Net V1 model...'
            )

        import tempfile
        import nibabel as nib

        # Patch torch.load for PyTorch 2.6+ (weights_only default changed)
        _original_load = torch.load

        def _patched_load(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return _original_load(*args, **kwargs)

        torch.load = _patched_load

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                input_dir = Path(tmpdir) / 'input'
                output_dir = Path(tmpdir) / 'output'
                input_dir.mkdir()
                output_dir.mkdir()

                # Save volume as NIfTI (nnU-Net V1 expects _0000 suffix for modality 0)
                # numpy (Z, Y, X) → NIfTI affine uses (X, Y, Z) spacing
                affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
                nifti_img = nib.Nifti1Image(volume.astype(np.float32), affine)
                nib.save(nifti_img, str(input_dir / 'case_0000.nii.gz'))

                if progress_callback:
                    await progress_callback(
                        stage='segment',
                        percent=50,
                        message='Running KiTS21 V1 inference...'
                    )

                # Determine available folds
                available_folds = []
                for fold_dir in sorted(model_dir.iterdir()):
                    if fold_dir.is_dir() and fold_dir.name.startswith('fold_'):
                        fold_num = int(fold_dir.name.split('_')[1])
                        if (fold_dir / 'model_final_checkpoint.model').exists():
                            available_folds.append(fold_num)

                if not available_folds:
                    raise SegmentationError(
                        f"No model checkpoints found in {model_dir}"
                    )

                logger.info(
                    f"Running nnU-Net V1 prediction with folds: {available_folds}"
                )

                # Run prediction
                predict_from_folder(
                    model=str(model_dir),
                    input_folder=str(input_dir),
                    output_folder=str(output_dir),
                    folds=available_folds,
                    save_npz=False,
                    num_threads_preprocessing=1,
                    num_threads_nifti_save=1,
                    lowres_segmentations=None,
                    part_id=0,
                    num_parts=1,
                    tta=True,
                    mixed_precision=True,
                    overwrite_existing=True,
                    mode='normal',
                    overwrite_all_in_gpu=None,
                    step_size=0.5,
                    checkpoint_name='model_final_checkpoint',
                )

                # Load prediction result
                output_file = output_dir / 'case.nii.gz'
                if not output_file.exists():
                    # Try alternative naming patterns
                    nii_files = list(output_dir.glob('*.nii.gz'))
                    if nii_files:
                        output_file = nii_files[0]
                    else:
                        raise SegmentationError(
                            f"No prediction output found in {output_dir}"
                        )

                pred_nifti = nib.load(str(output_file))
                mask = np.asarray(pred_nifti.dataobj).astype(np.int16)

                logger.info(
                    f"KiTS21 V1 prediction complete: "
                    f"mask shape={mask.shape}, unique labels={np.unique(mask)}"
                )

                return mask

        except SegmentationError:
            raise
        except Exception as e:
            logger.error(f"KiTS21 V1 inference failed: {e}")
            raise SegmentationError(f"KiTS21 V1 inference failed: {e}") from e
        finally:
            torch.load = _original_load

    async def _run_kits21_v2(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        kits21_dir: Path,
        progress_callback: Optional[Callable]
    ) -> np.ndarray:
        """
        Run KiTS21 inference using nnU-Net V2 format models.

        Args:
            volume: Input volume (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            kits21_dir: Path to nnU-Net V2 model directory
            progress_callback: Progress callback function

        Returns:
            Segmentation mask as int16 array

        Raises:
            SegmentationError: If nnunetv2 is not installed or inference fails
        """
        try:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        except ImportError as e:
            raise SegmentationError(
                "nnU-Net v2 not installed. "
                "Run: pip install nnunetv2"
            ) from e

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=30,
                message='Loading KiTS21 nnU-Net V2 model...'
            )

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device='cuda' in str(self.device),
            device=torch.device(self.device),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False
        )

        try:
            predictor.initialize_from_trained_model_folder(
                str(kits21_dir),
                use_folds=(0,),
                checkpoint_name='checkpoint_final.pth',
            )
        except Exception as e:
            raise SegmentationError(
                f"Failed to load KiTS21 V2 model from {kits21_dir}: {e}"
            ) from e

        if progress_callback:
            await progress_callback(
                stage='segment',
                percent=50,
                message='Running KiTS21 V2 inference...'
            )

        properties = {
            'spacing': spacing,
            'shape': volume.shape
        }

        try:
            predictions = predictor.predict_single_npy_array(
                volume,
                properties,
                None,
                1
            )
            return predictions.astype(np.int16)

        except Exception as e:
            logger.error(f"KiTS21 V2 inference failed: {e}")
            raise SegmentationError(f"KiTS21 V2 inference failed: {e}") from e

    def _extract_kidney_labels(
        self,
        mask: np.ndarray,
        model_name: str
    ) -> np.ndarray:
        """
        Re-map full segmentation to kidney-relevant labels only.

        For TotalSegmentator: extracts kidney L/R, renal arteries/veins,
        aorta, IVC.
        For KiTS21: already kidney-specific, passes through.

        Args:
            mask: Full segmentation mask with all labels
            model_name: Name of the model used

        Returns:
            Filtered mask with only kidney-relevant labels
        """
        relevant_labels = set(self.MODELS[model_name]['labels'].keys())
        kidney_mask = np.zeros_like(mask)

        for label_id in relevant_labels:
            kidney_mask[mask == label_id] = label_id

        num_nonzero = np.count_nonzero(kidney_mask)
        logger.info(
            f"Extracted {num_nonzero} voxels across {len(relevant_labels)} "
            f"kidney-relevant labels"
        )

        return kidney_mask
