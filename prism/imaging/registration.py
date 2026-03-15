"""
PRISM Registration Engine

Multi-phase CT image registration using SimpleITK.
Aligns contrast-enhanced phases to noncontrast baseline.
"""

import gc
from typing import Tuple, Optional, Callable, Dict, Any

import numpy as np
import SimpleITK as sitk

from prism.core.config import config as app_config
from prism.core.logging import get_logger
from prism.core.exceptions import RegistrationError

logger = get_logger(__name__)


class RegistrationEngine:
    """
    Multi-phase CT image registration.

    Aligns contrast-enhanced phases (arterial, venous) to the noncontrast
    baseline using a three-step approach:
      1. Rigid initialization (translation + rotation, 6 DOF)
      2. Affine refinement (adds scaling + shear, 12 DOF)
      3. B-Spline deformable correction (local tissue deformation)

    Uses Mattes Mutual Information as the similarity metric, which is
    robust to intensity differences between contrast phases.

    All registration parameters are loaded from .env configuration.
    """

    # Limit ITK threads to prevent per-thread memory explosion on
    # high-core-count systems (e.g. 76-core H100 servers)
    _MAX_THREADS = 16

    def __init__(self):
        """Initialize registration engine with parameters from configuration."""
        # Limit ITK threads to prevent per-thread memory explosion on
        # high-core-count systems (76 threads × ~12 GB per thread = 900+ GB)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(self._MAX_THREADS)
        logger.info(f"ITK global thread limit set to {self._MAX_THREADS}")

        # Rigid registration parameters
        self.rigid_params = {
            'iterations': app_config.REG_RIGID_ITERATIONS,
            'learning_rate': app_config.REG_RIGID_LEARNING_RATE,
            'convergence_window': 10,
            'shrink_factors': [4, 2, 1],
            'smoothing_sigmas': [2, 1, 0]
        }

        # Affine registration parameters
        self.affine_params = {
            'iterations': app_config.REG_AFFINE_ITERATIONS,
            'learning_rate': 0.5,
            'shrink_factors': [2, 1],
            'smoothing_sigmas': [1, 0]
        }

        # B-spline deformable registration parameters
        self.bspline_params = {
            'grid_spacing_mm': app_config.REG_BSPLINE_GRID_SPACING_MM,
            'iterations': app_config.REG_BSPLINE_ITERATIONS,
            'shrink_factors': [4, 2, 1],
            'smoothing_sigmas': [2, 1, 0]
        }

        # Common parameters
        self.sampling_percentage = app_config.REG_SAMPLING_PERCENTAGE
        self.histogram_bins = app_config.REG_HISTOGRAM_BINS

        logger.info(
            f"RegistrationEngine initialized: "
            f"method={app_config.REG_METHOD}, "
            f"rigid_iterations={self.rigid_params['iterations']}, "
            f"bspline_grid_spacing={self.bspline_params['grid_spacing_mm']}mm"
        )

    async def register_to_baseline(
        self,
        noncontrast: np.ndarray,
        contrast_phase: np.ndarray,
        spacing: Tuple[float, float, float],
        method: Optional[str] = None,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Register contrast phase to noncontrast baseline.

        Args:
            noncontrast: Fixed image (Z, Y, X) in HU
            contrast_phase: Moving image (Z, Y, X) in HU
            spacing: Voxel spacing (Z, Y, X) in mm
            method: 'rigid', 'affine', or 'deformable'. If None, uses config.
            progress_callback: Optional async callable for progress updates

        Returns:
            Tuple of (registered_volume, metrics_dict)

        Raises:
            RegistrationError: If registration fails or inputs are invalid
        """
        if method is None:
            method = app_config.REG_METHOD

        if method not in ('rigid', 'affine', 'deformable'):
            raise RegistrationError(
                f"Invalid registration method: {method}. "
                f"Must be 'rigid', 'affine', or 'deformable'."
            )

        if noncontrast.shape != contrast_phase.shape:
            raise RegistrationError(
                f"Volume shape mismatch: noncontrast {noncontrast.shape} "
                f"vs contrast {contrast_phase.shape}"
            )

        logger.info(
            f"Starting {method} registration on volumes of shape {noncontrast.shape}"
        )

        if progress_callback:
            await progress_callback(
                stage='register',
                percent=10,
                message='Preparing registration...'
            )

        # Convert numpy arrays to SimpleITK images
        fixed = self._numpy_to_sitk(noncontrast, spacing)
        moving = self._numpy_to_sitk(contrast_phase, spacing)

        metrics = {'method': method}

        # Step 1: Rigid registration
        logger.info("Starting rigid registration...")
        rigid_transform = self._rigid_registration(fixed, moving)

        moving_rigid = sitk.Resample(
            moving, fixed, rigid_transform,
            sitk.sitkLinear, 0.0, moving.GetPixelID()
        )

        if progress_callback:
            await progress_callback(
                stage='register',
                percent=40,
                message='Rigid alignment complete'
            )

        if method == 'rigid':
            result = sitk.GetArrayFromImage(moving_rigid)
            logger.info("Rigid registration complete")
            return result, metrics

        # Step 2: Affine registration
        logger.info("Starting affine registration...")
        affine_transform = self._affine_registration(fixed, moving_rigid)

        # Free rigid-resampled image (no longer needed)
        del moving_rigid
        gc.collect()

        # Composite rigid + affine
        composite_affine = sitk.CompositeTransform(3)
        composite_affine.AddTransform(rigid_transform)
        composite_affine.AddTransform(affine_transform)

        moving_affine = sitk.Resample(
            moving, fixed, composite_affine,
            sitk.sitkLinear, 0.0, moving.GetPixelID()
        )

        if progress_callback:
            await progress_callback(
                stage='register',
                percent=60,
                message='Affine refinement complete'
            )

        if method == 'affine':
            result = sitk.GetArrayFromImage(moving_affine)
            logger.info("Affine registration complete")
            return result, metrics

        # Step 3: B-Spline deformable registration
        logger.info("Starting B-spline deformable registration...")

        # Free the original moving image before B-spline to reduce peak memory.
        # We keep `moving` reference for final resample — use composite transform.
        # Actually, we need `moving` for the final resample, so keep it.
        # But delete composite_affine after extracting moving_affine.
        del composite_affine
        gc.collect()

        bspline_transform = self._bspline_registration(fixed, moving_affine)

        # Free affine-resampled image
        del moving_affine
        gc.collect()

        if progress_callback:
            await progress_callback(
                stage='register',
                percent=90,
                message='Deformable registration complete'
            )

        # Composite rigid + affine + bspline
        composite_final = sitk.CompositeTransform(3)
        composite_final.AddTransform(rigid_transform)
        composite_final.AddTransform(affine_transform)
        composite_final.AddTransform(bspline_transform)

        registered = sitk.Resample(
            moving, fixed, composite_final,
            sitk.sitkBSpline, 0.0, moving.GetPixelID()
        )

        result = sitk.GetArrayFromImage(registered)

        # Store the composite transform and fixed-image reference so callers
        # can apply the same registration to volumes at a different resolution
        # (coarse-register / fine-apply pattern).  Callers that do not need
        # the transform can simply ignore these keys or pop them.
        metrics['_transform'] = composite_final
        metrics['_fixed_image'] = fixed

        # Free the resampled result and the original moving image; the
        # composite transform and fixed image are retained in metrics above.
        del registered, moving
        gc.collect()

        if progress_callback:
            await progress_callback(
                stage='register',
                percent=100,
                message='Registration complete'
            )

        logger.info("Deformable registration complete")
        return result, metrics

    def _numpy_to_sitk(
        self,
        array: np.ndarray,
        spacing: Tuple[float, float, float]
    ) -> sitk.Image:
        """
        Convert numpy array to SimpleITK image with correct spacing.

        SimpleITK uses (X, Y, Z) spacing convention, while numpy uses (Z, Y, X).
        This method handles the conversion.

        Args:
            array: Numpy array (Z, Y, X)
            spacing: Voxel spacing (Z, Y, X) in mm

        Returns:
            SimpleITK Image with proper spacing
        """
        # Convert to float32 for registration
        img = sitk.GetImageFromArray(array.astype(np.float32))

        # SimpleITK spacing is (X, Y, Z), so reverse our (Z, Y, X) spacing
        img.SetSpacing(spacing[::-1])

        return img

    def _rigid_registration(
        self,
        fixed: sitk.Image,
        moving: sitk.Image
    ) -> sitk.Transform:
        """
        Perform rigid registration (6 DOF: 3 translation + 3 rotation).

        Uses Euler3DTransform with geometry-based initialization and
        RegularStepGradientDescent optimizer.

        Args:
            fixed: Fixed SimpleITK image
            moving: Moving SimpleITK image

        Returns:
            Rigid transformation

        Raises:
            RegistrationError: If registration fails
        """
        try:
            registration = sitk.ImageRegistrationMethod()

            # Metric: Mattes Mutual Information
            registration.SetMetricAsMattesMutualInformation(
                numberOfHistogramBins=self.histogram_bins
            )
            registration.SetMetricSamplingStrategy(registration.RANDOM)
            registration.SetMetricSamplingPercentage(self.sampling_percentage)

            # Initialize transform based on geometry
            initial_transform = sitk.CenteredTransformInitializer(
                fixed, moving,
                sitk.Euler3DTransform(),
                sitk.CenteredTransformInitializerFilter.GEOMETRY
            )
            registration.SetInitialTransform(initial_transform)

            # Optimizer: Regular Step Gradient Descent
            registration.SetOptimizerAsRegularStepGradientDescent(
                learningRate=self.rigid_params['learning_rate'],
                minStep=0.001,
                numberOfIterations=self.rigid_params['iterations'],
                gradientMagnitudeTolerance=1e-4
            )
            registration.SetOptimizerScalesFromPhysicalShift()

            # Multi-resolution pyramid
            registration.SetShrinkFactorsPerLevel(
                self.rigid_params['shrink_factors']
            )
            registration.SetSmoothingSigmasPerLevel(
                self.rigid_params['smoothing_sigmas']
            )
            registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

            # Interpolator
            registration.SetInterpolator(sitk.sitkLinear)

            # Execute registration
            final_transform = registration.Execute(fixed, moving)

            logger.debug(
                f"Rigid registration: optimizer stop={registration.GetOptimizerStopConditionDescription()}, "
                f"iterations={registration.GetOptimizerIteration()}"
            )

            return final_transform

        except Exception as e:
            logger.error(f"Rigid registration failed: {e}")
            raise RegistrationError(f"Rigid registration failed: {e}") from e

    def _affine_registration(
        self,
        fixed: sitk.Image,
        moving: sitk.Image
    ) -> sitk.Transform:
        """
        Perform affine registration (12 DOF: rigid + scaling + shear).

        Args:
            fixed: Fixed SimpleITK image
            moving: Moving SimpleITK image (typically already rigidly aligned)

        Returns:
            Affine transformation

        Raises:
            RegistrationError: If registration fails
        """
        try:
            registration = sitk.ImageRegistrationMethod()

            # Metric: Mattes Mutual Information
            registration.SetMetricAsMattesMutualInformation(
                numberOfHistogramBins=self.histogram_bins
            )
            registration.SetMetricSamplingStrategy(registration.RANDOM)
            registration.SetMetricSamplingPercentage(self.sampling_percentage)

            # Initialize affine transform
            initial_transform = sitk.CenteredTransformInitializer(
                fixed, moving,
                sitk.AffineTransform(3),
                sitk.CenteredTransformInitializerFilter.GEOMETRY
            )
            registration.SetInitialTransform(initial_transform)

            # Optimizer: Regular Step Gradient Descent with lower learning rate
            registration.SetOptimizerAsRegularStepGradientDescent(
                learningRate=self.affine_params['learning_rate'],
                minStep=0.001,
                numberOfIterations=self.affine_params['iterations'],
                gradientMagnitudeTolerance=1e-4
            )
            registration.SetOptimizerScalesFromPhysicalShift()

            # Multi-resolution pyramid (coarser than rigid)
            registration.SetShrinkFactorsPerLevel(
                self.affine_params['shrink_factors']
            )
            registration.SetSmoothingSigmasPerLevel(
                self.affine_params['smoothing_sigmas']
            )
            registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

            # Interpolator
            registration.SetInterpolator(sitk.sitkLinear)

            # Execute registration
            final_transform = registration.Execute(fixed, moving)

            logger.debug(
                f"Affine registration: optimizer stop={registration.GetOptimizerStopConditionDescription()}, "
                f"iterations={registration.GetOptimizerIteration()}"
            )

            return final_transform

        except Exception as e:
            logger.error(f"Affine registration failed: {e}")
            raise RegistrationError(f"Affine registration failed: {e}") from e

    def _bspline_registration(
        self,
        fixed: sitk.Image,
        moving: sitk.Image
    ) -> sitk.Transform:
        """
        Perform B-spline deformable registration.

        Uses BSplineTransform with MattesMutualInformation metric
        and LBFGSB optimizer for local deformation correction.

        Args:
            fixed: Fixed SimpleITK image
            moving: Moving SimpleITK image (typically already affinely aligned)

        Returns:
            B-spline transformation

        Raises:
            RegistrationError: If registration fails
        """
        try:
            registration = sitk.ImageRegistrationMethod()

            # Initialize B-spline transform grid
            grid_spacing_mm = self.bspline_params['grid_spacing_mm']
            mesh_size = [
                int(fixed.GetSize()[i] * fixed.GetSpacing()[i] / grid_spacing_mm)
                for i in range(3)
            ]
            # Ensure mesh size is at least 3 in each dimension
            mesh_size = [max(3, s) for s in mesh_size]

            num_params = 3  # 3D
            for m in mesh_size:
                num_params *= (m + 3)  # B-spline order 3 adds 3
            logger.info(
                f"B-spline mesh_size={mesh_size}, "
                f"grid_spacing={grid_spacing_mm}mm, "
                f"~{num_params} control point parameters"
            )

            initial_transform = sitk.BSplineTransformInitializer(
                fixed,
                mesh_size,
                order=3
            )
            registration.SetInitialTransform(initial_transform, inPlace=True)

            # Metric: Mattes Mutual Information (robust across contrast phases,
            # much faster than ANTSNeighborhoodCorrelation for large volumes)
            registration.SetMetricAsMattesMutualInformation(
                numberOfHistogramBins=self.histogram_bins
            )
            registration.SetMetricSamplingStrategy(registration.RANDOM)
            registration.SetMetricSamplingPercentage(0.15)

            # Optimizer: LBFGSB (quasi-Newton method, good for B-spline)
            registration.SetOptimizerAsLBFGSB(
                gradientConvergenceTolerance=1e-5,
                numberOfIterations=self.bspline_params['iterations'],
                maximumNumberOfCorrections=5,
                maximumNumberOfFunctionEvaluations=100,
                costFunctionConvergenceFactor=1e7
            )

            # Single-level pyramid at 4x downsampled. With 25mm B-spline grid,
            # control points define deformations at ~12.5mm+ wavelength.
            # 4x downsampled voxels (~3mm) are sufficient to optimize these.
            # Higher-resolution levels add massive compute cost (13-100x)
            # without meaningful quality gain for this grid spacing.
            registration.SetShrinkFactorsPerLevel([4])
            registration.SetSmoothingSigmasPerLevel([2])
            registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

            # B-spline interpolator for smoother resampling
            registration.SetInterpolator(sitk.sitkBSpline)

            # Execute registration
            final_transform = registration.Execute(fixed, moving)

            logger.debug(
                f"B-spline registration: optimizer stop={registration.GetOptimizerStopConditionDescription()}, "
                f"iterations={registration.GetOptimizerIteration()}"
            )

            return final_transform

        except Exception as e:
            logger.error(f"B-spline registration failed: {e}")
            raise RegistrationError(f"B-spline registration failed: {e}") from e

    @staticmethod
    def apply_transform(
        volume: np.ndarray,
        volume_spacing: Tuple[float, float, float],
        reference_shape: Tuple[int, int, int],
        reference_spacing: Tuple[float, float, float],
        transform: sitk.CompositeTransform,
    ) -> np.ndarray:
        """
        Apply a pre-computed transform to a volume at an arbitrary resolution.

        Enables the *coarse-register / fine-apply* pattern: compute the full
        rigid → affine → B-spline transform on downsampled volumes for speed,
        then call this method to resample the original full-resolution volume
        into registered space for visualization and downstream analysis.

        The ``_transform`` and ``_fixed_image`` keys stored in the metrics dict
        returned by :meth:`register_to_baseline` are the intended inputs.
        Because the B-spline control-point displacements are defined in
        physical (mm) space, the transform is resolution-independent and can be
        applied to volumes with spacing different from the one used during
        optimisation.

        Memory management: all intermediate SimpleITK objects are explicitly
        deleted and :func:`gc.collect` is called before returning.

        Args:
            volume: Moving volume to resample, shape (Z, Y, X), any HU dtype.
            volume_spacing: Voxel spacing of *volume* in mm, order (Z, Y, X).
            reference_shape: Target output shape (Z, Y, X).
            reference_spacing: Target voxel spacing in mm, order (Z, Y, X).
            transform: Pre-computed :class:`sitk.CompositeTransform` as
                returned in ``metrics['_transform']`` by
                :meth:`register_to_baseline`.

        Returns:
            Resampled numpy array with shape *reference_shape* (Z, Y, X)
            and dtype float32.

        Raises:
            RegistrationError: If resampling fails for any reason.
        """
        try:
            moving = sitk.GetImageFromArray(volume.astype(np.float32))
            # SimpleITK spacing convention is (X, Y, Z); invert (Z, Y, X) input
            moving.SetSpacing(tuple(float(s) for s in volume_spacing[::-1]))

            # Build a blank reference image that defines the output grid.
            # Size in SimpleITK is (X, Y, Z), i.e. reverse of numpy (Z, Y, X).
            reference = sitk.Image(
                [
                    int(reference_shape[2]),
                    int(reference_shape[1]),
                    int(reference_shape[0]),
                ],
                sitk.sitkFloat32,
            )
            reference.SetSpacing(
                tuple(float(s) for s in reference_spacing[::-1])
            )

            # Resample moving volume through the pre-computed composite
            # transform.  B-spline interpolation preserves sub-voxel continuity
            # across the resampled volume (same as the final resample in
            # register_to_baseline).
            resampled = sitk.Resample(
                moving,
                reference,
                transform,
                sitk.sitkBSpline,
                0.0,
                moving.GetPixelID(),
            )

            result = sitk.GetArrayFromImage(resampled)

            del resampled, moving, reference
            gc.collect()

            logger.debug(
                f"apply_transform: resampled volume to shape {result.shape} "
                f"at spacing {reference_spacing}"
            )
            return result

        except Exception as exc:
            logger.error(f"apply_transform failed: {exc}")
            raise RegistrationError(
                f"Failed to apply pre-computed transform: {exc}"
            ) from exc
