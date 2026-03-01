"""
RITE-NOW Smart Mask Editor

Interactive mask editor for extending kidney segmentation to include renal masses.
Uses multi-dimensional feature analysis and region growing.
"""

from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, sobel
from skimage.feature import graycomatrix, graycoprops

from rite_now.core.config import config
from rite_now.core.logging import get_logger
from rite_now.core.exceptions import MaskEditError
from rite_now.db.models import ROIFeatureVector
from rite_now.utils.gpu_manager import GPUManager

logger = get_logger(__name__)


class SmartMaskEditor:
    """
    Interactive mask editor for extending kidney segmentation to include
    renal masses.

    Designed for use on contrast-enhanced phases (arterial or venous)
    where tumor enhancement provides maximum feature contrast against
    normal parenchyma.

    Workflow:
      1. User draws ROI around a suspicious mass on a 2D slice.
      2. compute_roi_features() extracts a multi-dimensional feature vector.
      3. grow_region() expands the mask to neighboring voxels with similar features.
      4. The expanded mask is merged with the kidney segmentation mask.
      5. propagate_mask_to_phases() maps the mask to all phases via registration.

    Features analyzed:
      - Mean and standard deviation of HU density
      - 8-bin density histogram (normalized)
      - Enhancement delta (HU gain from noncontrast, if available)
      - Edge gradient magnitude (Sobel)
      - GLCM texture: energy, contrast, homogeneity, correlation
    """

    def __init__(self):
        """Initialize smart mask editor with configuration from .env."""
        self.similarity_threshold = config.MASK_SIMILARITY_THRESHOLD
        self.max_grow_iterations = config.MASK_MAX_GROW_ITERATIONS
        self.window_size = config.MASK_WINDOW_SIZE
        self.tumor_label = config.MASK_TUMOR_LABEL
        self.gpu_batch_size = config.MASK_GPU_BATCH_SIZE

        self.gpu_manager = GPUManager()
        self.device = self.gpu_manager.get_device()
        self._use_gpu = self.gpu_manager.is_cuda_available()

        logger.info(
            f"SmartMaskEditor initialized: "
            f"similarity_threshold={self.similarity_threshold}, "
            f"max_iterations={self.max_grow_iterations}, "
            f"window_size={self.window_size}, "
            f"gpu={'enabled' if self._use_gpu else 'disabled'}"
        )

    def compute_roi_features(
        self,
        volume: np.ndarray,
        roi_bounds: Tuple[slice, slice, slice],
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> ROIFeatureVector:
        """
        Extract multi-dimensional feature vector from a user-defined ROI.

        Args:
            volume: Contrast-enhanced phase volume (Z, Y, X) in HU
            roi_bounds: 3-tuple of slices defining the ROI bounding box
            noncontrast_volume: Optional noncontrast volume for enhancement delta

        Returns:
            ROIFeatureVector with all computed features

        Raises:
            MaskEditError: If ROI is invalid or empty
        """
        # Extract ROI data
        try:
            roi_data = volume[roi_bounds]
        except Exception as e:
            raise MaskEditError(f"Invalid ROI bounds: {e}") from e

        if roi_data.size == 0:
            raise MaskEditError("ROI is empty")

        logger.debug(f"Computing features for ROI shape {roi_data.shape}")

        # Basic HU statistics
        mean_hu = float(np.mean(roi_data))
        std_hu = float(np.std(roi_data))

        # Density histogram (8 bins covering typical HU range)
        histogram, _ = np.histogram(
            roi_data.flatten(),
            bins=8,
            range=(-200, 600),
            density=True
        )

        # Enhancement delta
        enhancement_delta = None
        if noncontrast_volume is not None:
            try:
                nc_roi = noncontrast_volume[roi_bounds]
                enhancement_delta = float(np.mean(roi_data) - np.mean(nc_roi))
                logger.debug(f"Enhancement delta: {enhancement_delta:.2f} HU")
            except Exception as e:
                logger.warning(f"Could not compute enhancement delta: {e}")

        # Edge gradient (mean Sobel magnitude at ROI boundary)
        edge_gradient = self._compute_edge_gradient(volume, roi_bounds)

        # GLCM texture features (computed on central slice of ROI)
        glcm_features = self._compute_glcm(roi_data)

        logger.info(
            f"ROI features: mean_hu={mean_hu:.1f}, std_hu={std_hu:.1f}, "
            f"edge_gradient={edge_gradient:.2f}, "
            f"enhancement_delta={enhancement_delta}"
        )

        return ROIFeatureVector(
            mean_hu=mean_hu,
            std_hu=std_hu,
            histogram=histogram,
            enhancement_delta=enhancement_delta,
            edge_gradient=edge_gradient,
            glcm_features=glcm_features
        )

    def grow_region(
        self,
        volume: np.ndarray,
        seed_mask: np.ndarray,
        reference_features: ROIFeatureVector,
        existing_kidney_mask: np.ndarray,
        similarity_threshold: Optional[float] = None,
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Expand seed mask to include all contiguous voxels with similar features.

        Algorithm:
          1. Initialize wavefront from boundary voxels of seed_mask.
          2. For each wavefront voxel, compute local feature similarity
             against the reference_features.
          3. If similarity >= threshold and voxel is not already in the kidney
             parenchyma mask, accept it and add its 6-connected neighbors.
          4. Continue until wavefront is empty or max iterations reached.

        Uses GPU-accelerated batch processing when CUDA is available,
        with automatic fallback to CPU on OOM or when FORCE_CPU is set.

        Args:
            volume: Contrast-enhanced volume (Z, Y, X) in HU
            seed_mask: Binary mask from user's initial ROI
            reference_features: Feature vector from compute_roi_features()
            existing_kidney_mask: Current segmentation mask (to avoid overwriting)
            similarity_threshold: Acceptance threshold (0.0-1.0). If None, uses config.
            noncontrast_volume: Optional for enhancement-based similarity

        Returns:
            Expanded binary mask (tumor region)

        Raises:
            MaskEditError: If inputs are invalid
        """
        if similarity_threshold is None:
            similarity_threshold = self.similarity_threshold

        if seed_mask.shape != volume.shape:
            raise MaskEditError(
                f"Seed mask shape {seed_mask.shape} does not match "
                f"volume shape {volume.shape}"
            )

        logger.info(
            f"Starting region growing with threshold={similarity_threshold:.3f}"
        )

        # Try GPU path if available
        if self._use_gpu:
            try:
                # Estimate memory: ~55 bytes per voxel for all tensors
                voxel_count = volume.size
                estimated_gb = (voxel_count * 55) / (1024 ** 3)
                self.gpu_manager.check_memory(estimated_gb)

                return self._grow_region_gpu(
                    volume, seed_mask, reference_features,
                    existing_kidney_mask, similarity_threshold,
                    noncontrast_volume
                )
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                logger.warning(
                    f"GPU region growing failed ({e}), falling back to CPU"
                )
                self.gpu_manager.clear_cache()

        return self._grow_region_cpu(
            volume, seed_mask, reference_features,
            existing_kidney_mask, similarity_threshold,
            noncontrast_volume
        )

    def _grow_region_cpu(
        self,
        volume: np.ndarray,
        seed_mask: np.ndarray,
        reference_features: ROIFeatureVector,
        existing_kidney_mask: np.ndarray,
        similarity_threshold: float,
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        CPU fallback: serial BFS region growing (original implementation).

        Args:
            volume: Contrast-enhanced volume (Z, Y, X) in HU
            seed_mask: Binary mask from user's initial ROI
            reference_features: Feature vector from compute_roi_features()
            existing_kidney_mask: Current segmentation mask
            similarity_threshold: Acceptance threshold (0.0-1.0)
            noncontrast_volume: Optional for enhancement-based similarity

        Returns:
            Expanded binary mask (tumor region)
        """
        result_mask = seed_mask.copy().astype(bool)
        visited = seed_mask.copy().astype(bool)

        # Get initial wavefront: boundary voxels of seed mask
        dilated = binary_dilation(seed_mask)
        wavefront_mask = dilated & ~seed_mask & ~visited
        wavefront = list(zip(*np.where(wavefront_mask)))

        iterations = 0
        accepted_count = 0
        rejected_count = 0

        while wavefront and iterations < self.max_grow_iterations:
            next_wavefront = []

            for voxel in wavefront:
                z, y, x = voxel

                if visited[z, y, x]:
                    continue
                visited[z, y, x] = True

                # Skip if already classified as normal kidney parenchyma
                if existing_kidney_mask[z, y, x] > 0:
                    rejected_count += 1
                    continue

                # Compute local feature similarity
                local_features = self._compute_local_features(
                    volume, z, y, x,
                    window_size=self.window_size,
                    noncontrast_volume=noncontrast_volume
                )
                similarity = self._feature_similarity(
                    reference_features,
                    local_features
                )

                if similarity >= similarity_threshold:
                    result_mask[z, y, x] = True
                    accepted_count += 1

                    # Add 6-connected neighbors to next wavefront
                    for dz, dy, dx in [
                        (-1, 0, 0), (1, 0, 0),
                        (0, -1, 0), (0, 1, 0),
                        (0, 0, -1), (0, 0, 1)
                    ]:
                        nz, ny, nx = z + dz, y + dy, x + dx
                        if (0 <= nz < volume.shape[0] and
                            0 <= ny < volume.shape[1] and
                            0 <= nx < volume.shape[2] and
                            not visited[nz, ny, nx]):
                            next_wavefront.append((nz, ny, nx))
                else:
                    rejected_count += 1

            wavefront = next_wavefront
            iterations += 1

            # Log progress every 500 iterations
            if iterations % 500 == 0:
                logger.debug(
                    f"Iteration {iterations}: accepted={accepted_count}, "
                    f"rejected={rejected_count}, wavefront={len(wavefront)}"
                )

        logger.info(
            f"Region growing complete (CPU): {accepted_count} voxels added "
            f"in {iterations} iterations (threshold: {similarity_threshold:.3f})"
        )

        return result_mask.astype(np.int16)

    def _precompute_feature_maps_gpu(
        self,
        volume: np.ndarray,
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Precompute all per-voxel feature maps on GPU using 3D convolutions.

        Replaces per-voxel windowed statistics with full-volume convolutions:
        - Mean HU via uniform 3D kernel
        - Std HU via E[X^2] - E[X]^2
        - 8-bin histogram via bucketize + grouped convolution
        - Enhancement delta via mean convolution on both volumes

        Args:
            volume: Contrast-enhanced volume (Z, Y, X) in HU
            noncontrast_volume: Optional noncontrast volume

        Returns:
            Dict of feature map tensors on GPU device
        """
        ws = self.window_size
        half = ws // 2
        pad = (half, half, half, half, half, half)

        vol_t = torch.from_numpy(volume.astype(np.float32)).to(self.device)
        # Shape for conv3d: (1, 1, D, H, W)
        vol_5d = vol_t.unsqueeze(0).unsqueeze(0)

        # Build uniform kernel (1, 1, ws, ws, ws)
        kernel = torch.ones(1, 1, ws, ws, ws, device=self.device,
                            dtype=torch.float32)

        # Count-normalization: convolve ones with zero-padding to get
        # valid element counts at boundaries, matching CPU boundary behavior
        ones_5d = torch.ones_like(vol_5d)
        count_map = F.conv3d(
            F.pad(ones_5d, pad, mode='constant', value=0.0),
            kernel
        )
        count_map = count_map.clamp(min=1.0)

        # Padded volume for convolution (replicate matches CPU clamp behavior)
        vol_padded = F.pad(vol_5d, pad, mode='constant', value=0.0)

        # Mean HU: sum / count
        sum_map = F.conv3d(vol_padded, kernel)
        mean_map = sum_map / count_map

        # Std HU: sqrt(E[X^2] - E[X]^2)
        vol_sq_padded = F.pad(vol_5d ** 2, pad, mode='constant', value=0.0)
        sum_sq_map = F.conv3d(vol_sq_padded, kernel)
        mean_sq_map = sum_sq_map / count_map
        variance_map = (mean_sq_map - mean_map ** 2).clamp(min=0.0)
        std_map = torch.sqrt(variance_map)

        # 8-bin histogram: bucketize into bins, one-hot, convolve each channel
        bin_edges = torch.linspace(-200, 600, 9, device=self.device)
        # Use inner edges for bucketize (7 boundaries for 8 bins)
        inner_edges = bin_edges[1:-1]
        bin_indices = torch.bucketize(vol_t, inner_edges)  # (D, H, W), values 0..7

        # Create one-hot: (8, D, H, W)
        D, H, W = vol_t.shape
        one_hot = torch.zeros(8, D, H, W, device=self.device, dtype=torch.float32)
        for b in range(8):
            one_hot[b] = (bin_indices == b).float()

        # Grouped conv3d: treat each bin as a channel
        # Input: (1, 8, D, H, W), kernel: (8, 1, ws, ws, ws), groups=8
        one_hot_5d = one_hot.unsqueeze(0)
        hist_kernel = torch.ones(8, 1, ws, ws, ws, device=self.device,
                                 dtype=torch.float32)
        one_hot_padded = F.pad(one_hot_5d, pad, mode='constant', value=0.0)
        hist_sum = F.conv3d(one_hot_padded, hist_kernel, groups=8)
        # Normalize to density: divide by count * bin_width
        bin_width = 100.0  # (600 - (-200)) / 8
        # count_map is (1,1,D,H,W), expand to (1,8,D,H,W)
        hist_map = hist_sum / (count_map * bin_width)

        features = {
            'mean_hu': mean_map.squeeze(0).squeeze(0),   # (D, H, W)
            'std_hu': std_map.squeeze(0).squeeze(0),      # (D, H, W)
            'histogram': hist_map.squeeze(0),              # (8, D, H, W)
        }

        # Enhancement delta
        if noncontrast_volume is not None:
            nc_t = torch.from_numpy(
                noncontrast_volume.astype(np.float32)
            ).to(self.device)
            nc_5d = nc_t.unsqueeze(0).unsqueeze(0)
            nc_padded = F.pad(nc_5d, pad, mode='constant', value=0.0)
            nc_sum_map = F.conv3d(nc_padded, kernel)
            nc_mean_map = nc_sum_map / count_map
            enh_map = mean_map.squeeze(0).squeeze(0) - nc_mean_map.squeeze(0).squeeze(0)
            features['enhancement_delta'] = enh_map
            del nc_t, nc_5d, nc_padded, nc_sum_map, nc_mean_map

        # Cleanup intermediate tensors
        del vol_t, vol_5d, ones_5d, count_map, vol_padded, sum_map
        del vol_sq_padded, sum_sq_map, mean_sq_map, variance_map
        del bin_indices, one_hot, one_hot_5d, one_hot_padded, hist_sum

        return features

    @torch.no_grad()
    def _grow_region_gpu(
        self,
        volume: np.ndarray,
        seed_mask: np.ndarray,
        reference_features: ROIFeatureVector,
        existing_kidney_mask: np.ndarray,
        similarity_threshold: float,
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        GPU-accelerated region growing using batched tensor operations.

        Processes the entire wavefront in parallel each iteration instead
        of one voxel at a time. Uses precomputed feature maps from 3D
        convolutions to avoid per-voxel windowed statistics.

        Args:
            volume: Contrast-enhanced volume (Z, Y, X) in HU
            seed_mask: Binary mask from user's initial ROI
            reference_features: Feature vector from compute_roi_features()
            existing_kidney_mask: Current segmentation mask
            similarity_threshold: Acceptance threshold (0.0-1.0)
            noncontrast_volume: Optional for enhancement-based similarity

        Returns:
            Expanded binary mask (tumor region)
        """
        with self.gpu_manager.track_memory("mask_region_growing"):
            # 1. Precompute feature maps for entire volume
            feature_maps = self._precompute_feature_maps_gpu(
                volume, noncontrast_volume
            )

            # 2. Prepare reference feature scalars/vectors
            ref_mean = torch.tensor(
                reference_features.mean_hu, device=self.device,
                dtype=torch.float32
            )
            ref_sigma = torch.tensor(
                max(reference_features.std_hu, 10.0), device=self.device,
                dtype=torch.float32
            )
            ref_hist = torch.from_numpy(
                reference_features.histogram.astype(np.float32)
            ).to(self.device)
            ref_hist_norm = torch.linalg.norm(ref_hist).clamp(min=1e-8)

            has_enhancement = (
                reference_features.enhancement_delta is not None
                and 'enhancement_delta' in feature_maps
            )
            if has_enhancement:
                ref_enh = torch.tensor(
                    reference_features.enhancement_delta, device=self.device,
                    dtype=torch.float32
                )

            # 3. Initialize masks on GPU
            D, H, W = volume.shape
            result_mask = torch.from_numpy(
                seed_mask.astype(bool)
            ).to(self.device)
            visited = result_mask.clone()
            kidney_mask = torch.from_numpy(
                existing_kidney_mask > 0
            ).to(self.device)

            # 4. Build 6-connectivity dilation kernel (1, 1, 3, 3, 3)
            dilation_kernel = torch.zeros(
                1, 1, 3, 3, 3, device=self.device, dtype=torch.float32
            )
            # Center cross pattern for 6-connectivity
            dilation_kernel[0, 0, 1, 1, 0] = 1.0  # -x
            dilation_kernel[0, 0, 1, 1, 2] = 1.0  # +x
            dilation_kernel[0, 0, 1, 0, 1] = 1.0  # -y
            dilation_kernel[0, 0, 1, 2, 1] = 1.0  # +y
            dilation_kernel[0, 0, 0, 1, 1] = 1.0  # -z
            dilation_kernel[0, 0, 2, 1, 1] = 1.0  # +z
            dilation_kernel[0, 0, 1, 1, 1] = 1.0  # center (keep existing)

            # 5. Iterative wavefront expansion
            iterations = 0
            accepted_total = 0

            mean_map = feature_maps['mean_hu']
            std_map = feature_maps['std_hu']
            hist_map = feature_maps['histogram']
            enh_map = feature_maps.get('enhancement_delta')

            while iterations < self.max_grow_iterations:
                # a. Dilate result_mask via conv3d
                mask_float = result_mask.float().unsqueeze(0).unsqueeze(0)
                dilated = F.conv3d(
                    F.pad(mask_float, (1, 1, 1, 1, 1, 1), mode='constant',
                          value=0.0),
                    dilation_kernel
                )
                dilated_bool = (dilated.squeeze(0).squeeze(0) > 0.5)

                # b. Wavefront: dilated & not visited & not kidney
                wavefront = dilated_bool & ~visited & ~kidney_mask

                # c. Mark visited
                visited |= wavefront

                # d. Check if wavefront is empty
                wavefront_count = wavefront.sum().item()
                if wavefront_count == 0:
                    break

                # e. Extract feature values at wavefront positions
                wf_mean = mean_map[wavefront]        # (N,)
                wf_hist = hist_map[:, wavefront]      # (8, N)

                # f. Compute similarity for all wavefront voxels in parallel
                # HU similarity: exp(-0.5 * ((mean - ref_mean) / sigma)^2)
                hu_diff = wf_mean - ref_mean
                hu_sim = torch.exp(-0.5 * (hu_diff / ref_sigma) ** 2)

                # Histogram cosine similarity
                wf_hist_norm = torch.linalg.norm(wf_hist, dim=0).clamp(min=1e-8)
                dot_product = (ref_hist.unsqueeze(1) * wf_hist).sum(dim=0)
                hist_sim = dot_product / (ref_hist_norm * wf_hist_norm)

                if has_enhancement:
                    wf_enh = enh_map[wavefront]
                    enh_diff = torch.abs(wf_enh - ref_enh)
                    enh_sim = torch.exp(-enh_diff / 50.0)
                    similarity = 0.35 * hu_sim + 0.35 * hist_sim + 0.30 * enh_sim
                else:
                    similarity = 0.5 * hu_sim + 0.5 * hist_sim

                # g. Threshold to get accepted mask
                accepted = similarity >= similarity_threshold

                # h. Write accepted voxels back into result_mask
                accepted_count = accepted.sum().item()
                if accepted_count > 0:
                    # Get wavefront coordinates, filter to accepted
                    wf_coords = torch.nonzero(wavefront, as_tuple=False)
                    accepted_coords = wf_coords[accepted]
                    result_mask[
                        accepted_coords[:, 0],
                        accepted_coords[:, 1],
                        accepted_coords[:, 2]
                    ] = True
                    accepted_total += accepted_count

                iterations += 1

                # i. Log progress every 500 iterations
                if iterations % 500 == 0:
                    logger.debug(
                        f"GPU iteration {iterations}: "
                        f"accepted_total={accepted_total}, "
                        f"wavefront={wavefront_count}"
                    )

            logger.info(
                f"Region growing complete (GPU): {accepted_total} voxels added "
                f"in {iterations} iterations "
                f"(threshold: {similarity_threshold:.3f})"
            )

            # 6. Transfer result to CPU
            result_np = result_mask.cpu().numpy().astype(np.int16)

            # 7. Cleanup GPU tensors
            del result_mask, visited, kidney_mask, dilation_kernel
            del mask_float, dilated, dilated_bool, wavefront
            del mean_map, std_map, hist_map, enh_map
            del feature_maps
            self.gpu_manager.clear_cache()

            return result_np

    def merge_with_kidney_mask(
        self,
        kidney_mask: np.ndarray,
        tumor_mask: np.ndarray,
        tumor_label: Optional[int] = None
    ) -> np.ndarray:
        """
        Merge tumor region into kidney segmentation mask with a distinct label.

        Args:
            kidney_mask: Existing kidney segmentation (label map)
            tumor_mask: Binary tumor mask from grow_region()
            tumor_label: Integer label for tumor voxels. If None, uses config.

        Returns:
            Updated mask with tumor regions labeled

        Raises:
            MaskEditError: If shapes don't match
        """
        if tumor_label is None:
            tumor_label = self.tumor_label

        if kidney_mask.shape != tumor_mask.shape:
            raise MaskEditError(
                f"Kidney mask shape {kidney_mask.shape} does not match "
                f"tumor mask shape {tumor_mask.shape}"
            )

        merged = kidney_mask.copy()
        merged[tumor_mask > 0] = tumor_label

        num_tumor_voxels = np.count_nonzero(tumor_mask)
        logger.info(
            f"Merged {num_tumor_voxels} tumor voxels with label {tumor_label}"
        )

        return merged

    def _compute_edge_gradient(
        self,
        volume: np.ndarray,
        roi_bounds: Tuple[slice, slice, slice]
    ) -> float:
        """
        Compute mean gradient magnitude at ROI boundary using Sobel.

        Args:
            volume: Full volume (Z, Y, X)
            roi_bounds: ROI bounding box

        Returns:
            Mean edge gradient magnitude
        """
        roi = volume[roi_bounds].astype(np.float64)

        if roi.ndim == 3:
            # Use central slice for 2D gradient computation
            mid_z = roi.shape[0] // 2
            slice_2d = roi[mid_z]
        else:
            slice_2d = roi

        # Compute Sobel gradients
        gx = sobel(slice_2d, axis=0)
        gy = sobel(slice_2d, axis=1)
        magnitude = np.sqrt(gx**2 + gy**2)

        # Mean gradient at boundary (high gradient regions)
        # Use 75th percentile threshold to focus on edges
        threshold = np.percentile(magnitude, 75)
        edge_pixels = magnitude > threshold
        edge_gradient = float(np.mean(magnitude[edge_pixels]))

        return edge_gradient

    def _compute_glcm(self, roi_data: np.ndarray) -> Dict[str, float]:
        """
        Compute GLCM texture features from ROI.

        GLCM (Gray-Level Co-occurrence Matrix) captures spatial relationships
        between pixel intensities.

        Args:
            roi_data: ROI pixel data

        Returns:
            Dictionary with GLCM features: energy, contrast, homogeneity, correlation
        """
        if roi_data.ndim == 3:
            # Use central slice for 2D GLCM
            mid_z = roi_data.shape[0] // 2
            slice_2d = roi_data[mid_z]
        else:
            slice_2d = roi_data

        # Quantize to 32 levels for GLCM (reduces computation)
        quantized = np.clip(slice_2d, -200, 600)
        quantized = ((quantized + 200) / 800 * 31).astype(np.uint8)

        try:
            # Compute GLCM with distance=1, angle=0, symmetric and normalized
            glcm = graycomatrix(
                quantized,
                distances=[1],
                angles=[0],
                levels=32,
                symmetric=True,
                normed=True
            )

            # Extract Haralick features
            features = {
                'energy': float(graycoprops(glcm, 'energy')[0, 0]),
                'contrast': float(graycoprops(glcm, 'contrast')[0, 0]),
                'homogeneity': float(graycoprops(glcm, 'homogeneity')[0, 0]),
                'correlation': float(graycoprops(glcm, 'correlation')[0, 0])
            }

        except Exception as e:
            logger.warning(f"GLCM computation failed: {e}")
            features = {
                'energy': 0.0,
                'contrast': 0.0,
                'homogeneity': 0.0,
                'correlation': 0.0
            }

        return features

    def _compute_local_features(
        self,
        volume: np.ndarray,
        z: int,
        y: int,
        x: int,
        window_size: int = 5,
        noncontrast_volume: Optional[np.ndarray] = None
    ) -> ROIFeatureVector:
        """
        Compute features for a local window around a voxel.

        This is a simplified version of compute_roi_features optimized for
        per-voxel computation during region growing.

        Args:
            volume: Full volume (Z, Y, X)
            z, y, x: Voxel coordinates
            window_size: Size of local window (must be odd)
            noncontrast_volume: Optional for enhancement computation

        Returns:
            ROIFeatureVector with local features
        """
        half = window_size // 2

        # Extract local window with boundary checking
        z_start = max(0, z - half)
        z_end = min(volume.shape[0], z + half + 1)
        y_start = max(0, y - half)
        y_end = min(volume.shape[1], y + half + 1)
        x_start = max(0, x - half)
        x_end = min(volume.shape[2], x + half + 1)

        local = volume[z_start:z_end, y_start:y_end, x_start:x_end]

        # Basic HU statistics
        mean_hu = float(np.mean(local))
        std_hu = float(np.std(local))

        # Histogram
        histogram, _ = np.histogram(
            local.flatten(),
            bins=8,
            range=(-200, 600),
            density=True
        )

        # Enhancement delta (if available)
        enhancement_delta = None
        if noncontrast_volume is not None:
            nc_local = noncontrast_volume[z_start:z_end, y_start:y_end, x_start:x_end]
            enhancement_delta = float(np.mean(local) - np.mean(nc_local))

        # Skip edge gradient and GLCM for per-voxel computation (too expensive)
        # These are only used for initial ROI characterization
        return ROIFeatureVector(
            mean_hu=mean_hu,
            std_hu=std_hu,
            histogram=histogram,
            enhancement_delta=enhancement_delta,
            edge_gradient=0.0,
            glcm_features={
                'energy': 0.0,
                'contrast': 0.0,
                'homogeneity': 0.0,
                'correlation': 0.0
            }
        )

    def _feature_similarity(
        self,
        ref: ROIFeatureVector,
        candidate: ROIFeatureVector
    ) -> float:
        """
        Compute similarity between two feature vectors.

        Uses weighted combination of:
          - HU mean proximity (Gaussian, sigma = ref.std_hu)
          - Histogram cosine similarity
          - Enhancement delta proximity (if available)

        Args:
            ref: Reference feature vector (from initial ROI)
            candidate: Candidate feature vector (from neighboring voxel)

        Returns:
            Similarity score in [0.0, 1.0]
        """
        # HU mean proximity (Gaussian similarity)
        sigma = max(ref.std_hu, 10.0)  # Minimum sigma of 10 HU
        hu_diff = abs(ref.mean_hu - candidate.mean_hu)
        hu_sim = np.exp(-0.5 * (hu_diff / sigma) ** 2)

        # Histogram cosine similarity
        dot = np.dot(ref.histogram, candidate.histogram)
        norm_ref = np.linalg.norm(ref.histogram)
        norm_cand = np.linalg.norm(candidate.histogram)
        hist_sim = dot / (norm_ref * norm_cand + 1e-8)

        # Enhancement similarity (if available)
        if (ref.enhancement_delta is not None and
            candidate.enhancement_delta is not None):
            enh_diff = abs(ref.enhancement_delta - candidate.enhancement_delta)
            # Exponential decay with 50 HU characteristic scale
            enh_sim = np.exp(-enh_diff / 50.0)

            # Weighted combination with enhancement
            weights = [0.35, 0.35, 0.30]
            similarity = (
                weights[0] * hu_sim +
                weights[1] * hist_sim +
                weights[2] * enh_sim
            )
        else:
            # Without enhancement: equal weighting of HU and histogram
            weights = [0.5, 0.5]
            similarity = weights[0] * hu_sim + weights[1] * hist_sim

        return float(similarity)
