"""
Multi-signal CT phase classifier.

Uses four independent signals to determine the contrast phase of each
series in a study: contrast agent tag, series description keywords,
relative acquisition timing, and HU histogram profiling.
"""

import re
import numpy as np
from typing import Dict, List

from rite_now.db.models import DICOMSeriesInfo, Phase
from rite_now.core.logging import get_logger
from rite_now.core.config import config
from rite_now.imaging.preprocessing import extract_central_region

logger = get_logger(__name__)


class PhaseClassifier:
    """
    Multi-signal CT phase classifier.

    Uses four independent signals to determine the contrast phase of each
    series in a study. This replaces simple single-tag approaches with a
    robust multi-signal fusion strategy.

    Signals and default weights:
      1. Contrast agent tag (0.25) - presence/absence of ContrastBolusAgent
      2. Series description keywords (0.30) - regex matching against known patterns
      3. Relative timing (0.20) - acquisition order within the study
      4. HU histogram profiling (0.25) - density analysis in central region

    Each signal produces a confidence score per phase. The weighted aggregate
    determines final classification. Minimum confidence threshold prevents
    low-confidence assignments.
    """

    def __init__(self):
        """Initialize phase classifier with signal weights from config."""
        # Load weights from configuration
        self.signal_weights = {
            'contrast_tag': config.PHASE_WEIGHT_CONTRAST_TAG,
            'description': config.PHASE_WEIGHT_DESCRIPTION,
            'timing': config.PHASE_WEIGHT_TIMING,
            'hu_histogram': config.PHASE_WEIGHT_HU_HISTOGRAM,
        }

        self.min_confidence = config.PHASE_MIN_CONFIDENCE

        # Regex patterns for series description matching
        self.description_patterns = {
            Phase.NONCONTRAST: [
                r'\bwithout\b',
                r'\bnon[\s-]?con',
                r'\bpre[\s-]?con',
                r'\bplain\b',
                r'\bunenhanced\b',
                r'\bbaseline\b',
                r'\bw/o\b',
                r'\bnc\b',
            ],
            Phase.ARTERIAL: [
                r'\barterial\b',
                r'\bart\b',
                r'\bearly\b',
                r'\bcorticomedullary\b',
                r'\bcortical\b',
                r'\bcmp\b',
                r'\bbolus\b',
            ],
            Phase.VENOUS: [
                r'\bvenous\b',
                r'\bven\b',
                r'\bnephrographic\b',
                r'\bnephro\b',
                r'\bportal\b',
                r'\bdelayed\b',
                r'\bequilibrium\b',
                r'\blate\b',
                r'\bpost[\s-]?contrast\b',
                r'\b\d{2,3}\s*sec\b',  # "70 sec", "60sec" → delayed/venous
                r'\babdomen\b',         # "ABDOMEN 70 SEC" common venous naming
                r'\bexcretory\b',
            ],
        }

        # Series description patterns that indicate non-volumetric
        # reconstructions (MIP, MPR, VRT, etc.) — these should be
        # excluded from phase classification entirely
        self.exclusion_patterns = [
            r'\bmip\b',
            r'\bsag\s*mip\b',
            r'\bcor\s*mip\b',
            r'\bmpr\b',
            r'\bvrt\b',
            r'\bvr\b',
            r'\b3d\b',
            r'\brecon',
            r'\bslab\b',
            r'\bthin\s*mip\b',
        ]

    def classify(self, series_list: List[DICOMSeriesInfo]) -> Dict[Phase, DICOMSeriesInfo]:
        """
        Classify each series in the study to a phase.

        Returns a dict mapping Phase to DICOMSeriesInfo. If a phase cannot be
        assigned with sufficient confidence, it is omitted (with a warning).

        Args:
            series_list: List of loaded DICOM series to classify

        Returns:
            Dict mapping Phase enum to DICOMSeriesInfo (only confident assignments)
        """
        if len(series_list) == 0:
            logger.warning("No series provided for classification")
            return {}

        if len(series_list) == 1:
            # Single series - cannot determine phase by comparison
            logger.warning(
                "Only one series found; classifying as UNKNOWN. "
                "Multi-phase classification requires multiple series."
            )
            series_list[0].phase = Phase.UNKNOWN
            series_list[0].phase_confidence = 0.0
            return {Phase.UNKNOWN: series_list[0]}

        # Filter out non-volumetric reconstructions (MIP, MPR, VRT)
        volumetric_series = []
        for series in series_list:
            desc = (series.description or '').lower()
            excluded = any(
                re.search(pat, desc, re.IGNORECASE)
                for pat in self.exclusion_patterns
            )
            if excluded:
                logger.info(
                    f"Excluding reconstruction series from classification: "
                    f"'{series.description}' (series {series.series_uid[:12]}...)"
                )
            else:
                volumetric_series.append(series)

        if not volumetric_series:
            logger.warning(
                "All series were excluded as reconstructions; "
                "falling back to unfiltered classification"
            )
            volumetric_series = series_list

        # Score each series for each phase
        scores: Dict[str, Dict[Phase, float]] = {}

        for series in volumetric_series:
            uid = series.series_uid
            scores[uid] = {
                Phase.NONCONTRAST: 0.0,
                Phase.ARTERIAL: 0.0,
                Phase.VENOUS: 0.0,
            }

            # Signal 1: Contrast agent tag
            tag_scores = self._score_contrast_tag(series)
            for phase, score in tag_scores.items():
                scores[uid][phase] += score * self.signal_weights['contrast_tag']

            # Signal 2: Description keywords
            desc_scores = self._score_description(series)
            for phase, score in desc_scores.items():
                scores[uid][phase] += score * self.signal_weights['description']

            # Signal 3: Relative timing
            timing_scores = self._score_timing(series, volumetric_series)
            for phase, score in timing_scores.items():
                scores[uid][phase] += score * self.signal_weights['timing']

            # Signal 4: HU histogram
            hu_scores = self._score_hu_profile(series)
            for phase, score in hu_scores.items():
                scores[uid][phase] += score * self.signal_weights['hu_histogram']

        # Assign phases using greedy best-match assignment
        return self._resolve_assignments(scores, volumetric_series)

    def _score_contrast_tag(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        """
        Score based on ContrastBolusAgent DICOM tag.

        Presence of contrast agent indicates contrast-enhanced phase.
        Cannot distinguish arterial vs venous by this signal alone.

        Args:
            series: DICOM series to score

        Returns:
            Dict mapping Phase to confidence score [0, 1]
        """
        agent = (series.contrast_agent or '').strip()

        if not agent:
            # No contrast agent -> likely noncontrast
            return {
                Phase.NONCONTRAST: 1.0,
                Phase.ARTERIAL: 0.0,
                Phase.VENOUS: 0.0,
            }
        else:
            # Contrast present -> arterial or venous, equal probability
            return {
                Phase.NONCONTRAST: 0.0,
                Phase.ARTERIAL: 0.5,
                Phase.VENOUS: 0.5,
            }

    def _score_description(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        """
        Score based on SeriesDescription keyword matching.

        Uses regex patterns to identify phase-specific terminology.

        Args:
            series: DICOM series to score

        Returns:
            Dict mapping Phase to confidence score [0, 1]
        """
        desc = (series.description or '').lower()
        result = {
            Phase.NONCONTRAST: 0.0,
            Phase.ARTERIAL: 0.0,
            Phase.VENOUS: 0.0,
        }

        for phase, patterns in self.description_patterns.items():
            for pattern in patterns:
                if re.search(pattern, desc, re.IGNORECASE):
                    result[phase] = 1.0
                    break

        # Normalize if multiple phases matched (defensive, shouldn't happen often)
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result

    def _score_timing(
        self,
        series: DICOMSeriesInfo,
        all_series: List[DICOMSeriesInfo]
    ) -> Dict[Phase, float]:
        """
        Score based on relative acquisition time within the study.

        Rather than using absolute timing windows (which vary by protocol),
        this uses relative ordering: earliest = noncontrast, middle = arterial,
        latest = venous.

        Args:
            series: DICOM series to score
            all_series: All series in the study for comparison

        Returns:
            Dict mapping Phase to confidence score [0, 1]
        """
        # Extract series with valid acquisition times
        times = []
        for s in all_series:
            if s.acquisition_time is not None:
                times.append((s.series_uid, s.acquisition_time))

        if len(times) < 2 or series.acquisition_time is None:
            # Cannot determine relative timing - return uniform distribution
            return {
                Phase.NONCONTRAST: 0.33,
                Phase.ARTERIAL: 0.33,
                Phase.VENOUS: 0.33,
            }

        # Sort by acquisition time
        times.sort(key=lambda x: x[1])
        uids_sorted = [t[0] for t in times]

        # Find rank of current series
        rank = uids_sorted.index(series.series_uid)
        n = len(uids_sorted)

        # Compute relative position (0.0 = earliest, 1.0 = latest)
        if n == 2:
            if rank == 0:
                # First of two -> likely noncontrast
                return {
                    Phase.NONCONTRAST: 0.7,
                    Phase.ARTERIAL: 0.2,
                    Phase.VENOUS: 0.1,
                }
            else:
                # Second of two -> likely venous (or arterial)
                return {
                    Phase.NONCONTRAST: 0.0,
                    Phase.ARTERIAL: 0.3,
                    Phase.VENOUS: 0.7,
                }
        elif n >= 3:
            relative_pos = rank / (n - 1)
            if relative_pos < 0.33:
                # Early -> noncontrast
                return {
                    Phase.NONCONTRAST: 0.8,
                    Phase.ARTERIAL: 0.15,
                    Phase.VENOUS: 0.05,
                }
            elif relative_pos < 0.67:
                # Middle -> arterial
                return {
                    Phase.NONCONTRAST: 0.05,
                    Phase.ARTERIAL: 0.8,
                    Phase.VENOUS: 0.15,
                }
            else:
                # Late -> venous
                return {
                    Phase.NONCONTRAST: 0.05,
                    Phase.ARTERIAL: 0.15,
                    Phase.VENOUS: 0.8,
                }

        # Fallback
        return {
            Phase.NONCONTRAST: 0.33,
            Phase.ARTERIAL: 0.33,
            Phase.VENOUS: 0.33,
        }

    def _score_hu_profile(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        """
        Score based on HU histogram analysis.

        Analyzes the central region of the volume for high-density voxels
        characteristic of contrast enhancement. Noncontrast scans have
        aortic HU ~40; arterial phase ~300-400; venous phase ~150-200.

        Args:
            series: DICOM series to score

        Returns:
            Dict mapping Phase to confidence score [0, 1]
        """
        if series.pixel_data is None:
            return {
                Phase.NONCONTRAST: 0.33,
                Phase.ARTERIAL: 0.33,
                Phase.VENOUS: 0.33,
            }

        volume = series.pixel_data

        # Sample central region (where aorta/vena cava typically are)
        # Use 40% in Z (abdomen focus), 30% in X/Y (central structures)
        z, y, x = volume.shape

        z_start, z_end = int(z * 0.3), int(z * 0.7)
        y_start, y_end = int(y * 0.35), int(y * 0.65)
        x_start, x_end = int(x * 0.35), int(x * 0.65)

        central = volume[z_start:z_end, y_start:y_end, x_start:x_end]

        # Count high-HU voxels (likely contrast-enhanced vessels)
        high_hu_fraction = np.mean(central > 150)
        very_high_hu_fraction = np.mean(central > 250)

        if high_hu_fraction < 0.01:
            # Very few high-density voxels -> likely noncontrast
            return {
                Phase.NONCONTRAST: 0.9,
                Phase.ARTERIAL: 0.05,
                Phase.VENOUS: 0.05,
            }
        elif very_high_hu_fraction > 0.005:
            # Many very bright voxels -> likely arterial (bright aorta)
            return {
                Phase.NONCONTRAST: 0.0,
                Phase.ARTERIAL: 0.8,
                Phase.VENOUS: 0.2,
            }
        else:
            # Moderate enhancement -> likely venous
            return {
                Phase.NONCONTRAST: 0.0,
                Phase.ARTERIAL: 0.2,
                Phase.VENOUS: 0.8,
            }

    def _resolve_assignments(
        self,
        scores: Dict[str, Dict[Phase, float]],
        series_list: List[DICOMSeriesInfo]
    ) -> Dict[Phase, DICOMSeriesInfo]:
        """
        Assign each series to its best-scoring phase using greedy assignment.

        Each phase can have at most one series assigned. Assignments are made
        in order of confidence (highest first) to avoid conflicts.

        Args:
            scores: Nested dict mapping series_uid -> phase -> score
            series_list: List of all series

        Returns:
            Dict mapping Phase to assigned DICOMSeriesInfo
        """
        # Build list of (score, series_uid, phase) candidates
        candidates = []
        for uid, phase_scores in scores.items():
            for phase, score in phase_scores.items():
                candidates.append((score, uid, phase))

        # Sort by score (highest first)
        candidates.sort(reverse=True, key=lambda x: x[0])

        assigned_phases = {}
        assigned_uids = set()
        uid_to_series = {s.series_uid: s for s in series_list}

        for score, uid, phase in candidates:
            # Skip if phase already assigned or series already assigned
            if phase in assigned_phases or uid in assigned_uids:
                continue

            # Skip if below minimum confidence threshold
            if score < self.min_confidence:
                continue

            # Assign this series to this phase
            series = uid_to_series[uid]
            series.phase = phase
            series.phase_confidence = score
            assigned_phases[phase] = series
            assigned_uids.add(uid)

            logger.info(
                f"Phase {phase.value}: series {uid[:12]}... "
                f"(confidence: {score:.2f}, desc: '{series.description}')"
            )

        # Warn about unassigned expected phases
        expected = {Phase.NONCONTRAST, Phase.ARTERIAL, Phase.VENOUS}
        missing = expected - set(assigned_phases.keys())
        if missing:
            logger.warning(
                f"Could not identify phases with sufficient confidence: "
                f"{[p.value for p in missing]}"
            )

        return assigned_phases
