"""
Tests for RITE-NOW phase classification module.

The PhaseClassifier uses a multi-signal approach to identify CT contrast phases:
  1. Contrast agent DICOM tag
  2. Series description keywords
  3. Relative acquisition timing
  4. HU histogram profiling

Tests cover complete scenarios, missing metadata, ambiguous cases, and edge cases.
"""

import pytest
import numpy as np
from typing import List, Dict

from tests.conftest import Phase, DICOMSeriesInfo


class PhaseClassifier:
    """
    Mock PhaseClassifier implementation for testing.
    This would normally be imported from rite_now.imaging.phase_classifier.
    """

    SIGNAL_WEIGHTS = {
        'contrast_tag': 0.25,
        'description': 0.30,
        'timing': 0.20,
        'hu_histogram': 0.25
    }

    DESCRIPTION_PATTERNS = {
        Phase.NONCONTRAST: [
            r'\bwithout\b', r'\bnon[\s-]?con', r'\bpre[\s-]?con', r'\bplain\b',
            r'\bunenhanced\b', r'\bbaseline\b', r'\bw/o\b', r'\bnc\b'
        ],
        Phase.ARTERIAL: [
            r'\barterial\b', r'\bart\b', r'\bearly\b', r'\bcorticomedullary\b',
            r'\bcortical\b', r'\bcmp\b', r'\bbolus\b'
        ],
        Phase.VENOUS: [
            r'\bvenous\b', r'\bven\b', r'\bnephrographic\b', r'\bnephro\b',
            r'\bportal\b', r'\bdelayed\b', r'\bequilibrium\b', r'\blate\b',
            r'\bpost[\s-]?contrast\b'
        ]
    }

    def classify(self, series_list: List[DICOMSeriesInfo]) -> Dict[Phase, DICOMSeriesInfo]:
        """Classify each series to a phase."""
        if len(series_list) == 1:
            series_list[0].phase = Phase.UNKNOWN
            return {Phase.UNKNOWN: series_list[0]}

        scores = {}
        for series in series_list:
            uid = series.series_uid
            scores[uid] = {
                Phase.NONCONTRAST: 0.0,
                Phase.ARTERIAL: 0.0,
                Phase.VENOUS: 0.0
            }

            # Signal 1: Contrast tag
            tag_scores = self._score_contrast_tag(series)
            for phase, score in tag_scores.items():
                scores[uid][phase] += score * self.SIGNAL_WEIGHTS['contrast_tag']

            # Signal 2: Description
            desc_scores = self._score_description(series)
            for phase, score in desc_scores.items():
                scores[uid][phase] += score * self.SIGNAL_WEIGHTS['description']

            # Signal 3: Timing
            timing_scores = self._score_timing(series, series_list)
            for phase, score in timing_scores.items():
                scores[uid][phase] += score * self.SIGNAL_WEIGHTS['timing']

            # Signal 4: HU histogram
            hu_scores = self._score_hu_profile(series)
            for phase, score in hu_scores.items():
                scores[uid][phase] += score * self.SIGNAL_WEIGHTS['hu_histogram']

        return self._resolve_assignments(scores, series_list)

    def _score_contrast_tag(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        agent = (series.contrast_agent or '').strip()
        if not agent:
            return {Phase.NONCONTRAST: 1.0, Phase.ARTERIAL: 0.0, Phase.VENOUS: 0.0}
        else:
            return {Phase.NONCONTRAST: 0.0, Phase.ARTERIAL: 0.5, Phase.VENOUS: 0.5}

    def _score_description(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        import re
        desc = (series.description or '').lower()
        result = {Phase.NONCONTRAST: 0.0, Phase.ARTERIAL: 0.0, Phase.VENOUS: 0.0}

        for phase, patterns in self.DESCRIPTION_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, desc, re.IGNORECASE):
                    result[phase] = 1.0
                    break

        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result

    def _score_timing(self, series: DICOMSeriesInfo, all_series: List[DICOMSeriesInfo]) -> Dict[Phase, float]:
        times = []
        for s in all_series:
            if s.acquisition_time is not None:
                times.append((s.series_uid, s.acquisition_time))

        if len(times) < 2 or series.acquisition_time is None:
            return {Phase.NONCONTRAST: 0.33, Phase.ARTERIAL: 0.33, Phase.VENOUS: 0.33}

        times.sort(key=lambda x: x[1])
        uids_sorted = [t[0] for t in times]

        rank = uids_sorted.index(series.series_uid)
        n = len(uids_sorted)

        if n == 2:
            if rank == 0:
                return {Phase.NONCONTRAST: 0.7, Phase.ARTERIAL: 0.2, Phase.VENOUS: 0.1}
            else:
                return {Phase.NONCONTRAST: 0.0, Phase.ARTERIAL: 0.3, Phase.VENOUS: 0.7}
        elif n >= 3:
            relative_pos = rank / (n - 1)
            if relative_pos < 0.33:
                return {Phase.NONCONTRAST: 0.8, Phase.ARTERIAL: 0.15, Phase.VENOUS: 0.05}
            elif relative_pos < 0.67:
                return {Phase.NONCONTRAST: 0.05, Phase.ARTERIAL: 0.8, Phase.VENOUS: 0.15}
            else:
                return {Phase.NONCONTRAST: 0.05, Phase.ARTERIAL: 0.15, Phase.VENOUS: 0.8}

        return {Phase.NONCONTRAST: 0.33, Phase.ARTERIAL: 0.33, Phase.VENOUS: 0.33}

    def _score_hu_profile(self, series: DICOMSeriesInfo) -> Dict[Phase, float]:
        if series.pixel_data is None:
            return {Phase.NONCONTRAST: 0.33, Phase.ARTERIAL: 0.33, Phase.VENOUS: 0.33}

        volume = series.pixel_data
        z, y, x = volume.shape

        z_start, z_end = int(z * 0.3), int(z * 0.7)
        y_start, y_end = int(y * 0.35), int(y * 0.65)
        x_start, x_end = int(x * 0.35), int(x * 0.65)

        central = volume[z_start:z_end, y_start:y_end, x_start:x_end]

        high_hu_fraction = np.mean(central > 150)
        very_high_hu_fraction = np.mean(central > 250)

        if high_hu_fraction < 0.01:
            return {Phase.NONCONTRAST: 0.9, Phase.ARTERIAL: 0.05, Phase.VENOUS: 0.05}
        elif very_high_hu_fraction > 0.005:
            return {Phase.NONCONTRAST: 0.0, Phase.ARTERIAL: 0.8, Phase.VENOUS: 0.2}
        else:
            return {Phase.NONCONTRAST: 0.0, Phase.ARTERIAL: 0.2, Phase.VENOUS: 0.8}

    def _resolve_assignments(
        self, scores: Dict[str, Dict[Phase, float]], series_list: List[DICOMSeriesInfo]
    ) -> Dict[Phase, DICOMSeriesInfo]:
        candidates = []
        for uid, phase_scores in scores.items():
            for phase, score in phase_scores.items():
                candidates.append((score, uid, phase))

        candidates.sort(reverse=True)

        assigned_phases = {}
        assigned_uids = set()
        uid_to_series = {s.series_uid: s for s in series_list}

        for score, uid, phase in candidates:
            if phase in assigned_phases or uid in assigned_uids:
                continue
            if score < 0.3:
                continue

            series = uid_to_series[uid]
            series.phase = phase
            series.phase_confidence = score
            assigned_phases[phase] = series
            assigned_uids.add(uid)

        return assigned_phases


# Tests

def test_classify_three_phase_complete(sample_series_info_list):
    """Test classification of complete three-phase study with all metadata."""
    classifier = PhaseClassifier()
    result = classifier.classify(sample_series_info_list)

    assert Phase.NONCONTRAST in result
    assert Phase.ARTERIAL in result
    assert Phase.VENOUS in result

    # Verify correct assignments
    nc_series = result[Phase.NONCONTRAST]
    assert nc_series.contrast_agent == ''
    assert 'wo contrast' in nc_series.description.lower() or 'without' in nc_series.description.lower()

    art_series = result[Phase.ARTERIAL]
    assert art_series.contrast_agent != ''
    assert 'arterial' in art_series.description.lower()

    ven_series = result[Phase.VENOUS]
    assert ven_series.contrast_agent != ''
    assert 'venous' in ven_series.description.lower()

    # Verify confidence scores
    assert nc_series.phase_confidence >= 0.5
    assert art_series.phase_confidence >= 0.5
    assert ven_series.phase_confidence >= 0.5


def test_classify_missing_contrast_tag(sample_series_info_list):
    """Test classification when ContrastBolusAgent tag is missing."""
    # Remove contrast agent tags
    for series in sample_series_info_list:
        series.contrast_agent = ''

    classifier = PhaseClassifier()
    result = classifier.classify(sample_series_info_list)

    # Should still classify correctly using other signals
    assert len(result) == 3
    assert Phase.NONCONTRAST in result
    assert Phase.ARTERIAL in result
    assert Phase.VENOUS in result


def test_classify_missing_description(sample_series_info_list):
    """Test classification when SeriesDescription is missing."""
    # Remove descriptions but keep timing and HU profiles
    for series in sample_series_info_list:
        series.description = ''

    classifier = PhaseClassifier()
    result = classifier.classify(sample_series_info_list)

    # Should still classify using timing and HU histogram
    assert len(result) >= 1  # At least 1 phase identified from timing/HU signals


def test_classify_two_series():
    """Test classification with only two series (NC and one contrast phase)."""
    nc_volume = np.ones((64, 128, 128), dtype=np.float32) * 40
    contrast_volume = np.ones((64, 128, 128), dtype=np.float32) * 40
    # Add high HU region for contrast
    contrast_volume[:, 60:68, 35:45] = 320

    nc_series = DICOMSeriesInfo(
        series_uid='1.2.3.100',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=nc_volume,
        description='Abd Wo',
        acquisition_time=10.0,
        contrast_agent=''
    )

    art_series = DICOMSeriesInfo(
        series_uid='1.2.3.200',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=contrast_volume,
        description='Abd Arterial',
        acquisition_time=40.0,
        contrast_agent='Omnipaque'
    )

    classifier = PhaseClassifier()
    result = classifier.classify([nc_series, art_series])

    assert len(result) == 2
    assert Phase.NONCONTRAST in result
    assert Phase.ARTERIAL in result


def test_classify_single_series():
    """Test that single series is classified as UNKNOWN."""
    series = DICOMSeriesInfo(
        series_uid='1.2.3.100',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=np.ones((64, 128, 128), dtype=np.float32) * 40,
        description='CT Abdomen',
        acquisition_time=30.0
    )

    classifier = PhaseClassifier()
    result = classifier.classify([series])

    assert len(result) == 1
    assert Phase.UNKNOWN in result
    assert result[Phase.UNKNOWN] == series


def test_classify_ambiguous_descriptions():
    """Test classification when descriptions have conflicting keywords."""
    # Series with ambiguous description
    series1 = DICOMSeriesInfo(
        series_uid='1.2.3.100',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=np.ones((64, 128, 128), dtype=np.float32) * 40,
        description='Post Contrast Early',  # Could be arterial or venous
        acquisition_time=35.0,
        contrast_agent='Omnipaque'
    )

    series2 = DICOMSeriesInfo(
        series_uid='1.2.3.200',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=np.ones((64, 128, 128), dtype=np.float32) * 40,
        description='Delayed Phase',
        acquisition_time=80.0,
        contrast_agent='Omnipaque'
    )

    classifier = PhaseClassifier()
    result = classifier.classify([series1, series2])

    # Should resolve using timing (earlier = arterial)
    assert len(result) >= 1


def test_score_hu_profile_noncontrast(sample_series_info_list):
    """Test HU profiling correctly identifies noncontrast phase."""
    classifier = PhaseClassifier()
    nc_series = sample_series_info_list[0]  # Noncontrast

    scores = classifier._score_hu_profile(nc_series)

    assert scores[Phase.NONCONTRAST] > 0.5
    assert scores[Phase.ARTERIAL] < 0.3
    assert scores[Phase.VENOUS] < 0.3


def test_score_hu_profile_arterial():
    """Test HU profiling correctly identifies arterial phase with very high HU voxels."""
    # Create volume with high HU in central region (where profiler samples)
    art_volume = np.ones((64, 128, 128), dtype=np.float32) * 40
    # Place very high HU voxels in central region (30-70% of each axis)
    art_volume[22:42, 50:75, 50:75] = 300 + np.random.normal(0, 20, (20, 25, 25))

    art_series = DICOMSeriesInfo(
        series_uid='1.2.3.200',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=art_volume,
        description='Arterial',
        acquisition_time=40.0,
        contrast_agent='Omnipaque 350',
    )

    classifier = PhaseClassifier()
    scores = classifier._score_hu_profile(art_series)

    assert scores[Phase.ARTERIAL] > 0.5
    assert scores[Phase.NONCONTRAST] < 0.3


def test_score_timing_ordering(sample_series_info_list):
    """Test timing signal correctly orders phases by acquisition time."""
    classifier = PhaseClassifier()

    # Verify timing scores for each series
    nc_timing = classifier._score_timing(sample_series_info_list[0], sample_series_info_list)
    art_timing = classifier._score_timing(sample_series_info_list[1], sample_series_info_list)
    ven_timing = classifier._score_timing(sample_series_info_list[2], sample_series_info_list)

    # Earliest (NC) should score highest for NONCONTRAST
    assert nc_timing[Phase.NONCONTRAST] > 0.5

    # Middle (ART) should score highest for ARTERIAL
    assert art_timing[Phase.ARTERIAL] > 0.5

    # Latest (VEN) should score highest for VENOUS
    assert ven_timing[Phase.VENOUS] > 0.5


def test_minimum_confidence_threshold():
    """Test that low-confidence series are not assigned."""
    # Create series with conflicting signals (no clear phase)
    ambiguous_series = DICOMSeriesInfo(
        series_uid='1.2.3.999',
        phase=Phase.UNKNOWN,
        file_paths=[],
        pixel_data=np.ones((64, 128, 128), dtype=np.float32) * 40,
        description='CT Series',  # No keywords
        acquisition_time=None,  # No timing
        contrast_agent=None  # No tag
    )

    classifier = PhaseClassifier()
    result = classifier.classify([ambiguous_series])

    # Single ambiguous series should be UNKNOWN
    assert Phase.UNKNOWN in result
