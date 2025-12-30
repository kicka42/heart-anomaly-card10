"""
Anomaly Detection Module
========================
Heart rate anomaly detection using threshold-based, HRV-based,
and ML-based (Isolation Forest) approaches.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from collections import deque
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum


class AnomalyType(Enum):
    """Types of anomalies that can be detected."""
    TACHYCARDIA = "tachycardia"
    BRADYCARDIA = "bradycardia"
    STRESS = "stress"
    FATIGUE = "fatigue"
    ARRHYTHMIA = "arrhythmia"
    IRREGULAR_RHYTHM = "irregular_rhythm"
    PREMATURE_BEAT = "premature_beat"


@dataclass
class Anomaly:
    """Detected anomaly data class."""
    type: AnomalyType
    message: str
    severity: float  # 0.0 - 1.0
    value: Optional[float] = None
    metric: Optional[str] = None
    timestamp: Optional[str] = None


class HeartAnomalyDetector:
    """
    Comprehensive heart rate anomaly detector.

    Detection methods:
    1. Threshold-based: High/low heart rate alerts
    2. HRV-based: Stress and fatigue detection via RMSSD/SDNN
    3. ML-based: Arrhythmia detection using Isolation Forest
    """

    def __init__(self, sample_rate: int = 128):
        """
        Initialize anomaly detector.

        Args:
            sample_rate: ECG sample rate in Hz
        """
        self.sample_rate = sample_rate

        # Threshold parameters (configurable)
        self.hr_high_threshold = 100  # Tachycardia threshold (BPM)
        self.hr_low_threshold = 60    # Bradycardia threshold (BPM)

        # HRV thresholds for stress/fatigue
        self.rmssd_low_threshold = 20   # Low RMSSD = stress
        self.sdnn_low_threshold = 50    # Low SDNN = fatigue

        # R-R variability threshold
        self.variability_threshold = 0.2  # >20% CV indicates irregularity

        # Isolation Forest for arrhythmia detection
        self.isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=100,
            max_samples="auto",
        )
        self.scaler = StandardScaler()
        self.model_trained = False

        # Feature history for model training
        self.feature_history: deque = deque(maxlen=1000)
        self.min_training_samples = 100

    def set_thresholds(
        self,
        hr_high: Optional[int] = None,
        hr_low: Optional[int] = None,
        rmssd_low: Optional[float] = None,
        sdnn_low: Optional[float] = None,
    ) -> None:
        """Update detection thresholds."""
        if hr_high is not None:
            self.hr_high_threshold = hr_high
        if hr_low is not None:
            self.hr_low_threshold = hr_low
        if rmssd_low is not None:
            self.rmssd_low_threshold = rmssd_low
        if sdnn_low is not None:
            self.sdnn_low_threshold = sdnn_low

    def detect_threshold_anomalies(self, bpm: float) -> List[Anomaly]:
        """
        Simple threshold-based anomaly detection.

        Args:
            bpm: Current heart rate in BPM

        Returns:
            List of detected threshold anomalies
        """
        anomalies = []

        if bpm <= 0:
            return anomalies

        # Tachycardia (high heart rate)
        if bpm > self.hr_high_threshold:
            severity = min((bpm - self.hr_high_threshold) / 40, 1.0)
            anomalies.append(Anomaly(
                type=AnomalyType.TACHYCARDIA,
                message=f"High heart rate: {bpm:.0f} BPM",
                severity=severity,
                value=bpm,
                metric="bpm",
            ))

        # Bradycardia (low heart rate)
        if bpm < self.hr_low_threshold:
            severity = min((self.hr_low_threshold - bpm) / 20, 1.0)
            anomalies.append(Anomaly(
                type=AnomalyType.BRADYCARDIA,
                message=f"Low heart rate: {bpm:.0f} BPM",
                severity=severity,
                value=bpm,
                metric="bpm",
            ))

        return anomalies

    def detect_hrv_anomalies(self, hrv_metrics: Optional[Dict]) -> List[Anomaly]:
        """
        HRV-based anomaly detection for stress and fatigue.

        Low RMSSD indicates reduced parasympathetic activity (stress).
        Low SDNN indicates reduced overall HRV (fatigue/poor recovery).

        Args:
            hrv_metrics: Dictionary of HRV metrics from signal_processor

        Returns:
            List of detected HRV anomalies
        """
        anomalies = []

        if hrv_metrics is None:
            return anomalies

        rmssd = hrv_metrics.get("rmssd", 0)
        sdnn = hrv_metrics.get("sdnn", 0)

        # Stress detection (low RMSSD)
        if rmssd > 0 and rmssd < self.rmssd_low_threshold:
            severity = 1.0 - (rmssd / self.rmssd_low_threshold)
            severity = max(0, min(severity, 1.0))
            anomalies.append(Anomaly(
                type=AnomalyType.STRESS,
                message=f"Low HRV indicates stress (RMSSD: {rmssd:.1f}ms)",
                severity=severity,
                value=rmssd,
                metric="rmssd",
            ))

        # Fatigue detection (low SDNN)
        if sdnn > 0 and sdnn < self.sdnn_low_threshold:
            severity = 1.0 - (sdnn / self.sdnn_low_threshold)
            severity = max(0, min(severity, 1.0))
            anomalies.append(Anomaly(
                type=AnomalyType.FATIGUE,
                message=f"Low HRV indicates fatigue (SDNN: {sdnn:.1f}ms)",
                severity=severity,
                value=sdnn,
                metric="sdnn",
            ))

        return anomalies

    def _extract_rr_features(self, rr_intervals: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract features from R-R intervals for ML model.

        Features:
        - Mean R-R interval
        - Std of R-R intervals
        - Range (max - min)
        - Mean successive difference
        - Premature beat ratio
        """
        if len(rr_intervals) < 5:
            return None

        rr = np.array(rr_intervals[-10:])  # Use last 10 intervals

        features = np.array([
            np.mean(rr),
            np.std(rr),
            np.max(rr) - np.min(rr),
            np.mean(np.abs(np.diff(rr))),
            len(rr[rr < np.mean(rr) * 0.8]) / len(rr),  # Short beat ratio
        ])

        return features.reshape(1, -1)

    def detect_arrhythmia(self, rr_intervals: np.ndarray) -> List[Anomaly]:
        """
        Detect arrhythmias using Isolation Forest.

        The model learns normal rhythm patterns and flags anomalous patterns.

        Args:
            rr_intervals: R-R intervals in milliseconds

        Returns:
            List of detected arrhythmia anomalies
        """
        anomalies = []

        if len(rr_intervals) < 5:
            return anomalies

        # Extract features
        features = self._extract_rr_features(rr_intervals)
        if features is None:
            return anomalies

        # Add to training history
        self.feature_history.append(features.flatten())

        # Train model if enough data
        if len(self.feature_history) >= self.min_training_samples and not self.model_trained:
            self._train_model()

        # Predict if model is trained
        if self.model_trained:
            try:
                X_scaled = self.scaler.transform(features)
                prediction = self.isolation_forest.predict(X_scaled)
                score = self.isolation_forest.score_samples(X_scaled)[0]

                if prediction[0] == -1:  # Anomaly detected
                    severity = min(abs(score) * 2, 1.0)
                    anomalies.append(Anomaly(
                        type=AnomalyType.ARRHYTHMIA,
                        message="Irregular heartbeat pattern detected (ML)",
                        severity=severity,
                        value=score,
                        metric="anomaly_score",
                    ))
            except Exception as e:
                print(f"ML prediction error: {e}")

        # Also check coefficient of variation
        rr = np.array(rr_intervals[-10:])
        cv = np.std(rr) / np.mean(rr) if np.mean(rr) > 0 else 0

        if cv > self.variability_threshold:
            severity = min(cv / 0.4, 1.0)
            anomalies.append(Anomaly(
                type=AnomalyType.IRREGULAR_RHYTHM,
                message=f"High beat-to-beat variability (CV: {cv:.1%})",
                severity=severity,
                value=cv,
                metric="cv",
            ))

        return anomalies

    def _train_model(self) -> None:
        """Train the Isolation Forest model on collected features."""
        try:
            X = np.array(list(self.feature_history))
            X_scaled = self.scaler.fit_transform(X)
            self.isolation_forest.fit(X_scaled)
            self.model_trained = True
            print(f"ML model trained on {len(X)} samples")
        except Exception as e:
            print(f"Model training failed: {e}")

    def detect_premature_beats(
        self,
        rr_intervals: np.ndarray,
        threshold: float = 0.2
    ) -> List[Anomaly]:
        """
        Detect premature beats based on R-R interval patterns.

        A premature beat shows as a short R-R followed by a long compensatory pause.

        Args:
            rr_intervals: R-R intervals in milliseconds
            threshold: Relative threshold for detection

        Returns:
            List of premature beat anomalies
        """
        anomalies = []

        if len(rr_intervals) < 5:
            return anomalies

        rr = np.array(rr_intervals)

        for i in range(4, len(rr)):
            avg_rr = np.mean(rr[i-4:i])

            # Short beat followed by long pause
            if rr[i-1] < avg_rr * (1 - threshold) and rr[i] > avg_rr * (1 + threshold * 0.5):
                severity = min(abs(1 - rr[i-1] / avg_rr), 1.0)
                anomalies.append(Anomaly(
                    type=AnomalyType.PREMATURE_BEAT,
                    message=f"Premature beat detected at interval {i}",
                    severity=severity,
                    value=rr[i-1],
                    metric="rr_interval",
                ))

        return anomalies

    def analyze(
        self,
        bpm: Optional[float],
        rr_intervals: np.ndarray,
        hrv_metrics: Optional[Dict],
    ) -> List[Anomaly]:
        """
        Run all anomaly detection algorithms.

        Args:
            bpm: Current heart rate in BPM
            rr_intervals: R-R intervals in milliseconds
            hrv_metrics: HRV metrics dictionary

        Returns:
            List of all detected anomalies
        """
        all_anomalies = []

        # 1. Threshold-based detection
        if bpm and bpm > 0:
            all_anomalies.extend(self.detect_threshold_anomalies(bpm))

        # 2. HRV-based detection
        if hrv_metrics:
            all_anomalies.extend(self.detect_hrv_anomalies(hrv_metrics))

        # 3. Arrhythmia detection (ML + rule-based)
        if len(rr_intervals) >= 5:
            all_anomalies.extend(self.detect_arrhythmia(rr_intervals))

        # 4. Premature beat detection
        if len(rr_intervals) >= 5:
            all_anomalies.extend(self.detect_premature_beats(rr_intervals))

        # Sort by severity (highest first)
        all_anomalies.sort(key=lambda a: a.severity, reverse=True)

        return all_anomalies

    def get_status(self) -> Dict:
        """Get detector status."""
        return {
            "model_trained": self.model_trained,
            "training_samples": len(self.feature_history),
            "min_required": self.min_training_samples,
            "thresholds": {
                "hr_high": self.hr_high_threshold,
                "hr_low": self.hr_low_threshold,
                "rmssd_low": self.rmssd_low_threshold,
                "sdnn_low": self.sdnn_low_threshold,
            },
        }

    def reset(self) -> None:
        """Reset detector state."""
        self.feature_history.clear()
        self.model_trained = False
