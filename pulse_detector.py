"""
Pulse Detector Module
=====================
QRS complex detection and R-R interval tracking for heart rate
and heart rate variability (HRV) calculation.
"""


class PulseDetector:
    def __init__(self, sample_rate=128):
        self.sample_rate = sample_rate

        # Pulse detection state
        self.samples_since_last_pulse = 0
        self.q_threshold = -1
        self.r_threshold = 1
        self.q_spike = -500  # Samples since Q-spike (init to "long ago")
        self.pulse = -1  # Current BPM, -1 if unknown

        # R-R interval tracking for HRV
        self.rr_intervals = []  # Last N R-R intervals in samples
        self.MAX_RR_HISTORY = 10

    def detect(self, history, num_new_samples):
        """
        Detect QRS complex in the newest samples.

        Algorithm:
        1. Look at 3 consecutive samples (prev, cur, next)
        2. Detect Q-spike: local minimum below threshold
        3. Detect R-spike: local maximum above threshold within 0.1s of Q-spike
        4. Calculate BPM from R-R interval

        Args:
            history: List of recent ECG samples
            num_new_samples: Number of new samples added

        Returns:
            Current BPM or -1 if unknown
        """
        if len(history) < num_new_samples + 2:
            return -1

        # Look at triplets starting 2 samples before new samples
        start_idx = len(history) - num_new_samples - 2

        for i in range(start_idx, len(history) - 2):
            prev = history[i]
            cur = history[i + 1]
            next_ = history[i + 2]

            self.samples_since_last_pulse += 1

            # Detect Q-spike (local minimum below threshold)
            if prev > cur < next_ and cur < self.q_threshold:
                self.q_spike = self.samples_since_last_pulse
                # Expect next Q-spike to be at least 60% as deep
                self.q_threshold = (cur * 3) // 5

            # Detect R-spike (local maximum above threshold, within 0.1s of Q-spike)
            elif prev < cur > next_ and cur > self.r_threshold:
                # QRS complex is < 0.1s, so Q and R spikes must be close
                qrs_window = self.sample_rate // 10

                if self.samples_since_last_pulse - self.q_spike < qrs_window:
                    # Valid R-spike found - calculate BPM
                    self.pulse = 60 * self.sample_rate // self.samples_since_last_pulse

                    # Store R-R interval
                    self.rr_intervals.append(self.samples_since_last_pulse)
                    if len(self.rr_intervals) > self.MAX_RR_HISTORY:
                        self.rr_intervals.pop(0)

                    # Reset for next beat
                    self.q_spike = -self.sample_rate

                    # Validate BPM (30-210 range)
                    if self.pulse < 30 or self.pulse > 210:
                        self.pulse = -1

                    # Expect next R-spike to be at least 60% as high
                    self.r_threshold = (cur * 3) // 5
                    self.samples_since_last_pulse = 0

            # Reset thresholds if no pulse detected for 2 seconds
            elif self.samples_since_last_pulse > 2 * self.sample_rate:
                self.q_threshold = -1
                self.r_threshold = 1
                self.pulse = -1

        return self.pulse

    def get_rr_intervals_ms(self):
        """
        Get R-R intervals in milliseconds for HRV calculation.

        Returns:
            List of R-R intervals in milliseconds
        """
        return [(rr * 1000) // self.sample_rate for rr in self.rr_intervals]

    def get_rr_intervals_samples(self):
        """
        Get raw R-R intervals in samples.

        Returns:
            List of R-R intervals in samples
        """
        return self.rr_intervals.copy()

    def reset(self):
        """Reset detector state."""
        self.samples_since_last_pulse = 0
        self.q_threshold = -1
        self.r_threshold = 1
        self.q_spike = -500
        self.pulse = -1
        self.rr_intervals = []
