"""
Heart Anomaly Detection App
===========================
ECG monitoring with BLE streaming for heart rate anomaly detection.

Features:
- Real-time ECG visualization
- BPM display with threshold alerts
- BLE streaming to computer for anomaly analysis
"""
import buttons
import display
import leds
import max30001
import time
import os
import sys

# Add app directory to path for local imports
sys.path.append("/apps/heart_anomaly/")
from pulse_detector import PulseDetector
from ble_service import BLEService

# Display constants
WIDTH = 160
HEIGHT = 80
GRAPH_HEIGHT = 50
GRAPH_OFFSET_Y = 55  # Y position for graph baseline
HISTORY_MAX = WIDTH * 4  # 640 samples (~5s at 128Hz)
DRAW_AFTER_SAMPLES = 5

# Colors
COLOR_BG = [0, 0, 0]
COLOR_LINE = [255, 255, 255]
COLOR_BPM_NORMAL = [0, 255, 0]
COLOR_BPM_HIGH = [255, 100, 0]
COLOR_BPM_LOW = [0, 200, 255]
COLOR_ALERT = [255, 0, 0]
COLOR_STREAMING = [0, 255, 255]

# Default settings
DEFAULT_SAMPLE_RATE = 128
DEFAULT_MODE_USB = False
DEFAULT_BIAS = False
DEFAULT_HR_HIGH = 100
DEFAULT_HR_LOW = 60


class HeartAnomalyApp:
    """Main application class."""

    def __init__(self):
        self.disp = display.open()

        # Settings
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.mode_usb = DEFAULT_MODE_USB
        self.bias = DEFAULT_BIAS
        self.hr_high_threshold = DEFAULT_HR_HIGH
        self.hr_low_threshold = DEFAULT_HR_LOW
        self.filter_enabled = True

        # State
        self.history = []
        self.bpm = -1
        self.update_screen = 0
        self.paused = False

        # High-pass filter state (removes baseline wander)
        self.moving_average = 0
        self.alpha = 2
        self.beta = 3
        self.beta_dash = self.beta / (self.alpha + self.beta)

        # Components
        self.pulse_detector = PulseDetector(self.sample_rate)
        self.ble_service = BLEService(
            on_connect=self._on_ble_connect,
            on_disconnect=self._on_ble_disconnect
        )
        self.sensor = None

        # LED state
        leds.dim_top(1)

    def _on_ble_connect(self):
        """Handle BLE connection."""
        print("BLE connected")

    def _on_ble_disconnect(self):
        """Handle BLE disconnection."""
        print("BLE disconnected")
        self.disp.backlight(20)

    def _sensor_callback(self, datasets):
        """
        Callback for ECG sensor data.

        Args:
            datasets: List of raw ECG sample values
        """
        if len(datasets) == 0 or self.paused:
            return

        # Calculate alert flags for BLE
        flags = 0
        if self.bpm > 0:
            if self.bpm > self.hr_high_threshold:
                flags |= 0x01  # High HR
            if self.bpm < self.hr_low_threshold:
                flags |= 0x02  # Low HR

        # Stream via BLE if connected
        if self.ble_service.is_streaming():
            self.ble_service.send_samples(datasets, self.bpm, flags)

        # Apply high-pass filter and update history
        for val in datasets:
            if self.filter_enabled:
                filtered = val - self.moving_average
                self.moving_average += self.beta_dash * (val - self.moving_average)
                self.history.append(filtered)
            else:
                self.history.append(val)

        # Trim history
        if len(self.history) > HISTORY_MAX:
            self.history = self.history[-HISTORY_MAX:]

        # Detect pulse
        self.bpm = self.pulse_detector.detect(self.history, len(datasets))

        # Update LEDs on heartbeat
        if self.bpm > 0 and self.pulse_detector.samples_since_last_pulse < 5:
            self._pulse_led()

        # Trigger display update
        self.update_screen += len(datasets)
        if self.update_screen >= DRAW_AFTER_SAMPLES:
            self._draw()

    def _pulse_led(self):
        """Flash LED on heartbeat."""
        # Flash top rocket LED red
        leds.set_rocket(0, 31)
        leds.set_rocket(1, 0)

    def _get_bpm_color(self):
        """Get color based on BPM value."""
        if self.bpm <= 0:
            return COLOR_LINE
        if self.bpm > self.hr_high_threshold:
            return COLOR_BPM_HIGH
        if self.bpm < self.hr_low_threshold:
            return COLOR_BPM_LOW
        return COLOR_BPM_NORMAL

    def _draw(self):
        """Render display."""
        self.disp.clear(COLOR_BG)

        # Status bar (row 0-15)
        # BPM display
        bpm_color = self._get_bpm_color()
        if self.bpm > 0:
            self.disp.print("BPM:{:3d}".format(self.bpm), posx=0, posy=0, fg=bpm_color)
        else:
            self.disp.print("BPM:---", posx=0, posy=0, fg=COLOR_LINE)

        # Streaming indicator
        if self.ble_service.is_streaming():
            self.disp.print(">>", posx=140, posy=0, fg=COLOR_STREAMING)

        # ECG Graph (row 16-65)
        if len(self.history) > 1:
            # Calculate scale based on max value
            s_end = len(self.history)
            s_start = max(0, s_end - WIDTH)
            segment = self.history[s_start:s_end]

            value_max = max(abs(x) for x in segment) if segment else 1
            if value_max == 0:
                value_max = 1
            scale = (GRAPH_HEIGHT // 2) / value_max

            # Draw waveform
            prev_y = int(-segment[0] * scale + GRAPH_OFFSET_Y)
            for x, val in enumerate(segment[1:], 1):
                cur_y = int(-val * scale + GRAPH_OFFSET_Y)
                # Clamp to graph area
                prev_y = max(16, min(65, prev_y))
                cur_y = max(16, min(65, cur_y))
                self.disp.line(x - 1, prev_y, x, cur_y, col=COLOR_LINE)
                prev_y = cur_y

        # Bottom bar (row 66-79)
        # Mode indicator
        mode_text = "USB" if self.mode_usb else "Finger"
        if self.bias:
            mode_text += "+B"
        self.disp.print(mode_text, posx=0, posy=66, fg=COLOR_LINE)

        # Alert indicator
        if self.bpm > 0:
            if self.bpm > self.hr_high_threshold:
                self.disp.print("HIGH!", posx=110, posy=66, fg=COLOR_ALERT)
            elif self.bpm < self.hr_low_threshold:
                self.disp.print("LOW!", posx=115, posy=66, fg=COLOR_BPM_LOW)

        # Pause indicator
        if self.paused:
            self.disp.print("PAUSED", posx=50, posy=40, fg=COLOR_ALERT)

        self.disp.update()
        self.update_screen = 0

        # Reset LED after pulse flash
        leds.set_rocket(0, 0)

    def _open_sensor(self):
        """Initialize ECG sensor."""
        self.sensor = max30001.MAX30001(
            usb=self.mode_usb,
            bias=self.bias,
            sample_rate=self.sample_rate,
            callback=self._sensor_callback,
        )
        print("Sensor opened: mode={}, bias={}, rate={}".format(
            "USB" if self.mode_usb else "Finger",
            self.bias,
            self.sample_rate
        ))

    def _close_sensor(self):
        """Close ECG sensor."""
        if self.sensor:
            self.sensor.close()
            self.sensor = None

    def _toggle_pause(self):
        """Toggle pause state."""
        self.paused = not self.paused
        if not self.paused:
            self.history = []
            self.pulse_detector.reset()
        leds.clear()

    def _toggle_mode(self):
        """Toggle between Finger and USB mode."""
        self._close_sensor()
        self.mode_usb = not self.mode_usb
        self.history = []
        self.pulse_detector.reset()
        self._open_sensor()

    def _toggle_bias(self):
        """Toggle bias circuit."""
        self._close_sensor()
        self.bias = not self.bias
        self.history = []
        self.pulse_detector.reset()
        self._open_sensor()

    def _show_welcome(self):
        """Show welcome screen with button hints."""
        self.disp.clear(COLOR_BG)
        self.disp.print("Heart", posx=40, posy=0, fg=COLOR_BPM_NORMAL)
        self.disp.print("Anomaly", posx=30, posy=20, fg=COLOR_BPM_NORMAL)

        self.disp.print("Pause >", posx=90, posy=45, fg=COLOR_STREAMING)
        self.disp.print("< Mode  Bias >", posx=0, posy=65, fg=COLOR_LINE)

        self.disp.update()
        time.sleep(2)

    def run(self):
        """Main application loop."""
        self._show_welcome()
        self._open_sensor()

        # Button state tracking
        button_prev = 0

        try:
            while True:
                # Read buttons
                button_cur = buttons.read(
                    buttons.BOTTOM_LEFT | buttons.BOTTOM_RIGHT | buttons.TOP_RIGHT
                )

                # Detect button press (transition from not pressed to pressed)
                if button_cur != button_prev:
                    # TOP_RIGHT: Toggle pause
                    if button_cur & buttons.TOP_RIGHT and not (button_prev & buttons.TOP_RIGHT):
                        self._toggle_pause()

                    # BOTTOM_LEFT: Toggle mode (Finger/USB)
                    if button_cur & buttons.BOTTOM_LEFT and not (button_prev & buttons.BOTTOM_LEFT):
                        self._toggle_mode()

                    # BOTTOM_RIGHT: Toggle bias
                    if button_cur & buttons.BOTTOM_RIGHT and not (button_prev & buttons.BOTTOM_RIGHT):
                        self._toggle_bias()

                    button_prev = button_cur

                time.sleep_ms(50)

        except KeyboardInterrupt:
            pass
        finally:
            self._close_sensor()
            self.ble_service.close()
            leds.clear()


# Entry point
if __name__ == "__main__":
    app = HeartAnomalyApp()
    app.run()
