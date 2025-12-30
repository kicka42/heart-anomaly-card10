"""
BLE Client Module
=================
Async BLE client for receiving ECG data from card10 badge.
"""
import asyncio
import struct
import time
import threading
from collections import deque
from typing import Optional, Tuple, List, Callable

from bleak import BleakClient, BleakScanner

# UUIDs matching the badge app
SERVICE_UUID = "42230400-2342-2342-2342-234223422342"
ECG_CHAR_UUID = "42230401-2342-2342-2342-234223422342"
META_CHAR_UUID = "42230402-2342-2342-2342-234223422342"


class ECGBLEClient:
    """
    Async BLE client for receiving ECG stream from card10 badge.

    Thread-safe buffers for integration with Streamlit.
    """

    def __init__(self, sample_rate: int = 128, buffer_size: int = 2560):
        """
        Initialize BLE client.

        Args:
            sample_rate: Expected sample rate from badge (128 or 256 Hz)
            buffer_size: Maximum samples to keep in buffer
        """
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size

        # Thread-safe buffers
        self.sample_buffer: deque = deque(maxlen=buffer_size)
        self.timestamps: deque = deque(maxlen=buffer_size)
        self.bpm_buffer: deque = deque(maxlen=300)

        # Connection state
        self.client: Optional[BleakClient] = None
        self.connected = False
        self.device_name = ""
        self.device_address = ""

        # Packet tracking
        self.last_sequence = -1
        self.dropped_packets = 0
        self.total_samples = 0

        # Thread lock
        self._lock = threading.Lock()

        # Callbacks
        self.on_sample_callback: Optional[Callable] = None

    async def scan_for_device(self, timeout: float = 10.0) -> Optional[dict]:
        """
        Scan for card10 badge with Heart Anomaly service.

        Args:
            timeout: Scan timeout in seconds

        Returns:
            Device info dict or None if not found
        """
        print(f"Scanning for card10 badge ({timeout}s)...")

        devices = await BleakScanner.discover(timeout=timeout)

        for device in devices:
            # Check by service UUID
            uuids = device.metadata.get("uuids", [])
            if SERVICE_UUID.lower() in [str(u).lower() for u in uuids]:
                return {
                    "name": device.name or "card10",
                    "address": device.address,
                    "rssi": device.rssi,
                }

            # Also check by name pattern
            if device.name and "card10" in device.name.lower():
                return {
                    "name": device.name,
                    "address": device.address,
                    "rssi": device.rssi,
                }

        return None

    async def connect(self, device_address: str) -> bool:
        """
        Connect to card10 badge.

        Args:
            device_address: BLE device address

        Returns:
            True if connected successfully
        """
        try:
            self.client = BleakClient(device_address)
            await self.client.connect()

            self.connected = True
            self.device_address = device_address
            self.last_sequence = -1
            self.dropped_packets = 0

            # Subscribe to notifications
            await self.client.start_notify(ECG_CHAR_UUID, self._ecg_callback)
            await self.client.start_notify(META_CHAR_UUID, self._meta_callback)

            print(f"Connected to {device_address}")
            return True

        except Exception as e:
            print(f"Connection failed: {e}")
            self.connected = False
            return False

    async def disconnect(self) -> None:
        """Disconnect from device."""
        if self.client and self.connected:
            try:
                await self.client.stop_notify(ECG_CHAR_UUID)
                await self.client.stop_notify(META_CHAR_UUID)
                await self.client.disconnect()
            except Exception as e:
                print(f"Disconnect error: {e}")

            self.connected = False
            print("Disconnected")

    def _ecg_callback(self, sender, data: bytes) -> None:
        """
        Handle incoming ECG data packets.

        Packet format:
          - 2 bytes: sequence number (uint16, big-endian)
          - N*2 bytes: samples (int16, big-endian)
        """
        if len(data) < 4:
            return

        # Parse sequence number
        seq = struct.unpack(">H", data[:2])[0]

        # Parse samples
        num_samples = (len(data) - 2) // 2
        samples = struct.unpack(">" + "h" * num_samples, data[2:])

        # Check for dropped packets
        if self.last_sequence >= 0:
            expected = (self.last_sequence + 1) & 0xFFFF
            if seq != expected:
                # Estimate dropped based on sequence gap
                gap = (seq - expected) & 0xFFFF
                if gap < 1000:  # Reasonable gap
                    self.dropped_packets += gap

        self.last_sequence = seq

        # Add samples to buffer with timestamps
        with self._lock:
            base_time = time.time()
            for i, sample in enumerate(samples):
                t = base_time - (num_samples - 1 - i) / self.sample_rate
                self.sample_buffer.append(sample)
                self.timestamps.append(t)
                self.total_samples += 1

        # Callback if registered
        if self.on_sample_callback:
            self.on_sample_callback(samples)

    def _meta_callback(self, sender, data: bytes) -> None:
        """
        Handle incoming metadata packets.

        Packet format:
          - 2 bytes: sequence number (uint16, big-endian)
          - 2 bytes: BPM (int16, big-endian, -1 if unknown)
          - 1 byte: flags
        """
        if len(data) < 5:
            return

        seq, bpm, flags = struct.unpack(">HhB", data[:5])

        with self._lock:
            self.bpm_buffer.append({
                "time": time.time(),
                "bpm": bpm,
                "flags": flags,
                "high_hr": bool(flags & 0x01),
                "low_hr": bool(flags & 0x02),
                "irregular": bool(flags & 0x04),
            })

    def get_samples(self, count: Optional[int] = None) -> Tuple[List[float], List[int]]:
        """
        Get samples from buffer (thread-safe).

        Args:
            count: Number of samples to get, or None for all

        Returns:
            Tuple of (timestamps, samples)
        """
        with self._lock:
            if count is None:
                timestamps = list(self.timestamps)
                samples = list(self.sample_buffer)
            else:
                timestamps = list(self.timestamps)[-count:]
                samples = list(self.sample_buffer)[-count:]
            return timestamps, samples

    def get_latest_bpm(self) -> Tuple[Optional[float], Optional[int], Optional[int]]:
        """
        Get most recent BPM reading.

        Returns:
            Tuple of (timestamp, bpm, flags) or (None, None, None)
        """
        with self._lock:
            if self.bpm_buffer:
                latest = self.bpm_buffer[-1]
                return latest["time"], latest["bpm"], latest["flags"]
            return None, None, None

    def get_bpm_history(self) -> List[dict]:
        """Get BPM history."""
        with self._lock:
            return list(self.bpm_buffer)

    def get_stats(self) -> dict:
        """Get connection statistics."""
        with self._lock:
            return {
                "connected": self.connected,
                "device_address": self.device_address,
                "total_samples": self.total_samples,
                "dropped_packets": self.dropped_packets,
                "buffer_size": len(self.sample_buffer),
            }

    def clear_buffers(self) -> None:
        """Clear all data buffers."""
        with self._lock:
            self.sample_buffer.clear()
            self.timestamps.clear()
            self.bpm_buffer.clear()
            self.total_samples = 0
            self.dropped_packets = 0


async def test_connection():
    """Test BLE connection (standalone)."""
    client = ECGBLEClient()

    # Scan for device
    device = await client.scan_for_device()
    if not device:
        print("No card10 badge found")
        return

    print(f"Found: {device['name']} ({device['address']})")

    # Connect
    if await client.connect(device["address"]):
        print("Receiving data... (Ctrl+C to stop)")

        try:
            while True:
                await asyncio.sleep(1)
                timestamps, samples = client.get_samples(10)
                ts, bpm, flags = client.get_latest_bpm()
                stats = client.get_stats()

                if samples:
                    print(f"Samples: {len(samples)}, BPM: {bpm}, "
                          f"Total: {stats['total_samples']}, "
                          f"Dropped: {stats['dropped_packets']}")
        except KeyboardInterrupt:
            pass

        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(test_connection())
