"""
BLE Service Module
==================
BLE GATT server for streaming ECG data and metadata.
"""
import bluetooth
import struct

# BLE IRQ event constants
_IRQ_CENTRAL_CONNECT = const(1)
_IRQ_CENTRAL_DISCONNECT = const(2)
_IRQ_GATTS_WRITE = const(3)


class BLEService:
    """
    BLE GATT server for Heart Anomaly Detection.

    Services:
    - Heart Anomaly Service (custom UUID)
      - ECG Data Characteristic (notify): Raw ECG samples
      - Metadata Characteristic (notify): BPM + status flags
    """

    # Custom UUIDs for Heart Anomaly Detection
    SERVICE_UUID = bluetooth.UUID("42230400-2342-2342-2342-234223422342")
    ECG_CHAR_UUID = bluetooth.UUID("42230401-2342-2342-2342-234223422342")
    META_CHAR_UUID = bluetooth.UUID("42230402-2342-2342-2342-234223422342")

    def __init__(self, on_connect=None, on_disconnect=None):
        """
        Initialize BLE service.

        Args:
            on_connect: Callback when central connects
            on_disconnect: Callback when central disconnects
        """
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect

        self.streaming = False
        self.sample_count = 0

        self.ble = None
        self.ecg_handle = None
        self.meta_handle = None
        self.ecg_cccd = None

        self._init_ble()

    def _init_ble(self):
        """Initialize BLE and register GATT services."""
        try:
            self.ble = bluetooth.BLE()
            self.ble.active(True)
            self.ble.irq(self._irq_handler)

            # Define characteristics
            ECG_DATA = (
                self.ECG_CHAR_UUID,
                bluetooth.FLAG_READ | bluetooth.FLAG_NOTIFY,
            )
            META_DATA = (
                self.META_CHAR_UUID,
                bluetooth.FLAG_READ | bluetooth.FLAG_NOTIFY,
            )

            # Register service
            SERVICE = (self.SERVICE_UUID, (ECG_DATA, META_DATA))
            ((self.ecg_handle, self.meta_handle),) = self.ble.gatts_register_services(
                (SERVICE,)
            )

            # CCCD handle is automatically created at handle + 1
            self.ecg_cccd = self.ecg_handle + 1

            # Disable notifications by default
            self.ble.gatts_write(self.ecg_cccd, b"\x00\x00")

            print("BLE service initialized")
        except OSError as e:
            print("BLE init failed:", e)
            self.ble = None

    def _irq_handler(self, event, data):
        """Handle BLE events."""
        if event == _IRQ_CENTRAL_CONNECT:
            print("BLE: Central connected")
            if self.on_connect:
                self.on_connect()

        elif event == _IRQ_CENTRAL_DISCONNECT:
            print("BLE: Central disconnected")
            self.streaming = False
            if self.on_disconnect:
                self.on_disconnect()

        elif event == _IRQ_GATTS_WRITE:
            conn_handle, value_handle = data
            if value_handle == self.ecg_cccd:
                value = self.ble.gatts_read(value_handle)
                print("BLE: CCCD write:", value)

                # 0x0000 = notifications off, anything else = on
                if value == b"\x00\x00":
                    self.streaming = False
                else:
                    self.streaming = True
                    self.sample_count = 0

    def is_streaming(self):
        """Check if BLE streaming is active."""
        return self.streaming and self.ble is not None

    def is_available(self):
        """Check if BLE is available."""
        return self.ble is not None

    def send_samples(self, samples, bpm=-1, flags=0):
        """
        Send ECG samples and metadata via BLE notifications.

        ECG Packet format (max 20 bytes for BLE 4.0):
          - 2 bytes: sequence number (uint16, big-endian)
          - N*2 bytes: samples (int16, big-endian) - up to 9 samples

        Metadata Packet format (sent every 64 samples):
          - 2 bytes: sequence number (uint16, big-endian)
          - 2 bytes: BPM (int16, big-endian, -1 if unknown)
          - 1 byte: flags (bit 0: high HR, bit 1: low HR, bit 2: irregular)

        Args:
            samples: List of ECG sample values
            bpm: Current BPM (-1 if unknown)
            flags: Status flags byte
        """
        if not self.is_streaming():
            return

        try:
            # Pack ECG data packet
            # Format: sequence (2 bytes) + samples (N*2 bytes)
            seq = self.sample_count & 0xFFFF
            ecg_packet = struct.pack(">H", seq)
            ecg_packet += struct.pack(">" + ("h" * len(samples)), *samples)

            self.ble.gatts_notify(1, self.ecg_handle, ecg_packet)

            # Send metadata packet periodically (every 64 samples)
            if self.sample_count % 64 == 0:
                meta_packet = struct.pack(">HhB", seq, bpm, flags)
                self.ble.gatts_notify(1, self.meta_handle, meta_packet)

            self.sample_count += len(samples)

        except OSError as e:
            # BLE disconnected or error
            if e.args[0] == 5:  # Not connected
                self.streaming = False
            else:
                print("BLE send error:", e)

    def get_sample_count(self):
        """Get total samples sent."""
        return self.sample_count

    def close(self):
        """Cleanup BLE resources."""
        if self.ble:
            try:
                self.ble.active(False)
            except OSError:
                pass
            self.ble = None
