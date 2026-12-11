"""Leafora - Wi-Fi setup over Bluetooth Low Energy (BLE).

The ESP32 sketch advertises itself as "Leafora-ESP32" and listens on a small
custom BLE service. This module finds it, sends the Wi-Fi name and password,
and reports the stages the Settings screen shows:

    searching -> connecting -> waiting -> connecting_wifi -> connected
                                                       -> server_unreachable
                                                       -> failed

PROTOCOL (must match hardware/leafora_upload/leafora_upload.ino)
    Service 6e400001-b5a3-f393-e0a9-e50e24dcca9e
    App -> board (write):   6e400002-b5a3-f393-e0a9-e50e24dcca9e
    Board -> app (notify):  6e400003-b5a3-f393-e0a9-e50e24dcca9e

    app sends (each block ends with a blank line):
        cmd=status
        cmd=forget
        cmd=wifi / ssid=<name> / pass=<password> / server=<url>

    board answers (line based, sent in small chunks):
        stage=<token> / message=<text> / ip=<addr or ->

The Wi-Fi password only ever travels over this local Bluetooth link and is
never printed by the board or stored by the backend.

This works on Windows/macOS/Linux with the 'bleak' package. On Android it needs
an APK built with Bluetooth permissions, which this project does not have yet,
so the phone shows a clear message instead of failing silently.
"""
import asyncio
import threading

from kivy.clock import Clock
from kivy.utils import platform

DEVICE_NAME = 'LEAFORA'               # advertising name, upper-cased compare
SERVICE_UUID = '6e400001-b5a3-f393-e0a9-e50e24dcca9e'
RX_UUID = '6e400002-b5a3-f393-e0a9-e50e24dcca9e'   # app writes here
TX_UUID = '6e400003-b5a3-f393-e0a9-e50e24dcca9e'   # board notifies here

SCAN_SECONDS = 8.0
CONNECT_TIMEOUT = 20.0
CHUNK = 20                            # small writes keep every phone happy
STATUS_WAIT = 40.0                    # how long to wait for the Wi-Fi result

# Stages that end the wait. The board joins in ~20s, then spends a few seconds
# checking the backend, so 40s covers a full attempt. 'server_unreachable' is a
# real answer - the board joined the Wi-Fi but cannot see the laptop - and it
# used to be ignored, which made the app report a timeout instead.
# 'found' is the answer to cmd=find: the board located the laptop by itself.
RESULT_STAGES = ('connected', 'failed', 'server_unreachable', 'ready', 'found')

# The board ends a message at a blank line. ble_android.py joins the command's
# lines itself, so it adds this marker when it sends the block.
BLOCK_END = '\n\n'


def _status_line(text):
    return text if text.endswith(BLOCK_END) else text + BLOCK_END


def clean_server(url):
    """Exactly what the board stores: no spaces, no trailing slash."""
    return (url or '').strip().rstrip('/')


def _parse(buffer):
    """Turn one accumulated notification into {'stage':..,'message':..,'ip':..}.

    The board ends every reply with a blank line ("\\n\\n"). Waiting for that
    marker matters because the reply travels in small chunks: a chunk boundary
    also lands right after a "\\n", so treating a single newline as the end
    handed the app a half message with no stage in it.
    """
    if '\n\n' not in buffer:
        return None
    fields = {}
    for line in buffer.split('\n\n')[0].split('\n'):
        if '=' in line:
            key, value = line.split('=', 1)
            fields[key.strip()] = value.strip()
    if 'stage' not in fields:
        return None
    return fields


class WifiConfigurator:
    """Runs the BLE work in the background and reports back on the Kivy thread."""

    def __init__(self, on_status):
        # on_status(stage, message, ip) - always called on the Kivy main thread
        self._on_status = on_status
        self._loop = None
        self._thread = None
        self._busy = False

    # ------------------------------------------------------------ public API
    def available(self):
        """(ok, message). Why BLE setup cannot run here, when it cannot."""
        if platform == 'android':
            return True, ''
        try:
            import bleak  # noqa: F401
        except Exception:
            return False, 'Bluetooth library missing on this PC. Run: pip install bleak'
        return True, ''

    def configure(self, ssid, password, server_url='', api_key=''):
        """Scan, connect, send the details, and follow the board's status."""
        if self._busy:
            self._emit('failed', 'Already talking to the ESP32. Give it a moment.')
            return
        if platform == 'android':
            if any('\n' in v or '\r' in v for v in (ssid, password, server_url)):
                self._emit('failed', 'Credentials cannot contain line breaks')
                return
            command = 'cmd=wifi\nssid=' + ssid + '\npass=' + password
            server = clean_server(server_url)
            if server:
                command += '\nserver=' + server
            # The app key travels with the command only so the board can tell the
            # app it may open the address with it. The board never stores it.
            if api_key and '\n' not in api_key and '\r' not in api_key:
                command += '\nkey=' + api_key
            self._android(command, True)
            return
        self._busy = True
        self._run(self._do_configure(ssid, password, server_url))

    def refresh_status(self):
        if platform == 'android':
            self._android('cmd=status', False)
            return
        self._run(self._do_status())

    def find_backend(self):
        """Ask the board to look for the laptop on this Wi-Fi and report its address."""
        self._emit('searching', 'Asking the ESP32 to find the backend...')
        if platform == 'android':
            self._android('cmd=find', False)
            return
        self._run(self._do_find())

    def forget(self):
        if platform == 'android':
            self._android('cmd=forget', False)
            return
        self._run(self._do_forget())

    def _android(self, command, wait_wifi):
        if self._busy:
            return
        self._busy = True
        from ble_android import run
        def finished():
            self._busy = False
        try:
            run(command, wait_wifi, self._emit, finished)
        except Exception as exc:
            finished()
            self._emit('failed', str(exc))

    # ------------------------------------------------------------ plumbing
    def _emit(self, stage, message, ip='-', server=''):
        Clock.schedule_once(
            lambda dt: self._on_status(stage, message, ip, server), 0)

    def _run(self, coro):
        """Start the asyncio loop once, then hand this job to it."""
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
            self._thread.start()

        async def guarded():
            try:
                await coro
            except Exception as exc:
                message = str(exc) or exc.__class__.__name__
                self._emit('failed', self._explain(message))
            finally:
                self._busy = False

        asyncio.run_coroutine_threadsafe(guarded(), self._loop)

    @staticmethod
    def _explain(message):
        low = message.lower()
        if 'not found' in low or 'no esp32' in low:
            return 'ESP32 not found. Power it on and keep it near the laptop.'
        if 'notify' in low or 'characteristic' in low:
            return 'Connected, but the board did not answer. Re-upload the sketch.'
        if 'timeout' in low or 'timed out' in low:
            return 'The ESP32 did not answer in time. Press its reset button.'
        if 'not permitted' in low or 'access is denied' in low or '0x5' in low:
            return 'Bluetooth is off, or another app is holding the ESP32.'
        return 'Bluetooth error: ' + message

    # ------------------------------------------------------------ the work
    async def _find_device(self):
        from bleak import BleakScanner

        def matches(device, adv):
            name = (adv.local_name or device.name or '').upper()
            uuids = {str(u).lower() for u in (adv.service_uuids or [])}
            return name.startswith(DEVICE_NAME) or SERVICE_UUID in uuids

        return await BleakScanner.find_device_by_filter(matches, timeout=SCAN_SECONDS)

    async def _listen(self, client, want_result, seconds):
        """Collect status notifications; returns the last complete message."""
        from bleak import BleakClient  # noqa: F401  (kept for typing clarity)
        buffer = {'text': ''}
        done = {'event': asyncio.Event(), 'fields': None}

        def on_notify(sender, data):
            buffer['text'] += bytes(data).decode('utf-8', 'ignore')
            fields = _parse(buffer['text'])
            if fields:
                buffer['text'] = ''
                done['fields'] = fields
                server = fields.get('server', '')
                if server == '-':
                    server = ''      # the board says "-" until Wi-Fi is really up
                self._emit(fields['stage'], fields.get('message', ''),
                           fields.get('ip', '-'), server)
                if want_result and fields['stage'] in RESULT_STAGES:
                    done['event'].set()

        await client.start_notify(TX_UUID, on_notify)
        try:
            await asyncio.wait_for(done['event'].wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass
        finally:
            try:
                await client.stop_notify(TX_UUID)
            except Exception:
                pass
        return done['fields']

    async def _write_blocks(self, client, text):
        data = _status_line(text).encode('utf-8')
        for start in range(0, len(data), CHUNK):
            piece = data[start:start + CHUNK]
            await client.write_gatt_char(RX_UUID, piece, response=True)
            await asyncio.sleep(0.05)

    async def _do_configure(self, ssid, password, server_url):
        from bleak import BleakClient

        self._emit('searching', 'Searching for the ESP32...')
        device = await self._find_device()
        if device is None:
            raise RuntimeError('No ESP32 found nearby')

        self._emit('connecting', 'Found it. Connecting...')
        async with BleakClient(device, timeout=CONNECT_TIMEOUT) as client:
            self._emit('waiting', 'Connected. Sending your Wi-Fi details...')
            block = 'cmd=wifi\nssid=' + ssid + '\npass=' + password
            server = clean_server(server_url)
            if server:
                block += '\nserver=' + server
            await self._write_blocks(client, block)

            self._emit('connecting_wifi', 'ESP32 is joining your Wi-Fi...')
            await self._listen(client, want_result=True, seconds=STATUS_WAIT)

    async def _do_status(self):
        from bleak import BleakClient

        self._emit('searching', 'Searching for the ESP32...')
        device = await self._find_device()
        if device is None:
            raise RuntimeError('No ESP32 found nearby')

        self._emit('connecting', 'Found it. Connecting...')
        async with BleakClient(device, timeout=CONNECT_TIMEOUT) as client:
            await self._write_blocks(client, 'cmd=status')
            fields = await self._listen(client, want_result=False, seconds=8.0)
            if fields is None:
                raise RuntimeError('The ESP32 did not answer')

    async def _do_find(self):
        from bleak import BleakClient

        self._emit('searching', 'Searching for the ESP32...')
        device = await self._find_device()
        if device is None:
            raise RuntimeError('No ESP32 found nearby')

        self._emit('connecting', 'Found it. Connecting...')
        async with BleakClient(device, timeout=CONNECT_TIMEOUT) as client:
            # The board broadcasts to the whole Wi-Fi and answers with the laptop
            # address it found, so nobody has to read an IP off the laptop.
            await self._write_blocks(client, 'cmd=find')
            fields = await self._listen(client, want_result=False, seconds=15.0)
            if fields is None:
                raise RuntimeError('The ESP32 did not answer')

    async def _do_forget(self):
        from bleak import BleakClient

        self._emit('searching', 'Searching for the ESP32...')
        device = await self._find_device()
        if device is None:
            raise RuntimeError('No ESP32 found nearby')

        self._emit('connecting', 'Found it. Connecting...')
        async with BleakClient(device, timeout=CONNECT_TIMEOUT) as client:
            await self._write_blocks(client, 'cmd=forget')
            await self._listen(client, want_result=False, seconds=8.0)
