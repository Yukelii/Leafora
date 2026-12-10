import threading
import time
import traceback
from kivy.clock import Clock


def run(command, wait_wifi, emit, finished):
    from android.permissions import request_permissions, check_permission
    from jnius import autoclass
    from ble_wifi import BLOCK_END, RESULT_STAGES

    activity = autoclass(
        'org.kivy.android.PythonActivity'
    ).mActivity

    sdk = autoclass('android.os.Build$VERSION').SDK_INT

    permissions = (
        [
            'android.permission.BLUETOOTH_SCAN',
            'android.permission.BLUETOOTH_CONNECT'
        ]
        if sdk >= 31 else
        ['android.permission.ACCESS_FINE_LOCATION']
    )

    def report_error(step, exc):
        detail = str(exc)

        print(
            'LEAFORA BLE:',
            step,
            detail,
            flush=True
        )

        traceback.print_exc()

        try:
            Log = autoclass('android.util.Log')
            Log.e('LEAFORA_BLE', step + ': ' + detail)
        except Exception:
            pass

        emit(
            'failed',
            step + ': ' + detail[:100]
        )

    def worker(bridge):
        step = 'Bluetooth scanning'

        try:
            emit('searching', 'Searching for the ESP32...')

            bridge.open(activity)

            emit('waiting', 'Connected over Bluetooth')

            step = 'Sending Wi-Fi configuration'

            # The board only acts on a command that ends with a blank line,
            # and bridge.send() takes one line, so the marker is added here.
            bridge.send(command + BLOCK_END)

            deadline = time.monotonic() + (
                45 if wait_wifi else 12
            )

            step = 'Waiting for ESP32 response'

            while time.monotonic() < deadline:
                msg = bridge.poll(500)

                if not msg:
                    continue

                fields = dict(
                    line.split('=', 1)
                    for line in str(msg).splitlines()
                    if '=' in line
                )

                stage = fields.get('stage', '')

                if not stage:
                    continue

                emit(
                    stage,
                    fields.get('message', ''),
                    fields.get('ip', '-')
                )

                if stage == 'failed':
                    return

                # server_unreachable is a real ending too: the board joined the
                # Wi-Fi but cannot reach the laptop. Ignoring it made a working
                # join look like a dead ESP32.
                if not wait_wifi or stage in RESULT_STAGES:
                    return

            emit('failed', 'ESP32 response timed out')

        except Exception as exc:
            report_error(step, exc)

        finally:
            try:
                bridge.close()
            except Exception:
                pass

            Clock.schedule_once(lambda dt: finished())

    def initialize_bridge(dt):
        try:
            Bridge = autoclass(
                'org.leafora.bridge.BleBridge'
            )

            bridge = Bridge()

            threading.Thread(
                target=worker,
                args=(bridge,),
                daemon=True
            ).start()

        except Exception as exc:
            report_error('Bridge initialization', exc)
            Clock.schedule_once(lambda dt: finished())

    def granted(*args):
        if all(check_permission(p) for p in permissions):
            Clock.schedule_once(initialize_bridge, 0)
        else:
            emit(
                'failed',
                'Allow Nearby Devices permissions.'
            )
            Clock.schedule_once(lambda dt: finished())

    if all(check_permission(p) for p in permissions):
        granted()
    else:
        request_permissions(permissions, granted)
