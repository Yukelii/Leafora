"""Let the ESP32 find this laptop without anyone typing its IP address.

The problem this solves
----------------------
A laptop's LAN address (`192.168.1.47`, `192.168.18.9`, ...) is handed out by
the router and changes when the laptop joins another Wi-Fi. The old setup typed
that address into the board and into the phone by hand, so every new network
meant editing both again.

How it works
------------
1. The backend listens on UDP port 8001 (a small, separate door next to the
   normal HTTP port 8000).
2. The board, right after it joins a Wi-Fi, shouts one broadcast packet in the
   local network: `LEAFORA-PROBE`.
3. Every backend that hears it answers with `LEAFORA-PORT=<http port>`. The
   board reads the laptop's address from the reply packet's source address -
   no address is ever typed.

This is plain UDP broadcast, which every phone hotspot, home router and campus
Wi-Fi already carries, and it needs no extra package on either side.
"""

from __future__ import annotations

import asyncio
import logging
import socket

logger = logging.getLogger(__name__)

#: UDP port the probe is answered on. Must match `DISCOVERY_PORT` in the sketch.
DISCOVERY_PORT = 8001

#: What a device sends to look for the backend. Must match the sketch.
PROBE = b"LEAFORA-PROBE"

#: Reply prefix; the HTTP port follows after the `=`.
REPLY_PREFIX = "LEAFORA-PORT="


def lan_ip_address() -> str:
    """This laptop's address on the real Wi-Fi, for printing at startup.

    The route lookup asks Windows which card it would send an internet packet
    on, and that is the Wi-Fi card. Nothing is actually sent. Virtual adapters
    (WSL, Docker, VPN) and never-configured cards come back empty, so a person
    reading the log never copies a fake address into the app again.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.5)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
    except OSError:
        return ""
    if ip.startswith(("127.", "169.254.")):
        return ""
    return ip


class _ProbeProtocol(asyncio.DatagramProtocol):
    """Answer every probe with this backend's HTTP port."""

    def __init__(self, http_port: int) -> None:
        self.http_port = http_port
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if self.transport is None:
            return
        if not data.strip().upper().startswith(PROBE):
            return
        reply = (REPLY_PREFIX + str(self.http_port)).encode("utf-8")
        try:
            self.transport.sendto(reply, addr)
        except OSError as exc:  # a device that vanished mid-answer
            logger.debug("Discovery reply to %s failed: %s", addr, exc)
        else:
            logger.info("Answered discovery probe from %s (port %s)", addr[0], self.http_port)


class DiscoveryService:
    """Start and stop the answerer, safely, next to the API.

    A port that is already taken (a second backend on this laptop, or another
    program holding 8001) must never stop the API from serving, so failures are
    logged and swallowed: the worst case is the old typed-address behaviour.
    """

    def __init__(self, http_port: int = 8000, port: int = DISCOVERY_PORT) -> None:
        self.http_port = http_port
        self.port = port
        self._transport: asyncio.DatagramTransport | None = None
        self._protocol: _ProbeProtocol | None = None

    async def start(self) -> bool:
        """Open the port. Returns True when probes will be answered."""
        if self._transport is not None:
            return True
        loop = asyncio.get_running_loop()
        try:
            transport, protocol = await loop.create_datagram_endpoint(
                lambda: _ProbeProtocol(self.http_port),
                local_addr=("0.0.0.0", self.port),
                allow_broadcast=True,
                reuse_port=False,
            )
        except OSError as exc:
            logger.warning(
                "Automatic discovery is off: UDP port %s is not available (%s). "
                "The app and the ESP32 will need the backend address typed in.",
                self.port,
                exc,
            )
            return False
        self._transport = transport  # type: ignore[assignment]
        self._protocol = protocol  # type: ignore[assignment]
        logger.info(
            "Automatic discovery ready on UDP %s - devices that ask for %s get port %s",
            self.port,
            PROBE.decode(),
            self.http_port,
        )
        # Tell the person who started the server which address devices must use.
        # Without this the address has to be dug out of ipconfig by hand, which is
        # exactly how a wrong one (a WSL or Docker adapter) ends up in the app.
        address = lan_ip_address()
        if address:
            logger.info(
                "This Wi-Fi address for the ESP32 and the app: http://%s:%s",
                address,
                self.http_port,
            )
        else:
            logger.warning(
                "No Wi-Fi address found - is this laptop connected to a network?"
            )
        return True

    async def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
            self._protocol = None

    @property
    def is_running(self) -> bool:
        return self._transport is not None


def broadcast_probe(port: int = DISCOVERY_PORT, timeout: float = 2.0) -> tuple[str, int] | None:
    """Look for a backend from this machine (used by the desktop app and tests).

    Sends the probe to the subnet-wide broadcast address and returns
    `(host, http_port)` for the first backend that answers, or None. Kept in
    this module so the 3-line socket dance lives in one place.
    """

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(timeout)
        try:
            sock.sendto(PROBE, ("255.255.255.255", port))
            while True:
                data, addr = sock.recvfrom(256)
                text = data.decode("utf-8", "ignore").strip()
                if not text.startswith(REPLY_PREFIX):
                    continue      # some other program talking on this port
                raw_port = text[len(REPLY_PREFIX):].split()[0]
                return addr[0], int(raw_port)
        except (socket.timeout, OSError, ValueError, IndexError):
            return None
