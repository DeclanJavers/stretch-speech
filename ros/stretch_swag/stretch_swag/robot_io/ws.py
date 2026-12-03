"""A tiny WebSocket client (RFC 6455) on the standard library, so the robot needs no pip install.

Just enough for streaming speech recognition: connect (wss://, extra headers), send binary/text
frames, and poll() for messages that have fully arrived without ever blocking (the mic loop calls
it between audio chunks, so a quiet server can't stall the audio).
"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import ssl
import struct
import urllib.parse

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketError(Exception):
    pass


def mask(data: bytes, key: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return data
    k = (key * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(k, "big")).to_bytes(n, "big")


def frame(opcode: int, payload: bytes, key: bytes | None = None) -> bytes:
    """One final frame. Clients must mask (key = 4 random bytes)."""
    n = len(payload)
    bit = 0x80 if key else 0
    if n < 126:
        head = struct.pack("!BB", 0x80 | opcode, bit | n)
    elif n < 1 << 16:
        head = struct.pack("!BBH", 0x80 | opcode, bit | 126, n)
    else:
        head = struct.pack("!BBQ", 0x80 | opcode, bit | 127, n)
    return head + key + mask(payload, key) if key else head + payload


def parse(buf: bytes):
    """(fin, opcode, payload, bytes used) for the first complete frame in buf, or None."""
    if len(buf) < 2:
        return None
    b1, b2 = buf[0], buf[1]
    n, i = b2 & 0x7F, 2
    if n == 126:
        if len(buf) < 4:
            return None
        n, i = struct.unpack("!H", buf[2:4])[0], 4
    elif n == 127:
        if len(buf) < 10:
            return None
        n, i = struct.unpack("!Q", buf[2:10])[0], 10
    key = None
    if b2 & 0x80:
        if len(buf) < i + 4:
            return None
        key, i = buf[i:i + 4], i + 4
    if len(buf) < i + n:
        return None
    payload = buf[i:i + n]
    return bool(b1 & 0x80), b1 & 0x0F, mask(payload, key) if key else payload, i + n


class WebSocket:
    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 10.0):
        u = urllib.parse.urlsplit(url)
        host, secure = u.hostname or "", u.scheme == "wss"
        self.timeout = timeout
        sock = socket.create_connection((host, u.port or (443 if secure else 80)), timeout=timeout)
        if secure:
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        self.sock = sock
        self.buf = b""
        self.closed, self.close_reason = False, ""
        self._parts: list[bytes] = []
        self._opcode = 0
        key = base64.b64encode(os.urandom(16)).decode()
        path = (u.path or "/") + ("?" + u.query if u.query else "")
        lines = [f"GET {path} HTTP/1.1", f"Host: {host}", "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
        lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
        try:
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
            head = self._read_until(b"\r\n\r\n")
        except OSError:
            sock.close()
            raise
        status, *header_lines = head.decode("latin-1").split("\r\n")
        hdr = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in header_lines)}
        code = status.split(" ")[1] if " " in status else "?"
        if code != "101":
            body = self._read_body(hdr)
            sock.close()
            raise WebSocketError(f"{status.strip()}: {hdr.get('dg-error') or body or 'no details'}")
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        if hdr.get("sec-websocket-accept") != accept:
            sock.close()
            raise WebSocketError("bad handshake (Sec-WebSocket-Accept)")

    # ---- handshake helpers ---------------------------------------------------------
    def _read_until(self, marker: bytes) -> bytes:
        while marker not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise WebSocketError("connection closed during the handshake")
            self.buf += chunk
        head, self.buf = self.buf.split(marker, 1)
        return head

    def _read_body(self, hdr: dict[str, str]) -> str:
        try:
            want = min(int(hdr.get("content-length", "0")), 4096)
            while len(self.buf) < want:
                chunk = self.sock.recv(4096)
                if not chunk:
                    break
                self.buf += chunk
            return self.buf[:want].decode(errors="replace").strip()
        except (OSError, ValueError):
            return ""

    # ---- frames --------------------------------------------------------------------
    def send_binary(self, data: bytes) -> None:
        self.sock.sendall(frame(0x2, data, os.urandom(4)))

    def send_text(self, text: str) -> None:
        self.sock.sendall(frame(0x1, text.encode(), os.urandom(4)))

    def poll(self) -> list[str | bytes]:
        """Messages that have fully arrived (str for text, bytes for binary). Never blocks."""
        if not self.closed:
            self.sock.setblocking(False)
            try:
                while True:
                    chunk = self.sock.recv(65536)
                    if not chunk:
                        self.closed = True
                        self.close_reason = self.close_reason or "connection closed"
                        break
                    self.buf += chunk
            except (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError):
                pass
            finally:
                if not self.closed:
                    self.sock.settimeout(self.timeout)
        out: list[str | bytes] = []
        while (f := parse(self.buf)) is not None:
            fin, opcode, payload, used = f
            self.buf = self.buf[used:]
            if opcode == 0x8:                                         # close
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1005
                self.close_reason = f"closed by server ({code} {payload[2:].decode(errors='replace')})".strip()
                self.closed = True
                try:
                    self.sock.sendall(frame(0x8, payload[:2], os.urandom(4)))
                except OSError:
                    pass
                break
            if opcode == 0x9:                                         # ping -> pong
                self.sock.sendall(frame(0xA, payload, os.urandom(4)))
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                self._opcode, self._parts = opcode, [payload]
            else:                                                     # continuation
                self._parts.append(payload)
            if fin:
                data = b"".join(self._parts)
                out.append(data.decode(errors="replace") if self._opcode == 0x1 else data)
                self._parts = []
        return out

    def close(self, text: str | None = None) -> None:
        """Optionally send a last text message (e.g. {"type": "CloseStream"}), then close."""
        try:
            if text is not None and not self.closed:
                self.send_text(text)
            if not self.closed:
                self.sock.sendall(frame(0x8, struct.pack("!H", 1000), os.urandom(4)))
        except OSError:
            pass
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass
