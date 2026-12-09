"""The Thinking Hat link (`pack-hat-link`): copies a plugged-in hat's recordings to this machine.

A Thinking Hat on USB shows a serial port that answers one JSON line per command (`{"id": 1, "cmd": "hello"}`).
This service watches for those ports and, for each hat, on plug-in and then every `ingest.thinking_hat_every_s`
while it stays plugged in (the hat keeps recording there):

1. says hello, and sets the hat's clock from this machine's;
2. pairs it the first time: the hat hands recordings only to the holder of its pack code, so the link gives it this
   machine's code (kept in `<paths.ingest>/thinking_hat/pack-code`). A hat locked with a PIN is left alone;
3. copies each finished block this machine doesn't hold yet, newest first, in pieces the hat checksums. A block is
   written under a `.part` name and renamed when whole, where the Thinking Hat source (sources/thinking_hat.py)
   picks it up on its next poll;
4. tells the hat which blocks it may clear from its card. The hat clears everything up to the block it's told, so
   that is the newest block for which it and every older block still on the card finished ingesting
   (`thinking_hat.safe_through`). Until then a block stays on the hat as well as here.

A hat from firmware 1.4.1 on sends pieces as raw bytes, up to the size it names; an older one sends base64, 64
sectors at a time. When a copy stalls (no reply), the link uses the older, slower way with that hat for an hour.
"""

import argparse
import base64
import json
import os
import secrets
import shutil
import signal
import threading
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from liberational import config as cfg
from liberational import logs
from liberational.ingest.sources import thinking_hat
from liberational.ingest.store import Store

LOG = logs.get("hat-link")
SECTOR = 512
PIECE = 64  # sectors per read, the old way
MAX_PIECE = 1024  # the most sectors per read this side will ask for, whatever the hat offers
USB_VENDORS = (0x303A, 0x2886)  # Espressif, and Seeed (the XIAO ESP32S3 the hat is built on)
SLOW_FOR_S = 3600.0
MIN_FREE_BYTES = 2 * 1024**3  # stop copying before the disk is full


class HatError(Exception):
    """The hat didn't answer, answered wrongly, or went away. Nothing is cleared from it."""


class HatGone(HatError):
    """The hat's serial port vanished mid hand-over: unplugged, or the hat reconnecting its own stuck USB link."""


class Port(Protocol):
    """A serial port, or a fake hat in tests. Reads return what arrived within a short timeout, possibly nothing."""

    def write(self, data: bytes) -> object: ...

    def flush(self) -> None: ...

    def readline(self) -> bytes: ...

    def read(self, size: int) -> bytes: ...

    def close(self) -> None: ...


class Link:
    """One command and its reply at a time. Lines that aren't a reply to the command (the hat's own log) are
    skipped."""

    def __init__(self, port: Port, clock: Callable[[], float] = time.monotonic) -> None:
        self.port, self.clock, self.next_id = port, clock, 1

    def cmd(self, name: str, timeout: float = 15.0, **fields: Any) -> dict[str, Any]:
        msg_id, self.next_id = self.next_id, self.next_id + 1
        try:
            self.port.write(json.dumps({"id": msg_id, "cmd": name, **fields}).encode() + b"\n")
            self.port.flush()
        except OSError as e:
            raise HatGone(f"the hat went away ({e})") from e
        end = self.clock() + timeout
        while self.clock() < end:
            try:
                line = self.port.readline().strip()
            except OSError as e:
                raise HatGone(f"the hat went away ({e})") from e
            if not line.startswith(b"{"):
                continue
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get("id") == msg_id:
                return reply
        raise HatError(f"no answer to {name} within {timeout:.0f} s")

    def read_exact(self, size: int, timeout: float = 30.0) -> bytes:
        """`size` bytes, or fewer when the hat stopped sending."""
        out = bytearray()
        end = self.clock() + timeout
        while len(out) < size and self.clock() < end:
            try:
                out += self.port.read(size - len(out))
            except OSError as e:
                raise HatGone(f"the hat went away ({e})") from e
        return bytes(out)

    def drain(self, quiet_s: float = 0.3, limit_s: float = 5.0) -> None:
        """Throws away what the hat is still sending, until it has been quiet for a moment."""
        end = last = self.clock()
        end += limit_s
        while self.clock() < end and self.clock() - last < quiet_s:
            try:
                if self.port.read(65536):
                    last = self.clock()
            except OSError:
                return


def copy_block(link: Link, code: str, index: int, sectors: int, dst: Path, *, piece: int, raw: bool) -> int:
    """Copies slot `index` of the hat's card to `dst`. Each piece is checked against the hat's checksum and read
    again when it doesn't match. Returns the bytes written."""
    part = dst.with_name(dst.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    with part.open("wb") as f:
        at = 0
        while at < sectors:
            n = min(piece, sectors - at)
            for attempt in range(4):
                try:
                    r = link.cmd(
                        "dock_read", timeout=30.0, code=code, i=index, at=at, n=n, **({"raw": True} if raw else {})
                    )
                except HatError:
                    if attempt == 3:
                        raise
                    continue
                if not r.get("ok"):
                    raise HatError(f"the hat couldn't read sector {at}: {r.get('err')}")
                if "raw" in r:
                    blob = link.read_exact(int(r["raw"]))
                else:
                    try:
                        blob = base64.b64decode(str(r.get("b64", "")), validate=True)
                    except ValueError:
                        blob = b""
                if len(blob) == n * SECTOR and (zlib.crc32(blob) & 0x7FFFFFFF) == r.get("crc"):
                    break
                LOG.warning(f"a piece at sector {at} arrived damaged; reading it again")
                if raw:
                    link.drain()  # the rest of the damaged piece mustn't be read as replies
            else:
                raise HatError(f"sector {at} wouldn't read cleanly")
            f.write(blob)
            at += n
        f.flush()
        os.fsync(f.fileno())
    part.replace(dst)
    return sectors * SECTOR


def ring_id(raw: object) -> int:
    """The id of the hat's card layout, which the hat sends as hex text ("04c084fb")."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return int(str(raw), 16)


def pack_code(base: Path) -> str:
    """This machine's pack code: what a hat must be given before it hands recordings to this machine."""
    path = base / "pack-code"
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        base.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_text(secrets.token_hex(6))
        return path.read_text().strip()


def held(base: Path, hat: str, ring: int) -> set[int]:
    """The blocks of `ring` this machine already holds (waiting, converted, or set aside as unreadable)."""
    folder = thinking_hat.block_path(base, hat, ring, 0).parent
    return {
        int(m.group(2))
        for p in folder.glob(f"{ring:08x}-*")
        if p.suffix in {".bin", ".json", ".bad"}
        and (m := thinking_hat.BLOCK_NAME.fullmatch(p.with_suffix(".bin").name))
    }


@dataclass
class Result:
    hat: str = ""
    copied: int = 0
    bytes: int = 0
    cleared_through: int = 0
    left: str = ""  # why nothing was done, when nothing was

    def __str__(self) -> str:
        if not self.hat:
            return "not a hat"
        if self.left:
            return f"hat {self.hat} left alone: {self.left}"
        text = f"hat {self.hat}: {self.copied} block(s) ({self.bytes / 1e6:.1f} MB) copied"
        return text + (f"; its card may clear through block {self.cleared_through}" if self.cleared_through else "")


def hand_over(
    link: Link,
    store: Store,
    base: Path,
    code: str,
    *,
    slow: bool = False,
    free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    now: Callable[[], float] = time.time,
) -> Result:
    """One plugged-in hat, start to finish."""
    hello = link.cmd("hello", timeout=5.0, probe=True)
    if hello.get("re") != "hello" or not hello.get("hat"):
        return Result()
    out = Result(hat=thinking_hat.filed_as(str(hello["hat"])))  # a replacement hat files as the one it replaced
    raw_settings = hello.get("settings")
    settings: dict[str, Any] = raw_settings if isinstance(raw_settings, dict) else {}
    if hello.get("locked"):
        out.left = "it's locked with a PIN; unlock it in its SETUP.HTML first"
        return out
    if not settings.get("pack_on") or settings.get("pack_code") != code:
        r = link.cmd("set", timeout=10.0, pack_on=True, pack_code=code)
        if r.get("ok") is False:
            out.left = f"it couldn't be paired with this machine: {r.get('err')}"
            return out
        LOG.info(f"hat {out.hat}: paired with this machine")
    link.cmd("time", timeout=5.0, unix=int(now()))
    opened = link.cmd("dock_open", timeout=120.0, code=code)  # the hat reads its whole card's catalog
    if not opened.get("ok"):
        why = {
            "wrong_pack_code": "its pack code isn't this machine's",
            "pack_off": "its pack switch is off",
            "busy_uploading": "it's sending over WiFi",
            "card_not_ready": "its card isn't ready",
        }
        out.left = why.get(str(opened.get("err")), f"the hat said: {opened.get('err')}")
        return out
    try:
        ring, slots = ring_id(opened.get("ring")), int(opened["slots"])
    except (KeyError, TypeError, ValueError) as e:
        raise HatError(f"the hat's reply to dock_open made no sense ({e})") from e
    base.mkdir(parents=True, exist_ok=True)
    have = held(base, out.hat, ring)
    todo, on_hat = [], []
    for i in range(slots):
        r = link.cmd("dock_slot", timeout=30.0, code=code, i=i)
        if not r.get("ok"):
            raise HatError(f"the hat couldn't describe slot {i}: {r.get('err')}")
        on_hat.append(int(r["gen"]))
        if int(r["gen"]) not in have:
            todo.append((int(r["gen"]), i, int(r["sectors"])))
    # Newest first: what was just recorded is what its wearer wants to see first, and a backlog fills in behind it.
    # A pulled cable loses nothing: the next hand-over copies whatever this machine still doesn't hold.
    todo.sort(reverse=True)
    fast = "max_n" in opened and not slow
    piece = max(1, min(int(opened.get("max_n") or PIECE), MAX_PIECE)) if fast else PIECE
    if todo:
        LOG.info(f"hat {out.hat}: {slots} blocks on its card, {len(todo)} to copy")
    for gen, i, sectors in todo:
        if free_bytes(base) < MIN_FREE_BYTES + sectors * SECTOR:
            LOG.warning(f"hat {out.hat}: this machine's disk is nearly full; the rest stays on the hat")
            break
        r = link.cmd("dock_slot", timeout=30.0, code=code, i=i)  # the hat reads from the slot it was last asked about
        if not r.get("ok") or int(r["gen"]) != gen or int(r["sectors"]) != sectors:
            raise HatError(f"slot {i} changed on the hat while copying; the next hand-over goes on from here")
        dst = thinking_hat.block_path(base, out.hat, ring, gen)
        out.bytes += copy_block(link, code, i, sectors, dst, piece=piece, raw=fast)
        out.copied += 1
        LOG.debug(f"hat {out.hat}: block {gen} copied ({sectors * SECTOR / 1e6:.1f} MB)")
    safe = thinking_hat.safe_through(store, base, out.hat, ring, on_hat)
    if safe > 0 and slots > 1:
        done = link.cmd("dock_done", timeout=120.0, code=code, have=safe)
        if done.get("ok"):
            out.cleared_through = safe
        else:
            LOG.warning(f"hat {out.hat}: it didn't clear its card ({done.get('err')}); the copies here are safe")
    try:
        link.cmd("dock_close", timeout=5.0)  # tells a newer hat this link is idle on purpose
    except HatError:
        pass
    return out


def usb_hats() -> list[str]:
    """Serial devices that may be a hat, by USB vendor."""
    from serial.tools import list_ports

    return [p.device for p in list_ports.comports() if p.vid in USB_VENDORS]


def open_serial(device: str) -> Port:
    import serial

    return serial.Serial(device, 115200, timeout=0.5, write_timeout=5)


@dataclass
class Watcher:
    """Hands over each hat when it's plugged in, then every `every_s` while it stays; a failure is tried again
    after `retry_s`, or after `gone_retry_s` when the hat's port vanished: a hat that reconnects its own stuck link
    is back within seconds, with most of its card still to copy."""

    store: Store
    base: Path
    every_s: float
    retry_s: float = 60.0
    gone_retry_s: float = 5.0
    find: Callable[[], list[str]] = usb_hats
    open: Callable[[str], Port] = open_serial
    link: Callable[[Port], Link] = Link
    clock: Callable[[], float] = time.monotonic
    due: dict[str, float] = field(default_factory=dict)
    slow_until: dict[str, float] = field(default_factory=dict)
    quiet: set[str] = field(default_factory=set)

    def step(self) -> None:
        present = set(self.find())
        for gone in set(self.due) - present:
            del self.due[gone]
            self.quiet.discard(gone)
        code = pack_code(self.base)
        for device in sorted(present):
            if self.clock() < self.due.get(device, 0.0):
                continue
            try:
                port = self.open(device)
            except OSError:
                continue  # busy (a flash tool has it), or gone again: next round
            try:
                slow = self.clock() < self.slow_until.get(device, 0.0)
                result = hand_over(self.link(port), self.store, self.base, code, slow=slow)
                self.due[device] = self.clock() + self.every_s
                nothing = bool(result.hat) and not result.copied and not result.left and not result.cleared_through
                if not (nothing and device in self.quiet):  # a round with nothing new is said once
                    LOG.info(str(result) if result.hat else f"{device} isn't a hat; left alone")
                self.quiet.add(device) if nothing else self.quiet.discard(device)
            except (HatError, KeyError, TypeError, ValueError) as e:  # a reply this code didn't expect is a failure too
                self.due[device] = self.clock() + (self.gone_retry_s if isinstance(e, HatGone) else self.retry_s)
                LOG.warning(f"{device}: {e}. Nothing was cleared from the hat; trying again soon.")
                if "no answer" in str(e) and self.clock() >= self.slow_until.get(device, 0.0):
                    self.slow_until[device] = self.clock() + SLOW_FOR_S
                    LOG.warning(f"{device}: copying the slower, steadier way for the next hour")
            finally:
                port.close()


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pack-hat-link", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--once", action="store_true", help="look once, hand over what's plugged in, and exit")
    args = ap.parse_args(argv)
    store = Store(cfg.path("paths.state") / "ingest.sqlite3")
    watcher = Watcher(store, thinking_hat.root(), float(cfg.get("ingest.thinking_hat_every_s")))
    if args.once:
        watcher.step()
        return
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    LOG.info(f"watching USB for Thinking Hats; a hat left plugged in hands over every {watcher.every_s:.0f} s")
    while not stop.is_set():
        watcher.step()
        stop.wait(3.0)
