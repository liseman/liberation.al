"""The Thinking Hat source: a head-worn recorder (sound all the time, a photo a second) whose card is copied to this
machine in blocks, polled by `pack-ingest poll`.

The hat link (`ingest/hat_link.py`, `pack-hat-link`) copies each finished block off a plugged-in hat into
`<paths.ingest>/thinking_hat/<hat>/blocks/<ring>-<gen>.bin`. A block is the hat's own format: a header sector, then
records (a JPEG, a run of IMA ADPCM sound, or a line of the hat's event log), each stamped with microseconds since
the hat booted. The event log carries the wall clock ("time unix_ms= us="), so every record has a real time.

Each poll turns the oldest waiting blocks into media beside them, under `<hat>/media/`, and writes a manifest
(`<ring>-<gen>.json`) naming what the block became. One file per stretch the hat ran without a restart:

- sound and photos: a Matroska file with the photos as H.264 at one frame a second and the sound as FLAC, both
  starting at the same instant. The hat doesn't store a photo that matches the last one it kept, so a kept photo is
  held until the next one; every kept photo is a keyframe and the held seconds cost almost nothing.
- sound only (photos switched off on the hat): a FLAC file.

Those files are what the source lists. Each goes through the pipeline onto the hat's own streams,
`thinking-hat-<hat>.video_v1` and `.audio_v1`, at the time it was recorded, like a Wyze segment. A block is deleted
once everything it became has been handed over; its manifest stays, since the hat link reads the manifests to tell
the hat which blocks it may clear from its card (`safe_through`): only blocks whose media finished ingesting.
The link copies the newest block first, so blocks can arrive out of order; the clock points of one boot are kept
in the source's state and date every block of that boot, whichever arrives first.

A stretch whose clock the hat never set (no "time" line in this block or an earlier one of the same boot) waits
`CLOCK_WAIT_S` for a later block to date it, then is placed to end when its block was copied.
"""

import datetime as dt
import json
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from liberational import config as cfg
from liberational import logs
from liberational.ingest import media
from liberational.ingest.pipeline import stream_name
from liberational.ingest.sources import NotConfigured, RemoteItem, SourceState, Status
from liberational.ingest.store import Store

LOG = logs.get("ingest-hat")
NAME = "thinking_hat"

SECTOR = 512
SLOT_MAGIC = b"TCAPSLOT"
REC_MAGIC = 0x31524354  # "TCR1"
REC_JPEG, REC_ADPCM, REC_EVENT = 1, 2, 3
_SLOT = struct.Struct("<8sIIIIIIqI16sI")
_REC = struct.Struct("<IBBHIIIIqIIQIIII")

ADPCM_BLOCK = 256  # bytes: one IMA ADPCM block
ADPCM_SAMPLES = 505  # samples a block decodes to
SILENT_BLOCK = b"\0" * ADPCM_BLOCK  # predictor 0, step 0, zero nibbles: silence
AUDIO_RATE = 16000

FPS = 1  # the hat takes a photo a second
BLOCKS_PER_POLL = 6  # converted per poll, so one poll of a long backlog still ends
CLOCK_WAIT_S = 600.0  # how long an undated stretch waits for a later block to date it
MIN_UNIX_MS = 1_700_000_000_000  # a clock before this was never set
BLOCK_NAME = re.compile(r"([0-9a-f]{8})-(\d{8})\.bin")
MEDIA_NAME = re.compile(r"\d{8}-\d{6}Z-[0-9a-f]{8}-\d{8}-\d+\.(mkv|flac)")


class BadBlock(ValueError):
    """A file that isn't one of the hat's blocks."""


@dataclass(frozen=True)
class Record:
    kind: int
    session: int  # one per boot of the hat
    t_us: int  # microseconds since that boot
    aux0: int  # a JPEG's frame number, or the first sample of a run of sound
    aux1: int  # the sound's sample rate
    payload: bytes


@dataclass(frozen=True)
class Block:
    ring: int
    gen: int
    records: list[Record]


def read_block(buf: bytes) -> Block:
    """The records of one block, in the order the hat wrote them. A record that fails a checksum ends the block:
    only the last record before a power cut can be torn."""
    if len(buf) < _SLOT.size:
        raise BadBlock("too short to be a block")
    magic, version, ring, gen, _session, _index, _flags, _t_us, _fw, _reserved, crc = _SLOT.unpack_from(buf, 0)
    if magic != SLOT_MAGIC or version != 1 or zlib.crc32(buf[:60]) != crc:
        raise BadBlock("no block header")
    return Block(ring, gen, list(_records(buf, ring, gen)))


def _records(buf: bytes, ring: int, gen: int) -> Iterator[Record]:
    view = memoryview(buf)
    pos = SECTOR
    while pos + _REC.size <= len(buf):
        (magic, kind, _flags, header, rec_ring, rec_gen, session, _seq, t_us, size, payload_crc, aux0, aux1, _aux2,
         _aux3, header_crc) = _REC.unpack_from(buf, pos)  # fmt: skip
        if magic != REC_MAGIC or header != _REC.size or rec_ring != ring or rec_gen != gen:
            return
        end = pos + _REC.size + size
        if zlib.crc32(view[pos : pos + 60]) != header_crc or end > len(buf):
            return
        payload = bytes(view[pos + _REC.size : end])
        if zlib.crc32(payload) != payload_crc:
            return
        yield Record(kind, session, t_us, aux0, aux1, payload)
        pos += (_REC.size + size + SECTOR - 1) // SECTOR * SECTOR


def build_block(ring: int, gen: int, records: Iterable[tuple[int, int, int, int, int, bytes]]) -> bytes:
    """The inverse of `read_block`, for tests and tools: records are (kind, session, t_us, aux0, aux1, payload)."""
    head = _SLOT.pack(SLOT_MAGIC, 1, ring, gen, 0, 0, 0, 0, 0, b"\0" * 16, 0)
    out = bytearray(head[:60] + struct.pack("<I", zlib.crc32(head[:60])))
    out += b"\0" * (SECTOR - len(out))
    for seq, (kind, session, t_us, aux0, aux1, payload) in enumerate(records):
        rec = _REC.pack(
            REC_MAGIC, kind, 0, _REC.size, ring, gen, session, seq, t_us, len(payload), zlib.crc32(payload),
            aux0, aux1, 0, 0, 0,
        )  # fmt: skip
        whole = rec[:60] + struct.pack("<I", zlib.crc32(rec[:60])) + payload
        out += whole + b"\0" * (-len(whole) % SECTOR)
    return bytes(out)


# ---- the hat's clock and its private places, from its event log

_KV = re.compile(r"(\w+)=(\S+)")


def _event(text: str) -> tuple[str, dict[str, str]]:
    """'hold start reason=place back_us=12' as ('hold start', {'reason': 'place', 'back_us': '12'})."""
    fields = dict(_KV.findall(text))
    return re.sub(r"\s+", " ", _KV.sub("", text)).strip().rstrip(":"), fields


def _int(raw: str | None) -> int | None:
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def clock_points(records: Iterable[Record]) -> list[tuple[int, int]]:
    """Every (microseconds since boot, Unix milliseconds) pair these event records give, for one boot."""
    out = []
    for r in records:
        if r.kind != REC_EVENT:
            continue
        head, kv = _event(r.payload.decode("utf-8", "replace"))
        unix_ms = _int(kv.get("unix_ms"))
        if unix_ms is None or unix_ms < MIN_UNIX_MS:
            continue
        if head == "time" and (us := _int(kv.get("us"))) is not None:
            out.append((us, unix_ms))
        elif head == "status":
            out.append((r.t_us, unix_ms))
    return out


def wall_time(points: list[tuple[int, int]], t_us: int) -> float:
    """The Unix time of `t_us`, from the latest clock point at or before it (the first covers anything earlier)."""
    us, ms = points[0]
    for p in points:
        if p[0] <= t_us:
            us, ms = p
    return ms / 1000.0 + (t_us - us) / 1e6


def private_spans(records: Iterable[Record]) -> list[tuple[int, int]]:
    """Stretches (in microseconds since boot) to throw away: what the hat recorded between its last clear look
    around and noticing it was somewhere its wearer marked private."""
    out = []
    for r in records:
        if r.kind != REC_EVENT:
            continue
        head, kv = _event(r.payload.decode("utf-8", "replace"))
        back = _int(kv.get("back_us"))
        if head == "hold start" and back is not None and back > 0:
            out.append((back, r.t_us))
    return out


def _private(t_us: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= t_us <= b for a, b in spans)


# ---- one boot's part of a block, as media


@dataclass
class Stretch:
    """What one block holds of one boot of the hat: its photos and its sound, on the boot's own clock."""

    session: int
    photos: list[tuple[int, bytes]] = field(default_factory=list)  # (t_us, JPEG)
    sound: list[tuple[int, int, bytes]] = field(default_factory=list)  # (first sample, t_us, ADPCM blocks)
    rate: int = AUDIO_RATE
    last_us: int = 0


def stretches(block: Block) -> tuple[dict[int, Stretch], dict[int, list[tuple[int, int]]]]:
    """A block's records by boot, private stretches left out, and the clock points each boot's events give."""
    by_session: dict[int, list[Record]] = {}
    for r in block.records:
        by_session.setdefault(r.session, []).append(r)
    out: dict[int, Stretch] = {}
    clocks: dict[int, list[tuple[int, int]]] = {}
    for session, records in by_session.items():
        clocks[session] = clock_points(records)
        hidden = private_spans(records)
        s = Stretch(session)
        for r in records:
            s.last_us = max(s.last_us, r.t_us)
            if _private(r.t_us, hidden):
                continue
            if r.kind == REC_JPEG and r.payload:
                s.photos.append((r.t_us, r.payload))
            elif r.kind == REC_ADPCM and len(r.payload) >= ADPCM_BLOCK:
                s.sound.append((r.aux0, r.t_us, r.payload))
                s.rate = r.aux1 or AUDIO_RATE
        if s.photos or s.sound:
            out[session] = s
    return out, clocks


def stitch(sound: list[tuple[int, int, bytes]]) -> tuple[bytes, int]:
    """One run of ADPCM blocks from a stretch's sound records, and the boot time (t_us) of its first sample. A gap
    (records the hat dropped) becomes silence, so sample n is always n / rate seconds after the first."""
    runs = sorted(sound)
    if not runs:
        return b"", 0
    pos, t0 = runs[0][0], runs[0][1]
    out = bytearray()
    for first, _t_us, payload in runs:
        if first > pos:
            missing = (first - pos) // ADPCM_SAMPLES
            out += SILENT_BLOCK * missing
            pos += missing * ADPCM_SAMPLES
        if first < pos:
            continue  # a record written twice
        whole = len(payload) // ADPCM_BLOCK * ADPCM_BLOCK
        out += payload[:whole]
        pos += whole // ADPCM_BLOCK * ADPCM_SAMPLES
    return bytes(out), t0


def adpcm_wav(blocks: bytes, rate: int) -> bytes:
    """`blocks` as an IMA ADPCM WAV file, which ffmpeg reads."""
    samples = len(blocks) // ADPCM_BLOCK * ADPCM_SAMPLES
    fmt = struct.pack("<HHIIHHHH", 0x11, 1, rate, rate * ADPCM_BLOCK // ADPCM_SAMPLES, ADPCM_BLOCK, 4, 2, ADPCM_SAMPLES)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", 4) + struct.pack("<I", samples)
        + b"data" + struct.pack("<I", len(blocks)) + blocks
    )  # fmt: skip
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _ffmpeg(args: list[str], dst: Path) -> None:
    try:
        out = subprocess.run(
            [media.tool("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args, str(dst)],
            capture_output=True,
            text=True,
            timeout=media.FFMPEG_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        dst.unlink(missing_ok=True)
        raise media.MediaError("ffmpeg took too long") from e
    if out.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        lines = [ln.strip() for ln in (out.stderr or "").splitlines() if ln.strip()]
        raise media.MediaError(f"ffmpeg couldn't convert it: {lines[-1][:300] if lines else 'no reason given'}")


def write_media(s: Stretch, dst: Path) -> tuple[Path, int]:
    """Writes the stretch as one file (`dst` with `.mkv`, or `.flac` when it has no photos) and returns it with the
    boot time (t_us) its first frame and first sample sit at. Photos and sound start together: whichever begins
    later is led in (silence, or the first photo held)."""
    blocks, sound_us = stitch(s.sound)
    photos = sorted(s.photos)
    start_us = min([t for t, _ in photos[:1]] + ([sound_us] if blocks else []))
    if blocks and sound_us > start_us:  # silence up to the first sample, to the nearest ADPCM block
        lead = round((sound_us - start_us) / 1e6 * s.rate / ADPCM_SAMPLES)
        blocks = SILENT_BLOCK * lead + blocks
    with tempfile.TemporaryDirectory(prefix="hat-", dir=dst.parent) as tmp:
        work = Path(tmp)
        sound_in: list[str] = []
        if blocks:
            (work / "sound.wav").write_bytes(adpcm_wav(blocks, s.rate))
            sound_in = ["-i", str(work / "sound.wav")]
        sound_out = ["-ac", "1", "-ar", str(media.AUDIO_RATE), "-sample_fmt", "s16", "-c:a", "flac"]
        if not photos:
            out = dst.with_suffix(".flac")
            _ffmpeg([*sound_in, *sound_out], out)
            return out, start_us
        end_us = max(s.last_us, photos[-1][0]) + 1_000_000
        lines, keys = ["ffconcat version 1.0"], []
        for i, (t_us, jpeg) in enumerate(photos):
            (work / f"{i:06d}.jpg").write_bytes(jpeg)
            shown_from = start_us if i == 0 else t_us
            until = photos[i + 1][0] if i + 1 < len(photos) else end_us
            lines += [f"file '{i:06d}.jpg'", f"duration {max(until - shown_from, 1) / 1e6:.6f}"]
            keys.append(f"{(shown_from - start_us) / 1e6:.3f}")
        lines.append(f"file '{len(photos) - 1:06d}.jpg'")  # the concat reader needs the last file named twice
        (work / "photos.txt").write_text("\n".join(lines) + "\n")
        out = dst.with_suffix(".mkv")
        _ffmpeg(
            [
                "-f", "concat", "-safe", "0", "-i", str(work / "photos.txt"), *sound_in,
                "-map", "0:v:0", *(["-map", "1:a:0"] if blocks else []),
                "-fps_mode", "cfr", "-r", str(FPS),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                # A keyframe where each kept photo starts and nowhere else: the held seconds are nearly free, and
                # whatever reads keyframes reads exactly the photos the hat kept.
                "-force_key_frames", ",".join(keys), "-sc_threshold", "0", "-g", "100000",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p",
                *(sound_out if blocks else []),
            ],
            out,
        )  # fmt: skip
        return out, start_us


# ---- the source


def root() -> Path:
    return cfg.path("paths.ingest") / "thinking_hat"


def filed_as(hat: str) -> str:
    """The hat whose folder and streams `hat`'s recordings go to: itself, unless `ingest.thinking_hat_replaces` says
    it took another hat's place ("new=old"). A replacement's recordings then continue the old hat's streams. Its
    blocks sit beside the old hat's without clashing, since each card names its blocks with its own id."""
    mine = stream_name(hat)
    for pair in cfg.get("ingest.thinking_hat_replaces"):
        new, sep, old = str(pair).partition("=")
        if sep and stream_name(new) == mine and old.strip():
            return old.strip()
    return hat


def hat_stream(hat: str) -> str:
    return f"thinking-hat-{stream_name(hat)}"


def block_path(base: Path, hat: str, ring: int, gen: int) -> Path:
    """Where the hat link puts a copied block."""
    return base / stream_name(hat) / "blocks" / f"{ring:08x}-{gen:08d}.bin"


def _manifest(block: Path) -> Path:
    return block.with_suffix(".json")


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None


def _key(hat_dir: Path, name: str) -> str:
    return f"{hat_dir.name}/{name}"


def finished(store: Store, base: Path, hat: str, ring: int, gen: int) -> bool:
    """Whether block `gen` has been converted and everything it became finished ingesting."""
    folder = base / stream_name(hat) / "blocks"
    manifest = _read_manifest(folder / f"{ring:08x}-{gen:08d}.json")
    if manifest is None:
        return False
    for name in manifest.get("media", []):
        item_id = store.seen_item(NAME, _key(folder.parent, str(name)))
        item = store.get(item_id) if item_id is not None else None
        if item is None or item.status != "done":
            return False
    return True


def safe_through(store: Store, base: Path, hat: str, ring: int, on_hat: Iterable[int]) -> int:
    """The newest block the hat may clear from its card, given the blocks it holds (`on_hat`). The hat clears
    everything up to the block it's told, so that block and every older one it still holds must have finished
    ingesting here. 0 when its oldest hasn't. A block that failed to ingest, or wasn't copied yet (the link copies
    the newest first), holds the line: its recording exists nowhere else."""
    safe = 0
    for gen in sorted(on_hat):
        if not finished(store, base, hat, ring, gen):
            break
        safe = gen
    return safe


@dataclass
class ThinkingHatSource:
    root: Path
    now: Callable[[], float] = time.time
    name: str = NAME
    label: str = "Thinking Hat"
    ongoing: bool = True

    @classmethod
    def from_config(cls) -> ThinkingHatSource:
        return cls(root=root())

    def hats(self) -> list[Path]:
        return sorted(p for p in self.root.iterdir() if p.is_dir()) if self.root.is_dir() else []

    def status(self) -> Status:
        hats = self.hats()
        if not hats:
            return Status(
                False,
                "No hat has handed anything over yet. Turn on the Thinking Hat link service and plug a hat in by USB.",
            )
        waiting = sum(1 for h in hats for _ in (h / "blocks").glob("*.bin"))
        names = ", ".join(h.name for h in hats)
        return Status(True, f"{len(hats)} hat(s): {names}" + (f"; {waiting} block(s) waiting" if waiting else ""))

    def _convert(self, hat_dir: Path, block_file: Path, state: SourceState) -> bool:
        """Turns one block into media and a manifest. False when it has to wait for its clock."""
        m = BLOCK_NAME.fullmatch(block_file.name)
        if m is None:
            return True
        try:
            block = read_block(block_file.read_bytes())
        except BadBlock as e:
            LOG.warning(f"{hat_dir.name}: {block_file.name} isn't a block ({e}); set aside")
            block_file.rename(block_file.with_suffix(".bad"))
            return True
        parts, found = stretches(block)
        saved = state.get()
        clocks: dict[str, list[list[int]]] = saved.setdefault("clocks", {})
        for session, points in found.items():
            if points:
                key = f"{hat_dir.name}:{block.ring:08x}:{session}"
                merged = sorted({(int(a), int(b)) for a, b in [*clocks.get(key, []), *points]})
                clocks[key] = [[a, b] for a, b in merged][-64:]
        undated = [s for s in parts if not clocks.get(f"{hat_dir.name}:{block.ring:08x}:{s}")]
        copied_at = block_file.stat().st_mtime
        if undated and self.now() - copied_at < CLOCK_WAIT_S:
            state.put(saved)
            return False
        media_dir = hat_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        made: list[dict[str, Any]] = []
        for session, part in sorted(parts.items()):
            points = [(int(a), int(b)) for a, b in clocks.get(f"{hat_dir.name}:{block.ring:08x}:{session}", [])]
            tmp = media_dir / f".{block.ring:08x}-{block.gen:08d}-{session}.part"
            path, start_us = write_media(part, tmp)
            if points:
                start = wall_time(points, start_us)
            else:  # never dated: placed so it ends when the block was copied
                start = copied_at - (part.last_us - start_us) / 1e6
            stamp = dt.datetime.fromtimestamp(start, dt.UTC).strftime("%Y%m%d-%H%M%S")
            final = media_dir / f"{stamp}Z-{block.ring:08x}-{block.gen:08d}-{session}{path.suffix}"
            path.replace(final)
            made.append({"name": final.name, "start": start, "dated": bool(points)})
        state.put(saved)
        manifest = {"media": [x["name"] for x in made], "parts": made}
        tmp_manifest = _manifest(block_file).with_suffix(".json.part")
        tmp_manifest.write_text(json.dumps(manifest))
        tmp_manifest.replace(_manifest(block_file))
        LOG.info(f"{hat_dir.name}: block {block.gen} became {len(made)} file(s)")
        return True

    def list_new(self, state: SourceState) -> list[RemoteItem]:
        hats = self.hats()
        if not hats:
            raise NotConfigured("no Thinking Hat has handed anything over yet")
        if not shutil.which("ffmpeg"):
            raise NotConfigured("ffmpeg isn't installed (mise install)")
        items: list[RemoteItem] = []
        budget = BLOCKS_PER_POLL
        for hat_dir in hats:
            blocks = hat_dir / "blocks"
            for block_file in sorted(blocks.glob("*.bin")):
                manifest = _read_manifest(_manifest(block_file))
                if manifest is None:
                    if budget <= 0:
                        break
                    try:
                        if not self._convert(hat_dir, block_file, state):
                            continue  # waiting for its clock; later blocks may still convert, and may date it
                    except (media.MediaError, OSError) as e:
                        LOG.warning(f"{hat_dir.name}: couldn't convert {block_file.name}: {e}")
                        continue
                    budget -= 1
                    manifest = _read_manifest(_manifest(block_file))
                names = [str(n) for n in (manifest or {}).get("media", [])]
                if manifest is not None and all(state.seen(_key(hat_dir, n)) for n in names):
                    block_file.unlink(missing_ok=True)  # everything it became has been handed over
            starts: dict[str, float] = {}
            for manifest_file in blocks.glob("*.json"):
                for part in (_read_manifest(manifest_file) or {}).get("parts", []):
                    starts[str(part.get("name"))] = float(part.get("start") or 0.0)
            for path in sorted((hat_dir / "media").glob("*")) if (hat_dir / "media").is_dir() else []:
                if not MEDIA_NAME.fullmatch(path.name) or state.seen(_key(hat_dir, path.name)):
                    continue
                items.append(
                    RemoteItem(
                        key=_key(hat_dir, path.name),
                        name=f"{hat_dir.name} {path.name}",
                        taken_at=starts.get(path.name),
                        stream=hat_stream(hat_dir.name),
                        extra={"path": str(path)},
                    )
                )
        return items

    def fetch(self, item: RemoteItem, into: Path) -> Path:
        """The converted file itself: it's already on this machine (the pipeline moves it out of the hat's folder)."""
        path = Path(str(item.extra.get("path", "")))
        if not path.is_file() or not MEDIA_NAME.fullmatch(path.name) or self.root not in path.resolve().parents:
            raise FileNotFoundError(f"no hat recording at {path}")
        return path
