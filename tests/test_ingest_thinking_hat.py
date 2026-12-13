"""The Thinking Hat source and the hat link: the hat's block format, its clock, what a block becomes, which blocks
the hat may clear, and the cable hand-over against a fake hat (ffmpeg for real; a fake registrar for the broker)."""

import base64
import io
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import pytest
from PIL import Image

from liberational import config
from liberational.ingest import hat_link, runner
from liberational.ingest import sources as src
from liberational.ingest.pipeline import Pipeline
from liberational.ingest.sources import thinking_hat as hat
from liberational.ingest.store import Store

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
RING = 0xC0DE1234
BOOT_UNIX = 1_790_000_000.0  # the wall time at which the fake hat booted
SEC = 1_000_000


class FakeRegistrar:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def video(self, stream, path, start, fps):
        self.calls.append(("video", stream, start, fps))
        return f"chunk-{len(self.calls)}"

    def audio(self, stream, path, start):
        self.calls.append(("audio", stream, start))
        return f"chunk-{len(self.calls)}"


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "state" / "ingest.sqlite3")


@pytest.fixture
def base(tmp_path):
    return tmp_path / "ingest" / "thinking_hat"


def jpeg(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), (shade, 40, 200 - shade)).save(out, "JPEG")
    return out.getvalue()


def photo(t_s: float, shade: int = 90, session: int = 1) -> tuple:
    return (hat.REC_JPEG, session, int(t_s * SEC), 0, 0, jpeg(shade))


def sound(first_sample: int, t_s: float, blocks: int = 8, session: int = 1) -> tuple:
    return (hat.REC_ADPCM, session, int(t_s * SEC), first_sample, 16000, hat.SILENT_BLOCK * blocks)


def event(t_s: float, text: str, session: int = 1) -> tuple:
    return (hat.REC_EVENT, session, int(t_s * SEC), 0, 0, text.encode())


def clock(session: int = 1) -> tuple:
    return event(2, f"time unix_ms={int(BOOT_UNIX * 1000) + 2000} us={2 * SEC}", session)


def put_block(base: Path, gen: int, records: list[tuple], hat_id: str = "AB12") -> Path:
    path = hat.block_path(base, hat_id, RING, gen)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hat.build_block(RING, gen, records))
    return path


# ---- the block format, the clock, and private places


def test_a_torn_last_record_ends_the_block_without_losing_the_ones_before():
    whole = hat.build_block(RING, 7, [photo(1), photo(2), photo(3)])
    block = hat.read_block(whole[: len(whole) - 600])  # the power went while the third photo was being written
    assert [r.t_us for r in block.records] == [1 * SEC, 2 * SEC]
    assert (block.ring, block.gen) == (RING, 7)


def test_a_file_that_isnt_a_block_is_refused():
    with pytest.raises(hat.BadBlock):
        hat.read_block(b"\0" * 4096)


def test_a_record_of_another_block_left_in_a_reused_slot_isnt_read():
    stale = hat.build_block(RING, 6, [photo(1), photo(2)])
    fresh = hat.build_block(RING, 7, [photo(9)])
    reused = fresh + stale[len(fresh) :]  # the slot held block 6 before; block 7 overwrote only its start
    assert [r.t_us for r in hat.read_block(reused).records] == [9 * SEC]


def test_a_time_is_read_from_the_latest_clock_point_before_it():
    points = [(2 * SEC, 1_790_000_002_000), (100 * SEC, 1_790_000_105_000)]  # the hat's clock was 5 s slow, then set
    assert hat.wall_time(points, 50 * SEC) == pytest.approx(1_790_000_050.0)
    assert hat.wall_time(points, 110 * SEC) == pytest.approx(1_790_000_115.0)
    assert hat.wall_time(points, 1 * SEC) == pytest.approx(1_790_000_001.0)  # before the first point: counted back


def test_a_clock_the_hat_never_set_gives_no_point():
    records = hat.read_block(hat.build_block(RING, 1, [event(5, "time unix_ms=12000 us=5000000")])).records
    assert hat.clock_points(records) == []


def test_what_was_recorded_on_the_way_into_a_private_place_is_left_out():
    records = [photo(10), photo(20), photo(30), event(31, f"hold start reason=place back_us={15 * SEC}"), photo(40)]
    parts, _clocks = hat.stretches(hat.read_block(hat.build_block(RING, 1, records)))
    assert [t for t, _ in parts[1].photos] == [10 * SEC, 40 * SEC]


def test_dropped_sound_becomes_silence_so_later_samples_keep_their_time():
    one = b"\x01" * hat.ADPCM_BLOCK
    blocks, t0 = hat.stitch([(0, 5 * SEC, one * 2), (hat.ADPCM_SAMPLES * 5, 9 * SEC, one)])  # blocks 2, 3, 4 lost
    assert t0 == 5 * SEC
    assert blocks == one * 2 + hat.SILENT_BLOCK * 3 + one


def test_sound_written_twice_is_kept_once():
    one = b"\x01" * hat.ADPCM_BLOCK
    blocks, _ = hat.stitch([(0, 0, one * 2), (0, 0, one * 2), (hat.ADPCM_SAMPLES * 2, 0, one)])
    assert blocks == one * 3


# ---- what a block becomes


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def keyframes(path: Path) -> list[float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries",
         "frame=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )  # fmt: skip
    return [float(x.strip(",")) for x in out.stdout.split()]


@needs_ffmpeg
def test_a_block_becomes_one_file_whose_keyframes_are_the_photos_the_hat_kept(base, store):
    # The hat kept a photo at 10 s and 11 s, then nothing changed in front of it until 40 s. Sound runs from 10 s.
    put_block(base, 5, [clock(), photo(10), sound(0, 10, blocks=64), photo(11, 120), photo(40, 30)])
    source = hat.ThinkingHatSource(base)
    [item] = source.list_new(src.SourceState(store, "thinking_hat"))
    assert item.stream == "thinking-hat-ab12"
    assert item.taken_at == pytest.approx(BOOT_UNIX + 10)
    path = source.fetch(item, base)
    info = probe(path)
    assert sorted(s["codec_name"] for s in info["streams"]) == ["flac", "h264"]
    assert keyframes(path) == pytest.approx([0.0, 1.0, 30.0])  # held seconds aren't keyframes
    assert float(info["format"]["duration"]) == pytest.approx(31.0, abs=1.5)


@needs_ffmpeg
def test_sound_that_starts_after_the_first_photo_is_led_in_with_silence(base, store):
    put_block(base, 5, [clock(), photo(10), photo(11), sound(0, 13, blocks=32)])  # 32 blocks: 1.01 s of sound
    source = hat.ThinkingHatSource(base)
    [item] = source.list_new(src.SourceState(store, "thinking_hat"))
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source.fetch(item, base)), "-map", "0:a:0", "-f", "s16le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    lead = 3.0  # the photos begin at 10 s, the sound at 13 s
    assert len(pcm) / 2 / 16000 == pytest.approx(lead + 1.01, abs=0.05)
    assert item.taken_at == pytest.approx(BOOT_UNIX + 10)


@needs_ffmpeg
def test_a_hat_with_photos_switched_off_gives_a_sound_file(base, store):
    put_block(base, 5, [clock(), sound(0, 10, blocks=32)])
    source = hat.ThinkingHatSource(base)
    [item] = source.list_new(src.SourceState(store, "thinking_hat"))
    assert source.fetch(item, base).suffix == ".flac"


@needs_ffmpeg
def test_a_restart_inside_a_block_makes_two_files_each_at_its_own_time(base, store):
    later = event(1, f"time unix_ms={int((BOOT_UNIX + 3600) * 1000)} us=0", session=2)
    put_block(base, 5, [clock(), photo(10), photo(11), later, photo(5, session=2), photo(6, session=2)])
    items = hat.ThinkingHatSource(base).list_new(src.SourceState(store, "thinking_hat"))
    assert sorted(i.taken_at or 0.0 for i in items) == pytest.approx([BOOT_UNIX + 10, BOOT_UNIX + 3605])


@needs_ffmpeg
def test_a_later_block_of_the_same_boot_is_dated_by_the_clock_an_earlier_one_gave(base, store):
    state = src.SourceState(store, "thinking_hat")
    source = hat.ThinkingHatSource(base)
    put_block(base, 5, [clock(), photo(10), photo(11)])
    source.list_new(state)
    put_block(base, 6, [photo(500), photo(501)])  # no clock line of its own
    items = source.list_new(state)
    assert max(i.taken_at or 0.0 for i in items) == pytest.approx(BOOT_UNIX + 500)


@needs_ffmpeg
def test_an_undated_block_waits_for_a_clock_then_is_placed_by_when_it_was_copied(base, store):
    block = put_block(base, 5, [photo(10), photo(11), photo(70)])
    copied = block.stat().st_mtime
    state = src.SourceState(store, "thinking_hat")
    assert hat.ThinkingHatSource(base, now=lambda: copied + 60).list_new(state) == []
    [item] = hat.ThinkingHatSource(base, now=lambda: copied + hat.CLOCK_WAIT_S + 1).list_new(state)
    assert item.taken_at == pytest.approx(copied - 60)  # the 60 s it covers end when it was copied


def test_a_file_that_isnt_a_block_is_set_aside_and_doesnt_stop_the_poll(base, store, monkeypatch):
    monkeypatch.setattr(hat.shutil, "which", lambda _name: "ffmpeg")
    bad = hat.block_path(base, "AB12", RING, 5)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not a block")
    assert hat.ThinkingHatSource(base).list_new(src.SourceState(store, "thinking_hat")) == []
    assert not bad.exists() and bad.with_suffix(".bad").exists()


def test_a_source_no_hat_has_reached_says_so(base, store):
    source = hat.ThinkingHatSource(base)
    assert not source.status().configured and not source.status().later
    with pytest.raises(src.NotConfigured):
        source.list_new(src.SourceState(store, "thinking_hat"))


def test_a_path_outside_the_hats_folder_is_never_fetched(base, tmp_path):
    outside = tmp_path / "20261101-083000Z-c0de1234-00000005-1.mkv"
    outside.write_bytes(b"x")
    item = src.RemoteItem(key="ab12/x", name="x", extra={"path": str(outside)})
    with pytest.raises(FileNotFoundError):
        hat.ThinkingHatSource(base).fetch(item, tmp_path)


@needs_ffmpeg
def test_a_polled_block_is_registered_on_the_hats_streams_at_its_own_time_and_then_deleted(base, store, tmp_path):
    block = put_block(base, 5, [clock(), photo(10), sound(0, 10, blocks=32), photo(11, 120)])
    fake = FakeRegistrar()
    pipe = Pipeline(store, tmp_path / "ingest", fake, now=lambda: 1_900_000_000.0)
    source = hat.ThinkingHatSource(base)
    result = runner.poll_source(pipe, source)
    assert (result.new, result.done, result.failed) == (1, 1, 0)
    assert sorted(fake.calls) == [
        ("audio", "thinking-hat-ab12", pytest.approx(BOOT_UNIX + 10)),
        ("video", "thinking-hat-ab12", pytest.approx(BOOT_UNIX + 10), 1.0),
    ]
    assert block.exists()  # still here until a later poll sees everything it became was handed over
    assert runner.poll_source(pipe, source).new == 0
    assert not block.exists() and block.with_suffix(".json").exists()


# ---- which blocks the hat may clear


def manifest(base: Path, gen: int, names: list[str]) -> None:
    path = hat.block_path(base, "AB12", RING, gen).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"media": names}))


def ingested(store: Store, name: str, status: str) -> None:
    item, _ = store.add(sha256=name, source="thinking_hat", source_key=f"ab12/{name}", name=name, original="x",
                        stream="thinking-hat-ab12", added_ts=0.0)  # fmt: skip
    store.update(item.id, status=status)
    store.mark_seen("thinking_hat", f"ab12/{name}", item.id)


def test_a_hat_may_clear_only_through_the_last_block_whose_recordings_all_finished(base, store):
    manifest(base, 5, ["a.mkv"])
    manifest(base, 6, ["b.mkv", "c.mkv"])
    manifest(base, 7, ["d.mkv"])
    for name, status in [("a.mkv", "done"), ("b.mkv", "done"), ("c.mkv", "failed"), ("d.mkv", "done")]:
        ingested(store, name, status)
    assert hat_safe(base, store, [5, 6, 7]) == 5  # block 6 has a failed part, and 7 comes after it


def test_an_older_block_not_copied_yet_holds_back_the_newer_ones_already_ingested(base, store):
    manifest(base, 7, ["d.mkv"])  # the newest was copied first
    ingested(store, "d.mkv", "done")
    assert hat_safe(base, store, [5, 6, 7]) == 0  # clearing through 7 would take 5 and 6 with it


def test_a_block_still_waiting_to_be_converted_holds_back_the_ones_after_it(base, store):
    manifest(base, 5, ["a.mkv"])
    ingested(store, "a.mkv", "done")
    hat.block_path(base, "AB12", RING, 6).write_bytes(b"waiting")
    manifest(base, 7, ["d.mkv"])
    ingested(store, "d.mkv", "done")
    assert hat_safe(base, store, [5, 6, 7]) == 5


def test_blocks_the_hat_no_longer_holds_dont_count(base, store):
    manifest(base, 7, ["d.mkv"])
    ingested(store, "d.mkv", "done")
    assert hat_safe(base, store, [7]) == 7  # 5 and 6 were cleared from the card long ago


def test_a_block_that_held_nothing_to_keep_counts_as_finished(base, store):
    manifest(base, 5, [])
    assert hat_safe(base, store, [5]) == 5


def test_nothing_may_be_cleared_before_anything_was_ingested(base, store):
    manifest(base, 5, ["a.mkv"])  # converted, not yet handed over
    assert hat_safe(base, store, [5]) == 0


def hat_safe(base: Path, store: Store, on_hat: list[int]) -> int:
    return hat.safe_through(store, base, "AB12", RING, on_hat)


# ---- the cable hand-over, against a fake hat


class FakeHat:
    """A hat on a serial port: answers the commands the link sends, from `slots` (gen -> block bytes)."""

    def __init__(
        self,
        slots: dict[int, bytes],
        *,
        pack_code: str = "",
        locked: bool = False,
        raw: bool = True,
        hat_id: str = "AB12",
    ) -> None:
        self.slots, self.pack_code, self.locked, self.raw, self.hat_id = dict(slots), pack_code, locked, raw, hat_id
        self.out = bytearray()
        self.commands: list[dict] = []
        self.cleared_through = 0
        self.damage_next_piece = False
        self.silent_from: str | None = None  # a command the hat stops answering at
        self.selected: int | None = None

    def write(self, data: bytes) -> int:
        msg = json.loads(data)
        self.commands.append(msg)
        reply = self.answer(msg)
        if reply is not None:
            self.out += json.dumps({"id": msg["id"], **reply[0]}).encode() + b"\n" + reply[1]
        return len(data)

    def answer(self, msg: dict) -> tuple[dict, bytes] | None:
        cmd, gens = msg["cmd"], sorted(self.slots)
        if cmd == self.silent_from:
            return None
        if cmd == "hello":
            settings = {"pack_on": bool(self.pack_code), "pack_code": self.pack_code}
            return {"re": "hello", "hat": self.hat_id, "locked": self.locked, "settings": settings}, b""
        if cmd == "set":
            self.pack_code = msg["pack_code"]
            return {"ok": True}, b""
        if cmd in ("time", "dock_close"):
            return {"ok": True}, b""
        if msg.get("code") != self.pack_code:
            return {"ok": False, "err": "wrong_pack_code"}, b""
        if cmd == "dock_open":
            extra = {"max_n": 256} if self.raw else {}
            return {"ok": True, "ring": f"{RING:08x}", "slots": len(gens), **extra}, b""  # hex text, as the hat sends
        if cmd == "dock_slot":
            self.selected = msg["i"]
            gen = gens[msg["i"]]
            return {"ok": True, "gen": gen, "sectors": len(self.slots[gen]) // 512}, b""
        if cmd == "dock_read":
            if msg["i"] != self.selected:
                return {"ok": False, "err": "read_failed"}, b""
            data = self.slots[gens[msg["i"]]][msg["at"] * 512 : (msg["at"] + msg["n"]) * 512]
            crc = zlib.crc32(data) & 0x7FFFFFFF
            if self.damage_next_piece:
                self.damage_next_piece = False
                data = bytes([data[0] ^ 0x55]) + data[1:]
            if msg.get("raw"):
                return {"ok": True, "crc": crc, "raw": len(data)}, data + b"\n"
            return {"ok": True, "crc": crc, "b64": base64.b64encode(data).decode()}, b""
        if cmd == "dock_done":
            self.cleared_through = msg["have"]
            return {"ok": True}, b""
        raise AssertionError(f"the link sent a command the hat doesn't have: {cmd}")

    def flush(self) -> None:
        pass

    def readline(self) -> bytes:
        end = self.out.find(b"\n") + 1
        line = bytes(self.out[:end])
        del self.out[:end]
        return line

    def read(self, size: int) -> bytes:
        data = bytes(self.out[:size])
        del self.out[:size]
        return data

    def close(self) -> None:
        pass


def a_block(gen: int, photos: int = 3) -> bytes:
    return hat.build_block(RING, gen, [clock(), *[photo(10 + i) for i in range(photos)]])


def ticking():
    """A clock that moves a second each time it's read, so a wait for an answer that never comes ends."""
    now = [0.0]

    def clock() -> float:
        now[0] += 1.0
        return now[0]

    return clock


def link_to(fake: hat_link.Port) -> hat_link.Link:
    return hat_link.Link(fake, clock=ticking())


def held(base: Path) -> dict[int, bytes]:
    folder = hat.block_path(base, "AB12", RING, 0).parent
    return {int(p.stem.split("-")[1]): p.read_bytes() for p in folder.glob("*.bin")}


@pytest.mark.parametrize("raw", [True, False], ids=["raw-pieces", "base64-pieces"])
def test_a_hand_over_copies_every_block_this_machine_doesnt_hold(base, store, raw):
    slots = {5: a_block(5), 6: a_block(6, photos=300), 7: a_block(7)}
    fake = FakeHat(slots, pack_code="k7", raw=raw)
    result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert (result.hat, result.copied, result.left) == ("AB12", 3, "")
    assert held(base) == slots
    assert result.bytes == sum(len(b) for b in slots.values())


def test_a_hat_that_replaced_another_files_its_blocks_with_the_one_it_replaced(base, store):
    fake = FakeHat({5: a_block(5)}, pack_code="k7", hat_id="CD34")
    with config.override({"ingest": {"thinking_hat_replaces": ["cd34=AB12"]}}):
        result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert (result.hat, result.copied) == ("AB12", 1)
    assert held(base) == {5: a_block(5)}
    assert not (base / "cd34").exists()


def test_a_hat_no_setting_names_files_under_its_own_id(base, store):
    fake = FakeHat({5: a_block(5)}, pack_code="k7", hat_id="CD34")
    with config.override({"ingest": {"thinking_hat_replaces": ["ef56=AB12", "not a pair"]}}):
        result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert result.hat == "CD34"
    assert held(base) == {}
    assert len(list((base / "cd34" / "blocks").glob("*.bin"))) == 1


def test_the_newest_block_is_copied_first_and_an_interrupted_backlog_is_finished_later(base, store):
    slots = {5: a_block(5), 6: a_block(6), 7: a_block(7)}
    fake = FakeHat(slots, pack_code="k7")
    seen_reads: list[int] = []
    real = fake.answer

    def answer(msg):
        if msg["cmd"] == "dock_read":
            seen_reads.append(msg["i"])
            if msg["i"] == 1:
                return None  # the cable is pulled while the second block is being copied
        return real(msg)

    fake.answer = answer
    with pytest.raises(hat_link.HatError):
        hat_link.hand_over(link_to(fake), store, base, "k7")
    assert seen_reads[0] == 2 and set(held(base)) == {7}  # slot 2 is block 7, the newest
    fake.answer = real
    hat_link.hand_over(link_to(fake), store, base, "k7")
    assert held(base) == slots


def test_a_second_hand_over_copies_only_what_is_new(base, store):
    fake = FakeHat({5: a_block(5), 6: a_block(6)}, pack_code="k7")
    hat_link.hand_over(link_to(fake), store, base, "k7")
    fake.slots[7] = a_block(7)
    fake.commands.clear()
    result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert result.copied == 1
    assert {c["i"] for c in fake.commands if c["cmd"] == "dock_read"} == {2}


def test_a_piece_that_arrives_damaged_is_read_again(base, store):
    fake = FakeHat({5: a_block(5)}, pack_code="k7")
    fake.damage_next_piece = True
    hat_link.hand_over(link_to(fake), store, base, "k7")
    assert held(base) == {5: a_block(5)}


def test_a_new_hat_is_given_this_machines_code_before_anything_is_copied(base, store):
    fake = FakeHat({5: a_block(5)})
    result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert fake.pack_code == "k7" and result.copied == 1


def test_a_locked_hat_is_left_alone(base, store):
    fake = FakeHat({5: a_block(5)}, locked=True)
    result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert "PIN" in result.left and held(base) == {}
    assert [c["cmd"] for c in fake.commands] == ["hello"]


def test_something_on_usb_that_isnt_a_hat_is_left_alone(base, store):
    class NotAHat(FakeHat):
        def answer(self, msg):
            return {"re": "error"}, b""

    assert hat_link.hand_over(link_to(NotAHat({})), store, base, "k7").hat == ""


def test_a_hat_is_told_to_clear_only_what_finished_ingesting(base, store):
    fake = FakeHat({5: a_block(5), 6: a_block(6)}, pack_code="k7")
    hat_link.hand_over(link_to(fake), store, base, "k7")
    assert fake.cleared_through == 0  # copied, but nothing has been ingested yet
    manifest(base, 6, ["b.mkv"])
    ingested(store, "b.mkv", "done")
    hat_link.hand_over(link_to(fake), store, base, "k7")
    assert fake.cleared_through == 0  # the newer block finished first; clearing through it would take block 5 too
    manifest(base, 5, ["a.mkv"])
    ingested(store, "a.mkv", "done")
    result = hat_link.hand_over(link_to(fake), store, base, "k7")
    assert (fake.cleared_through, result.cleared_through) == (6, 6)


def test_a_full_disk_stops_the_copy_and_leaves_the_rest_on_the_hat(base, store):
    fake = FakeHat({5: a_block(5), 6: a_block(6)}, pack_code="k7")
    result = hat_link.hand_over(link_to(fake), store, base, "k7", free_bytes=lambda _p: 1024)
    assert result.copied == 0 and held(base) == {}


def test_a_hat_that_stops_answering_mid_copy_leaves_no_half_block_to_be_read(base, store):
    fake = FakeHat({5: a_block(5)}, pack_code="k7")
    fake.silent_from = "dock_read"
    with pytest.raises(hat_link.HatError, match="no answer"):
        hat_link.hand_over(link_to(fake), store, base, "k7")
    assert held(base) == {}


def test_the_pack_code_is_made_once_and_kept(base):
    first = hat_link.pack_code(base)
    assert len(first) >= 8 and hat_link.pack_code(base) == first


# ---- the watcher


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def watcher(base: Path, store: Store, fakes: dict[str, FakeHat], clock: Clock) -> hat_link.Watcher:
    return hat_link.Watcher(
        store, base, every_s=600.0, find=lambda: sorted(fakes), open=lambda d: fakes[d], link=link_to, clock=clock
    )


def hellos(fake: FakeHat) -> int:
    return sum(1 for c in fake.commands if c["cmd"] == "hello")


def test_a_hat_left_plugged_in_hands_over_again_after_the_interval_and_not_before(base, store):
    fake, clock = FakeHat({5: a_block(5)}, pack_code=hat_link.pack_code(base)), Clock()
    w = watcher(base, store, {"/dev/hat": fake}, clock)
    w.step()
    clock.now += 599
    w.step()
    assert hellos(fake) == 1
    clock.now += 2
    w.step()
    assert hellos(fake) == 2


def test_a_hat_unplugged_and_plugged_back_in_hands_over_at_once(base, store):
    fake, clock = FakeHat({5: a_block(5)}, pack_code=hat_link.pack_code(base)), Clock()
    fakes = {"/dev/hat": fake}
    w = watcher(base, store, fakes, clock)
    w.step()
    fakes.clear()
    w.step()
    fakes["/dev/hat"] = fake
    w.step()
    assert hellos(fake) == 2


def test_after_a_stalled_copy_the_next_try_comes_soon_and_uses_the_slower_pieces(base, store):
    fake, clock = FakeHat({5: a_block(5)}, pack_code=hat_link.pack_code(base)), Clock()
    fake.silent_from = "dock_read"
    w = watcher(base, store, {"/dev/hat": fake}, clock)
    w.step()
    fake.silent_from = None
    fake.commands.clear()
    clock.now += w.retry_s + 1
    w.step()
    reads = [c for c in fake.commands if c["cmd"] == "dock_read"]
    assert reads and all("raw" not in c and c["n"] <= hat_link.PIECE for c in reads)
    assert held(base) == {5: a_block(5)}


def test_a_hat_whose_port_vanished_mid_copy_is_tried_again_within_seconds(base, store):
    class Vanishing(FakeHat):
        gone = True

        def write(self, data: bytes) -> int:
            if self.gone and json.loads(data)["cmd"] == "dock_read":
                raise OSError(6, "Device not configured")
            return super().write(data)

    fake, clock = Vanishing({5: a_block(5)}, pack_code=hat_link.pack_code(base)), Clock()
    w = watcher(base, store, {"/dev/hat": fake}, clock)
    w.step()
    assert held(base) == {}
    fake.gone = False
    clock.now += 4
    w.step()
    assert held(base) == {}
    clock.now += 2
    w.step()
    assert held(base) == {5: a_block(5)}


def test_a_reply_the_link_cant_make_sense_of_is_a_failed_hand_over_not_a_crash(base, store):
    class OddHat(FakeHat):
        def answer(self, msg):
            reply = super().answer(msg)
            return ({"ok": True, "ring": "not hex", "slots": 1}, b"") if msg["cmd"] == "dock_open" else reply

    fake, clock = OddHat({5: a_block(5)}, pack_code=hat_link.pack_code(base)), Clock()
    w = watcher(base, store, {"/dev/hat": fake}, clock)
    w.step()
    assert held(base) == {}
    assert w.due["/dev/hat"] == clock.now + w.retry_s
