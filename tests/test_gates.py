"""Failure-case tests the spec requires before a long run (spec: 'If you must implement the pipeline')."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from emailtopod import master as master_mod
from emailtopod.compare import diff_flags
from emailtopod.plan import validate_plan
from emailtopod.pronounce import apply_edits, validate_edits, _rule_edits
from emailtopod.script import chunk_block
from emailtopod.util import GateError, sha256_file, sha256_text, write_record

BLOCKS = [
    {"block_id": "text-1", "kind": "text", "text": "Hello world.", "content_hash": sha256_text("Hello world.")},
    {"block_id": "image-1", "kind": "image", "content_hash": "abc"},
    {"block_id": "text-2", "kind": "text", "text": "Signature", "content_hash": sha256_text("Signature")},
]
FIGS = {"image-1": {"asset_hash": "abc", "status": "described"}}


def plan():
    return {"decisions": [
        {"block_id": "text-1", "kind": "text", "action": "include", "content_hash": BLOCKS[0]["content_hash"]},
        {"block_id": "image-1", "kind": "image", "action": "include", "content_hash": "abc",
         "spoken_description": "Figure: a chart.", "visual_review": {"asset_hash": "abc"}},
        {"block_id": "text-2", "kind": "text", "action": "exclude", "reason": "Signature",
         "content_hash": BLOCKS[2]["content_hash"]}]}


def test_valid_plan_passes():
    validate_plan(plan(), BLOCKS, FIGS)


@pytest.mark.parametrize("mutate", [
    lambda p: p["decisions"].pop(0),                                          # missing block
    lambda p: p["decisions"].append(copy.deepcopy(p["decisions"][0])),        # repeated block
    lambda p: p["decisions"].reverse(),                                       # reordered
    lambda p: p["decisions"][2].pop("reason"),                                # exclusion without reason
    lambda p: p["decisions"][0].__setitem__("content_hash", "changed"),       # source text changed
    lambda p: p["decisions"][1]["visual_review"].__setitem__("asset_hash", "x"),  # description for other image
])
def test_plan_gate_rejects(mutate):
    p = plan()
    mutate(p)
    with pytest.raises(GateError):
        validate_plan(p, BLOCKS, FIGS)


def test_image_without_description_rejected():
    p = plan()
    p["decisions"][1].pop("spoken_description")
    with pytest.raises(GateError):
        validate_plan(p, BLOCKS, FIGS)


TEXT = {"b": "DNA → RNA → protein, repeats of 15–49 nt, dated 2026-09-29."}


def test_rule_edits_arrows_and_ranges_not_dates():
    edits = _rule_edits("b", TEXT["b"])
    validate_edits(edits, TEXT)
    out = apply_edits(TEXT["b"], edits)
    assert out == "DNA to RNA to protein, repeats of 15 to 49 nt, dated 2026-09-29."


@pytest.mark.parametrize("edit", [
    {"block_id": "b", "start": 0, "end": 3, "original": "RNA", "replacement": "x", "category": "acronym"},   # span mismatch
    {"block_id": "b", "start": 0, "end": 3, "original": "DNA", "replacement": "", "category": "acronym"},    # empty non-URL
    {"block_id": "b", "start": 0, "end": 3, "original": "DNA", "replacement": "x", "category": "rewrite"},  # bad category
    {"block_id": "zz", "start": 0, "end": 3, "original": "DNA", "replacement": "x", "category": "acronym"},  # unknown block
])
def test_invalid_edits_rejected(edit):
    with pytest.raises(GateError):
        validate_edits([edit], TEXT)


def test_overlapping_edits_rejected():
    a = {"block_id": "b", "start": 0, "end": 3, "original": "DNA", "replacement": "D N A", "category": "acronym"}
    b = {"block_id": "b", "start": 2, "end": 5, "original": TEXT["b"][2:5], "replacement": "x", "category": "symbol"}
    with pytest.raises(GateError):
        validate_edits([a, b], TEXT)


def test_chunking_keeps_every_word_and_limit():
    text = ("This is a sentence. " * 60) + ("word " * 200)
    chunks = chunk_block(text.strip(), 600)
    assert " ".join(chunks).split() == text.split()
    assert max(len(c) for c in chunks) <= 600


def test_asr_compare_flags_real_faults_only():
    assert diff_flags("Neighbourhood matters, 3,500 genes.", "Neighborhood matters. 3500 genes") == []
    assert diff_flags("one particularly important enzyme", "one important enzyme")[0]["kind"] == "omission"
    assert diff_flags("around nine hundred and fifty agents", "around 950 agents") == []
    assert diff_flags("bread and butter", "bread butter")[0]["kind"] == "omission"  # ordinary 'and' still counts
    assert diff_flags("M C E D testing is new", "MCED testing is new") == []
    assert diff_flags("a test", "test")[0]["kind"] == "omission"  # lone 'a' is still a word


def _fake_render_episode(tmp: Path, seconds: float = 1.0) -> Path:
    ep = tmp / "ep"
    (ep / "chunks" / "c0001").mkdir(parents=True)
    wav = ep / "chunks" / "c0001" / "take0.wav"
    sf.write(wav, (0.1 * np.sin(np.arange(int(24000 * seconds)) / 10)).astype(np.float32), 24000, subtype="FLOAT")
    write_record(ep / "script.json", "script", {"source_sha256": "s", "episode_fingerprint": "f",
                                                "chunks": [{"chunk_id": "c0001"}]})
    write_record(ep / "render.json", "render", {"source_sha256": "s", "episode_fingerprint": "f", "complete": True,
                                                "chunks": [{"chunk_id": "c0001", "wav": "chunks/c0001/take0.wav",
                                                            "audio_sha256": sha256_file(wav),
                                                            "samples": int(24000 * seconds), "pause_after_ms": 0}]})
    return ep


def test_corrupted_cached_audio_blocks_master(tmp_path):
    ep = _fake_render_episode(tmp_path)
    with open(ep / "chunks" / "c0001" / "take0.wav", "r+b") as f:
        f.seek(200)
        f.write(b"\x00\x01\x02\x03")
    with pytest.raises(GateError, match="hash mismatch"):
        master_mod.build_master(ep, {"title": "t", "artist": "a", "date": "d", "source_sha256": "s"})


def test_incomplete_render_blocks_master(tmp_path):
    ep = _fake_render_episode(tmp_path)
    r = json.loads((ep / "render.json").read_text())
    r["complete"] = False
    (ep / "render.json").write_text(json.dumps(r))
    with pytest.raises(GateError, match="not complete"):
        master_mod.build_master(ep, {"title": "t", "artist": "a", "date": "d", "source_sha256": "s"})


def test_master_happy_path_and_size_rule(tmp_path):
    ep = _fake_render_episode(tmp_path, seconds=3.0)
    rec = master_mod.build_master(ep, {"title": "t", "artist": "a", "date": "d", "source_sha256": "s"})
    assert rec["compact_mp3"]["bytes"] < master_mod.SIZE_LIMIT
    assert rec["compact_mp3"]["encoded_from_master_sha256"] == rec["master"]["sha256"]


def test_size_limit_is_strict(tmp_path, monkeypatch):
    """Exactly 25,000,000 bytes must fail and fall to the next bitrate."""
    ep = _fake_render_episode(tmp_path, seconds=3.0)
    real_stat = Path.stat
    calls = {"n": 0}

    class FakeStat:
        def __init__(self, s, size):
            self._s, self.st_size = s, size

        def __getattr__(self, k):
            return getattr(self._s, k)

    def fake_stat(self, *a, **k):
        s = real_stat(self, *a, **k)
        if self.name.startswith(".compact.mp3") and self.name.endswith(".part.mp3"):
            calls["n"] += 1
            return FakeStat(s, 25_000_000 if calls["n"] == 1 else s.st_size)
        return s

    monkeypatch.setattr(Path, "stat", fake_stat)
    rec = master_mod.build_master(ep, {"title": "t", "artist": "a", "date": "d", "source_sha256": "s"})
    assert rec["compact_mp3"]["kbps"] == 112  # 128 rejected at exactly the limit


def test_failed_figure_is_excluded_not_fatal():
    from emailtopod.plan import _rule
    block = {"block_id": "image-1", "kind": "image", "resolved": True, "content_hash": "abc"}
    action, category, reason = _rule(block, {"status": "failed", "error": "vision call failed"})
    assert (action, category) == ("exclude", "figure-unavailable") and "failed" in reason
    p = plan()
    p["decisions"][1] = {"block_id": "image-1", "kind": "image", "action": "exclude", "category": category,
                         "reason": reason, "content_hash": "abc"}
    validate_plan(p, BLOCKS, FIGS)


# ---------------------------------------------------------------- PDF newsletters and quoted posts (2026-10-09)


def test_verbatim_post_crosscheck_catches_misreads():
    from emailtopod.figures import spoken_post, verbatim_disagreements
    ocr = "Pat Example @ Joo\n@patexample\nS&P 500 $SPY closed at a record high.\n\n12/21/99...4.2\n10/6/26...2.6\n"
    good = "S&P 500 $SPY closed at a record high.\n\n12/21/99…4.2\n10/6/26…2.6"
    assert verbatim_disagreements(good, ocr) == []
    assert verbatim_disagreements(good.replace("4.2", "4.7"), ocr) == [{"qwen": "12/21/99...4.7", "tesseract": "12/21/99...4.2"}]
    assert spoken_post("Pat Example", good) == \
        "Pat Example posted: S&P 500 $SPY closed at a record high. 12/21/99…4.2, 10/6/26…2.6."


def test_pdf_roles_are_decided_by_rule():
    from emailtopod.plan import _rule
    assert _rule({"kind": "text", "text": "t h e d a i l y", "role": "masthead"}, None)[:2] == ("exclude", "masthead")
    assert _rule({"kind": "text", "text": "©2026 ...", "role": "fine-print"}, None)[:2] == ("exclude", "legal-footer")
    assert _rule({"kind": "image", "role": "logo", "resolved": True}, None)[:2] == ("exclude", "decorative-image")
    assert _rule({"kind": "text", "text": "INHALE", "role": "title"}, None)[0] == "include"


def test_post_author_name_corrected_from_ocr(monkeypatch):
    from PIL import Image
    from emailtopod import figures
    monkeypatch.setattr(figures, "ocr_words", lambda img: "Pat Example @ Joo\n@patexample\nRecord high.\n")
    calls = []

    def fake_ask(system, images, text, **kw):
        calls.append(text)
        return ({"spoken_description": "x", "claims": []}, {})
    monkeypatch.setattr(figures, "_ask", fake_ask)
    ctx = {"before": "", "after": "", "article": ""}
    r = figures.describe_post(Image.new("RGB", (10, 10)), {"author_name": "Patt Example", "post_text": "Record high."}, ctx, "")
    assert r["spoken_description"].startswith("Pat Example posted: Record high.")
    r = figures.describe_post(Image.new("RGB", (10, 10)), {"author_name": "Someone Else", "post_text": "Record high."}, ctx, "")
    assert r["fallback"]


def test_tweet_pronunciation_rules():
    from emailtopod.pronounce import _rule_edits
    t = "S&P 500 $SPY was > 2: 6/22/29...2.1, 12/3/99...2.0. Saturday 10/10. 2026-09-29 low/high 1/2"
    assert apply_edits(t, _rule_edits("x", t)) == ("S and P 500 SPY was greater than 2: June twenty-second, twenty-nine, 2.1, "
                                                   "December third, ninety-nine, 2.0. Saturday October tenth. 2026-09-29 low/high 1/2")


def test_acronym_expansions_rejected(monkeypatch, tmp_path):
    from emailtopod import pronounce
    text = "SPCX is buying NVDA chips and AI."
    write_record(tmp_path / "blocks.json", "blocks", {"blocks": [{"block_id": "text-1", "kind": "text", "text": text}]})
    write_record(tmp_path / "plan.json", "plan", {"source_sha256": "s", "decisions": [
        {"block_id": "text-1", "kind": "text", "action": "include"}]})
    monkeypatch.setattr(pronounce, "_post", lambda payload: {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
        {"edits": [{"block_id": "text-1", "original": "SPCX", "replacement": "SpaceX", "category": "acronym"},
                   {"block_id": "text-1", "original": "NVDA", "replacement": "N V D A", "category": "acronym"},
                   {"block_id": "text-1", "original": "AI", "replacement": "A I", "category": "acronym"}]})}}]})
    r = pronounce.build_edits(tmp_path)
    assert [e["original"] for e in r["edits"]] == ["NVDA", "AI"]
    assert r["rejected_proposals"][0]["original"] == "SPCX"


# ---------------------------------------------------------------- delivery (public release)

def test_delivery_never_overwrites(tmp_path):
    from emailtopod.deliver import _copy_new
    src = tmp_path / "a.mp3"
    src.write_bytes(b"one")
    out = tmp_path / "out"
    first = _copy_new(src, out, "Show.mp3")
    src.write_bytes(b"two")
    second = _copy_new(src, out, "Show.mp3")
    assert (first.name, second.name) == ("Show.mp3", "Show (2).mp3")
    assert first.read_bytes() == b"one" and second.read_bytes() == b"two"
    assert not list(out.glob(".*.part"))


def test_signal_is_off_without_a_recipient(monkeypatch):
    from emailtopod import config, signal_dm
    monkeypatch.setattr(config, "SIGNAL_TO", "")
    assert signal_dm.send_dm("hello") is None
