import struct
import unittest
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.system.ui.lib.hangul import (
  CHOSEONG,
  HANGUL_UI_FONT,
  JUNGSEONG,
  HangulComposer,
  compose_syllable,
  contains_hangul,
  decompose_syllable,
)

# Letter keys from KEYBOARD_LAYOUTS["hangul"] / ["hangul_shift"] (not icons/specials).
HANGUL_KEY_LABELS = (
  "ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔ"
  "ㅁㄴㅇㄹㅎㅗㅓㅏㅣ"
  "ㅋㅌㅊㅍㅠㅜㅡ"
  "ㅃㅉㄸㄲㅆㅒㅖ"
)


def _otf_cmap_codepoints(path: Path) -> set[int]:
  """Codepoints present in an OpenType/TTF cmap (formats 4 and 12 only)."""
  data = path.read_bytes()
  _scaler, num_tables = struct.unpack_from(">4sH", data, 0)
  cmap_offset = None
  off = 12
  for _ in range(num_tables):
    tag, _checksum, offset, _length = struct.unpack_from(">4sIII", data, off)
    off += 16
    if tag == b"cmap":
      cmap_offset = offset
      break
  if cmap_offset is None:
    return set()

  _version, num_encodings = struct.unpack_from(">HH", data, cmap_offset)
  cps: set[int] = set()
  for i in range(num_encodings):
    _platform_id, _encoding_id, sub_offset = struct.unpack_from(">HHI", data, cmap_offset + 4 + i * 8)
    sub_off = cmap_offset + sub_offset
    fmt = struct.unpack_from(">H", data, sub_off)[0]
    if fmt == 4:
      _length, _language, seg_count_x2 = struct.unpack_from(">HHH", data, sub_off + 2)
      seg_count = seg_count_x2 // 2
      end_off = sub_off + 14
      start_off = end_off + seg_count_x2 + 2
      id_delta_off = start_off + seg_count_x2
      id_range_off = id_delta_off + seg_count_x2
      for seg in range(seg_count):
        end = struct.unpack_from(">H", data, end_off + 2 * seg)[0]
        start = struct.unpack_from(">H", data, start_off + 2 * seg)[0]
        id_delta = struct.unpack_from(">h", data, id_delta_off + 2 * seg)[0]
        id_range = struct.unpack_from(">H", data, id_range_off + 2 * seg)[0]
        for cp in range(start, end + 1):
          if id_range == 0:
            glyph = (cp + id_delta) & 0xFFFF
          else:
            glyph_off = id_range_off + 2 * seg + id_range + 2 * (cp - start)
            glyph = struct.unpack_from(">H", data, glyph_off)[0]
            if glyph != 0:
              glyph = (glyph + id_delta) & 0xFFFF
          if glyph != 0:
            cps.add(cp)
    elif fmt == 12:
      _reserved, _length, _language, n_groups = struct.unpack_from(">HIII", data, sub_off + 2)
      for group in range(n_groups):
        start, end, _glyph = struct.unpack_from(">III", data, sub_off + 16 + group * 12)
        cps.update(range(start, end + 1))
  return cps


class TestHangulCompose(unittest.TestCase):
  def test_simple_syllable(self):
    # ㅎ + ㅏ + ㄴ = 한
    c = HangulComposer()
    self.assertEqual(c.add("ㅎ"), ("", "ㅎ"))
    self.assertEqual(c.add("ㅏ"), ("", "하"))
    committed, composing = c.add("ㄴ")
    self.assertEqual(committed, "")
    self.assertEqual(composing, "한")
    self.assertEqual(c.flush(), "한")

  def test_gangnam(self):
    # ㄱㅏㅇㄴㅏㅁ → 강남
    c = HangulComposer()
    out = []
    for jamo in "ㄱㅏㅇㄴㅏㅁ":
      committed, composing = c.add(jamo)
      if committed:
        out.append(committed)
      self._last = composing
    out.append(c.flush())
    self.assertEqual("".join(out), "강남")

  def test_compound_vowel(self):
    # ㅎ + ㅗ + ㅏ = 화
    c = HangulComposer()
    c.add("ㅎ")
    c.add("ㅗ")
    _, composing = c.add("ㅏ")
    self.assertEqual(composing, "화")

  def test_jong_to_next_cho(self):
    # 안 + 녕 : ㄴ moves from jongseong to next choseong when ㅕ arrives
    c = HangulComposer()
    c.add("ㅇ")
    c.add("ㅏ")
    c.add("ㄴ")
    committed, composing = c.add("ㅕ")
    self.assertEqual(committed, "아")
    self.assertEqual(composing, "녀")
    _, composing = c.add("ㅇ")
    self.assertEqual(composing, "녕")

  def test_backspace(self):
    c = HangulComposer()
    c.add("ㅎ")
    c.add("ㅏ")
    c.add("ㄴ")
    self.assertEqual(c.composing, "한")
    self.assertEqual(c.backspace(), "하")
    self.assertEqual(c.backspace(), "ㅎ")
    self.assertEqual(c.backspace(), "")

  def test_helpers(self):
    self.assertEqual(compose_syllable("ㄱ", "ㅏ", "ㅇ"), "강")
    self.assertEqual(decompose_syllable("강"), ("ㄱ", "ㅏ", "ㅇ"))
    self.assertTrue(contains_hangul("강남역"))
    self.assertFalse(contains_hangul("hello"))


class TestHangulUiFont(unittest.TestCase):
  def test_hangul_key_label_font_has_jamo(self):
    """Hangul keyboard labels must come from a face that actually has those glyphs."""
    self.assertEqual(HANGUL_UI_FONT, "unifont.otf")
    font_path = Path(BASEDIR) / "openpilot/selfdrive/assets/fonts" / HANGUL_UI_FONT
    self.assertTrue(font_path.is_file(), f"missing {font_path}")
    # LFS pointer files are tiny ASCII; require the real OpenType payload.
    self.assertGreater(font_path.stat().st_size, 100_000, f"{font_path} looks like an LFS pointer")

    cmap = _otf_cmap_codepoints(font_path)
    for ch in HANGUL_KEY_LABELS:
      self.assertIn(ord(ch), cmap, f"Hangul key label {ch!r} missing from {HANGUL_UI_FONT}")

    # Composition tables also need to be drawable when shown as composing text.
    for ch in CHOSEONG + JUNGSEONG:
      if ch == " ":
        continue
      self.assertIn(ord(ch), cmap, f"jamo {ch!r} missing from {HANGUL_UI_FONT}")

    # Typed syllables (e.g. 한 from ㅎ+ㅏ+ㄴ) must be present too.
    for ch in "한강남":
      self.assertIn(ord(ch), cmap, f"syllable {ch!r} missing from {HANGUL_UI_FONT}")


if __name__ == "__main__":
  unittest.main()
