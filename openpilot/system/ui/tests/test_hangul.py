import unittest

from openpilot.system.ui.lib.hangul import HangulComposer, compose_syllable, contains_hangul, decompose_syllable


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


if __name__ == "__main__":
  unittest.main()
