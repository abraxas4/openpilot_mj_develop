"""Hangul (Korean) syllable composition for the on-screen touch keyboard.

Implements 두벌식-style composition over compatibility jamo (U+3131..U+318E).
"""
from __future__ import annotations

# Bundled NotoSansCJKkr-Regular.otf is a translation subset (Hangul syllables only,
# no compatibility jamo). unifont.otf already ships with openpilot and covers the
# jamo used as Hangul keyboard labels plus the full syllable block for typed text.
HANGUL_UI_FONT = "unifont.otf"

# Leading consonants (초성), vowels (중성), trailing consonants (종성; index 0 = none).
CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSEONG = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

CHO_INDEX = {c: i for i, c in enumerate(CHOSEONG)}
JUNG_INDEX = {c: i for i, c in enumerate(JUNGSEONG)}
JONG_INDEX = {c: i for i, c in enumerate(JONGSEONG) if i > 0}

# Complex jungseong built from two keys: (first, second) -> combined.
JUNG_COMPOSE = {
  ("ㅗ", "ㅏ"): "ㅘ", ("ㅗ", "ㅐ"): "ㅙ", ("ㅗ", "ㅣ"): "ㅚ",
  ("ㅜ", "ㅓ"): "ㅝ", ("ㅜ", "ㅔ"): "ㅞ", ("ㅜ", "ㅣ"): "ㅟ",
  ("ㅡ", "ㅣ"): "ㅢ",
}

# Complex jongseong built from two keys.
JONG_COMPOSE = {
  ("ㄱ", "ㅅ"): "ㄳ",
  ("ㄴ", "ㅈ"): "ㄵ", ("ㄴ", "ㅎ"): "ㄶ",
  ("ㄹ", "ㄱ"): "ㄺ", ("ㄹ", "ㅁ"): "ㄻ", ("ㄹ", "ㅂ"): "ㄼ",
  ("ㄹ", "ㅅ"): "ㄽ", ("ㄹ", "ㅌ"): "ㄾ", ("ㄹ", "ㅍ"): "ㄿ", ("ㄹ", "ㅎ"): "ㅀ",
  ("ㅂ", "ㅅ"): "ㅄ",
}

# Split a complex jongseong back into (stay_as_jong_or_empty, move_to_next_cho).
JONG_SPLIT = {
  "ㄳ": ("ㄱ", "ㅅ"),
  "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"),
  "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"),
  "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"),
  "ㅄ": ("ㅂ", "ㅅ"),
}

# Split a complex jungseong when backspacing.
JUNG_SPLIT = {
  "ㅘ": "ㅗ", "ㅙ": "ㅗ", "ㅚ": "ㅗ",
  "ㅝ": "ㅜ", "ㅞ": "ㅜ", "ㅟ": "ㅜ",
  "ㅢ": "ㅡ",
}


def is_jamo(ch: str) -> bool:
  return len(ch) == 1 and ("\u3131" <= ch <= "\u318E")


def is_hangul_syllable(ch: str) -> bool:
  return len(ch) == 1 and ("\uAC00" <= ch <= "\uD7A3")


def contains_hangul(text: str | None) -> bool:
  return any(is_jamo(c) or is_hangul_syllable(c) for c in (text or ""))


def compose_syllable(cho: str, jung: str, jong: str | None = None) -> str:
  """Build a precomposed Hangul syllable from compatibility jamo."""
  ci, ji = CHO_INDEX[cho], JUNG_INDEX[jung]
  ti = JONG_INDEX.get(jong, 0) if jong else 0
  return chr(0xAC00 + (ci * 21 + ji) * 28 + ti)


def decompose_syllable(ch: str) -> tuple[str, str, str | None] | None:
  if not is_hangul_syllable(ch):
    return None
  code = ord(ch) - 0xAC00
  ti = code % 28
  code //= 28
  ji = code % 21
  ci = code // 21
  jong = None if ti == 0 else JONGSEONG[ti]
  return CHOSEONG[ci], JUNGSEONG[ji], jong


class HangulComposer:
  """Incremental Hangul IME state for one composing syllable."""

  def __init__(self):
    self.cho: str | None = None
    self.jung: str | None = None
    self.jong: str | None = None

  def clear(self):
    self.cho = self.jung = self.jong = None

  @property
  def composing(self) -> str:
    if self.cho is None:
      return self.jung or ""
    if self.jung is None:
      return self.cho
    return compose_syllable(self.cho, self.jung, self.jong)

  def flush(self) -> str:
    text = self.composing
    self.clear()
    return text

  def add(self, jamo: str) -> tuple[str, str]:
    """Feed one compatibility jamo.

    Returns (committed_prefix, new_composing). The caller should replace any
    previous composing character with committed_prefix + new_composing.
    """
    if not is_jamo(jamo):
      committed = self.flush()
      return committed + jamo, ""

    # Vowel
    if jamo in JUNG_INDEX:
      return self._add_jung(jamo)
    # Consonant (choseong or jongseong)
    if jamo in CHO_INDEX or jamo in JONG_INDEX:
      return self._add_consonant(jamo)
    committed = self.flush()
    return committed + jamo, ""

  def backspace(self) -> str:
    """Undo one composition step; returns the new composing string (may be empty)."""
    if self.jong is not None:
      if self.jong in JONG_SPLIT:
        stay, _ = JONG_SPLIT[self.jong]
        self.jong = stay
      else:
        self.jong = None
      return self.composing
    if self.jung is not None:
      if self.cho is None:
        self.jung = None
        return ""
      if self.jung in JUNG_SPLIT:
        self.jung = JUNG_SPLIT[self.jung]
      else:
        self.jung = None
      return self.composing
    if self.cho is not None:
      self.cho = None
      return ""
    return ""

  def _add_jung(self, jamo: str) -> tuple[str, str]:
    if self.cho is None:
      # Bare vowel held as composing text until a consonant arrives.
      committed = self.flush()
      self.jung = jamo
      return committed, jamo

    if self.jung is None:
      self.jung = jamo
      return "", self.composing

    if self.jong is None:
      combined = JUNG_COMPOSE.get((self.jung, jamo))
      if combined is not None:
        self.jung = combined
        return "", self.composing
      # New vowel after a complete open syllable → commit and start a lone vowel.
      committed = self.flush()
      self.jung = jamo
      return committed, jamo

    # Vowel after jongseong: move (part of) jongseong to the next choseong.
    committed_jong_left, next_cho = self._detach_jong_for_vowel()
    if next_cho is None:
      committed = self.flush()
      self.jung = jamo
      return committed, jamo
    prev = compose_syllable(self.cho, self.jung, committed_jong_left)
    self.cho, self.jung, self.jong = next_cho, jamo, None
    return prev, self.composing

  def _detach_jong_for_vowel(self) -> tuple[str | None, str | None]:
    assert self.jong is not None
    if self.jong in JONG_SPLIT:
      stay, move = JONG_SPLIT[self.jong]
      return stay, move
    move = self.jong
    return None, move

  def _add_consonant(self, jamo: str) -> tuple[str, str]:
    if self.cho is None:
      # Commit a lone vowel if present, then start choseong.
      lone = self.jung
      self.jung = None
      self.cho = jamo
      return (lone or ""), self.composing

    if self.jung is None:
      committed = self.cho
      self.cho = jamo
      return committed, self.composing

    if self.jong is None:
      if jamo not in JONG_INDEX:
        # Double-consonant-only choseong like ㄸ can't be jongseong → commit and start new.
        committed = self.flush()
        self.cho = jamo
        return committed, self.composing
      self.jong = jamo
      return "", self.composing

    combined = JONG_COMPOSE.get((self.jong, jamo))
    if combined is not None:
      self.jong = combined
      return "", self.composing

    # Already have jongseong; commit syllable and start new choseong.
    committed = self.flush()
    self.cho = jamo
    return committed, self.composing
