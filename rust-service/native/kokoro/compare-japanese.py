"""CPU-only differential check against Kokoro 0.9.4 / Misaki 0.9.4."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shlex
import subprocess


MATCH = [
    ("prior/contextual-reading", "今日は東京へ行きます。"),
    ("prior/number-counter", "切手を3枚買いました。"),
    ("prior/quotes", "「新しい学校」はどこですか？"),
    ("prior/full-width-latin", "ＡＩでニュースを読みます。"),
    ("half-width-katakana", "ｶﾞｯｺｳでﾆｭｰｽを聞きます。"),
    ("width-and-irregular-number", "切手を８０６枚買いました。"),
    ("thousands", "全部で３００１円です。"),
    ("zero", "残りは0枚です。"),
    ("punctuation", "あ、はい。ええ…そう！"),
    ("known-symbols", "山・川《鳥》【花】〜海—空"),
    ("parentheses-and-model-filter", "これは（テスト）です。"),
    ("nasals", "新聞、銀行、温度を確認します。"),
    ("digraphs-and-length", "ヴァイオリンとティーカップ。"),
    ("loanword-kana", "ファイルをチェックします。"),
    ("sokuon-spacing", "やった！あっ、ちょっと待って。"),
    ("ascii-whitespace", "今日は\t 東京で　会います。"),
]

REJECT = [
    ("unknown-kanji", "𠮷です。".encode(), "unknown MeCab word"),
    ("latin-prose", "helloです。".encode(), "unsupported MeCab word"),
    ("emoji", "猫🐈です。".encode(), "unsupported character"),
    ("long-number", "10000円です。".encode(), "only integers"),
    ("leading-zero", "007番です。".encode(), "only integers"),
    ("decimal", "3.5キロです。".encode(), "complex numeric notation"),
    ("grouped-number", "1,000円です。".encode(), "complex numeric notation"),
    ("range", "3～5枚です。".encode(), "numeric ranges"),
    ("spaced-range", "3 〜 5枚です。".encode(), "numeric ranges"),
    ("signed", "-3度です。".encode(), "unsupported character"),
    ("mixed-identifier", "A3です。".encode(), "complex numeric notation"),
    ("unsupported-kana", "ケオォェ".encode(), "unsupported small-kana"),
    ("multiline", "東京\n京都".encode(), "expected a single line"),
    ("invalid-utf8", b"\xed\xa0\x80", "invalid UTF-8"),
    ("nul", b"\x00", "expected a single line"),
    ("punctuation-only", "。！？".encode(), "no Japanese speech text"),
    ("too-many-characters", ("あ" * 401).encode(), "Japanese chunk too long"),
    ("too-many-phonemes", ("キャット " * 79).encode(), "expected 1–510"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tracer", "unidic_dir", "tables_dir", "kokoro_config"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for package in ("kokoro", "misaki"):
        if version(package) != "0.9.4":
            raise SystemExit(f"requires {package} 0.9.4")
    config = args.kokoro_config.read_bytes()
    if hashlib.sha256(config).hexdigest() != \
            "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f":
        raise SystemExit("requires the pinned Kokoro config.json")
    vocab = json.loads(config)["vocab"]

    import unidic
    from fugashi import Tagger
    from kokoro import KPipeline
    from misaki import cutlet

    # Use a provisioned full dictionary, not fugashi's ambient default.
    unidic.DICDIR = str(args.unidic_dir.resolve())
    cutlet.Tagger = lambda: Tagger(shlex.join(["-r", "/dev/null", "-d", unidic.DICDIR]))
    reference = KPipeline(lang_code="j", model=False, repo_id="hexgrad/Kokoro-82M")
    cmd = [args.tracer.resolve(), args.unidic_dir.resolve(), args.tables_dir.resolve()]

    def model_ids(phonemes):
        # Kokoro 0.9.4 KModel.forward filters OOV symbols and adds two zero IDs.
        return [0, *(vocab[c] for c in phonemes if c in vocab), 0]

    for name, text in MATCH:
        chunks = list(reference(text))
        if len(chunks) != 1:
            raise AssertionError(f"{name}: expected one Kokoro chunk, got {len(chunks)}")
        expected = chunks[0].phonemes
        result = subprocess.run(cmd, input=text.encode(), capture_output=True, check=True)
        actual = result.stdout.decode().removesuffix("\n")
        expected_ids, actual_ids = model_ids(expected), model_ids(actual)
        if expected != actual or expected_ids != actual_ids:
            raise AssertionError(f"{name}: reference {expected!r}, native {actual!r}")
        oov = "".join(c for c in actual if c not in vocab)
        if oov != ("«»" if name == "parentheses-and-model-filter" else ""):
            raise AssertionError(f"{name}: unexpected OOV symbols {oov!r}")
        print(f"MATCH {name}: {actual} | {actual_ids}")
        if oov:
            print(f"  Style row: {len(actual)-1} raw vs. {len(actual_ids)-3} ID-derived ({oov!r})")
    for name, text, message in REJECT:
        result = subprocess.run(cmd, input=text, capture_output=True)
        if result.returncode != 2 or result.stdout or message not in result.stderr.decode():
            raise AssertionError(f"{name}: expected rejection containing {message!r}: {result}")
        print(f"REJECT {name}: {result.stderr.decode().strip()}")
    unavailable = subprocess.run(
        [*cmd[:2], args.tables_dir / "nonexistent"], input="今日は".encode(), capture_output=True
    )
    if unavailable.returncode != 1 or unavailable.stdout:
        raise AssertionError(f"missing assets must be frontend errors: {unavailable}")
    print(f"{len(MATCH)} phoneme/ID matches; {len(REJECT)} input rejections; missing assets rejected")


if __name__ == "__main__":
    main()
