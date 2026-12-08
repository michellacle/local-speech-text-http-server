"""Export legacy Kokoro Mandarin data from the hash-pinned offline packages."""

import argparse
import hashlib
from importlib import metadata
from pathlib import Path
import shutil

import jieba
from misaki.zh import ZHG2P
from pypinyin.constants import PHRASES_DICT, PINYIN_DICT
from pypinyin.contrib.tone_convert import to_tone3


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for key, value in sorted(rows):
            out.write(f"{key}\t{value}\n")


def license_file(project, expected_name):
    result = metadata.distribution(project)
    return next(result.locate_file(f) for f in result.files or () if f.name == expected_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("jieba_license", type=Path)
    parser.add_argument("ipa_license", type=Path)
    parser.add_argument("pinyin_data_license", type=Path)
    parser.add_argument("phrase_data_license", type=Path)
    args = parser.parse_args()
    for path, digest in [
        (args.jieba_license, "18ba0984839f85853b29fadaf992f7dba8fd0ca0fbeae34de2b8735222dc7a37"),
        (args.ipa_license, "0bc847bdc29b0ba04afb7ef9660dc0ba9b8796a9a7a814d106db5aa373a8a86d"),
        (args.pinyin_data_license, "9c048697be2502a16e8bcb282d5d465a07295b2def0ffb05a269c5d39dbe1586"),
        (args.phrase_data_license, "89ac55df747e4776088c3e77531ef61b973a1a59dd8e6a4548a58996da9a4f70"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"checksum mismatch: {path}")
    versions = {
        "jieba": "0.42.1",
        "pypinyin": "0.55.0",
        "misaki": "0.9.4",
        "cn2an": "0.5.23",
        "ordered-set": "4.1.0",
        "proces": "0.1.7",
    }
    for package, expected in versions.items():
        if metadata.version(package) != expected:
            parser.error(f"{package} must be version {expected}")

    def tone3(reading):
        return to_tone3(reading, neutral_tone_with_five=True)

    def han(text):
        return all("\u4e00" <= c <= "\u9fff" for c in text)

    singles = {
        chr(code): tone3(readings.split(",")[0])
        for code, readings in PINYIN_DICT.items()
        if han(chr(code))
    }
    phrases = {
        word: [tone3(readings[0]) for readings in pronunciation]
        for word, pronunciation in PHRASES_DICT.items()
        if han(word)
    }
    syllables = set(singles.values()) | {s for readings in phrases.values() for s in readings}
    ipa = {}
    for syllable in sorted(syllables):
        try:
            ipa[syllable] = ZHG2P.py2ipa(syllable)
        except (ValueError, AssertionError):
            # Misaki rejects these syllables too; retain dictionary match order
            # and let the worker report an error if a request uses one.
            continue

    args.output.mkdir()
    notices = args.output / "licenses"
    notices.mkdir()
    shutil.copyfile(args.jieba_license, notices / "jieba.txt")
    shutil.copyfile(args.ipa_license, notices / "pinyin-to-ipa.txt")
    shutil.copyfile(args.pinyin_data_license, notices / "pinyin-data.txt")
    shutil.copyfile(args.phrase_data_license, notices / "phrase-pinyin-data.txt")
    for project, source in [
        ("misaki", "LICENSE"),
        ("pypinyin", "LICENSE.txt"),
        ("cn2an", "LICENSE"),
    ]:
        shutil.copyfile(license_file(project, source), notices / (project + ".txt"))
    shutil.copyfile(Path(jieba.__file__).with_name("dict.txt"), args.output / "jieba.dict")
    write_table(args.output / "characters.tsv", singles.items())
    write_table(args.output / "phrases.tsv", ((k, " ".join(v)) for k, v in phrases.items()))
    write_table(args.output / "syllables.tsv", ipa.items())
    files = sorted(path for path in args.output.rglob("*") if path.is_file())
    with (args.output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as out:
        for path in files:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), "", path.relative_to(args.output), file=out)


if __name__ == "__main__":
    main()
