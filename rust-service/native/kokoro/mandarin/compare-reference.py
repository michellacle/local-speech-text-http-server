"""Compare the standalone worker with the pinned legacy frontend (no GPU)."""

import argparse
import os
import subprocess

import jieba
from misaki.zh import ZHG2P


FIXTURES = (
    "银行行长行走。",
    "重庆的重量很重要。",
    "你好，很好，不对，一样。",
    "小明买了3.5公斤苹果。",
    "音乐会结束后，我们一起去快乐地散步。",
    "长大以后，他想当银行经理。",
    "朝阳区的朝阳很好看。",
    "2024年12月8日，气温3℃，上涨-12.5%。",
    "有3/8的学生读了101本书。",
    "这儿有2,500元和001个苹果。",
    "-0、-0.00、00012、10、10010、10.020。",
    "2020年2月29日；20年3月；12日，20256年。",
    "数字１２.５０和地址A203。",
    "「你好」，OpenAI。",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker")
    parser.add_argument("assets")
    parser.add_argument("cache", help="existing directory for Jieba's Python cache")
    args = parser.parse_args()
    jieba.dt.tmp_dir = args.cache
    reference = ZHG2P(version=None)
    for text in FIXTURES:
        expected, _ = reference(text)
        actual = subprocess.check_output(
            [args.worker, args.assets], input=text.encode("utf-8"), env={"PATH": os.defpath}
        )
        if actual != expected.encode("utf-8"):
            raise SystemExit(f"{text}: expected {expected!r}, received {actual.decode('utf-8')!r}")
    print(f"{len(FIXTURES)} exact UTF-8 phoneme matches")


if __name__ == "__main__":
    main()
