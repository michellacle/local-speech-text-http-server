"""Convert a trusted, pinned Kokoro voice into the native runtime format."""

import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    voice = torch.load(args.source, map_location="cpu", weights_only=True)
    if (
        not isinstance(voice, torch.Tensor)
        or voice.ndim not in (2, 3)
        or voice.shape[-1] != 256
        or voice.numel() != voice.shape[0] * 256
        or voice.shape[0] < 510
        or not torch.isfinite(voice).all()
    ):
        parser.error("source is not a finite Kokoro voice pack with at least 510 rows")
    voice.detach().float().numpy().astype("<f4").tofile(args.destination)


if __name__ == "__main__":
    main()
