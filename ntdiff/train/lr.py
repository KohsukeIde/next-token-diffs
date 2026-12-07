"""Read a hidden width and print the recipient learning rate; no files are written."""
from __future__ import annotations
import argparse


def width_lr(d_hidden: int) -> float:
    """The post's width rule (recipe literals retain their historical rounding)."""
    if d_hidden <= 0:
        raise ValueError("hidden width must be positive")
    return 1e-5 * (1024 / d_hidden) ** 0.5


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d_hidden", type=int)
    print(width_lr(p.parse_args().d_hidden))


if __name__ == "__main__":
    main()
