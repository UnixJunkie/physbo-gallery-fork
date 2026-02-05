"""
PHYSBO multi-objective "unified" tutorial sample (NDS / ParEGO) based on:
tutorial_multi_unified.pdf  (VLMOP2 and Kita-Yabumoto-Mori-Nishikawa benchmarks)

What this script does:
- VLMOP2: compare HVPI vs NDS vs ParEGO (random + bayes; VID; runtime)

Prerequisites:
- pip install physbo
"""

import physbo
import multi


def main():
    multi.demo(physbo.test_functions.multi_objective.VLMOP2(dim=2), output_dir="vlmop2")


if __name__ == "__main__":
    main()
