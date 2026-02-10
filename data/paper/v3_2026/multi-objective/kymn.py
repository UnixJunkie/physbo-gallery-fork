# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026- The University of Tokyo
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
PHYSBO multi-objective "unified" tutorial sample (NDS / ParEGO) based on:
tutorial_multi_unified.pdf  (VLMOP2 and Kita-Yabumoto-Mori-Nishikawa benchmarks)

What this script does:
- KYMN (constrained): compare HVPI vs NDS vs ParEGO (random + bayes; VID; runtime)

Prerequisites:
- pip install physbo
"""

import physbo
import multi


def main():
    multi.demo(
        physbo.test_functions.multi_objective.KitaYabumotoMoriNishikawa(),
        output_dir="kymn",
    )


if __name__ == "__main__":
    main()
