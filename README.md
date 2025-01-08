## PHYSBO Gallery

### About

[PHYSBO (optimization tools for PHYSics based on Bayesian Optimization)](https://www.pasums.issp.u-tokyo.ac.jp/physbo/en/) is a Python library for fast and scalable Bayesian optimization. It has been developed mainly for application in the basic sciences such as physics and materials science. Bayesian optimization is used to select an appropriate input for experiments/simulations from candidate inputs listed in advance in order to obtain better output values with the help of machine learning prediction. PHYSBO can be used to find better solutions for both single and multi-objective optimization problems. At each cycle in the Bayesian optimization, a single proposal or multiple proposals can be obtained for the next experiments/simulations. These proposals can be obtained interactively for use in experiments. PHYSBO is available at https://github.com/issp-center-dev/PHYSBO.
This repository provides the sample data including input and output data for PHYSBO.

### License

- Documents: CC BY 4.0
- Source codes: GNU General Public License v3.0 or later

We hope that you cite the reference when you publish the results using PHYSBO, our data or codes:

[Yuichi Motoyama, Ryo Tamura, Kazuyoshi Yoshimi, Kei Terayama, Tsuyoshi Ueno, Koji Tsuda, "Bayesian optimization package: PHYSBO", Computer Physics Comunications 278, 108405(2022)](https://www.sciencedirect.com/science/article/pii/S0010465522001242?via%3Dihub).

Bibtex:

@article{MOTOYAMA2022108405,
title = {Bayesian optimization package: PHYSBO},
journal = {Computer Physics Communications},
volume = {278},
pages = {108405},
year = {2022},
issn = {0010-4655},
doi = {https://doi.org/10.1016/j.cpc.2022.108405},
url = {https://www.sciencedirect.com/science/article/pii/S0010465522001242},
author = {Yuichi Motoyama and Ryo Tamura and Kazuyoshi Yoshimi and Kei Terayama and Tsuyoshi Ueno and Koji Tsuda}
}


### Folder structures

- LICENSE
- README.md
- data
  - paper
    - cpc_2022
      - fig.2-a
      - fig.2-b
      - fig.3-a
      - fig.3-b
      - fig.4
      - fig.5
      - fig.6
  - tutorial
    - basic
    - Guassian_process
    - interactive_mode
    ...
- tools
  - physbo_exe
      - physbo.exe.zip
      - PHYSBO_exe_manual_en.md
      - PHYSBO_exe_manual_prev.md
      - candidates.csv


### Contact

- physbo-dev__at__issp.u-tokyo.ac.jp

please replace \_\_at\_\_ by @.
