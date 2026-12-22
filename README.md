# Feature Relevance Intervals - FRI

![Feature Relevance Intervals - FRI](docs/relevancebars.png)


![Travis (.org)](https://img.shields.io/travis/lpfann/fri)
![Coveralls github](https://img.shields.io/coveralls/github/lpfann/fri)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1188749.svg)](https://doi.org/10.5281/zenodo.1188749)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpfann/fri/blob/master/docs/Guide.ipynb)
![PyPI](https://img.shields.io/pypi/v/fri)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fri)
![GitHub](https://img.shields.io/github/license/lpfann/fri)

__FRI__ is a Python 3 package for analytical feature selection
purposes. It allows superior feature selection in the sense that all
important features are conserved. At the moment we support multiple
linear models for solving Classification, Regression and Ordinal
Regression Problems. We also support LUPI paradigm where at learning
time, privileged information is available.

# Usage
Please refer to the [documentation](https://lpfann.github.io/fri/) for advice.
For a quick start we provide a simple guide which leads through the main functions.

## Installation
`FRI` requires __Python 3.12+__.

For a __stable__ version from `PyPI` use
```shell
$ pip install fri
```
or with new versions of `pip` (>=19?) you can clone the repository and run
```shell
$ pip install .
```
in the folder on the `master` or `dev` branch.
## Documentation
Check out our online documentation [here](https://lpfann.github.io/fri/).
There you can find a quick start guide and more background information.

You can also run the guide directly online without setup [here](https://colab.research.google.com/github/lpfann/fri/blob/master/docs/Guide.ipynb).




# Development
For dependency management we use [uv](https://docs.astral.sh/uv/).

If you have `uv` installed, use
```shell
$ uv sync
```
inside the project folder to create a new `.venv` and to install all dependencies.
Run commands inside the `venv` with `uv run ...`, or activate it with
```shell
$ source .venv/bin/activate
```

#### Docs
The [documentation](https://lpfann.github.io/fri/) is compiled using [portray](https://github.com/timothycrosley/portray/).
Portray 1.8 and its `pdocs`/`mkdocs` stack are not compatible with NumPy 2 / Python 3.12+,
so docs are built in an isolated legacy Python 3.11 environment defined by
`docs/requirements-docs.txt`. Use
```shell
$ ./scripts/build_docs.sh in_browser
```
or
```shell
$ ./scripts/build_docs.sh as_html
```
to preview the documentation or build it into `site/`.

The documentation files are generated from `Python` docstrings inside the source files
and from Markdown located in the `docs` folder.

#### Releases
To create a new release:
1. Create a new GitHub release with a version tag (e.g., `v10.0.0` or `9.0.0`)
2. The version is extracted from the tag and updated only in the CI checkout (`uv version` updates `pyproject.toml` and `uv.lock`); these changes are not committed back to the repository
3. GitHub Actions converts the notebooks and builds the docs with `scripts/build_docs.sh as_html` before publishing the package with `uv publish`, so a broken docs build fails before anything is published
4. The package is built and published to PyPI, then the docs are deployed to GitHub Pages

## Upgrading to 10.0
- Python >=3.12 and NumPy >=2 are required.
- HiGHS replaces cvxpy/ECOS for the LP solve path. The `cvxpy` dependency is removed; low-level `add_constraint` and `cvx_problem` APIs are no longer usable.
- `uv` packaging replaces Poetry (`pyproject.toml` + `uv.lock`).
- `ProblemName` values are preserved as lists (model class and `arfs_gen` problem name).
 

## References  

[1] Göpfert C, Pfannschmidt L, Hammer B. Feature Relevance Bounds for Linear Classification. In: Proceedings of the ESANN. 25th European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning;
<https://pub.uni-bielefeld.de/publication/2908201>

[2] Göpfert C, Pfannschmidt L, Göpfert JP, Hammer B. Interpretation of Linear Classifiers by Means of Feature Relevance Bounds. Neurocomputing.
<https://pub.uni-bielefeld.de/publication/2915273>

[3] Lukas Pfannschmidt, Jonathan Jakob, Michael Biehl, Peter Tino, Barbara Hammer: Feature Relevance Bounds for Ordinal Regression. Proceedings of the ESANN. 27th European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning; Accepted.
<https://pub.uni-bielefeld.de/record/2933893>

[4] Pfannschmidt L, Göpfert C, Neumann U, Heider D, Hammer B: FRI - Feature Relevance Intervals for Interpretable and Interactive Data Exploration. Presented at the 16th IEEE International Conference on Computational Intelligence in Bioinformatics and Computational Biology, Certosa di Pontignano, Siena - Tuscany, Italy. <https://ieeexplore.ieee.org/document/8791489>
