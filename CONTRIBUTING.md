# Contributing to grog3d

We want to make contributing to this project as easy and transparent as possible.

## Our Development Process

grog3d is research code released to reproduce the paper's inference results. Bug fixes,
installation fixes and documentation improvements are welcome. We are unlikely to accept
changes to the model, the sampling recipe or the defaults in `grog3d/config.py`, because
those are fixed properties of the released checkpoints.

## Pull Requests

We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes (`python -m pytest tests`).
5. Make sure your code lints.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

## Contributor License Agreement ("CLA")

In order to accept your pull request, we need you to submit a CLA. You only need to do
this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues

We use GitHub issues to track public bugs. Please ensure your description is clear and
has sufficient instructions to be able to reproduce the issue, including your GPU, CUDA
version and the output of `bash install.sh`.

Meta has a [bounty program](https://bugbounty.meta.com/) for the safe disclosure of
security bugs. In those cases, please go through the process outlined on that page and do
not file a public issue.

## Coding Style

* Python: 4 spaces for indentation, lines up to 100 characters.
* C++/CUDA: match the surrounding code.

## License

By contributing to grog3d, you agree that your contributions will be licensed under the
LICENSE file in the root directory of this source tree.
