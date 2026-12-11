# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where the released weights live on disk.

Every entry of ``config.WEIGHTS`` is a path relative to the weights directory: the
``--weights`` flag, else ``$GROG3D_WEIGHTS``, else ``~/.cache/grog3d``. Absolute paths are
used as they are. See the README for the expected layout.
"""

from __future__ import annotations

import os

ENV = "GROG3D_WEIGHTS"
DEFAULT = "~/.cache/grog3d"


def weights_dir() -> str:
    return os.path.expanduser(os.environ.get(ENV) or DEFAULT)


def _resolve(path: str) -> str:
    return os.path.join(weights_dir(), os.path.expanduser(path))


def local_file(path: str) -> str:
    """The local path of one weights file."""
    local = _resolve(path)
    if not os.path.isfile(local):
        raise FileNotFoundError(
            f"missing weights file {local} (set --weights or ${ENV}; see the README)"
        )
    return local


def local_dir(path: str) -> str:
    """The local path of a weights directory (e.g. a Hugging Face model folder)."""
    local = _resolve(path)
    if not os.path.isdir(local):
        raise FileNotFoundError(
            f"missing weights directory {local} (set --weights or ${ENV}; see the README)"
        )
    return local


def download(repo_id: str, token: str | None = None) -> str:
    """Fetch every entry of ``config.WEIGHTS`` from the Hugging Face model repo ``repo_id``
    into the weights directory and return it. Files already there are kept, so a restart
    with persistent storage downloads nothing."""
    from grog3d.config import WEIGHTS
    from huggingface_hub import snapshot_download

    patterns = ["config.json"]  # used to count downloads of the model
    for path in WEIGHTS.values():  # a file, a .json/.safetensors pair, or a folder
        patterns += [path, f"{path}.json", f"{path}.safetensors", f"{path}/*"]
    snapshot_download(
        repo_id, local_dir=weights_dir(), allow_patterns=patterns, token=token
    )
    return weights_dir()
