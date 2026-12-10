# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Grog3D from the command line: one or more unposed images -> a complete scene mesh.

    python run.py view0.png view1.png view2.png view3.png --out out/
    python run.py assets/example/room --out out/room --texture --bake-kernels trellis2-cuda

The first image is the reference view. `python run.py --help` lists every option;
docs/USAGE.md explains them. Same as the `grog3d` command installed by pip.
"""

from grog3d.inference.run import main

if __name__ == "__main__":
    main()
