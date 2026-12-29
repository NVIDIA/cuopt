# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import glob
import re
import sys

for filename in glob.iglob("**/*.ipynb", recursive=True):
    skip = False

    if "/build/" in filename:
        skip = True

    for line in open(filename, "r"):
        if re.search("# Skip notebook test", line):
            skip = True
            print(f"SKIPPING {filename} (marked as skip)", file=sys.stderr)
            break

    if not skip:
        print(filename)
