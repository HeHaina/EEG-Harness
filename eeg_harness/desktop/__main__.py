# Copyright 2026 Ted Black
# SPDX-License-Identifier: Apache-2.0

from .app import main

if __name__ == "__main__":
    main(shots="--shots" in __import__("sys").argv)
