#!/usr/bin/env python3
"""CLI runner for Stage 4: Generalizable Asymmetric U-Net Fine-Tuning."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tyro

from splat4d.train_unet import TrainUNetConfig, train_gaussian_unet


def main():
    cfg = tyro.cli(TrainUNetConfig)
    train_gaussian_unet(cfg)


if __name__ == "__main__":
    main()
