"""Serve the single-task pi0.5 checkpoint for white-block pickup."""

import dataclasses
import logging
import pathlib

import tyro

from serve_ur5_pi05_12tasks_finetuned import Args as BaseArgs
from serve_ur5_pi05_12tasks_finetuned import main


@dataclasses.dataclass
class Args(BaseArgs):
    checkpoint_dir: pathlib.Path = pathlib.Path(
        "/home/cs/ldy_workspace/pi_deploy/pi05_ur5_finetuned_results_20260814/"
        "pi05_ur5_task0_2k_checkpoint"
    )
    config_name: str = "pi05_ur5_task0_2k_deploy"
    default_prompt: str | None = "pick up the white block"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
