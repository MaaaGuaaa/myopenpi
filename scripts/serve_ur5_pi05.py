"""Serve pi0.5-base with the UR5e/GELLO input and output transforms.

The server accepts a WebSocket observation containing two RGB images, a
seven-dimensional UR5e state, and a prompt. It applies the UR5e mapping and
normalization, runs pi0.5, then returns seven-dimensional absolute joint and
gripper targets. This process never connects to or commands robot hardware.
"""

import dataclasses
import logging
import pathlib
import socket

import tyro

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config


@dataclasses.dataclass
class Args:
    checkpoint_dir: pathlib.Path = pathlib.Path("~/.cache/openpi/openpi-assets/checkpoints/pi05_base")
    host: str = "0.0.0.0"
    port: int = 8000
    default_prompt: str | None = None


def main(args: Args) -> None:
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    norm_stats = checkpoint_dir / "assets" / "ur5e" / "norm_stats.json"
    if not (checkpoint_dir / "params").is_dir():
        raise FileNotFoundError(f"missing checkpoint parameters: {checkpoint_dir / 'params'}")
    if not norm_stats.is_file():
        raise FileNotFoundError(f"missing UR5e normalization statistics: {norm_stats}")

    train_config = config.get_config("pi05_ur5e_gello")
    policy = policy_config.create_trained_policy(
        train_config,
        checkpoint_dir,
        default_prompt=args.default_prompt,
    )
    logging.info("Serving pi05_base with UR5e normalization from %s", norm_stats)
    logging.info("Expected observation keys: observation/image, observation/wrist_image, observation/state, prompt")
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={
            **policy.metadata,
            "robot": "ur5e_gello",
            "checkpoint": str(checkpoint_dir),
            "norm_stats": "ur5e",
        },
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
