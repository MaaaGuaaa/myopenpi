"""Serve the pi0.5 checkpoint fine-tuned on 12 UR5 tasks."""

import dataclasses
import logging
import pathlib

import tyro

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints
from openpi.training import config


@dataclasses.dataclass
class Args:
    checkpoint_dir: pathlib.Path = pathlib.Path(
        "/home/cs/ldy_workspace/pi_deploy/pi05_ur5_finetuned_results_20260814/"
        "pi05_ur5_all_5k_checkpoint"
    )
    config_name: str = "pi05_ur5_all_5k_deploy"
    norm_asset_id: str = "lerobot_20hz"
    host: str = "0.0.0.0"
    port: int = 8000
    default_prompt: str | None = None


def main(args: Args) -> None:
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    params_dir = checkpoint_dir / "params"
    norm_dir = checkpoint_dir / "assets" / args.norm_asset_id
    if not params_dir.is_dir():
        raise FileNotFoundError(f"missing checkpoint parameters: {params_dir}")
    if not (norm_dir / "norm_stats.json").is_file():
        raise FileNotFoundError(f"missing checkpoint normalization statistics: {norm_dir / 'norm_stats.json'}")

    train_config = config.get_config(args.config_name)
    norm_stats = checkpoints.load_norm_stats(checkpoint_dir / "assets", args.norm_asset_id)
    policy = policy_config.create_trained_policy(
        train_config,
        checkpoint_dir,
        norm_stats=norm_stats,
        default_prompt=args.default_prompt,
    )
    logging.info("Serving fine-tuned pi0.5 checkpoint: %s", checkpoint_dir)
    logging.info("Using inference config: %s", args.config_name)
    logging.info("Using checkpoint normalization asset: %s", norm_dir / "norm_stats.json")
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={
            **policy.metadata,
            "robot": "ur5e_gello",
            "checkpoint": str(checkpoint_dir),
            "norm_stats": str(norm_dir / "norm_stats.json"),
        },
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
