import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


UR5_ACTION_DIM = 7
UR5_ACTION_HORIZON = 16
UR5_CONTROL_HZ = 30


def make_ur5_example() -> dict:
    return {
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros((UR5_ACTION_DIM,), dtype=np.float32),
        "prompt": "do something",
    }


def _parse_image(name: str, image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"{name} must have three dimensions, got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"{name} must be an RGB image, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or np.any((image < 0.0) | (image > 1.0)):
            raise ValueError(f"floating-point {name} must contain finite values in [0, 1]")
        image = (image * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8 or floating point, got {image.dtype}")
    return np.ascontiguousarray(image)


def _parse_vector(name: str, value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (UR5_ACTION_DIM,):
        raise ValueError(f"{name} must have shape ({UR5_ACTION_DIM},), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


@dataclasses.dataclass(frozen=True)
class UR5Inputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image("observation/image", data["observation/image"])
        wrist_image = _parse_image("observation/wrist_image", data["observation/wrist_image"])
        state = _parse_vector("observation/state", data["observation/state"])

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != UR5_ACTION_DIM:
                raise ValueError(
                    f"actions must have shape (action_horizon, {UR5_ACTION_DIM}), got {actions.shape}"
                )
            if not np.isfinite(actions).all():
                raise ValueError("actions must contain only finite values")
            inputs["actions"] = actions

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class UR5Outputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim != 2 or actions.shape[-1] < UR5_ACTION_DIM:
            raise ValueError(f"model actions must have shape (action_horizon, >=7), got {actions.shape}")
        actions = actions[:, :UR5_ACTION_DIM]
        if not np.isfinite(actions).all():
            raise ValueError("model actions must contain only finite values")
        return {"actions": actions}
