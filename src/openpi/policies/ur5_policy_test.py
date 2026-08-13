import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import ur5_policy
from openpi.training import config as _config


def test_ur5_inputs_maps_observation_to_model_inputs():
    base = np.full((3, 12, 16), 0.5, dtype=np.float32)
    wrist = np.full((12, 16, 3), 7, dtype=np.uint8)
    state = np.arange(7, dtype=np.float32)
    actions = np.arange(21, dtype=np.float32).reshape(3, 7)

    result = ur5_policy.UR5Inputs(model_type=_model.ModelType.PI05)(
        {
            "observation/image": base,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "actions": actions,
            "prompt": b"pick up the block",
        }
    )

    assert result["image"]["base_0_rgb"].shape == (12, 16, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    np.testing.assert_array_equal(result["image"]["left_wrist_0_rgb"], wrist)
    assert not result["image_mask"]["right_wrist_0_rgb"]
    np.testing.assert_array_equal(result["state"], state)
    np.testing.assert_array_equal(result["actions"], actions)
    assert result["prompt"] == "pick up the block"


def test_ur5_inputs_rejects_wrong_state_dimension():
    example = ur5_policy.make_ur5_example()
    example["observation/state"] = np.zeros(6, dtype=np.float32)

    with pytest.raises(ValueError, match=r"shape \(7,\)"):
        ur5_policy.UR5Inputs(model_type=_model.ModelType.PI05)(example)


def test_ur5_outputs_returns_only_robot_dimensions():
    actions = np.arange(64, dtype=np.float32).reshape(2, 32)

    result = ur5_policy.UR5Outputs()({"actions": actions})

    np.testing.assert_array_equal(result["actions"], actions[:, :7])


def test_pi05_ur5_config_round_trips_absolute_joint_actions(tmp_path):
    config = _config.get_config("pi05_ur5e_gello")
    data_config = config.data.create(tmp_path, config.model)
    state = np.arange(7, dtype=np.float32)
    actions = np.stack([state + 0.1, state + 0.2])
    actions[:, 6] = [0.25, 0.75]

    repacked = transforms.compose(data_config.repack_transforms.inputs)(
        {
            "image": np.zeros((8, 10, 3), dtype=np.uint8),
            "wrist_image": np.zeros((8, 10, 3), dtype=np.uint8),
            "state": state,
            "actions": actions.copy(),
            "prompt": "move",
        }
    )
    transformed = transforms.compose(data_config.data_transforms.inputs)(repacked)

    np.testing.assert_allclose(transformed["actions"][:, :6], actions[:, :6] - state[:6])
    np.testing.assert_allclose(transformed["actions"][:, 6], actions[:, 6])

    restored = transforms.compose(data_config.data_transforms.outputs)(
        {"state": transformed["state"], "actions": transformed["actions"].copy()}
    )
    np.testing.assert_allclose(restored["actions"], actions)
    assert config.policy_metadata == {
        "action_dim": ur5_policy.UR5_ACTION_DIM,
        "action_horizon": ur5_policy.UR5_ACTION_HORIZON,
        "control_hz": ur5_policy.UR5_CONTROL_HZ,
    }
