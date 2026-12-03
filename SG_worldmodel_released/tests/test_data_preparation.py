"""Check trajectory packing, training compatibility, and raw-volume sampling."""

import copy

import h5py
import nibabel as nib
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from sonograph.data.build_dataset import build_dataset
from sonograph.data.dataset import SceneGraphPoseDataset
from sonograph.data.surface_sampling import export_surface_samples
from sonograph.engine.trainer import train
from sonograph.scene_graph.slice_sampler import DEFAULTS, LiveSliceSampler
from sonograph.utils import load_config, read_json, resolve_path, write_json


def _graph(area):
    return {
        "nodes": [
            {
                "node_id": name,
                "label": label,
                "component_count": 1,
                "bbox_norm": [0.1, 0.2, 0.3, 0.4],
                "centroid_norm": [0.25, 0.4],
                "area_ratio": area,
            }
            for name, label in (("organ_3", 3), ("organ_4", 4))
        ],
        "triplets": [{"subject": "organ_3", "predicate": "is left of", "object": "organ_4"}],
        "pair_features": [
            {
                "subject": "organ_3",
                "object": "organ_4",
                "relative_dx": 0.2,
                "relative_depth": 0.1,
                "normalized_distance": 0.3,
                "adjacency_score": 0.4,
            }
        ],
    }


@pytest.fixture
def trajectories(tmp_path):
    source = tmp_path / "source"
    write_json(source / "manifest.json", {"train_cases": ["00018"], "test_cases": ["00037"]})
    for case, lengths, area, step in (("00018", [13, 3], 0.2, 1.0), ("00037", [4], 0.9, 20.0)):
        write_json(
            source / "goal_sg_sets" / f"{case}.json",
            {"goals": [{"goal_id": "goal", "observable_graph": _graph(area)}]},
        )
        for number, length in enumerate(lengths):
            trajectory_id = f"scan_{number}"
            action = np.eye(4)
            action[:3, :3] = Rotation.from_rotvec([0.0, 0.0, 0.02]).as_matrix()
            action[0, 3] = step
            pose = np.eye(4)
            pose[1, 3] = 100 * number
            frames = []
            for index in range(length):
                frames.append(
                    {
                        "frame_idx": index,
                        "pose_body_T": pose.tolist(),
                        "observable_graph": _graph(area),
                        "has_next_action": index < length - 1,
                        "delta_next_T": action.tolist(),
                        "delta_translation_local_mm": [step, 0, 0],
                        "delta_rotvec_local_rad": [0, 0, 0.02],
                    }
                )
                pose = pose @ action
            write_json(
                source / "trajectories" / case / f"{trajectory_id}.json",
                {
                    "trajectory_id": trajectory_id,
                    "terminal_goal_id": "goal",
                    "frames": frames,
                },
            )
    return source


def test_packing_preserves_windows_actions_and_train_only_statistics(trajectories, tmp_path):
    output = tmp_path / "packed"
    report = build_dataset(
        trajectories, output, schema_path=resolve_path("configs/gallbladder/graph_schema.json")
    )
    assert report["status"] == "PASS"
    assert report["total_cases"] == 2 and report["total_samples"] == 17
    assert report["train_cases"] == ["00018"] and report["test_cases"] == ["00037"]
    with h5py.File(output / "cache/train.h5", "r") as cache:
        samples = cache["samples"]
        np.testing.assert_array_equal(samples["history_frame_index"][0], [-1] * 9 + [0])
        np.testing.assert_array_equal(samples["future_frame_index"][0], np.arange(1, 11))
        np.testing.assert_array_equal(samples["history_frame_index"][10], np.arange(1, 11))
        np.testing.assert_array_equal(samples["future_frame_index"][11], [12] + [-1] * 9)
        np.testing.assert_array_equal(samples["history_frame_index"][12], [-1] * 9 + [13])
        for row in range(14):
            history = samples["history_frame_index"][row]
            future = samples["future_frame_index"][row]
            indices = np.r_[history[history >= 0], future[future >= 0]]
            assert np.unique(cache["frames/trajectory_index"][indices]).size == 1
            current = cache["frames/pose_body_T"][history[-1]]
            next_pose = cache["frames/pose_body_T"][future[0]]
            np.testing.assert_allclose(
                current @ samples["condition_action_delta_T"][row], next_pose
            )
        valid = samples["future_valid_mask"][:].astype(bool)
        expected_relative = samples["future_relative_pose_T"][:][..., :3, 3][valid].mean(axis=0)
        assert "pose_body_T" not in cache["goals"]
    normalization = read_json(output / "normalization.json")
    assert normalization["node_continuous"]["mean"][-1] == pytest.approx(0.2)
    assert normalization["action_translation_local_mm"]["mean"][0] == pytest.approx(1)
    np.testing.assert_allclose(
        normalization["future_relative_translation_mm"]["mean"], expected_relative
    )
    dataset = SceneGraphPoseDataset(output / "cache/train.h5")
    sample = dataset[12]
    assert len(dataset) == 14 and sample["case_id"] == "00018"
    assert not sample["history"]["node_valid_mask"][:-1].any()
    assert sample["goal_sg_set"]["node_features"].shape == (22, 7, 8)
    dataset.close()

    # Exercise the real trainer on a generated cache, including backpropagation.
    config = load_config("configs/gallbladder.yaml")
    model_config = read_json(resolve_path(config["model_config"]))
    model_config.update(d_model=16, heads=2, ffn_dim=32, encoder_layers=1, decoder_layers=1)
    write_json(tmp_path / "model.json", model_config)
    config.update(
        dataset=str(output),
        normalization=str(output / "normalization.json"),
        model_config=str(tmp_path / "model.json"),
    )
    config["training"].update(batch_size=2, num_workers=0, amp=False)
    train(config, torch.device("cpu"), output=tmp_path / "train", smoke_test=True)


@pytest.mark.parametrize("problem", ["overlap", "action", "vector", "short", "schema", "output"])
def test_invalid_sources_are_rejected_before_writing(trajectories, tmp_path, problem):
    output = tmp_path / "packed"
    schema_path = None
    if problem == "overlap":
        write_json(
            trajectories / "manifest.json", {"train_cases": ["00018"], "test_cases": ["00018"]}
        )
    elif problem in {"action", "vector", "short"}:
        path = trajectories / "trajectories/00018/scan_0.json"
        value = read_json(path)
        if problem == "action":
            value["frames"][0]["delta_next_T"][0][3] += 1
        elif problem == "vector":
            value["frames"][0]["delta_translation_local_mm"][0] += 1
        else:
            value["frames"] = value["frames"][:1]
        write_json(path, value)
    elif problem == "schema":
        schema = read_json(resolve_path("configs/gallbladder/graph_schema.json"))
        schema["max_triplets"] = 0
        schema_path = tmp_path / "schema.json"
        write_json(schema_path, schema)
    else:
        output.mkdir()
        (output / "keep.txt").write_text("existing data")
    with pytest.raises((ValueError, FileExistsError)):
        build_dataset(trajectories, output, schema_path=schema_path)
    assert not (output / "cache").exists()
    if problem == "output":
        assert (output / "keep.txt").read_text() == "existing data"


def test_raw_surface_export_preserves_world_coordinates(tmp_path):
    root = tmp_path / "volumes"
    case = root / "00018"
    case.mkdir(parents=True)
    coordinates = np.indices((41, 41, 41)) - 20
    radius = np.sqrt(np.square(coordinates).sum(axis=0))
    labels = np.zeros(radius.shape, dtype=np.int16)
    labels[radius <= 17] = 4
    labels[(radius >= 15.5) & (radius <= 17)] = 13
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [100, -70, 30]
    nib.save(nib.Nifti1Image(np.zeros_like(radius, dtype=np.float32), affine), case / "ct.nii.gz")
    nib.save(nib.Nifti1Image(labels, affine), case / "labelmap.nii.gz")
    settings = {
        "initial_position_mm": [174, -30, 70],
        "output_size": [32, 24],
        "mode_2": {"axis_step_mm": 8, "theta_step_deg": 15},
        "random_local_rotation_per_pose": {"enabled": False},
    }
    report = export_surface_samples(root, "00018", tmp_path / "sampled", settings)
    assert report["valid_pose_count"] > 0 and report["expert_trajectory"] is False
    with np.load(tmp_path / "sampled/surface_samples.npz") as data:
        ijk = np.rint((data["skin_points_world_mm"] - affine[:3, 3]) / 2).astype(int)
        assert np.all(labels[tuple(ijk.T)] == 13)
        poses = data["pose_world_T"]
        np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-5)
        np.testing.assert_array_equal(poses[:, 3], np.tile([0, 0, 0, 1], (len(poses), 1)))
        np.testing.assert_array_equal(data["variant_pose_world_T"][:, 0], poses)
    assert {path.name for path in case.iterdir()} == {"ct.nii.gz", "labelmap.nii.gz"}


def test_sampler_rejects_misaligned_raw_labelmap(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    for name, x in (("ct", 0), ("label", 1)):
        affine = np.eye(4)
        affine[0, 3] = x
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), affine), path)
        cfg[f"{name}_path"] = str(path)
    with pytest.raises(ValueError, match="affine"):
        LiveSliceSampler(cfg)
