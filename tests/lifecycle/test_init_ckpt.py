"""Weights-only initialisation (``init_ckpt``): fine-tuning starts from a checkpoint's weights
with a fresh optimizer, scheduler, epoch and step."""

from pathlib import Path

import pytest
import torch

import super_resolved_prediction.configs.registry  # noqa: F401
from super_resolved_prediction.train import train
from tests.helpers.experiments import FDRStateCallback, tiny_checkpoint_config

RECIPE = "geosr_argentina_buildings_moss_lite"


def _state(objects: dict) -> FDRStateCallback:
    return next(cb for cb in objects["callbacks"] if isinstance(cb, FDRStateCallback))


@pytest.fixture
def source_checkpoint(tmp_path: Path) -> Path:
    cfg = tiny_checkpoint_config("train", tmp_path / "source", max_epochs=2, recipe=RECIPE)
    train(cfg)
    checkpoint = tmp_path / "source" / "run" / "checkpoints" / "last.ckpt"
    assert torch.load(checkpoint, map_location="cpu", weights_only=False)["global_step"] >= 1
    return checkpoint


def test_init_ckpt_loads_weights_with_a_fresh_optimizer(
    source_checkpoint: Path, tmp_path: Path
) -> None:
    saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    cfg = tiny_checkpoint_config("train", tmp_path / "tuned", max_epochs=1, recipe=RECIPE)
    cfg.init_ckpt = str(source_checkpoint)
    _, objects = train(cfg)
    state = _state(objects)
    # weights at the start of fit are the checkpoint's
    for name, value in state.before.items():
        torch.testing.assert_close(value, saved["state_dict"][name], msg=name)
    # optimizer and counters start fresh, then one step is taken
    assert state.global_step_before == 0
    assert not state.optimizer_state_before["state"]
    assert objects["trainer"].global_step == 1
    assert objects["trainer"].current_epoch == 1  # one epoch run, counted from 0


def test_init_ckpt_strict_rejects_foreign_keys(source_checkpoint: Path, tmp_path: Path) -> None:
    saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    saved["state_dict"]["not_a_parameter"] = torch.zeros(1)
    foreign = tmp_path / "foreign.ckpt"
    torch.save(saved, foreign)
    cfg = tiny_checkpoint_config("train", tmp_path / "strict", max_epochs=1, recipe=RECIPE)
    cfg.init_ckpt = str(foreign)
    with pytest.raises(RuntimeError, match="not_a_parameter"):
        train(cfg)
    cfg = tiny_checkpoint_config("train", tmp_path / "loose", max_epochs=1, recipe=RECIPE)
    cfg.init_ckpt, cfg.init_ckpt_strict = str(foreign), False
    _, objects = train(cfg)
    assert objects["trainer"].global_step == 1


def test_lite_checkpoint_into_joint_with_key_map(source_checkpoint: Path, tmp_path: Path) -> None:
    saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    joint = "geosr_argentina_buildings_moss_joint"
    cfg = tiny_checkpoint_config("train", tmp_path / "nomap", max_epochs=1, recipe=joint)
    cfg.init_ckpt, cfg.init_ckpt_strict = str(source_checkpoint), False
    with pytest.raises(RuntimeError, match="no key matches"):
        train(cfg)  # without the map nothing would load: refused instead of silently random
    cfg = tiny_checkpoint_config("train", tmp_path / "map", max_epochs=1, recipe=joint)
    cfg.init_ckpt, cfg.init_ckpt_strict = str(source_checkpoint), False
    cfg.init_ckpt_map = "lite_to_flow"
    _, objects = train(cfg)
    before = _state(objects).before
    loaded = 0
    for key, value in saved.items():
        for source, target in (
            ("model.encoder.", "utae.encoder."),
            ("model.seg_head.", "feature_head."),
        ):
            if key.startswith(source) and (target + key[len(source) :]) in before:
                torch.testing.assert_close(before[target + key[len(source) :]], value, msg=key)
                loaded += 1
    assert loaded > 0 and any(k.startswith("flow_model.") for k in before)


def test_ckpt_path_takes_precedence(source_checkpoint: Path, tmp_path: Path) -> None:
    saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    cfg = tiny_checkpoint_config(
        "train", tmp_path / "resume", max_epochs=saved["epoch"] + 2, recipe=RECIPE
    )
    cfg.ckpt_path = str(source_checkpoint)
    cfg.init_ckpt = str(source_checkpoint)
    _, objects = train(cfg)
    assert _state(objects).global_step_before == saved["global_step"]  # resumed, not re-init
