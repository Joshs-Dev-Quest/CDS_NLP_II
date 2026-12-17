"""Configuration checks run without inference dependencies, network, or GPU."""

from dataclasses import replace
from pathlib import Path

import pytest

from nlp_project.models.config import load_model_config


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/models.toml"


# def test_checked_in_config_is_pinned_and_provisional():
#     config = load_model_config(CONFIG_PATH)
#     assert config.qwen.model_id == "Qwen/Qwen2.5-VL-7B-Instruct"
#     assert config.internvl.model_id == "OpenGVLab/InternVL3-8B"
#     assert config.generation.generation_kwargs() == {
#         "do_sample": False,
#         "num_beams": 1,
#         "num_return_sequences": 1,
#         "max_new_tokens": 1024,
#     }
#     with pytest.raises(ValueError, match="provisional"):
#         config.require_calibrated_output()
#     calibrated = replace(
#         config,
#         generation=replace(config.generation, output_limit_provisional=False),
#     )
#     calibrated.require_calibrated_output()


@pytest.mark.parametrize(
    "old,new",
    [
        ('revision = "cc594898137f460bfe9f0759e9844b3ce807cfb5"', 'revision = "main"'),
        ("do_sample = false", "do_sample = true"),
        ("num_beams = 1", "num_beams = 2"),
        ("num_return_sequences = 1", "num_return_sequences = true"),
        ("max_new_tokens = 1024", "max_new_tokens = 0"),
        ("max_new_tokens = 1024", "max_new_tokens = 1.5"),
        # ("output_limit_provisional = true", 'output_limit_provisional = "true"'),
        ('device = "cuda:0"', 'device = "automatic"'),
        ('device = "cuda:0"', 'device = "cpu"'),
        ('dtype = "bfloat16"', 'dtype = "int8"'),
        ("min_pixels = 3136", "min_pixels = 12845057"),
        ("min_pixels = 3136", "min_pixels = true"),
        ("image_size = 448", "image_size = 224"),
        ("min_tiles = 1", "min_tiles = 13"),
        ("max_tiles = 12", "max_tiles = 0"),
        ("use_thumbnail = true", 'use_thumbnail = "true"'),
        ("trust_remote_code = false", "trust_remote_code = true"),
        ('model_id = "OpenGVLab/InternVL3-8B"', 'model_id = "another/model"'),
        ("max_new_tokens = 1024", "max_tokens = 1024"),
        ("num_beams = 1", ""),
        ("[runtime]", "[runtime_typo]"),
    ],
)
def test_rejects_invalid_config(tmp_path, old, new):
    path = tmp_path / "models.toml"
    path.write_text(CONFIG_PATH.read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_model_config(path)


def test_cpu_configuration_is_explicit(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        CONFIG_PATH.read_text()
        .replace('device = "cuda:0"', 'device = "cpu"')
        .replace('dtype = "bfloat16"', 'dtype = "float32"')
    )
    assert load_model_config(path).runtime.device == "cpu"


def test_unknown_generation_setting_is_rejected(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        CONFIG_PATH.read_text().replace("[generation]", "[generation]\ntop_p = 0.9")
    )
    with pytest.raises(ValueError, match="top_p"):
        load_model_config(path)
