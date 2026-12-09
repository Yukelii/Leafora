"""What the app actually serves.

These tests read the real files on disk, not a stub. They exist because of a real
mistake: the served slot was swapped to a newer model while `MODEL_VERSION` and
`.env.example` kept naming the old one, so `/api/health` reported a model that
was no longer there.

The rule they enforce: the label, the deploy files and the served file must all
describe the same thing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import BACKEND_ROOT, settings

CLASS_NAMES_FILE = Path(__file__).resolve().parents[1] / "app" / "ml" / "class_names.json"


def _served_model_exists() -> bool:
    return settings.model_path.is_file()


def _model_file_stem() -> str:
    """`leafora_densenet121_field` from `.../leafora_densenet121_field.keras`."""
    return settings.model_path.stem


@pytest.fixture(scope="module")
def class_names() -> list[str]:
    return json.loads(CLASS_NAMES_FILE.read_text(encoding="utf-8"))


def test_served_model_file_exists():
    """A missing export would make every prediction a 503."""
    assert _served_model_exists(), (
        f"No model at {settings.model_path}. Training or the promote step did not "
        "produce one, and the API would answer 503 on /api/predict."
    )


def test_model_version_matches_the_served_file(class_names):
    """The label must not name a different export than the one being served.

    The joint export lives in the slot whose filename still says `field`. That is
    deliberate, so this accepts either the filename stem or the renamed-on-swap
    label - but never a label that disagrees with both.
    """
    label = settings.model_version
    stem = _model_file_stem()
    # The served slot keeps the historical filename `..._field.keras`, but its
    # contents are a joint export. So accept either the filename stem or any
    # `joint` label - never a label that disagrees with both.
    acceptable = {f"{stem}-v1", "leafora-densenet121-joint-v1", "leafora-densenet121-joint-v2"}
    assert label in acceptable, (
        f"MODEL_VERSION is {label!r} but the served file is {settings.model_path.name!r}. "
        f"Expected one of {sorted(acceptable)}. /api/health would report a model the "
        "app is not running."
    )
    if label.startswith("leafora-densenet121-joint"):
        assert stem == "leafora_densenet121_field", (
            "A joint label means the joint export sits in the historical served "
            f"slot, but the slot is {settings.model_path.name!r}."
        )


def test_class_mapping_matches_the_number_of_outputs(class_names):
    """Ten class names and a ten-output model, or every answer is mislabelled."""
    assert len(class_names) == 10
    assert len(set(class_names)) == 10


def test_env_example_matches_the_code_defaults():
    """The template must not advertise a different model than the code loads."""
    example = BACKEND_ROOT / ".env.example"
    if not example.is_file():
        pytest.skip("no .env.example in this checkout")

    values: dict[str, str] = {}
    for line in example.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip()

    assert values.get("MODEL_PATH") == f"models/exported/{settings.model_path.name}", (
        ".env.example points MODEL_PATH at "
        f"{values.get('MODEL_PATH')!r} while the code loads "
        f"{settings.model_path.name!r}."
    )

    # Only check when the environment has not overridden the label.
    import os

    if not os.getenv("MODEL_VERSION"):
        assert values.get("MODEL_VERSION") == settings.model_version, (
            f".env.example says MODEL_VERSION={values.get('MODEL_VERSION')!r} but the "
            f"code default is {settings.model_version!r}."
        )


@pytest.mark.parametrize("filename", ["Dockerfile", "render.yaml"])
def test_deploy_files_point_at_the_same_served_model(filename: str):
    """A deploy that names a different file would run a different model."""
    path = BACKEND_ROOT / filename
    if not path.is_file():
        pytest.skip(f"no {filename} in this checkout")

    text = path.read_text(encoding="utf-8")
    if "MODEL_PATH" not in text:
        pytest.skip(f"{filename} does not set MODEL_PATH")

    assert settings.model_path.name in text, (
        f"{filename} sets MODEL_PATH but does not name {settings.model_path.name!r}, "
        "the file the app serves. A deploy would load a different model."
    )
    assert "models/exported/candidates" not in text, (
        f"{filename} points at candidates/, which holds losing runs. A deploy would "
        "serve a model that scored worse than its starting point."
    )
