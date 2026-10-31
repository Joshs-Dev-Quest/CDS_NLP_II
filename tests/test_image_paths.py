"""Check image lookup using temporary files, without downloading map images."""

import os
from pathlib import Path

import pytest

from nlp_project.data.loader import load_csv_records, resolve_image_path


@pytest.fixture
def image_dir(tmp_path):
    directory = tmp_path / "images"
    directory.mkdir()
    return directory


@pytest.mark.parametrize("path_type", [str, Path])
def test_resolves_existing_image_in_subdirectory(image_dir, path_type):
    relative = Path("maps with spaces") / "Karte ä.png"
    image = image_dir / relative
    image.parent.mkdir()
    image.write_bytes(b"temporary file; image decoding is out of scope")

    resolved = resolve_image_path(path_type(relative), path_type(image_dir))

    assert resolved == image.resolve()
    assert resolved.is_absolute()
    assert resolved.read_bytes() == image.read_bytes()


def test_resolves_relative_image_directory(tmp_path, image_dir, monkeypatch):
    image = image_dir / "map.png"
    image.touch()
    monkeypatch.chdir(tmp_path)

    assert resolve_image_path("./map.png", "images") == image.resolve()


def test_image_directory_controls_lookup(tmp_path, image_dir, monkeypatch):
    # A file with the same name in the working directory must not be used.
    (tmp_path / "map.png").touch()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError) as error:
        resolve_image_path("map.png", image_dir)

    assert error.value.filename == str(image_dir / "map.png")


def test_resolves_image_names_from_csv_fixture(image_dir):
    fixture = Path(__file__).parent / "fixtures/mapverse-original-questions.csv"
    records = load_csv_records(fixture)
    expected = []
    for row in records:
        image = image_dir / row["image_name"]
        image.touch()
        expected.append(image.resolve())

    assert [
        resolve_image_path(row["image_name"], image_dir) for row in records
    ] == expected


@pytest.mark.parametrize("relative", ["missing.png", "missing/map.png"])
def test_rejects_missing_image(image_dir, relative):
    with pytest.raises(FileNotFoundError) as error:
        resolve_image_path(relative, image_dir)

    assert error.value.filename == str(image_dir / relative)


@pytest.mark.parametrize("relative", ["map.png", ".", Path()])
def test_rejects_directory_as_image(image_dir, relative):
    (image_dir / "map.png").mkdir()

    with pytest.raises(ValueError, match="image_path.*regular file"):
        resolve_image_path(relative, image_dir)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO requires POSIX")
def test_rejects_special_file_as_image(image_dir):
    os.mkfifo(image_dir / "map.png")

    with pytest.raises(ValueError, match="image_path.*regular file"):
        resolve_image_path("map.png", image_dir)


@pytest.mark.parametrize("relative", ["", " ", "\t\n"])
def test_rejects_empty_image_path(image_dir, relative):
    with pytest.raises(ValueError, match="image_path.*empty"):
        resolve_image_path(relative, image_dir)


def test_rejects_absolute_image_path_even_inside_directory(image_dir):
    image = image_dir / "map.png"
    image.touch()

    with pytest.raises(ValueError, match="image_path.*relative"):
        resolve_image_path(image, image_dir)


@pytest.mark.parametrize("exists", [False, True])
def test_rejects_parent_traversal(tmp_path, image_dir, exists):
    if exists:
        (tmp_path / "outside.png").touch()

    with pytest.raises(ValueError, match="image_path.*outside image_dir"):
        resolve_image_path("../outside.png", image_dir)


def test_rejects_symlink_to_file_outside_directory(tmp_path, image_dir):
    outside = tmp_path / "outside.png"
    outside.touch()
    (image_dir / "map.png").symlink_to(outside)

    with pytest.raises(ValueError, match="image_path.*outside image_dir"):
        resolve_image_path("map.png", image_dir)


def test_rejects_symlink_to_directory_with_same_prefix(tmp_path, image_dir):
    outside = tmp_path / "images-other"
    outside.mkdir()
    (outside / "map.png").touch()
    (image_dir / "maps").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="image_path.*outside image_dir"):
        resolve_image_path("maps/map.png", image_dir)


def test_resolves_symlink_to_image_inside_directory(image_dir):
    image = image_dir / "original.png"
    image.touch()
    (image_dir / "alias.png").symlink_to("original.png")

    assert resolve_image_path("alias.png", image_dir) == image.resolve()


def test_rejects_broken_symlink(image_dir):
    (image_dir / "alias.png").symlink_to("missing.png")

    with pytest.raises(FileNotFoundError):
        resolve_image_path("alias.png", image_dir)


def test_accepts_symlink_as_image_directory(tmp_path, image_dir):
    image = image_dir / "map.png"
    image.touch()
    alias = tmp_path / "image-link"
    alias.symlink_to(image_dir, target_is_directory=True)

    assert resolve_image_path("map.png", alias) == image.resolve()


def test_rejects_missing_image_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        resolve_image_path("map.png", missing)

    assert not missing.exists()


def test_rejects_file_as_image_directory(tmp_path):
    file = tmp_path / "images"
    file.touch()

    with pytest.raises(NotADirectoryError, match="image_dir.*directory"):
        resolve_image_path("map.png", file)
