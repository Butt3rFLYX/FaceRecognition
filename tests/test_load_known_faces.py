import sys

import pytest

import face_recognition_app


@pytest.fixture
def fake_lib():
    lib = sys.modules["face_recognition"]
    lib.loaded.clear()
    return lib


def test_loads_one_label_per_image(tmp_path, fake_lib):
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / "1.jpg").write_bytes(b"x")
    (tmp_path / "alice" / "2.PNG").write_bytes(b"x")
    (tmp_path / "bob").mkdir()
    (tmp_path / "bob" / "b.jpeg").write_bytes(b"x")

    encodings, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice", "alice", "bob"]
    assert len(encodings) == 3


def test_skips_hidden_and_non_image_files(tmp_path, fake_lib):
    (tmp_path / ".DS_Store").write_bytes(b"x")
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / ".DS_Store").write_bytes(b"x")
    (tmp_path / "alice" / "notes.txt").write_text("hi")
    (tmp_path / "alice" / "face.jpg").write_bytes(b"x")
    (tmp_path / "alice" / "folder.jpg").mkdir()

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice"]
    assert len(fake_lib.loaded) == 1
    assert fake_lib.loaded[0].endswith("face.jpg")


def test_broken_images_and_images_without_faces_are_skipped(tmp_path, fake_lib, capsys):
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / "broken.jpg").write_bytes(b"x")
    (tmp_path / "alice" / "noface.jpg").write_bytes(b"x")
    (tmp_path / "alice" / "good.jpg").write_bytes(b"x")

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice"]
    out = capsys.readouterr().out
    assert "broken.jpg" in out
    assert "no face found" in out


def test_main_explains_missing_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(face_recognition_app, "recognize_faces_in_video", lambda *a: called.append(a))

    assert face_recognition_app.main() == 1
    assert "known_faces" in capsys.readouterr().out
    assert called == []


def test_main_starts_video_with_loaded_faces(tmp_path, monkeypatch, fake_lib):
    (tmp_path / "known_faces" / "alice").mkdir(parents=True)
    (tmp_path / "known_faces" / "alice" / "a.jpg").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(face_recognition_app, "recognize_faces_in_video", lambda *a: called.append(a))

    assert face_recognition_app.main() == 0
    assert called and called[0][1] == ["alice"]
