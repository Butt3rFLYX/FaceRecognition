import sys

import pytest
from PIL import Image

import face_recognition_app

ORIENTATION = 0x0112  # number of the EXIF field that says how to turn a photo


def save_photo(path, color="red", orientation=None):
    """Save a small photo: 40 x 20 pixels, the right half is always black."""
    photo = Image.new("RGB", (40, 20), color)
    photo.paste("black", (20, 0, 40, 20))
    exif = Image.Exif()
    if orientation:
        exif[ORIENTATION] = orientation
    photo.save(path, exif=exif)


@pytest.fixture
def fake_lib():
    lib = sys.modules["face_recognition"]
    lib.images.clear()
    return lib


def test_loads_one_label_per_image(tmp_path, fake_lib):
    (tmp_path / "alice").mkdir()
    save_photo(tmp_path / "alice" / "1.jpg")
    save_photo(tmp_path / "alice" / "2.PNG")
    (tmp_path / "bob").mkdir()
    save_photo(tmp_path / "bob" / "b.jpeg")

    encodings, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice", "alice", "bob"]
    assert len(encodings) == 3


def test_skips_hidden_and_non_image_files(tmp_path, fake_lib):
    (tmp_path / ".DS_Store").write_bytes(b"x")
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / ".DS_Store").write_bytes(b"x")
    (tmp_path / "alice" / "notes.txt").write_text("hi")
    save_photo(tmp_path / "alice" / "face.jpg")
    (tmp_path / "alice" / "folder.jpg").mkdir()

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice"]
    assert len(fake_lib.images) == 1


def test_broken_images_and_images_without_faces_are_skipped(tmp_path, fake_lib, capsys):
    (tmp_path / "alice").mkdir()
    (tmp_path / "alice" / "broken.jpg").write_bytes(b"x")
    save_photo(tmp_path / "alice" / "noface.jpg", color="black")
    save_photo(tmp_path / "alice" / "good.jpg")

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice"]
    out = capsys.readouterr().out
    assert "broken.jpg" in out
    assert "no face found" in out


def test_sideways_phone_photo_is_turned_upright(tmp_path, fake_lib):
    (tmp_path / "alice").mkdir()
    save_photo(tmp_path / "alice" / "phone.png", orientation=6)  # 6 = turn 90 degrees clockwise

    face_recognition_app.load_known_faces(str(tmp_path))

    photo = fake_lib.images[0]
    assert photo.shape == (40, 20, 3)  # height, width, colors
    assert photo[0, 0].tolist() == [255, 0, 0]  # the red half is now at the top
    assert photo[-1, 0].tolist() == [0, 0, 0]


def test_photo_with_damaged_exif_data_is_still_used(tmp_path, fake_lib):
    (tmp_path / "alice").mkdir()
    Image.new("RGB", (40, 20), "red").save(tmp_path / "alice" / "a.png", exif=b"Exif\x00\x00garbage!")

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == ["alice"]


def test_partly_damaged_picture_is_skipped(tmp_path, fake_lib, capsys):
    (tmp_path / "alice").mkdir()
    path = tmp_path / "alice" / "damaged.png"
    Image.effect_noise((200, 200), 100).save(path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 255  # one wrong byte in the middle of the picture
    path.write_bytes(data)

    _, labels = face_recognition_app.load_known_faces(str(tmp_path))

    assert labels == []
    assert fake_lib.images == []
    assert "Skipping" in capsys.readouterr().out


def test_main_explains_missing_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(face_recognition_app, "recognize_faces_in_video", lambda *a: called.append(a))

    assert face_recognition_app.main() == 1
    assert "known_faces" in capsys.readouterr().out
    assert called == []


@pytest.mark.parametrize("camera_works, exit_code", [(True, 0), (False, 1)])
def test_main_starts_video_with_loaded_faces(tmp_path, monkeypatch, fake_lib, camera_works, exit_code):
    (tmp_path / "known_faces" / "alice").mkdir(parents=True)
    save_photo(tmp_path / "known_faces" / "alice" / "a.jpg")
    monkeypatch.chdir(tmp_path)
    called = []

    def fake_video(encodings, labels):
        called.append(labels)
        return camera_works

    monkeypatch.setattr(face_recognition_app, "recognize_faces_in_video", fake_video)

    assert face_recognition_app.main() == exit_code
    assert called == [["alice"]]
