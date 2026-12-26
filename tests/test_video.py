"""The video loop with a fake camera, a fake window and fake faces."""

import numpy as np
import pytest

import face_recognition_app


class FakeCamera:
    """Delivers the given number of black pictures and then fails."""

    def __init__(self, pictures, opened=True):
        self.pictures = pictures
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.pictures == 0:
            return False, None
        self.pictures -= 1
        return True, np.zeros((100, 100, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def run(monkeypatch):
    """Run the loop with one face in every picture and return (result, names shown)."""
    cv2 = face_recognition_app.cv2
    library = face_recognition_app.face_recognition

    def run(camera, distances=(), labels=(), key=-1):
        shown = []
        fakes = {
            "VideoCapture": lambda index: camera,
            "cvtColor": lambda frame, code: frame,
            "rectangle": lambda *args: None,
            "putText": lambda frame, name, *args: shown.append(name),
            "imshow": lambda title, frame: None,
            "waitKey": lambda delay: key,
            "destroyAllWindows": lambda: None,
            "COLOR_BGR2RGB": 4,
            "FONT_HERSHEY_SIMPLEX": 0,
        }
        for name, fake in fakes.items():
            monkeypatch.setattr(cv2, name, fake, raising=False)
        monkeypatch.setattr(library, "face_locations", lambda frame: [(30, 60, 60, 30)], raising=False)
        monkeypatch.setattr(library, "face_encodings", lambda frame, places: ["encoding"])
        monkeypatch.setattr(library, "face_distance", lambda known, face: np.array(distances), raising=False)
        monkeypatch.setattr(
            library, "compare_faces", lambda known, face: [d <= 0.6 for d in distances], raising=False
        )
        result = face_recognition_app.recognize_faces_in_video(list(labels), list(labels))
        return result, shown

    return run


@pytest.mark.parametrize(
    "distances, labels, expected",
    [
        ([0.5, 0.3], ["alice", "bob"], "bob"),  # both are close enough, bob is closer
        ([0.9, 0.8], ["alice", "bob"], "Unknown"),
        ([], [], "Unknown"),
    ],
)
def test_shows_the_closest_known_person(run, distances, labels, expected):
    camera = FakeCamera(pictures=5)
    assert run(camera, distances, labels, key=ord("q")) == (True, [expected])
    assert camera.released


def test_lost_camera_is_reported(run, capsys):
    camera = FakeCamera(pictures=2)
    result, shown = run(camera)
    assert result is False
    assert len(shown) == 2
    assert "stopped sending pictures" in capsys.readouterr().out
    assert camera.released


def test_missing_camera_is_reported(run, capsys):
    result, shown = run(FakeCamera(pictures=0, opened=False))
    assert result is False
    assert shown == []
    assert "Unable to access camera" in capsys.readouterr().out
