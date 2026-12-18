"""Replace the heavy camera and face libraries with small fakes.

The tests only check the program's own logic (which files are loaded, what
happens when the folder is missing), so neither dlib nor OpenCV nor a camera
is needed.
"""

import sys
import types

fake_cv2 = types.ModuleType("cv2")
sys.modules.setdefault("cv2", fake_cv2)


class FakeFaceRecognition(types.ModuleType):
    def __init__(self):
        super().__init__("face_recognition")
        self.loaded = []

    def load_image_file(self, path):
        if path.endswith("broken.jpg"):
            raise OSError("cannot identify image file")
        self.loaded.append(path)
        return path

    def face_encodings(self, image, locations=None):
        if image.endswith("noface.jpg"):
            return []
        return [f"encoding of {image}"]


sys.modules["face_recognition"] = FakeFaceRecognition()
