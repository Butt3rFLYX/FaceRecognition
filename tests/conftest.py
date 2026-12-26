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
        self.images = []

    def face_encodings(self, image, locations=None):
        """A completely black image counts as a photo without a face."""
        self.images.append(image)
        return ["encoding"] if image.any() else []


sys.modules["face_recognition"] = FakeFaceRecognition()
