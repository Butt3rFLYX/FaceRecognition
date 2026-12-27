import os
import sys

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}


def load_photo(path):
    """
    Load a photo as an RGB array, turned the right way up.
    Phones often store portrait photos sideways together with a note (EXIF) how
    to turn them. Without turning, no face is found in such a photo.
    """
    with Image.open(path) as image:
        image.load()  # a damaged picture must fail here, not inside the try below
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            pass  # damaged EXIF data (Pillow raises many different errors): use the photo as it is
        return np.array(image.convert("RGB"))


def load_known_faces(known_dir):
    """
    Read images from a directory and return encodings and labels.
    Each subdirectory name is treated as the label.
    Hidden files and files that are not images are skipped.
    """
    known_encodings = []
    known_labels = []
    for label in sorted(os.listdir(known_dir)):
        subdir = os.path.join(known_dir, label)
        if label.startswith('.') or not os.path.isdir(subdir):
            continue
        for img_name in sorted(os.listdir(subdir)):
            img_path = os.path.join(subdir, img_name)
            _, extension = os.path.splitext(img_name)
            if img_name.startswith('.') or extension.lower() not in IMAGE_EXTENSIONS:
                continue
            if not os.path.isfile(img_path):
                continue
            try:
                image = load_photo(img_path)
            except (OSError, ValueError) as error:
                print(f"Skipping {img_path}: {error}")
                continue
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_encodings.append(encodings[0])
                known_labels.append(label)
            else:
                print(f"Skipping {img_path}: no face found")
    return known_encodings, known_labels


def recognize_faces_in_video(known_encodings, known_labels):
    """
    Open the default camera and process each frame to find and recognize faces.
    Returns True if the user ended the program and False if the camera failed.
    """
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Unable to access camera")
        return False
    try:
        while True:
            ret, frame = video_capture.read()
            if not ret:
                print("The camera stopped sending pictures.")
                return False
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                matches = face_recognition.compare_faces(known_encodings, face_encoding)
                name = "Unknown"
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                if len(face_distances) > 0:
                    best_match_index = face_distances.argmin()
                    if matches[best_match_index]:
                        name = known_labels[best_match_index]
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                # Keep the label inside the picture when the face is at the top edge.
                text_y = top - 10 if top > 20 else bottom + 20
                cv2.putText(frame, name, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return True
    finally:
        video_capture.release()
        cv2.destroyAllWindows()


def main():
    known_faces_directory = "known_faces"
    if not os.path.isdir(known_faces_directory):
        print(f"The folder '{known_faces_directory}' was not found. "
              "Create it and add one subfolder with photos per person (see README).")
        return 1
    encodings, labels = load_known_faces(known_faces_directory)
    if not encodings:
        print("No known faces were loaded, so every face will be shown as 'Unknown'.")
    return 0 if recognize_faces_in_video(encodings, labels) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.")
