import os
import cv2
import face_recognition


def load_known_faces(known_dir):
    """
    Read images from a directory and return encodings and labels.
    Each subdirectory name is treated as the label.
    """
    known_encodings = []
    known_labels = []
    for label in os.listdir(known_dir):
        subdir = os.path.join(known_dir, label)
        if not os.path.isdir(subdir):
            continue
        for img_name in os.listdir(subdir):
            img_path = os.path.join(subdir, img_name)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_encodings.append(encodings[0])
                known_labels.append(label)
    return known_encodings, known_labels


def recognize_faces_in_video(known_encodings, known_labels):
    """
    Open the default camera and process each frame to find and recognize faces.
    """
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Unable to access camera")
        return
    try:
        while True:
            ret, frame = video_capture.read()
            if not ret:
                break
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
                cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Face Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        video_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    known_faces_directory = "known_faces"
    encodings, labels = load_known_faces(known_faces_directory)
    recognize_faces_in_video(encodings, labels)
