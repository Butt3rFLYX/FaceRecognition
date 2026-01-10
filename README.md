# Face Recognition Program  
  
This repository contains a Python program for real time face recognition using a webcam. The application uses the face_recognition library and OpenCV to detect and identify faces in video frames. It demonstrates a simple pipeline for loading known faces, encoding them, capturing video and comparing detected faces to known encodings.  
  
## Features  
  
* Load multiple known faces from a directory structure where each subfolder name is used as the label.  
* Capture video from the default camera and detect faces in each frame.  
* Compare detected faces with the known face encodings and display names for recognized faces.  
* Label unknown faces if no match is found.  
* The program is self contained and uses pre trained models included in the face_recognition library.  
  
## Prerequisites  
  
* Python 3.x  
* face_recognition library  
* OpenCV for Python  
  
Install dependencies with:  
  
```
pip install face_recognition opencv_python
```  
  
## Usage  
  
1. Create a directory named `known_faces` in the project root.  
2. Inside `known_faces`, create a subdirectory for each person you want to recognize and place one or more images of that person in the subfolder.  
3. Run the script `face_recognition_app.py`. The webcam window will open and display recognized faces in real time.  
4. Press the `q` key to exit the program.
