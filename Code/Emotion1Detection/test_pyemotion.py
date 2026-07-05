import cv2 as cv
from PyEmotion import *
import urllib.request
import os

try:
    print("Testing PyEmotion...")
    # downloading a sample face image
    url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
    urllib.request.urlretrieve(url, "lena.jpg")

    PyEmotion()
    er = DetectFace(device='cpu', gpu_id=0)
    frame, emotion = er.predict_emotion(cv.imread("lena.jpg"))
    print("Emotion detected:", emotion)
except Exception as e:
    import traceback
    traceback.print_exc()
