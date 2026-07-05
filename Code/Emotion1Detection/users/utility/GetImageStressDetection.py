import os
import cv2
import numpy as np
from django.conf import settings


class ImageExpressionDetect:
    """
    Emotion/stress detection from a face image.
    Uses OpenCV Haar Cascade for face detection and a pre-trained Keras model
    (model.h5) for emotion classification. Falls back to a grayscale-intensity
    heuristic if the model cannot be loaded.
    """

    # Emotion labels matching the model's output classes (alphabetical order,
    # as produced by Keras ImageDataGenerator.flow_from_directory)
    EMOTION_LABELS = {
        0: "Angry",
        1: "Disgusted",
        2: "Fearful",
        3: "Happy",
        4: "Neutral",
        5: "Sad",
        6: "Surprised",
    }

    def _load_model(self):
        """Load the Keras model. Using 'torch' backend as a workaround for TF DLL issues."""
        model_path = os.path.join(settings.BASE_DIR, 'model.h5')
        if not os.path.exists(model_path):
            print("[EmotionDetect] model.h5 not found")
            return None
        try:
            import os as sys_os
            sys_os.environ['KERAS_BACKEND'] = 'torch'
            import keras
            from keras.models import Sequential
            from keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense

            # Reconstruct the architecture using Keras 3 with Torch backend
            model = Sequential()
            model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
            model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
            model.add(MaxPooling2D(pool_size=(2, 2)))
            model.add(Dropout(0.25))
            model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            model.add(MaxPooling2D(pool_size=(2, 2)))
            model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
            model.add(MaxPooling2D(pool_size=(2, 2)))
            model.add(Dropout(0.25))
            model.add(Flatten())
            model.add(Dense(1024, activation='relu'))
            model.add(Dropout(0.5))
            model.add(Dense(7, activation='softmax'))

            model.load_weights(model_path)
            return model
        except Exception as e:
            print(f"[EmotionDetect] Error loading model: {str(e)}")
            import traceback
            traceback.print_exc()
            pass
        return None

    def _get_cascade_path(self):
        """Return path to Haar cascade XML (shipped with the project)."""
        project_cascade = os.path.join(settings.BASE_DIR, 'haarcascade_frontalface_default.xml')
        if os.path.exists(project_cascade):
            return project_cascade
        # Fallback: use OpenCV's bundled cascade
        return cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

    def _predict_with_model(self, model, face_gray_48):
        """Run the loaded model on a 48x48 grayscale face crop."""
        # Shape expected: (1, 48, 48, 1)
        inp = np.expand_dims(np.expand_dims(face_gray_48, -1), 0).astype('float32') / 255.0
        prediction = model.predict(inp, verbose=0)
        idx = int(np.argmax(prediction))
        return self.EMOTION_LABELS.get(idx, "Unknown")

    def _heuristic_emotion(self, face_gray):
        """
        Simple pixel-intensity heuristic when the model is unavailable.
        Darker face regions tend to correlate with lower arousal (sad/neutral),
        brighter with neutral/happy.  This is a rough approximation only.
        """
        mean_intensity = float(np.mean(face_gray))
        if mean_intensity < 60:
            return "Sad"
        elif mean_intensity < 100:
            return "Neutral"
        elif mean_intensity < 140:
            return "Happy"
        else:
            return "Surprised"

    def getExpression(self, imagepath):
        """
        Detect the dominant emotion from the given image file.

        Parameters
        ----------
        imagepath : str
            Filename (relative to MEDIA_ROOT) of the uploaded image.

        Returns
        -------
        str  – detected emotion string, e.g. "Happy", "Sad", "Angry", …
        """
        filepath = os.path.join(settings.MEDIA_ROOT, imagepath)

        if not os.path.exists(filepath):
            print(f"[EmotionDetect] File not found: {filepath}")
            return "Unknown"

        frame = cv2.imread(filepath)
        if frame is None:
            print(f"[EmotionDetect] Could not read image: {filepath}")
            return "Unknown"

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cascade_path = self._get_cascade_path()
        facecasc = cv2.CascadeClassifier(cascade_path)

        faces = facecasc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

        if len(faces) == 0:
            print(f"[EmotionDetect] No face detected in {filepath}.")
            # Instead of using the full image, which might be junk, let the user know
            return "No Face Detected"
        else:
            # Use the first (largest) detected face
            (x, y, w, h) = faces[0]
            roi_gray = cv2.resize(gray[y:y + h, x:x + w], (48, 48))

        # Try using the pre-trained Keras model
        model = self._load_model()
        if model is not None:
            try:
                emotion = self._predict_with_model(model, roi_gray)
                print(f"[EmotionDetect] Model predicted: {emotion} for {filepath}")
                return emotion
            except Exception as e:
                print(f"[EmotionDetect] Model prediction failed ({e}), using heuristic.")

        # Fallback: heuristic
        emotion = self._heuristic_emotion(roi_gray)
        print(f"[EmotionDetect] Heuristic emotion: {emotion} for {filepath}")
        return emotion

    def getLiveDetect(self):
        """Run live webcam emotion detection (opens a camera window)."""
        cascade_path = self._get_cascade_path()
        facecasc = cv2.CascadeClassifier(cascade_path)
        model = self._load_model()

        cap = cv2.VideoCapture(0)
        print("[EmotionDetect] Live detection started. Press Q to exit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = facecasc.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (255, 0, 0), 2)
                roi_gray = cv2.resize(gray[y:y + h, x:x + w], (48, 48))

                if model is not None:
                    try:
                        emotion = self._predict_with_model(model, roi_gray)
                    except Exception:
                        emotion = self._heuristic_emotion(roi_gray)
                else:
                    emotion = self._heuristic_emotion(roi_gray)

                cv2.putText(frame, emotion, (x + 20, y - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow('Stress Detection - Press Q to Exit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
