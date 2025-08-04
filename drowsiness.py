import cv2
import time
import pygame

# Load Haar cascades for face and eye detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Thresholds
DROWSINESS_TIME = 2  # seconds

# Variables to track drowsiness
start_time = None
drowsy = False

# Start video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame for better detection
    frame = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Preprocess the frame
    gray_frame = cv2.equalizeHist(gray_frame)
    gray_frame = cv2.GaussianBlur(gray_frame, (5, 5), 0)

    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.2, minNeighbors=7, minSize=(50, 50))

    eyes_detected = False
    for (x, y, w, h) in faces:
        roi_gray = gray_frame[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20))
        if len(eyes) >= 2:  # At least two eyes detected
            eyes_detected = True
            break

    # Check if eyes are not detected
    if not eyes_detected:
        if start_time is None:
            start_time = time.time()
        elif time.time() - start_time > DROWSINESS_TIME:
            drowsy = True
    else:
        start_time = None
        drowsy = False

    # Display bright red screen if drowsy
    if drowsy:
        frame[:] = (0, 0, 255)  # Bright red
        pygame.init()
        pygame.mixer.init()

        sound = pygame.mixer.Sound("C:/Users/gayat/Downloads/BKL TORI/alarm.wav")  # audio file path
        sound.play()
        
    cv2.putText(frame, "Drowsy" if drowsy else "Awake", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Drowsiness Detection", frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()