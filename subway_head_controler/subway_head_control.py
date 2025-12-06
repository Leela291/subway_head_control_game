import cv2
import mediapipe as mp
import pyautogui

# Initialize MediaPipe and webcam
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()
cap = cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    frame_height, frame_width, _ = frame.shape

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # Nose tip (landmark #1)
        nose = landmarks[1]
        x = int(nose.x * frame_width)
        y = int(nose.y * frame_height)

        # Draw a circle on nose
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Define central neutral region
        center_x = frame_width // 2
        center_y = frame_height // 2
        offset = 30  # Tolerance in pixels

        # Move Left
        if x < center_x - offset:
            pyautogui.press("left")

        # Move Right
        elif x > center_x + offset:
            pyautogui.press("right")

        # Move Up (Jump)
        elif y < center_y - offset:
            pyautogui.press("up")

        # Move Down (Slide)
        elif y > center_y + offset:
            pyautogui.press("down")

    cv2.imshow("Subway Head Controller", frame)

    if cv2.waitKey(1) == 27:  # Press Esc to quit
        break

cap.release()
cv2.destroyAllWindows()
