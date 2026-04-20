import cv2
import mediapipe as mp
from scipy.spatial import distance
import winsound
import threading

# -------------------- FUNCTIONS --------------------

# Eye Aspect Ratio (EAR)
def calculate_EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Mouth Aspect Ratio (MAR)
def calculate_MAR(mouth):
    vertical = distance.euclidean(mouth[0], mouth[1])
    horizontal = distance.euclidean(mouth[2], mouth[3])
    return vertical / horizontal

# Alarm sound (Windows)
def play_alarm():
    for _ in range(3):
        winsound.Beep(1500, 400)

# -------------------- SETUP --------------------

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]

cap = cv2.VideoCapture(0)

counter = 0
alarm_on = False

# -------------------- MAIN LOOP --------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:

            left_eye = []
            right_eye = []
            mouth = []

            # LEFT EYE
            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                left_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # RIGHT EYE
            for idx in RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                right_eye.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # MOUTH
            for idx in MOUTH:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                mouth.append((x, y))
                cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)

            # CALCULATIONS
            EAR = (calculate_EAR(left_eye) + calculate_EAR(right_eye)) / 2.0
            MAR = calculate_MAR(mouth)

            # DISPLAY
            cv2.putText(frame, f"EAR: {EAR:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            cv2.putText(frame, f"MAR: {MAR:.2f}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # ---------------- DROWSINESS ----------------
            if EAR < 0.25:
                counter += 1
            else:
                counter = 0
                alarm_on = False

            if counter > 30:
                cv2.putText(frame, "DROWSINESS ALERT!", (30, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=play_alarm).start()

            # ---------------- YAWNING ----------------
            if MAR > 0.6:
                cv2.putText(frame, "YAWNING!", (30, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=play_alarm).start()

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()