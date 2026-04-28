import cv2
import mediapipe as mp
import math


def distance(p1, p2):
    return math.dist(p1, p2)


def point(landmarks, index, width, height):
    lm = landmarks[index]
    return (int(lm.x * width), int(lm.y * height))


cap = cv2.VideoCapture(0)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:
    success, frame = cap.read()

    if not success:
        print("Camera not found")
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    eye_status = "No Face"
    expression = "No Face"
    color = (0, 0, 255)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Eye points
            left_eye_top = point(landmarks, 159, width, height)
            left_eye_bottom = point(landmarks, 145, width, height)
            right_eye_top = point(landmarks, 386, width, height)
            right_eye_bottom = point(landmarks, 374, width, height)

            left_eye_height = distance(left_eye_top, left_eye_bottom)
            right_eye_height = distance(right_eye_top, right_eye_bottom)
            avg_eye_height = (left_eye_height + right_eye_height) / 2

            if avg_eye_height < 5:
                eye_status = "Eyes Closed"
                color = (0, 0, 255)
            else:
                eye_status = "Eyes Open"
                color = (0, 255, 0)

            # Mouth points
            mouth_left = point(landmarks, 61, width, height)
            mouth_right = point(landmarks, 291, width, height)
            mouth_top = point(landmarks, 13, width, height)
            mouth_bottom = point(landmarks, 14, width, height)

            mouth_width = distance(mouth_left, mouth_right)
            mouth_height = distance(mouth_top, mouth_bottom)

            mouth_ratio = mouth_height / mouth_width

            if mouth_ratio > 0.35:
                expression = "Surprised / Mouth Open 😮"
            elif mouth_width > 75:
                expression = "Smiling 😊"
            else:
                expression = "Neutral 😐"

            # Draw face key points
            cv2.circle(frame, mouth_left, 4, (255, 255, 0), -1)
            cv2.circle(frame, mouth_right, 4, (255, 255, 0), -1)
            cv2.circle(frame, mouth_top, 4, (0, 255, 255), -1)
            cv2.circle(frame, mouth_bottom, 4, (0, 255, 255), -1)

            cv2.putText(
                frame,
                f"Mouth Ratio: {mouth_ratio:.2f}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

    cv2.putText(frame, eye_status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, expression, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Facial Expression Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()