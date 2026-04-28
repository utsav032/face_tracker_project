import cv2
import mediapipe as mp
import time


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

mode = "FIRST_NUMBER"

first_number = None
second_number = None
operator = None
result = None
message = "Show 1-5 fingers for first number"

last_count = None
stable_start = time.time()


def count_fingers(hand_landmarks, hand_label):
    fingers = []

    if hand_label == "Right":
        fingers.append(1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0)
    else:
        fingers.append(1 if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x else 0)

    tips = [8, 12, 16, 20]
    for tip in tips:
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y else 0)

    return sum(fingers)


def is_stable(count, seconds):
    global last_count, stable_start

    if count != last_count:
        last_count = count
        stable_start = time.time()
        return False

    return time.time() - stable_start >= seconds


def reset_all():
    global mode, first_number, second_number, operator, result, message, last_count
    mode = "FIRST_NUMBER"
    first_number = None
    second_number = None
    operator = None
    result = None
    message = "Reset done. Show first number"
    last_count = None


def calculate():
    global result, message

    if operator == "+":
        result = first_number + second_number
    elif operator == "-":
        result = first_number - second_number
    elif operator == "*":
        result = first_number * second_number
    elif operator == "/":
        if second_number == 0:
            result = None
            message = "Cannot divide by zero"
            return
        result = first_number / second_number

    message = f"Result: {first_number} {operator} {second_number} = {result}"


while True:
    success, frame = cap.read()

    if not success:
        print("Camera not found")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_result = hands.process(rgb)

    finger_count = None

    if hand_result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(hand_result.multi_hand_landmarks, hand_result.multi_handedness):
            hand_label = handedness.classification[0].label
            draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_count = count_fingers(hand_landmarks, hand_label)

            # Long 5 fingers = reset only
            if finger_count == 5 and is_stable(5, 2.0):
                reset_all()

            # First number input
            elif mode == "FIRST_NUMBER" and finger_count in [1, 2, 3, 4, 5] and is_stable(finger_count, 1.0):
                first_number = finger_count
                mode = "OPERATOR"
                message = "Now choose operator: 1=+, 2=-, 3=*, 4=/"
                last_count = None

            # Operator input
            elif mode == "OPERATOR" and finger_count in [1, 2, 3, 4] and is_stable(finger_count, 1.0):
                if finger_count == 1:
                    operator = "+"
                elif finger_count == 2:
                    operator = "-"
                elif finger_count == 3:
                    operator = "*"
                elif finger_count == 4:
                    operator = "/"

                mode = "SECOND_NUMBER"
                message = "Now show second number 1-5"
                last_count = None

            # Second number input
            elif mode == "SECOND_NUMBER" and finger_count in [1, 2, 3, 4, 5] and is_stable(finger_count, 1.0):
                second_number = finger_count
                calculate()
                mode = "RESULT"
                last_count = None

    # UI text
    cv2.putText(frame, f"Fingers: {finger_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(frame, f"Mode: {mode}", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"First: {first_number}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Operator: {operator}", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Second: {second_number}", (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if result is not None:
        cv2.putText(frame, f"Answer: {result}", (20, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

    cv2.putText(frame, message, (20, 330),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, "Operator: 1=ADD  2=SUB  3=MULTIPLY  4=DIVIDE", (20, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Hold 5 fingers for 2 sec = RESET | Q = Quit", (20, 465),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Gesture Calculator", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()