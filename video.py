import cv2
import mediapipe as mp
import pyautogui

# Initialize mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror image
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            h, w, c = img.shape

            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            # Index finger tip (id = 8)
            if lm_list:
                x1, y1 = lm_list[8][1], lm_list[8][2]

                # Convert coordinates to screen size
                screen_x = screen_width / w * x1
                screen_y = screen_height / h * y1

                pyautogui.moveTo(screen_x, screen_y)

                # Thumb tip (id = 4)
                x2, y2 = lm_list[4][1], lm_list[4][2]

                # Click gesture (distance between thumb & index)
                distance = ((x2 - x1)**2 + (y2 - y1)**2)**0.5

                if distance < 30:
                    pyautogui.click()

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Cursor Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()