import numpy as np
import mediapipe as mp
import cv2
import pyautogui

pyautogui.FAILSAFE = True


BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]
    print(hand_landmarks)
    h, w, _ = annotated_image.shape
    for lm in hand_landmarks[5:9]:

      cx, cy = int(lm.x * w), int(lm.y * h)
      cv2.circle(annotated_image, (cx, cy), 4, (0, 255, 0), -1)


    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks]
    y_coordinates = [landmark.y for landmark in hand_landmarks]
    text_x = int(min(x_coordinates) * width)
    text_y = int(min(y_coordinates) * height) - MARGIN

    # Draw handedness (left or right hand) on the image.
    cv2.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

  return annotated_image

def check_left_index_finger(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)
  centroid = np.array([0, 0])
  landmarks = np.zeros((21, 2))
  dist = 1000
  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]
    # print(hand_landmarks)
    h, w, _ = annotated_image.shape
    # Landmark list:
    # 0  = WRIST
    # THUMB
    # 1  = THUMB_CMC
    # 2  = THUMB_MCP
    # 3  = THUMB_IP
    # 4  = THUMB_TIP
    # INDEX FINGER
    # 5  = INDEX_MCP
    # 6  = INDEX_PIP
    # 7  = INDEX_DIP
    # 8  = INDEX_TIP
    # MIDDLE FINGER
    # 9  = MIDDLE_MCP
    # 10 = MIDDLE_PIP
    # 11 = MIDDLE_DIP
    # 12 = MIDDLE_TIP
    # RING FINGER
    # 13 = RING_MCP
    # 14 = RING_PIP
    # 15 = RING_DIP
    # 16 = RING_TIP
    # PINKY
    # 17 = PINKY_MCP
    # 18 = PINKY_PIP
    # 19 = PINKY_DIP
    # 20 = PINKY_TIP
    
    for i, lm in enumerate(hand_landmarks):
      cx, cy = int(lm.x * w), int(lm.y * h)
      landmarks[i] = np.array([cx, cy])
      # centroid[0] += cx
      # centroid[1] += cy
      cv2.circle(annotated_image, (cx, cy), 4, (0, 255, 0), -1)
    centroid = np.sum(landmarks, axis=0) / 21
    cv2.circle(annotated_image, (int(centroid[0]), int(centroid[1])), 4, (0, 0, 255), -1)
    
    # Distance between thumb tip and index tip
    dist = np.mean(np.square(landmarks[8]-landmarks[4]))

    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    # x_coordinates = [landmark.x for landmark in hand_landmarks]
    # y_coordinates = [landmark.y for landmark in hand_landmarks]
    # text_x = int(min(x_coordinates) * width)
    # text_y = int(min(y_coordinates) * height) - MARGIN
    text_x = int(landmarks[:, 0].min())
    text_y = int(landmarks[:, 1].min())  - MARGIN


    # Draw handedness (left or right hand) on the image.
    cv2.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

  return annotated_image, centroid, dist


scale = 0.5
model_path = "/Users/dkuczkow/moje/python/virtualmouse/hand_landmarker.task"



# Create a hand landmarker instance with the live stream mode:
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    print('hand landmarker result: {}'.format(result))

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    # result_callback=print_result
    )
cap = cv2.VideoCapture(0)
first_cent = None
DISTTHRESH = 500


with HandLandmarker.create_from_options(options) as landmarker:
  # The landmarker is initialized. Use it here.
  while cap.isOpened():
    success, image = cap.read()
    if not success:
      print("Ignoring empty camera frame.")
      # If loading a video, use 'break' instead of 'continue'.
      continue
    small = cv2.resize(image, None, fx=scale, fy=scale)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    result = landmarker.detect(mp_image)
    annotated_image, centroid, dist = check_left_index_finger(small, result)
    if first_cent is not None and dist < DISTTHRESH:
      mult = 1.5
      motion = mult * (centroid - first_cent)
      if np.any(np.abs(motion)>100):
        motion = np.array([0, 0])
      print("motion", motion)
      pyautogui.moveRel(-int(motion[0]), int(motion[1]), duration=0)
    first_cent = centroid

    # annotated_image = draw_landmarks_on_image(small, result)

    cv2.imshow("img", annotated_image) # cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(5) & 0xFF == 27:
      break
cap.release()

# # For webcam input:
# with mp_hands.Hands(
#     model_complexity=0,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5) as hands:
#   while cap.isOpened():
#     success, image = cap.read()
#     if not success:
#       print("Ignoring empty camera frame.")
#       # If loading a video, use 'break' instead of 'continue'.
#       continue

#     # To improve performance, optionally mark the image as not writeable to
#     # pass by reference.
#     image.flags.writeable = False
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     results = hands.process(image)

#     # Draw the hand annotations on the image.
#     image.flags.writeable = True
#     image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
#     if results.multi_hand_landmarks:
#       for hand_landmarks in results.multi_hand_landmarks:
#         mp_drawing.draw_landmarks(
#             image,
#             hand_landmarks,
#             mp_hands.HAND_CONNECTIONS,
#             mp_drawing_styles.get_default_hand_landmarks_style(),
#             mp_drawing_styles.get_default_hand_connections_style())
#     # Flip the image horizontally for a selfie-view display.
#     cv2.imshow('MediaPipe Hands', cv2.flip(image, 1))
#     if cv2.waitKey(5) & 0xFF == 27:
#       break
# cap.release()
