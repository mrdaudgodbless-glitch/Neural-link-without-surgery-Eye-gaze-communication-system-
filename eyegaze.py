# NEURAL LINK WITHOUT SURGERY
# Eye gaze communication system for paralysed patients
# GenHacks 2026 - Health care track
# built with Opencv-mediaPipe

import time  # time: To measure the time taken

import cv2  # opencv2: To open the camera, show video, draw keyboard on the screen
import mediapipe as mp  # Media pipe: Google Ai to find the faces + eyes + iris
import numpy as np  # NUmpy: To doaths fast (average of the eye position)
import pyttsx3  # pyttsx3: To make the computer speak louder the characters or text
from mediapipe.tasks import (
    python,  # Media pipe: Google Ai to find the faces + eyes + iris
)
from mediapipe.tasks.python import vision  # Media pipe: Google Ai

# ---- SPEECH ENGINE ----
engine = pyttsx3.init()        # start the speaker
engine.setProperty('rate',150) # setting the speaking speed


def speak(text):               # function called when patients wants to speak
    print(f'SPEAKING: {text}') # show the spoken text on the terminal
    engine.say(text)           # puts the text in the speaker
    engine.runAndWait()        # wait until it finishes to speak


# ---- MEDIAPIPE SETUP ----    
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_faces=1,min_face_detection_confidence=0.5,min_face_presence_confidence=0.5,min_tracking_confidence=0.5)

face_landmarker = vision.FaceLandmarker.create_from_options(options)
starter_time=time.monotonic()  # to measure the time taken by the model to process the frame
last_timestamp = -1



# Iris landmarks for media pipe
LEFT_EYE = [468, 469, 470, 471, 472]
RIGHT_EYE = [473, 474, 475, 476, 477]


#----- KEYBOARD SETUP -------

# simple keybord structure
KEYS = [["YES", "NO", "WATER", "HELP"], 
        ["PAIN", "FOOD", "MUM", "DOCTOR"], 
        ["A", "B", "C", "D", "E"], 
        ["F", "G", "H", "I", "J"],
        ["K", "L", "M", "N","O"],
        ["P", "Q", "R", "S","T"],
        ["U", "V", "W", "X","Y"],
        
        ["CLEAR", "SPEAK", "DELETE", "EXIT"]]

selected_row = 0
selected_col = 0
sentence = ""

# addition of the colors
BG = (25, 25, 45)  # dark navy background color
EMERGENCY = (0, 80, 255) # Red-Orange
LETTER_BG = (80,70,50) #dark blue grey
SELECTED = (0, 255, 0) # selected
SPEAK_BLUE = (255, 130, 0) # Blue speak

last_action_time = time.time()
gaze_hold_time = 1.2  

# drawing keyboard on the screen
def draw_keyboard (frame, row, col):
    h, w, _ = frame.shape

    #paint the whole screen dark navy
    frame[:] = BG

    cv2.rectangle (frame, (0,0),(w,80),(35,35,65),(-1))
    cv2.putText(frame, "Eye-Gaze communication system", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)
    cv2.putText (frame, f"Message: {sentence}", (10, 60),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)   
    
    # drawing keys.
    rows = len(KEYS)
    cols = 4
    key_w = w // cols
    key_h = (h-100) // rows

    


    for r in range(rows):
        for c in range(cols):
            x = c * key_w
            y = 100 + r * key_h
            x1 = (c+1) * key_w -5
            y1 = 100 + (r+1) * key_h -5
            
            # color arrangement
            if r == row and c == col:
                cv2.rectangle(frame, (x, y),(x1, y1), SELECTED, -1)
                text_color = (0, 0, 0) #black text green

            elif r == row and c == col:
                #EMERGENCY ROWS  
                cv2.rectangle(frame, (x, y),(x1, y1), EMERGENCY, -1) 
                text_color = (255, 255, 255)
            elif KEYS [r][c] == 'SPEAK':
                # SPEAK = Blue
                cv2.rectangle(frame, (x, y),(x1, y1), SPEAK_BLUE, -1) 
                text_color = (255, 255, 255)    
            else:
                cv2.rectangle(frame, (x, y),(x1, y1), LETTER_BG, -1)
                text_color = ( 255, 255, 255)

            text = KEYS [r][c] 
            text_size = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0] 
            tX =   x + (key_w - text_size[0]) // 2
            tY =   y + (key_h + text_size[1]) // 2
            cv2.putText(frame, text, (tX, tY),cv2.FONT_HERSHEY_SIMPLEX, 0.7,text_color, 2)
    
    cv2.putText(frame, "look LEFT/RIGHT to move    DOWN to select    UP to speak",(10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return frame            


def get_gaze_direction(landmarks, w, h):
    # getting left iris center
    left_x1 = np.mean ([landmarks[i].x for i in LEFT_EYE]) * w  
    left_y1 = np.mean ([landmarks[i].y for i in LEFT_EYE]) * h

    # getting right iris center            
    right_x1 = np.mean ([landmarks[i].x for i in RIGHT_EYE]) * w
    right_y1 = np.mean ([landmarks[i].y for i in RIGHT_EYE]) * h

    # Average both eyes to get a single gaze point
    eye_x = (left_x1 + right_x1) / 2
    eye_y = (left_y1 + right_y1) / 2

    #use nose tip to determine gaze direction
    nose_tip_x = landmarks[1].x * w
    nose_tip_y = landmarks[1].y * h

    dx = eye_x - nose_tip_x
    dy = eye_y - nose_tip_y

    # Threshold to determine gaze direction
    if dx < -15:
        return "LEFT"
    elif dx > 15:
        return "RIGHT"
    elif dy < -15:
        return "UP"
    elif dy > 15:
        return "DOWN"
    else:
        return "CENTER"


def main():   # THE ENGINE OF THE SYSTEM
    global selected_row, selected_col, sentence, last_action_time

    cap = cv2.VideoCapture('video.mp4')  # open the camera
    starter_time = time.monotonic()  
    last_timestamp = -1

    while True:
        ret, frame = cap.read()  # read the camera frame
        if not ret:
            print("Failed to access the camera.")
            break

        frame = cv2.flip(frame, 1)  # flip the frame horizontally
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # convert to RGB for mediapipe
        # process the frame with mediapipe image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        #Generate the time stamp for the current frame
        timestamp_ms = int((time.monotonic() - starter_time) * 1000)

        timestamp_ms = max(timestamp_ms, last_timestamp + 1)
        last_timestamp = timestamp_ms

        # Detecting the face landmarks uding the new media pipe API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = face_landmarker.detect_for_video(mp_image, timestamp_ms)


        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            gaze_direction = get_gaze_direction(landmarks, w, h)

            current_time = time.time()
            if gaze_direction == "UP":
                selected_row = max(0, selected_row - 1)
                last_action_time = current_time
            elif gaze_direction == "DOWN":
                if selected_row < 5:
                    selected_row += 1
                else: 
                    selected_row = min(len(KEYS) - 1, selected_row + 1)
                    last_action_time = current_time 
                                      
                
            elif gaze_direction == "LEFT":
                selected_col = max(0, selected_col - 1)
                last_action_time = current_time
            elif gaze_direction == "RIGHT":
                selected_col = min(3, selected_col + 1)
                last_action_time = current_time

            if current_time - last_action_time > gaze_hold_time:
                key_pressed = KEYS[selected_row][selected_col]
                if key_pressed == "CLEAR":
                    sentence = ""
                elif key_pressed == "DELETE":
                    sentence = sentence[:-1]
                elif key_pressed == "SPEAK":
                    speak(sentence)
                    sentence = ""
                elif key_pressed == "EXIT":
                    break
                else:
                    sentence += key_pressed + " "
                last_action_time = current_time

        frame = draw_keyboard(frame, selected_row, selected_col)
        cv2.imshow("Eye_gaze communication", frame)
        


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
