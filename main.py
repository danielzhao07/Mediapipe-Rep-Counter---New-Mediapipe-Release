# Import dependencies
import mediapipe as mp # Google's mediapipe library for pose detection
import numpy as np # numpy library
import cv2 as cv # camera, image and frame processing, drawing
import angles # file to calculate angles made my mouvement
import time # 3needed for time stamps

# MediaPipe Tasks API shortcuts (less typing)
BaseOptions = mp.tasks.BaseOptions # basic settings for file path
PoseLandmarker = mp.tasks.vision.PoseLandmarker # like mp.solutions.pose, but main pose detection class
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions # configuration options
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult # type of result, for type hints, detecting people, landmarkers, coords
VisionRunningMode = mp.tasks.vision.RunningMode # how to run, ie: image, video, live stream

# Path to your model
MODEL_PATH = r"C:\Users\danie\OneDrive - University of Waterloo\Co-op Grind\pose_landmarker_lite.task" # tell mp where to find AI model file
# use r for raw string, \ is interpreted literally

# Landmark indices (replaces mp_pose.PoseLandmark enum)
class PoseLandmark: # PoseLandmark class with landmark indices to make code more readable
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32

# Pose connections (which landmarks connect to which)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),  # left eye to left ear
    (0, 4), (4, 5), (5, 6), (6, 8),  # right eye to right ear
    (9, 10),  # mouth
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso
    (23, 24),  # hips
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
    (27, 29), (29, 31), (27, 31),  # left foot
    (28, 30), (30, 32), (28, 32),  # right foot
    (15, 17), (15, 19), (15, 21), (17, 19),  # left hand
    (16, 18), (16, 20), (16, 22), (18, 20),  # right hand
] # refer to landmarks diagram for connections
# tuples define connections and where lines should be drawn. (11, 13) can be used to draw a line between left should and left arm

cap = cv.VideoCapture(0) # setting up video capture device / int represents the recording device like webcam

# Curl counter variables
counter = 0
stage = None # whether at down or up position
latest_result = None # stores most recent detection from mp

# Callback function for LIVE_STREAM mode - mp will call when results are ready
def result_callback(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int): # result is PoseLandMarkerResult (detection result), output_image is mp.Image (image that is processed), timestamp_ms is the int of frame passed
    global latest_result # global to modify latest_result outside of function
    latest_result = result # save the latest result from result
# mediapipe will automatically call this function when it gets the results. this callback is needed because detect_async doesn't recturn
# anything

# Function to draw landmarks manually with OpenCV
def draw_landmarks(image, detection_result): # pass in image and detection result
    if detection_result is None or not detection_result.pose_landmarks: # if there is no detection object or no people are found (pose_landmarks list is empty), exit
        return
    
    h, w, c = image.shape # get dimensions: height, width, channels (3 for BGR color) -> Returns: (height, width, channel #s)
    
    for pose_landmarks in detection_result.pose_landmarks: # loop through each detected person (typically only 1 person, so 1 iteration)
        # Draw connections (lines between landmarks)
        for connection in POSE_CONNECTIONS: 
            start_idx, end_idx = connection # set starting and ending index to the tuple in POSE_CONNECTIONS (like (11, 13)), start_idx = 11, end_idx = 13 (tuple unpacking)
            start_lm = pose_landmarks[start_idx] # set variable to starting landmark (through indexing), like pose_landmarks(person 1)[11], so left shoulder
            end_lm = pose_landmarks[end_idx] # set variable to ending landmark (through indexing)
            
            # convert to pixel coordinates - convert from normalized to pixel coordinates
            start_point = (int(start_lm.x * w), int(start_lm.y * h)) # normalize start point (multiply x by w, y b height)
            end_point = (int(end_lm.x * w), int(end_lm.y * h)) # normalize end point (multiply x by w, y b height)
            
            cv.line(image, start_point, end_point, (245, 66, 230), 2)  # draw purple line with OpenCV
        
        # Draw landmarks (circles), loop through all 33 landmarks in person n (typically person 0)
        for lm in pose_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h) # normalize the coordinates
            cv.circle(image, (cx, cy), 4, (245, 117, 66), -1)  # orange dots

## Setup mediapipe instance
base_options = BaseOptions(model_asset_path=MODEL_PATH) # create base options with path to the model file
options = PoseLandmarkerOptions( # configure the options
    base_options=base_options, # file path
    running_mode=VisionRunningMode.LIVE_STREAM, # set running mode to live video (webcam)
    min_pose_detection_confidence=0.7, # only detect poses if 70%+ confident
    min_pose_presence_confidence=0.7, # only consider a person present if 70%+ confident
    min_tracking_confidence=0.7, # only track if 70%+ confident
    result_callback=result_callback # tell mp to call this function when results are ready
)

def rep_exercise(landmark_1, landmark_2, landmark_3):
    # Get coordinates (specifically x and y coords)
    joint_1 = [landmarks[landmark_1].x, landmarks[landmark_1].y] # store x and y coordinate of the left shoulder in a list
    joint_2 = [landmarks[landmark_2].x, landmarks[landmark_2].y] # store x and y coordinate of the elbow in a list
    joint_3 = [landmarks[landmark_3].x, landmarks[landmark_3].y] # store x and y coordinate of the wrist in a list

    # Calculate angle between the 3 landmarks
    angle = angles.calculate_angle(joint_1, joint_2, joint_3) # angle is measured at the elbow

    # Visualize Angle on screen
    cv.putText(image, str(int(angle)),
                tuple(np.multiply(joint_2, [640, 480]).astype(int)),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA)
    # ^ use cv2 putText method: pass in image, angle by converting to string, determine where positioning is (multiply elbow coordinate and dimensions of webcam) (convert to int then tuple, tuple holds x and y coordinate based on the webcam video)
    # font type, font size, colour of font (white), line width, line type

    return angle

def rep_logic(min, max, angle):
    global stage, counter # needed so we modify the global variables, not create local ones
    # Curl counter logic
    if angle > max: # if angle is greater than 160 (max), then down position
        stage = 'down'
    if angle < min and stage == 'down': # if angle is less than 30 (min) and stage is currently in down position
        stage = 'up' # reset to up
        counter += 1 # count 1 rep
        print(counter)

    return stage, counter

# with, as ensures cleanup when done. pose is the detector object
with PoseLandmarker.create_from_options(options) as pose: # set up new instance of mediapipe feed, access Pose estimation model. leverage as the variable pose
    while cap.isOpened(): # while loop - while cap is open / live feed
        ret, frame = cap.read() # ret is return variable to check if frame is read successfully, frame is the image - cap.read() reads the feed

        # Recolor image to RGB for results (mp needs RGB)
        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB) # re-order the colour arrays

        # Make detection (async - results come via callback)

        #wrap image in mp format, namely pass in the standard RGB image and pass in the pixel image (from numpy array raw pixels)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image) # mediapipe requires this, set image format to RGB, and get the data (image read from cv)
        timestamp_ms = int(time.time() * 1000) # get current time in milliseconds, returns milliseconds since 1970
        pose.detect_async(mp_image, timestamp_ms) # send the image to mp for processing, and the time it was taken. 
        # async returns it immediately and the result will come back later via result_callback

        # Recolour back to BGR
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR) # re-render back to BGR, since opencv reads BGR and needed for display/drawing later

        # Extract landmarks (connection points)
        try:
            if latest_result and latest_result.pose_landmarks: # if there is a PoseLandmarkerResult object and if there is at least a person, continue
                landmarks = latest_result.pose_landmarks[0] # variable to hold landmarks, 0 gets first person detected

                angle = rep_exercise(PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST)

                stage, counter = rep_logic(120, 160, angle) # min, max, angle


                # # Get coordinates (specifically x and y coords)
                # shoulder = [landmarks[PoseLandmark.LEFT_SHOULDER].x, landmarks[PoseLandmark.LEFT_SHOULDER].y] # store x and y coordinate of the left shoulder in a list
                # elbow = [landmarks[PoseLandmark.LEFT_ELBOW].x, landmarks[PoseLandmark.LEFT_ELBOW].y] # store x and y coordinate of the elbow in a list
                # wrist = [landmarks[PoseLandmark.LEFT_WRIST].x, landmarks[PoseLandmark.LEFT_WRIST].y] # store x and y coordinate of the wrist in a list

                # # Calculate angle between the 3 landmarks
                # angle = angles.calculate_angle(shoulder, elbow, wrist) # angle is measured at the elbow

                # # Visualize Angle on screen
                # cv.putText(image, str(int(angle)),
                #            tuple(np.multiply(elbow, [640, 480]).astype(int)),
                #            cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA)
                # # ^ use cv2 putText method: pass in image, angle by converting to string, determine where positioning is (multiply elbow coordinate and dimensions of webcam) (convert to int then tuple, tuple holds x and y coordinate based on the webcam video)
                # # font type, font size, colour of font (white), line width, line type

                # # Curl counter logic
                # if angle > 160: # if angle is greater than 160, then down position
                #     stage = 'down'
                # if angle < 30 and stage == 'down': # if angle is less than 30 and stage is currently in down position
                #     stage = 'up' # reset to up
                #     counter += 1 # count 1 rep
                #     print(counter)

        except:
            pass # pass if no detections or error / step out of loop. prevents program from crashing

        # use try and except block to avoiding destroy entire feed, pass if no detections are made

        # Render curl counter and visualize to screen
        # Setup status box
        cv.rectangle(image, (0,0), (225, 73), (245, 117, 16), thickness=-1) # image, start point of box, end point of box, colour, fill in square (-1 thickness)

        # Rep Data / Write in Box
        cv.putText(image, 'REPS', (15, 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv.LINE_AA) # displays title

        cv.putText(image, str(counter), (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 1, cv.LINE_AA) # displays counter

        # Stage Data / Write in Box
        cv.putText(image, 'STAGE', (65, 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv.LINE_AA) # displays title

        cv.putText(image, stage, (60, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 1, cv.LINE_AA) # displays stage

        # ^^ image, text to display, start coordinate, font, font size, colour, line width, line type

        # Render detections
        # draw detections to image
        draw_landmarks(image, latest_result) # call drawing function draw the skeleton diagram

        # display image with new landmarks drawn
        cv.imshow('Mediapipe Feed', image) # pop up window to visualize the image (frame)

        if cv.waitKey(10) & 0xFF == ord('q'): # break loop if window is closed or q is pressed
            break

    cap.release() # release the video feed camera
    cv.destroyAllWindows() # close all OpenCV windows