import main
import angles

# Get coordinates (specifically x and y coords)
shoulder = [landmarks[PoseLandmark.LEFT_SHOULDER].x, landmarks[PoseLandmark.LEFT_SHOULDER].y] # store x and y coordinate of the left shoulder in a list
elbow = [landmarks[PoseLandmark.LEFT_ELBOW].x, landmarks[PoseLandmark.LEFT_ELBOW].y] # store x and y coordinate of the elbow in a list
wrist = [landmarks[PoseLandmark.LEFT_WRIST].x, landmarks[PoseLandmark.LEFT_WRIST].y] # store x and y coordinate of the wrist in a list

# Calculate angle between the 3 landmarks
angle = angles.calculate_angle(shoulder, elbow, wrist) # angle is measured at the elbow

# Visualize Angle on screen
cv.putText(image, str(int(angle)),
        tuple(np.multiply(elbow, [640, 480]).astype(int)),
        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA)
# ^ use cv2 putText method: pass in image, angle by converting to string, determine where positioning is (multiply elbow coordinate and dimensions of webcam) (convert to int then tuple, tuple holds x and y coordinate based on the webcam video)
# font type, font size, colour of font (white), line width, line type

# Curl counter logic
if angle > 160: # if angle is greater than 160, then down position
    stage = 'down'
if angle < 30 and stage == 'down': # if angle is less than 30 and stage is currently in down position
    stage = 'up' # reset to up
    counter += 1 # count 1 rep
    print(counter)