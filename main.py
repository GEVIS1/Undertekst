import cv2
import pytesseract
from subtitle import Subtitle


print("DERP")
my_subtitle = Subtitle()
print(my_subtitle)

quit()

video = cv2.VideoCapture('/home/fen/Desktop/Episode 1/1集 带字幕.mp4')
video.set(cv2.CAP_PROP_POS_FRAMES, 109)
while video.isOpened():
    ret, frame = video.read()
    if not ret: break

    # Frame info
    framenum = int(video.get(cv2.CAP_PROP_POS_FRAMES))
    timestamp = round(video.get(cv2.CAP_PROP_POS_MSEC), 2)
    # Crop to the bottom area to speed up OCR
    height, width, _ = frame.shape
    # region = slice(int(height*0.65), int(height*0.75)), slice(0, width)
    # subtitle_roi = frame[region]

    # cv2.rectangle(frame, (0, int(height*0.6)), (width, height), (0, 255, 0), 10)

    # Original
    # cv2.imshow(f"Video frame: {framenum}", frame[region]) #cv2.resize(frame, (0, 0), fx=0.2, fy=0.2))

    frame_thresholded = frame  # [region]
    # Filter to make B/W
    # 2. Convert to Grayscale to simplify darkness detection
    gray = cv2.cvtColor(frame_thresholded, cv2.COLOR_BGR2GRAY)

    # 3. Apply thresholding:
    # All pixels with value < 50 (dark) become 0 (black)
    # All pixels with value > 50 (light) become 255 (white)
    _, mask = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY)

    # 4. Use the mask to set original image dark areas to black
    frame_thresholded[mask == 0] = [0, 0, 0]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 5))

    # Dilate the white regions horizontally
    dilated = cv2.dilate(mask, kernel, iterations=1)

    # Find Contours
    cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter for the largest white contour
    if cnts:
        largest_cnt = max(cnts, key=cv2.contourArea)

    # Create Bounding Box
    x, y, w, h = cv2.boundingRect(largest_cnt)
    # cv2.rectangle(frame_thresholded, (x, y), (x + w, y + h), (0, 255, 0), 10)

    margin = 20
    region = slice(y - margin, y + h + margin), slice(x - margin, x + w + margin)

    # Extract text
    text = pytesseract.image_to_string(frame_thresholded[region], lang="chi_sim", config='--psm 7')
    print(f"Frame: {framenum} Timestamp: {timestamp} Text: {text}")

    # frame_thresholded = cv2.resize(frame_thresholded[region], (0,0), fx=0.2, fy=0.2)
    cv2.imshow(f" ADJUSTED Video frame: {framenum}", frame_thresholded[region])

    k = cv2.waitKey(0)
    if k == 27:  # wait for ESC key to exit
        cv2.destroyAllWindows()
        break
