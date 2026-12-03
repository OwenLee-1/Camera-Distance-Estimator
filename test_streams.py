import cv2

url_1 = "rtsp://169.254.230.161:554/video"
url_2 = "rtsp://169.254.199.113:554/video"

cam_1 = cv2.VideoCapture(url_1, cv2.CAP_FFMPEG)
cam_2 = cv2.VideoCapture(url_2, cv2.CAP_FFMPEG)

try:
    print("Camera 1 connected:", cam_1.isOpened())
    print("Camera 2 connected:", cam_2.isOpened())

    if not cam_1.isOpened() or not cam_2.isOpened():
        raise RuntimeError("Camera connection failed")

    while True:

        success_1, frame_1 = cam_1.read()
        success_2, frame_2 = cam_2.read()

        if success_1:
            cv2.imshow("Camera 1", frame_1)

        if success_2:
            cv2.imshow("Camera 2", frame_2)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cam_1.release()
    cam_2.release()
    cv2.destroyAllWindows()