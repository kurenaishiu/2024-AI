import cv2
import matplotlib.pyplot as plt
import numpy as np

def crop(x1, y1, x2, y2, x3, y3, x4, y4, img) :
    """
    This function ouput the specified area (parking space image) of the input frame according to the input of four xy coordinates.
    
      Parameters:
        (x1, y1, x2, y2, x3, y3, x4, y4, frame)
        
        (x1, y1) is the lower left corner of the specified area
        (x2, y2) is the lower right corner of the specified area
        (x3, y3) is the upper left corner of the specified area
        (x4, y4) is the upper right corner of the specified area
        frame is the frame you want to get it's parking space image
        
      Returns:
        parking_space_image (image size = 360 x 160)
      
      Usage:
        parking_space_image = crop(x1, y1, x2, y2, x3, y3, x4, y4, img)
    """
    left_front = (x1, y1)
    right_front = (x2, y2)
    left_bottom = (x3, y3)
    right_bottom = (x4, y4)
    src_pts = np.array([left_front, right_front, left_bottom, right_bottom]).astype(np.float32)
    dst_pts = np.array([[0, 0], [0, 160], [360, 0], [360, 160]]).astype(np.float32)
    projective_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    croped = cv2.warpPerspective(img, projective_matrix, (360,160))
    return croped


def detect(data_path, clf):
    """
    Please read detectData.txt to understand the format. 
    Use cv2.VideoCapture() to load the video.gif.
    Use crop() to crop each frame (frame size = 1280 x 800) of video to get parking space images. (image size = 360 x 160) 
    Convert each parking space image into 36 x 16 and grayscale.
    Use clf.classify() function to detect car, If the result is True, draw the green box on the image like the example provided on the spec. 
    Then, you have to show the first frame with the bounding boxes in your report.
    Save the predictions as .txt file (ML_Models_pred.txt), the format is the same as Sample.txt.
    
      Parameters:
        dataPath: the path of detectData.txt
      Returns:
        No returns.
    """
    # Begin your code (Part 4)
    import os
    
    with open(data_path, 'r') as f:
        lines = f.readlines()
        
    parking_spaces = []
    for line in lines:
        parts = line.replace(',', ' ').strip().split()
        if len(parts) == 8:
          coords = list(map(int, line.strip().split()))
          parking_spaces.append(coords)
        
    video_dir = os.path.dirname(data_path)
    video_path = os.path.join(video_dir, 'video.gif') 
    
    if not os.path.exists(video_path):
        video_path = 'video.gif'
        
    cap = cv2.VideoCapture(video_path)
    
    frame_count = 0
    all_predictions = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break  
            
        frame_preds = []
        
        for coords in parking_spaces:
            x1, y1, x2, y2, x3, y3, x4, y4 = coords
            
            cropped = crop(x1, y1, x2, y2, x3, y3, x4, y4, frame)
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (16, 36))
            
            feature = resized.flatten()
            pred = clf.classify([feature])
            frame_preds.append(str(int(pred)))
            
            if pred == 1:
                pts = np.array([[x1, y1], [x2, y2], [x4, y4], [x3, y3]], np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                
        all_predictions.append(" ".join(frame_preds))
        
        if frame_count == 0:
            cv2.imwrite("first_frame_result.png", frame)
            
            plt.figure(figsize=(10, 6))
            plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            plt.title("Parking Space Detection")
            plt.axis('off')
            plt.show()
            
        frame_count += 1

    cap.release()
    
    with open("ML_Models_pred.txt", "w") as f:
      f.write("\n".join(all_predictions))
    # End your code (Part 4)
