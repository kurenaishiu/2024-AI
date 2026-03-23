import os
import cv2

def load_images(data_path):
    """
    Load all Images in the folder and transfer a list of tuples. 
    The first element is the numpy array of shape (m, n) representing the image.
    (remember to resize and convert the parking space images to 36 x 16 grayscale images.) 
    The second element is its classification (1 or 0)
      Parameters:
        dataPath: The folder path.
      Returns:
        dataset: The list of tuples.
    """
    # Begin your code (Part 1)
    dataset = []
    for folder_name in os.listdir(data_path):
        folder_path = os.path.join(data_path, folder_name)

        if not os.path.isdir(folder_path):
            continue
        
        if folder_name.lower() == 'car':
            label = 1
        elif folder_name.lower() == 'non-car':
            label = 0
        else:
            continue
        
        for file_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file_name)
            
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is not None:
                img_resized = cv2.resize(img, (16, 36))
                dataset.append((img_resized, label))
    # End your code (Part 1)
    return dataset
