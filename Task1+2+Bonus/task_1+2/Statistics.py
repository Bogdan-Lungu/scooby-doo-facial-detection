import os
import cv2 as cv
import numpy as np


def calculate_stats():
    """
    i use this small script to calculate the mean/std and the average size for the face box / window
    i tried to use standard sizes 36x36 like in the lab, it didn t work
    but then i checked some antrenare images in paint and it didn t match so i created this file
    to get a better approximation for the size, i calculated the aspect ratio of the heights and widths of the annotations
    as for the scales in Parameters.py i choose some values that were close in aspect ratio to the average one
    """
    # stats calculation logic
    print("Mean / Std:")
    
    # start from the current folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # go up two levels to get to the root folder
    BASE_DIR = os.path.abspath(os.path.join(current_dir, '../../'))
    # the training images are in 'antrenare'
    TRAIN_DIR = os.path.join(BASE_DIR, 'antrenare')
    
    # using os.walk to find all the jpg files in the folder and subfolders
    image_files = []
    for root, dirs, files in os.walk(TRAIN_DIR):
        for file in files:
            if file.endswith(".jpg"):
                full_path = os.path.join(root, file)
                image_files.append(full_path)
    
    # check if we found anything
    if len(image_files) == 0:
        print("No images! Problem with path!")
        return

    print("Found " + str(len(image_files)) + " images")

    # variables to keep track of the sums
    total_pixels = 0
    sum_rgb = np.zeros(3)
    sum_rgb_squared = np.zeros(3)

    count = 0
    # loop through every image we found
    for fpath in image_files:
        img = cv.imread(fpath)
        
        # checking progress
        count += 1
        if count % 1000 == 0:
            print("Checking image " + str(count) + " / " + str(len(image_files)))
            
        # openCV loads images as BGR so we need to change it to RGB
        # better for colors
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        
        # normalize 
        img = img / 255.0
        
        # add up the values for the mean calculation
        # adding the sum of all pixels in this image to the total sum
        total_pixels += (img.shape[0] * img.shape[1])
        sum_rgb += np.sum(img, axis=(0, 1))
        
        # for standard deviation we need the sum of squares
        sum_rgb_squared += np.sum(np.square(img), axis=(0, 1))

    # calculate the final mean and std using 
    # mean = sum / N
    final_mean = sum_rgb / total_pixels
    
    # std = sqrt((sum_sq / N) - mean^2)
    final_std = np.sqrt(sum_rgb_squared / total_pixels - np.square(final_mean))

    # print with 4 decimals
    print("mean =", np.round(final_mean, 4))                                             
    print("std =", np.round(final_std, 4))  

    print("\nAverage face size / median face size:")
    
    # now we can calculate the average face ratio for the scales 
    annotation_files = []
    all_files = os.listdir(TRAIN_DIR)
    for f in all_files:
        if f.endswith("_annotations.txt"):
            annotation_files.append(os.path.join(TRAIN_DIR, f))
    
    widths = []
    heights = []
    
    # check every file
    for fname in annotation_files:
        f = open(fname, 'r')
        lines = f.readlines()
        f.close()
        
        for line in lines:
            parts = line.strip().split()
            # the format is filename xmin ymin xmax ymax character 
            if len(parts) >= 6:
                x1 = int(parts[1])
                y1 = int(parts[2])
                x2 = int(parts[3])
                y2 = int(parts[4])
                
                w = x2 - x1
                h = y2 - y1

                widths.append(w)
                heights.append(h)

    if len(widths) == 0:
        print("No faces! Problem with the annotations files!")
        return

    # get the average for width and height
    avg_w = np.mean(widths)
    avg_h = np.mean(heights)
    
    # get the average 
    ratios = np.array(heights) / np.array(widths)
    avg_ratio = np.mean(ratios)
    med_ratio = np.median(ratios)

    print("Checked " + str(len(widths)) + " faces")
    print("Avg Width: " + "{:.2f}".format(avg_w))
    print("Avg Height: " + "{:.2f}".format(avg_h))
    print("Avg Ratio: " + "{:.2f}".format(avg_ratio))
    print("Median Ratio: " + "{:.2f}".format(med_ratio))

if __name__ == '__main__':
    calculate_stats()
