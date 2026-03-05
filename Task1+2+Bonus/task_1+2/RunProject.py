from Parameters import Parameters
from FacialDetector import FacialDetector
import os
import numpy as np
import cv2 as cv
import torch
import torch.nn.functional as F
import time

# main script that runs the entire project
def main():
    # initialize parameters and the detector class
    params = Parameters()
    detector = FacialDetector(params)

    # train the models
    print("Start training models:")
    detector.train_detector()
    detector.train_recognizer()

    # load the trained weights for both the detector and the recognizer
    # we use .eval() because we are doing inference, not training
    detector.model_det.load_state_dict(torch.load(params.path_model_task1))
    detector.model_det.eval()
    detector.model_rec.load_state_dict(torch.load(params.path_model_task2))
    detector.model_rec.eval()

    # find all the jpg images in the validation folder
    test_files = []
    # os.walk is used to search through all subfolders 
    for root, dirs, files in os.walk(params.dir_validare):
        for file in files:
            if file.endswith(".jpg"):
                full_path = os.path.join(root, file)
                test_files.append(full_path)
    
    # for task 1 
    detections_task1 = []
    scores_task1 = [] 
    file_names_task1 = []

    # for Task 2 
    # we store detections, scores, and filenames separately for each character
    detections_task2 = {
        'fred': {'d':[], 's':[], 'n':[]},
        'daphne': {'d':[], 's':[], 'n':[]},
        'shaggy': {'d':[], 's':[], 'n':[]},
        'velma': {'d':[], 's':[], 'n':[]}
    }

    print(f"Inference on {len(test_files)} images:")
    total_start = time.time()
    
    # loop through every image we found
    for i, img_path in enumerate(test_files):
        img_name = os.path.basename(img_path)
        img_start = time.time()

        # detect all faces in the current image
        # it uses the sliding window + CNN
        image_detections, image_scores = detector.detect_in_image(img_path, use_tta=params.use_tta)

        if len(image_detections) > 0:
            # save these for task 1 results
            detections_task1.extend(image_detections)
            scores_task1.extend(image_scores)
            file_names_task1.extend([img_name]*len(image_detections))

            # for every face we found, we need to recognize who it is
            img = cv.imread(img_path)
            if img is not None:
                img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
                
                patches = []
                valid_indices = []
                # prepare each detected face for the recognizer CNN
                for idx, (x1,y1,x2,y2) in enumerate(image_detections):
                    # make sure coordinates are within the image boundaries
                    x1=max(0,x1); y1=max(0,y1); x2=min(img.shape[1],x2); y2=min(img.shape[0],y2)
                    if x2<=x1 or y2<=y1: continue
                    
                    # crop the face patch and resize it to what the model expects (64x64)
                    patch = img[y1:y2, x1:x2]
                    patch = cv.resize(patch, (params.dim_window, params.dim_window))
                    # normalize and convert to tensor
                    patches.append(detector.transform(patch))
                    valid_indices.append(idx)

                if len(patches) > 0:
                    # process all faces from this image in one batch to go faster
                    batch = torch.stack(patches).to(detector.device)
                    with torch.no_grad():
                        # get the raw outputs from the model
                        out = detector.model_rec(batch)
                        # convert outputs to probabilities
                        probs = F.softmax(out, dim=1).cpu().numpy()

                    # assign each face to the correct character based on the probabilities
                    for k, patch_idx in enumerate(valid_indices):
                        det_score = image_scores[patch_idx]
                        face_probs = probs[k] # probabilities for [fred, daphne, shaggy, velma, unknown]
                        box = image_detections[patch_idx]

                        for char in ['fred', 'daphne', 'shaggy', 'velma']:
                            cid = params.class_map[char]
                            # the final score is the product of the detector score and the character probability
                            final_score = det_score * face_probs[cid]

                            # we only keep the detection if it s sure
                            if final_score > 0.01:
                                detections_task2[char]['d'].append(box)
                                detections_task2[char]['s'].append(final_score)
                                detections_task2[char]['n'].append(img_name)

        img_end = time.time()
        # progress
        if (i+1) % 20 == 0 or (i+1) == len(test_files):
            print(f"{i+1}/{len(test_files)} Last image: {img_name} Time: {img_end - img_start:.2f}s")

    print(f"Total Time for inference: {time.time() - total_start:.2f}s")
    
    # saving the results
    
    # subfolders for each task
    task1_dir = os.path.join(params.dir_save_files, 'task1')
    task2_dir = os.path.join(params.dir_save_files, 'task2')
    
    # create them if they don t exist 
    if not os.path.exists(task1_dir): os.makedirs(task1_dir)
    if not os.path.exists(task2_dir): os.makedirs(task2_dir)
    
    # save task 1
    np.save(os.path.join(task1_dir, 'detections_all_faces.npy'), np.array(detections_task1))
    np.save(os.path.join(task1_dir, 'scores_all_faces.npy'), np.array(scores_task1))
    np.save(os.path.join(task1_dir, 'file_names_all_faces.npy'), np.array(file_names_task1))

    # save task 2
    for char in ['fred', 'daphne', 'shaggy', 'velma']:
        np.save(os.path.join(task2_dir, f'detections_{char}.npy'), np.array(detections_task2[char]['d']))
        np.save(os.path.join(task2_dir, f'scores_{char}.npy'), np.array(detections_task2[char]['s']))
        np.save(os.path.join(task2_dir, f'file_names_{char}.npy'), np.array(detections_task2[char]['n']))

    print("Done! Results are in: ", params.dir_save_files)

if __name__ == '__main__': 
    main()