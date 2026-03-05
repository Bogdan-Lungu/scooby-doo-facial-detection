import os
import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm
import random

from Parameters import Parameters
from Model import CNN, FocalLoss

class FacialDetector:
    def __init__(self, params: Parameters):
        self.params = params
        # we check for cuda
        self.device = torch.device('cuda' if torch.cuda.is_available() and self.params.use_cuda else 'cpu')

        # init models 
        # detection 2 classes (face or no face)
        self.model_det = CNN(num_classes=2).to(self.device)
        # recognition 5 classes (4 of the main characters 1 for unknown)
        self.model_rec = CNN(num_classes=5).to(self.device)

        # normalize the image with the values from statistics
        # helps the CNN to learn better
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.3851, 0.3414, 0.3257], std=[0.2696, 0.2317, 0.2003])
        ])

        # here we practically just create more training data for better generalization
        # we rotate, change color, flip
        self.augment = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomRotation(10),
            transforms.RandomGrayscale(0.1),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.3851, 0.3414, 0.3257], std=[0.2696, 0.2317, 0.2003])
        ])

    def load_annotations(self):
        # helper function to get annotations 
        annotations = {}
        # we check for all annotation files in the training folder
        annotation_files = [f for f in os.listdir(self.params.dir_antrenare) if f.endswith('_annotations.txt')]

        for ann_file in annotation_files:
            # get the folder name
            char_folder = ann_file.replace('_annotations.txt', '')
            filename = os.path.join(self.params.dir_antrenare, ann_file)
            
            with open(filename, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    # make sure the line is valid
                    if len(parts) >= 6:
                        img_name = parts[0]
                        bbox = [int(x) for x in parts[1:5]]
                        cls_name = parts[5]

                        # construct the full path to the image
                        # we know images are in the characters subfolder
                        full_path = os.path.join(self.params.dir_antrenare, char_folder, img_name)

                        # if i found the image, save the annotation
                        if os.path.exists(full_path):
                            if full_path not in annotations:
                                annotations[full_path] = []
                            annotations[full_path].append({'bbox': bbox, 'class': cls_name})
        return annotations

    def get_training_crops(self, annotations, mode='detector'):
        # this function creates the dataset for training
        # it cuts out the faces (positive examples) and random background (negative examples)
        training_examples = []
        train_labels = []
        paths = list(annotations.keys())

        # iterate through all annotated images
        for img_path in tqdm(paths):
            img = cv.imread(img_path)
            if img is None: continue
            # convert from BGR to RGB
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            gt_list = annotations[img_path]

            # process positive examples (faces)
            for item in gt_list:
                bbox = item['bbox']
                cls = item['class']
                x1, y1, x2, y2 = bbox

                # verify coordinates to avoid errors
                x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
                if x2 <= x1 or y2 <= y1: continue

                # crop the face
                patch = img[y1:y2, x1:x2]
                # resize it to the standard window size (64x64)
                patch_resized = cv.resize(patch, (self.params.dim_window, self.params.dim_window))

                if mode == 'detector':
                    # for detection: label 1 means "face"
                    # add augmented version
                    training_examples.append(self.augment(patch_resized))
                    train_labels.append(1)
                    # add original version
                    training_examples.append(self.transform(patch_resized))
                    train_labels.append(1)
                elif mode == 'recognizer':
                    # for recognition: label is the character ID
                    if cls in self.params.class_map:
                        lbl = self.params.class_map[cls]
                        training_examples.append(self.augment(patch_resized))
                        train_labels.append(lbl)
                        training_examples.append(self.transform(patch_resized))
                        train_labels.append(lbl)

            # process negative examples (background)
            # this is only needed for the detector model
            if mode == 'detector':
                num_negative_per_image = 5 
                count = 0
                attempts = 0
                # i try to find random crops that do NOT overlap with any face
                while count < num_negative_per_image and attempts < 50:
                    attempts += 1
                    # pick a random size
                    crop_w = np.random.randint(self.params.dim_window, min(h, w))
                    crop_h = int(crop_w * random.uniform(0.8, 1.2))
                    if crop_w >= w or crop_h >= h: continue

                    # pick a random position
                    x = np.random.randint(0, w - crop_w)
                    y = np.random.randint(0, h - crop_h)

                    rect = [x, y, x+crop_w, y+crop_h]
                    max_iou = 0
                    # check overlap with all faces in this image
                    for item in gt_list:
                        iou = self.intersection_over_union(rect, item['bbox'])
                        if iou > max_iou: max_iou = iou

                    # if overlap is small (iou < 0.1), i consider it background (negative)
                    if max_iou < 0.1:
                        patch = img[y:y+crop_h, x:x+crop_w]
                        patch_resized = cv.resize(patch, (self.params.dim_window, self.params.dim_window))
                        training_examples.append(self.transform(patch_resized))
                        train_labels.append(0) # label 0 means "background"
                        count += 1

        if len(training_examples) == 0:
            return torch.empty(0), torch.empty(0)
        # convert lists to pytorch tensors
        return torch.stack(training_examples), torch.tensor(train_labels, dtype=torch.long)

    def intersection_over_union(self, boxA, boxB):
        # formula to calculate how much two boxes overlap
        # used for checking negatives and for NMS
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        
        # calculate intersection area
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        
        # calculate area of both boxes
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        
        # calculate IoU
        denom = float(boxAArea + boxBArea - interArea)
        if denom == 0: return 0
        return interArea / denom

    def train_detector(self):
        # main function to train the detection model
        annotations = self.load_annotations()
        print("Training Detector:")
        
        # delete old model if it exists to train the new model 
        if os.path.exists(self.params.path_model_task1):
             os.remove(self.params.path_model_task1)

        # prepare data
        training_examples, train_labels = self.get_training_crops(annotations, mode='detector')
        # start training loop
        self._train_loop(self.model_det, training_examples, train_labels, self.params.num_epochs,
                         self.params.path_model_task1, lr=1e-3)

        # hard negative mining 
        # i look for false positives (background classified as face)
        # and i retrain the model on these hard examples
        for round_idx in range(self.params.num_hard_negative_rounds):
            print(f"Mining Negatives Round {round_idx+1}:")
            hard_negative_examples = self.mine_hard_negatives(annotations)
            
            if len(hard_negative_examples) > 0:
                print(f"Found {len(hard_negative_examples)} hard negatives. Fine-tuning!")
                hn_labels = torch.zeros(len(hard_negative_examples), dtype=torch.long)
                
                # i mix the hard negatives with some positive examples
                # otherwise the model might forget what a face looks like
                num_hn = len(hard_negative_examples)
                pos_indices = (train_labels == 1).nonzero(as_tuple=True)[0]
                perm = torch.randperm(len(pos_indices))
                selected_pos_idx = pos_indices[perm[:num_hn]]

                # combine data
                ft_data = torch.cat((training_examples[selected_pos_idx], hard_negative_examples))
                ft_labels = torch.cat((train_labels[selected_pos_idx], hn_labels))

                # retrain for a few more epochs with lower learning rate
                self._train_loop(self.model_det, ft_data, ft_labels, self.params.num_finetune_epochs,
                                 self.params.path_model_task1, lr=1e-4)

    def train_recognizer(self):
        # main function to train the recognition model
        annotations = self.load_annotations()
        print("Training Recognizer:")
        
        if os.path.exists(self.params.path_model_task2):
             os.remove(self.params.path_model_task2)

        # prepare data with character labels
        training_examples, train_labels = self.get_training_crops(annotations, mode='recognizer')
        self._train_loop(self.model_rec, training_examples, train_labels, self.params.num_epochs_rec,
                         self.params.path_model_task2, lr=1e-3)

    def _train_loop(self, model, training_examples, train_labels, epochs, save_path, lr):
        # training loop using pythorch
        dataset = TensorDataset(training_examples, train_labels)
        loader = DataLoader(dataset, batch_size=self.params.batch_size, shuffle=True)
        
        # optimizer setup
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        # scheduler decreases learning rate over time
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # loss function setup
        criterion = nn.CrossEntropyLoss()
        if self.params.use_focal_loss:
            criterion = FocalLoss()

        model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            # iterate through batches
            for inputs, targets in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                running_loss += loss.item()
                # calculate accuracy for this batch
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
            
            scheduler.step()
            print(f"Epoch {epoch+1}; Loss: {running_loss/len(loader):.4f}; Acc: {100*correct/total:.2f}%")
        
        # save the trained weights
        torch.save(model.state_dict(), save_path)

    def mine_hard_negatives(self, annotations, num_images=1000):
        # find examples where the model is confident but wrong
        self.model_det.eval()
        paths = list(annotations.keys())
        
        # check a random subset of images to save time
        if len(paths) > num_images:
            paths = random.sample(paths, num_images)

        hard_negative_examples = []
        # i lower the threshold temporarily to find more potential errors
        orig_thresh = self.params.threshold
        self.params.threshold = 0.5 

        for img_path in tqdm(paths):
            # run detection on training image
            image_detections, _ = self.detect_in_image(img_path, use_tta=False)
            if len(image_detections) == 0: continue

            img = cv.imread(img_path)
            img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            gt_list = annotations[img_path]

            for det in image_detections:
                x1, y1, x2, y2 = det
                max_iou = 0
                # check if the detection overlaps with any real face
                for item in gt_list:
                    iou = self.intersection_over_union([x1, y1, x2, y2], item['bbox'])
                    if iou > max_iou: max_iou = iou

                # if IoU is low (< 0.1), it means the model found a "face" where there is none
                # this is a false positive (Hard Negative)
                if max_iou < 0.1:
                    x1=max(0,x1); y1=max(0,y1); x2=min(img.shape[1],x2); y2=min(img.shape[0],y2)
                    if x2<=x1 or y2<=y1: continue
                    patch = img[y1:y2, x1:x2]
                    patch_resized = cv.resize(patch, (self.params.dim_window, self.params.dim_window))
                    hard_negative_examples.append(self.transform(patch_resized))

        self.params.threshold = orig_thresh
        if len(hard_negative_examples) == 0: return torch.empty(0)
        return torch.stack(hard_negative_examples)

    def detect_in_image(self, img_path, use_tta=True):
        # performs inference on a single image
        original_img = cv.imread(img_path)
        if original_img is None: return [], []

        scales = [1.0]
        # test time augmentation (TTA): detect on multiple scales
        if use_tta: scales = self.params.tta_scales

        image_detections = []
        image_scores = []

        for sc in scales:
            img_scaled = original_img
            # resize image if needed
            if sc != 1.0:
                h, w = original_img.shape[:2]
                img_scaled = cv.resize(original_img, (int(w*sc), int(h*sc)))

            # detect on normal image
            d, s = self._detect_single(img_scaled, scale_factor=sc)
            image_detections.extend(d); image_scores.extend(s)

            # detect on flipped image (TTA)
            # if we see a face in the flipped image
            # we flip the coordinates back
            if use_tta and self.params.tta_flip:
                img_flip = cv.flip(img_scaled, 1)
                d_flip, s_flip = self._detect_single(img_flip, scale_factor=sc, flipped=True, orig_w=img_scaled.shape[1])
                image_detections.extend(d_flip); image_scores.extend(s_flip)

        if len(image_detections) == 0: return [], []

        # apply non-maximum suppression (soft-nms) to merge overlapping boxes
        return self.soft_nms(image_detections, image_scores)

    def _detect_single(self, img_bgr, scale_factor=1.0, flipped=False, orig_w=None):
        # helper function to run sliding window on one image at one scale
        image_detections = []
        image_scores = []

        img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]
        # convert entire image to tensor
        img_tensor_full = transforms.ToTensor()(img_rgb).to(self.device).unsqueeze(0)

        current_scale = 1.0

        # we resize the image multiple times (making it smaller) to find faces of different sizes
        # we stop when the image is too small (min_image_size)
        while min(int(img_h * current_scale), int(img_w * current_scale)) >= self.params.min_image_size:
            scaled_h = int(img_h * current_scale)
            scaled_w = int(img_w * current_scale)
            
            # efficient resizing on GPU
            img_level = F.interpolate(img_tensor_full, size=(scaled_h, scaled_w), mode='bilinear', align_corners=False)

            # normalization constants
            mean = torch.tensor([0.3851, 0.3414, 0.3257], device=self.device).view(1,3,1,1)
            std = torch.tensor([0.2696, 0.2317, 0.2003], device=self.device).view(1,3,1,1)

            # iterate through all defined window sizes
            for (win_w, win_h) in self.params.window_scales:
                if win_w > scaled_w or win_h > scaled_h: continue

                stride_x = int(win_w * self.params.stride_fraction)
                stride_y = int(win_h * self.params.stride_fraction)

                # we use unfold for speed
                try:
                    windows = F.unfold(img_level, kernel_size=(win_h, win_w), stride=(stride_y, stride_x))
                except: continue

                if windows.shape[2] == 0: continue
                # reshape to (num_windows, channels, height, width)
                windows = windows.transpose(1, 2).reshape(-1, 3, win_h, win_w)

                # process in batches to avoid running out of memory
                bs = 2048
                for i in range(0, len(windows), bs):
                    batch = windows[i:i+bs]
                    # resize window to model input size if needed
                    if win_w != self.params.dim_window or win_h != self.params.dim_window:
                        batch = F.interpolate(batch, size=(self.params.dim_window, self.params.dim_window),
                                              mode='bilinear', align_corners=False)
                    # normalize
                    batch = (batch - mean) / std

                    with torch.no_grad():
                        out = self.model_det(batch)
                        probs = F.softmax(out, dim=1)
                        # get score for "face" class (index 1)
                        batch_scores = probs[:, 1].cpu().numpy()

                    # keep only windows with high score
                    valid_mask = batch_scores > self.params.threshold
                    valid_idxs = np.where(valid_mask)[0]

                    if len(valid_idxs) > 0:
                        # calculate coordinates in the original image
                        grid_w = (scaled_w - win_w) // stride_x + 1
                        for local_idx in valid_idxs:
                            global_idx = i + local_idx
                            r = global_idx // grid_w
                            c = global_idx % grid_w
                            x = c * stride_x
                            y = r * stride_y

                            total_scale = current_scale * scale_factor
                            x1 = int(x / total_scale)
                            y1 = int(y / total_scale)
                            x2 = int((x + win_w) / total_scale)
                            y2 = int((y + win_h) / total_scale)

                            # if we flipped the image, we need to flip the x-coordinates back
                            if flipped:
                                real_orig_w = int(orig_w / scale_factor)
                                nx1 = real_orig_w - x2
                                nx2 = real_orig_w - x1
                                x1, x2 = nx1, nx2

                            image_detections.append([x1, y1, x2, y2])
                            image_scores.append(batch_scores[local_idx])

            # shrink image for next level 
            current_scale *= self.params.scale_factor
        return image_detections, image_scores

    def soft_nms(self, image_detections, image_scores):
        # soft nms: instead of deleting overlapping boxes, we reduce their score
        boxes = np.array(image_detections)
        scores = np.array(image_scores)
        sigma = self.params.soft_nms_sigma
        
        # sort boxes by score (highest first)
        idxs = np.argsort(scores)[::-1]
        keep_boxes = []
        keep_scores = []

        while len(idxs) > 0:
            i = idxs[0]
            keep_boxes.append(boxes[i])
            keep_scores.append(scores[i])
            if len(idxs) == 1: break

            # calculate overlap (IoU) with all other boxes
            xx1 = np.maximum(boxes[i,0], boxes[idxs[1:],0])
            yy1 = np.maximum(boxes[i,1], boxes[idxs[1:],1])
            xx2 = np.minimum(boxes[i,2], boxes[idxs[1:],2])
            yy2 = np.minimum(boxes[i,3], boxes[idxs[1:],3])
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            inter = w * h
            area1 = (boxes[i,2]-boxes[i,0]+1)*(boxes[i,3]-boxes[i,1]+1)
            area2 = (boxes[idxs[1:],2]-boxes[idxs[1:],0]+1)*(boxes[idxs[1:],3]-boxes[idxs[1:],1]+1)
            ious = inter / (area1 + area2 - inter)

            # gaussian decay
            decay = np.exp(-(ious**2)/sigma)
            scores[idxs[1:]] *= decay
            
            # re-sort and filter
            idxs = idxs[1:]
            new_order = np.argsort(scores[idxs])[::-1]
            idxs = idxs[new_order]
            
            # discard boxes that fell below a very low threshold
            mask = scores[idxs] > 0.05
            idxs = idxs[mask]
        return keep_boxes, keep_scores