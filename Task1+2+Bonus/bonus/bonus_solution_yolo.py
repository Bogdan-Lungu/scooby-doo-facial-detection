import os
import shutil
import cv2 as cv
import numpy as np
import yaml
from tqdm import tqdm
import glob
from ultralytics import YOLO # import the yolo library 

# ScoobyDooYolo holds all the paths/setting for yolo
class ScoobyDooYolo:
    def __init__(self):
        # find the project root folder
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # get the images from the folders 
        if os.path.exists(os.path.join(current_dir, '../../CAVA-2025-TEMA2')):
            self.base_dir = os.path.abspath(os.path.join(current_dir, '../../CAVA-2025-TEMA2'))
        else:
            # check 2 lvls up
            self.base_dir = os.path.abspath(os.path.join(current_dir, '../../'))
            
        self.dir_train_src = os.path.join(self.base_dir, 'antrenare')
        self.dir_val_src = os.path.join(self.base_dir, 'validare/validare')
        
        # the mandatory workspace to store the dataset
        self.work_dir = os.path.abspath('yolo_workspace')
        self.dataset_dir = os.path.join(self.work_dir, 'dataset')
        
        # IMPORTANT location where the solution is stored
        self.output_dir = os.path.abspath(os.path.join(current_dir, '../461_Lungu_Bogdan-Cosmin/bonus'))
        
        # create folders if missing
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # subfolders for each individual task
        self.task1_dir = os.path.join(self.output_dir, 'task1')
        self.task2_dir = os.path.join(self.output_dir, 'task2')
        
        # make them if not created 
        if not os.path.exists(self.task1_dir): os.makedirs(self.task1_dir)
        if not os.path.exists(self.task2_dir): os.makedirs(self.task2_dir)

        # characters for the model
        # we use map to associat them with a number (0 1 2 3 4)
        self.classes = ['fred', 'daphne', 'shaggy', 'velma', 'unknown']
        self.class_map = {name: i for i, name in enumerate(self.classes)}
        
        # using the nano model
        self.model_name = 'yolov8n.pt' 
        self.epochs = 15
        self.img_size = 640
        self.batch_size = 16

# yolo needs a different format than our txt files
# it needs [x_center, y_center, width, height] all normalized between 0 and 1
def convert_to_yolo_format(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    
    x_center = (box[0] + box[2]) / 2.0
    y_center = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    
    # normalize the values
    return [x_center * dw, y_center * dh, w * dw, h * dh]

def prepare_yolo_data(settings):
    print("Preparing the YOLO dataset structure...")
    
    # create the folders yolo expects for training
    dirs = [
        os.path.join(settings.dataset_dir, 'images/train'),
        os.path.join(settings.dataset_dir, 'images/val'),
        os.path.join(settings.dataset_dir, 'labels/train'),
        os.path.join(settings.dataset_dir, 'labels/val')
    ]
    
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            
    # read all the annotation files from the antrenare folder
    image_labels = {} 
    annotation_files = glob.glob(os.path.join(settings.dir_train_src, '*_annotations.txt'))
    
    print("Parsing annotation files...")
    for ann_file in annotation_files:
        # get the character name from the filename
        char_folder = os.path.basename(ann_file).replace('_annotations.txt', '')
        
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 6: continue
                
                img_name = parts[0]
                box = [float(x) for x in parts[1:5]]
                cls_name = parts[5]
                
                if cls_name not in settings.class_map: continue
                cls_id = settings.class_map[cls_name]
                
                # find the image 
                img_path = os.path.join(settings.dir_train_src, char_folder, img_name)
                
                if not os.path.exists(img_path):
                    # check if finding the image works
                    print(f"Image path problem!{img_path}")
                    continue
                
                if img_path not in image_labels:
                    image_labels[img_path] = []
                
                image_labels[img_path].append({'box_raw': box, 'cls_id': cls_id})

    # split the images
    # 90% training 
    # 10% validation
    all_images = list(image_labels.keys())
    np.random.shuffle(all_images)
    
    split_idx = int(len(all_images) * 0.9)
    train_list = all_images[:split_idx]
    val_list = all_images[split_idx:]
    
    def copy_and_label(img_list, split_name):
        dest_img = os.path.join(settings.dataset_dir, 'images', split_name)
        dest_lbl = os.path.join(settings.dataset_dir, 'labels', split_name)
        
        for img_path in tqdm(img_list, desc=f"Processing {split_name}"):
            # added the parent folder name to the filename to avoid name collisions 
            parent = os.path.basename(os.path.dirname(img_path))
            fname = os.path.basename(img_path)
            unique_name = f"{parent}_{fname}"
            
            # copy image file
            shutil.copy2(img_path, os.path.join(dest_img, unique_name))
            
            # get image size for normalization
            img = cv.imread(img_path)
            if img is None: continue
            h, w = img.shape[:2]
            
            # create the label file
            label_name = os.path.splitext(unique_name)[0] + ".txt"
            with open(os.path.join(dest_lbl, label_name), 'w') as lf:
                for item in image_labels[img_path]:
                    yolo_box = convert_to_yolo_format((w, h), item['box_raw'])
                    # yolo format
                    lf.write(f"{item['cls_id']} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}\n")

    copy_and_label(train_list, 'train')
    copy_and_label(val_list, 'val')
    
    # create the yaml file that tells yolo where everything is
    dataset_info = {
        'path': settings.dataset_dir,
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: name for i, name in enumerate(settings.classes)}
    }
    
    yaml_path = os.path.join(settings.work_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_info, f)
        
    return yaml_path

def train_yolo_model(settings, yaml_path):
    print(f"Training the model {settings.model_name}:")
    model = YOLO(settings.model_name)
    
    # this will fine-tune the model on the dataset
    model.train(
        data=yaml_path,
        epochs=settings.epochs,
        imgsz=settings.img_size,
        batch=settings.batch_size,
        project=settings.work_dir,
        name='yolo_run',
        exist_ok=True,
        verbose=True
    )
    return model

def run_yolo_inference(settings, model):
    print("Inference on the validation images:")
    
    # find all jpg files in the validation folder
    test_files = glob.glob(os.path.join(settings.dir_val_src, "*.jpg"))
    if not test_files:
        print("No validation images!")
        return

    # containers 
    # task 1 (all faces)
    t1_results = {'d': [], 's': [], 'n': []}
    # task 2 (specific characters)
    t2_results = {c: {'d': [], 's': [], 'n': []} for c in settings.classes if c != 'unknown'}
    
    # batches of 16 to be more efficient
    for i in tqdm(range(0, len(test_files), 16), desc="Detecting"):
        batch = test_files[i : i+16]
        results = model.predict(batch, imgsz=settings.img_size, conf=0.05, verbose=False)
        
        for res, fpath in zip(results, batch):
            name = os.path.basename(fpath)
            
            # extract bounding boxes and scores
            for box in res.boxes:
                # get coordinates: x1, y1, x2, y2
                coords = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu().numpy())
                cid = int(box.cls[0].cpu().numpy())
                char_name = settings.classes[cid]
                
                x1, y1, x2, y2 = map(int, coords)
                
                # task 1: add every face detection
                t1_results['d'].append([x1, y1, x2, y2])
                t1_results['s'].append(score)
                t1_results['n'].append(name)
                
                # task 2: add only if one of the 4 characters
                if char_name in t2_results:
                    t2_results[char_name]['d'].append([x1, y1, x2, y2])
                    t2_results[char_name]['s'].append(score)
                    t2_results[char_name]['n'].append(name)
                    
    print(f"Saving the results in: {settings.output_dir}")
    
    # save task 1 results
    np.save(os.path.join(settings.task1_dir, 'detections_all_faces.npy'), np.array(t1_results['d']))
    np.save(os.path.join(settings.task1_dir, 'scores_all_faces.npy'), np.array(t1_results['s']))
    np.save(os.path.join(settings.task1_dir, 'file_names_all_faces.npy'), np.array(t1_results['n']))
    
    # save task 2 results
    for char in t2_results:
        np.save(os.path.join(settings.task2_dir, f'detections_{char}.npy'), np.array(t2_results[char]['d']))
        np.save(os.path.join(settings.task2_dir, f'scores_{char}.npy'), np.array(t2_results[char]['s']))
        np.save(os.path.join(settings.task2_dir, f'file_names_{char}.npy'), np.array(t2_results[char]['n']))
        
    print("Done!")

if __name__ == "__main__":
    # main point of code 
    config = ScoobyDooYolo()
    
    # getting the dataset 
    yaml_file = prepare_yolo_data(config)
    
    # model training 
    trained_model = train_yolo_model(config, yaml_file)
    
    # final files
    run_yolo_inference(config, trained_model)
