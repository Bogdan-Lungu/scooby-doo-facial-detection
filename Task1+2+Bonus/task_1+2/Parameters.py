import os

class Parameters:
    def __init__(self):        
        # checking the main folder
        # start from the current file and go up 2
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = os.path.abspath(os.path.join(current_dir, '../../'))
        
        print(f"Base directory is: {self.base_dir}")

        # defining the paths for the images
        # training images
        self.dir_antrenare = os.path.join(self.base_dir, 'antrenare')
        # validation images 
        self.dir_validare = os.path.join(self.base_dir, 'validare/validare')
        # test images 
        self.dir_testare = os.path.join(self.base_dir, 'testare')

        # here i save the solution files 
        # i used the naming convention required for submission
        self.dir_save_files = os.path.abspath(os.path.join(current_dir, '../461_Lungu_Bogdan-Cosmin'))
        if not os.path.exists(self.dir_save_files):
            os.makedirs(self.dir_save_files)

        # saving the models
        self.path_model_task1 = os.path.join(self.dir_save_files, 'model_task1.pth')
        self.path_model_task2 = os.path.join(self.dir_save_files, 'model_task2.pth')

        # characters that interest us
        self.characters = ['daphne', 'fred', 'shaggy', 'velma']
        
        # mapping names to numbers for cnn 
        self.class_map = {'fred': 0, 'daphne': 1, 'shaggy': 2, 'velma': 3, 'unknown': 4}
        
        # sliding window size
        self.dim_window = 64

        # the window sizes i used, i made them based on the aspect ratio calculated in statistics
        # also i accounted for shaggy long face
        self.window_scales = [(32,42), (48,64), (58,72), (64,64), (64,84), (80,100)]

        # shrink image by 15% each step
        self.scale_factor = 0.85
        # we stop when image is smaller than this
        self.min_image_size = 48
        # move window by 10% of its size
        self.stride_fraction = 0.1

        # training settings
        self.batch_size = 64
        self.learning_rate = 0.001
        
        # 8 epochs for detection was enough based on loss
        self.num_epochs = 8       
        # same for recognition 
        self.num_epochs_rec = 12  
        
        # hard negative mining
        # re-train on mistakes
        self.num_finetune_epochs = 4
        self.num_hard_negative_rounds = 1
        
        # use cuda
        self.use_cuda = True
        
        # flip images to get more training data
        self.use_flip_images = True
        
        # use focal loss because we have too many background examples compared to faces
        self.use_focal_loss = True

        # thresholds
        # score threshold to keep a box
        self.threshold = 0.15 
        # iou threshold for nms
        self.iou_threshold = 0.3
        
        # non maximum suppression
        # soft nms because it works better when faces are close together
        self.use_soft_nms = True
        self.soft_nms_sigma = 0.5

        # test time augmentation
        # detecting on flipped and scaled versions of the image helps accuracy
        self.use_tta = True
        self.tta_scales = [0.9, 1.0, 1.1]
        self.tta_flip = True