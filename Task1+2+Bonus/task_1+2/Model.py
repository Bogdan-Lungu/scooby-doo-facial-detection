import torch
import torch.nn as nn
import torch.nn.functional as F

# cnn model
# the same structure for detection and for recognition 
# the only difference is the last layer 
# (2 classes vs 5 classes)
class CNN(nn.Module):
    def __init__(self, num_classes=2):
        super(CNN, self).__init__()

        # feature extraction part
        # 4 blocks of conv -> batchnorm -> relu -> maxpool
        # this makes the image smaller but deeper (more features)
        self.features = nn.Sequential(
            # block 1
            # input is 3 channels 
            nn.Conv2d(3, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            # pooling cuts size in half
            nn.MaxPool2d(2, 2),

            # block 2
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # block 3
            nn.Conv2d(96, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # block 4
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # classifier part
        # connected layers to decide the class based on features
        self.classifier = nn.Sequential(
            # flatten the input here
            nn.Linear(384 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            # dropout helps to stop overfitting
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            # final output layer
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # pass through the convolutional layers
        x = self.features(x)
        # flatten the tensor so it fits into linear layers
        x = x.view(x.size(0), -1)
        # pass through the classifier
        x = self.classifier(x)
        return x

# focal loss instead of simple cross entropy
# this is because we have way more background images (negatives) than faces (positives)
# this loss focuses more on the hard examples
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
