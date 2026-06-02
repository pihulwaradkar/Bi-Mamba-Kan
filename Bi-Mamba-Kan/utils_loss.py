import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean', weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs, targets):
        inputs = inputs.float()
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.weight)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class classification
    Directly optimizes F1-score (Dice coefficient)
    """
    def __init__(self, smooth=1.0, weight=None):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.weight = weight

    def forward(self, inputs, targets):
        # Cast to float32 to avoid overflow with AMP (FP16)
        inputs = inputs.float()
        # Apply softmax to get probabilities
        probs = F.softmax(inputs, dim=1)
        
        # One-hot encode targets - shape: (batch_size, num_classes)
        num_classes = inputs.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()
        
        # Calculate Dice coefficient for each class
        dice_scores = []
        for c in range(num_classes):
            pred_c = probs[:, c]
            target_c = targets_one_hot[:, c]
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)
        
        # Average across classes (optionally weighted)
        dice_scores = torch.stack(dice_scores)
        if self.weight is not None:
            dice_scores = dice_scores * self.weight
            dice_loss = 1.0 - dice_scores.sum() / self.weight.sum()
        else:
            dice_loss = 1.0 - dice_scores.mean()
        
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined loss: Focal + Dice
    Balances classification accuracy and F1-score optimization
    """
    def __init__(self, focal_weight=0.6, dice_weight=0.4, gamma=2, class_weights=None):
        super(CombinedLoss, self).__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal_loss = FocalLoss(gamma=gamma, weight=class_weights)
        self.dice_loss = DiceLoss(weight=class_weights)
    
    def forward(self, inputs, targets):
        focal = self.focal_loss(inputs, targets)
        dice = self.dice_loss(inputs, targets)
        return self.focal_weight * focal + self.dice_weight * dice
