import torch
import torch.nn.functional as F

def contrastive_loss(h1, h2, labels, margin=1.0):
    """
    h1, h2: 句向量
    labels: 1=相似, 0=不相似
    """
    distances = F.pairwise_distance(h1, h2)

    loss_pos = labels * torch.pow(distances, 2)
    loss_neg = (1 - labels) * torch.pow(torch.clamp(margin - distances, min=0.0), 2)

    loss = torch.mean(loss_pos + loss_neg)
    return loss