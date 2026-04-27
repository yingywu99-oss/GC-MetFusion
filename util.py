import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def softmax(scores):
    es = np.exp(scores - scores.max(axis=-1)[..., None])
    return es / es.sum(axis=-1)[..., None]


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res



#门控函数
class GlobalGate(nn.Module):
    def __init__(self, branch_num, hidden_dim=8):
        super(GlobalGate, self).__init__()
        self.bnum = branch_num
        self.conv = nn.Sequential(
            nn.Conv2d(128, hidden_dim, kernel_size=5, stride=2),
            nn.BatchNorm2d(hidden_dim),
            nn.Tanh(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, stride=2),
            nn.BatchNorm2d(hidden_dim),
            nn.Tanh())
        self.fc = nn.Conv2d(hidden_dim, self.bnum, kernel_size=1, bias=False)

    def forward(self, rgb, depth, temp=1.0, hard=False):
        x = torch.concat([rgb, depth], dim=1)    # x shape (bs, 64*2, 120, 160)
        y = self.conv(x)
        y = F.adaptive_avg_pool2d(y, 1)
        y = self.fc(y)
        y = DiffSoftmax(y, tau=temp, hard=hard, dim=1)
        return y.squeeze(-1).squeeze(-1)
    
def DiffSoftmax(logits, tau=1.0, hard=False, dim=-1):
    y_soft = (logits / tau).softmax(dim)
    if hard:
        # Straight through.
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(logits, memory_format=torch.legacy_contiguous_format).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        # Reparametrization trick.
        ret = y_soft
    return ret