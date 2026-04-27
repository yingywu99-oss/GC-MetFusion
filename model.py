import torch
import torchvision

from torch import nn
import torch.nn.functional as F
from torch.nn.init import normal_, constant_
from resnet2p1d import generate_model
from attn import AttentionModel, MultiHeadAttention, MultiOvoHeadAttention

from dataset import HistCT,SNNClassifier


class CTHist(nn.Module):
    def __init__(self):
        super(CTHist, self).__init__()
        self.ct_path = generate_model(model_depth=34, n_classes=10)
        self.hist_path = AttentionModel(dropout=True, n_classes=10)
        self.h_embed = nn.Linear(768, 512, bias=False)
        self.co_attn = MultiHeadAttention()
        self.classifiers = nn.Linear(512,2)
        self.ovo_att = MultiOvoHeadAttention(512,8)
        self.out_OVO = nn.Linear(5120,512)
        self.gelu = nn.GELU()

    def forward(self, ct, hist,mask):
        # f1 = self.ct_path(ct,mask, return_f=True)  # ct.shape=[bs, c, t, w, h]
        h = hist
        

        f2_ovo = self.hist_path(h.squeeze(), return_f=True)
        
        m_tensors = [f2_ovo[i].unsqueeze(0) for i in range(f2_ovo.size(0))]
        Ovo_att = []
        for main in m_tensors:
                others = list(set(m_tensors) - set([main]))
                att = self.ovo_att(others, main)
                Ovo_att.append(att.squeeze(1))
        comb = torch.cat(Ovo_att, dim=1)
        
        f2 = self.out_OVO(comb)
        


        # co-attention, q=f1, k=h, v=h
        # we use ct features to guide the feature aggregation.
        
        # h = self.h_embed(h)

        # f3, attn = self.co_attn(f1.unsqueeze(0), h, h)

        # f = torch.cat([f2, f3.squeeze(0)], 1)
        f2 = self.gelu(f2)
        logits = self.classifiers(f2)
    
        y_hat = torch.topk(logits, 1, dim=1)[1]
        y_prob = F.softmax(logits, dim=1)
        y_prob1 = F.softmax(logits, dim=1)[:, 1]
        
       

        return logits, y_hat ,y_prob1,y_prob


# root = './data'
# csv_file = './data.csv'
# split = './splits/split_0.csv'
#
# d_set = HistCT(root, csv_file, split, phase='train')
# ct_array, hist_pt, label = d_set[0]
# ct_array = torch.Tensor(ct_array).unsqueeze(0)
#
# m = CTHist()
# logits, y_hat, y_prob, _ = m(ct_array, hist_pt)
#
# print('Done')
