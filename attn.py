import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            m.bias.data.zero_()

        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


class AttentionGate(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=10):
        super(AttentionGate, self).__init__()

        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]

        self.attention_b = [nn.Linear(L, D),
                            nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)

        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        # print(x.shape)  Nx512
        a = self.attention_a(x)
        # 512xN
        b = self.attention_b(x)
        A = a.mul(b) 
        A = self.attention_c(A)  # N x n_classes
        return A, x


class AttentionModel(nn.Module):
    def __init__(self, dropout=False, n_classes=2):
        super(AttentionModel, self).__init__()
        fc = [nn.Linear(768, 512), nn.ReLU()]

        if dropout:
            fc.append(nn.Dropout(0.25))

        attention_net = AttentionGate(L=512, D=256, dropout=dropout, n_classes=10)  # attention module's output is a weight map
        fc.append(attention_net)

        self.attention_net = nn.Sequential(*fc)
        self.classifiers = nn.Linear(512, n_classes)

        self.n_classes = n_classes

        initialize_weights(self)

    def relocate(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.attention_net = self.attention_net.to(device)
        self.classifiers = self.classifiers.to(device)

    def forward(self, h, return_f=False):
        A, h = self.attention_net(h)
          # NxK
        A = torch.transpose(A, 1, 0)  # KxN
        
        A_raw = A
        A = F.softmax(A, dim=1) 
         # softmax over N
        M = torch.mm(A, h)
        if return_f:
            return M

        logits = self.classifiers(M)  # logits needs to be a [1 x 4] vector
        # print(logits.shape)
        Y_hat = torch.topk(logits, 1, dim=1)[1]

        return logits, Y_hat, A_raw, None


class ScaledDotProductAttention(nn.Module):
    """ Scaled Dot-Product Attention """
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):

        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)

        return output, attn


class MultiHeadAttention(nn.Module):
    """ Multi-Head Attention module """
    def __init__(self, n_head=1, d_model=512, d_k=512, d_v=512, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, q, k, v, mask=None):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.

        q, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        q += residual

        q = self.layer_norm(q)

        return q, attn


class OvOAttention(nn.Module):
    """
    Module that implements One-vs-Others attention mechanism as proposed by the paper.
    """
    def __init__(self):
        super(OvOAttention, self).__init__()
    
    def forward(self, others, main, W):
        """
        Compute context vector and attention weights using One-vs-Others attention.

        Args:
            others (List[torch.Tensor]): List of tensors of shape (batch_size, num_heads, seq_len, embed_dim) representing
                                          the other modality inputs.
            main (torch.Tensor): A tensor of shape (batch_size, num_heads, seq_len, embed_dim) representing the main modality input.
            W (torch.nn.Parameter): A learnable parameter tensor of shape (d_head, d_head) representing the weight matrix.

        Returns:
            torch.Tensor: A tensor of shape (batch_size, embed_dim) representing the context vector.
            torch.Tensor: A tensor of shape (batch_size, num_heads, seq_len) representing the attention weights.
        
        """
        mean = sum(others) / len(others)
        score = mean.squeeze(2) @ W @ main.squeeze(2).transpose(1, 2) 
        attn = F.softmax(score, -1)
        context = torch.bmm(attn, main.squeeze(2))
        return context, attn
    
class MultiOvoHeadAttention(nn.Module):
    """
    Module that implements Multi-Head attention mechanism. This was adapted and modified from https://github.com/sooftware/attentions. 

    Args:
        d_model (int): Dimensionality of the input embedding.
        num_heads (int): Number of attention heads.

    Returns:
        torch.Tensor: A tensor of shape (batch_size, seq_len, embed_dim) representing the context vector.
    """
    
    def __init__(self, d_model: int = 512, num_heads: int = 8):
        super(MultiOvoHeadAttention, self).__init__()

        assert d_model % num_heads == 0, "d_model % num_heads should be zero."

        self.d_head = int(d_model / num_heads)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ovo_attn = OvOAttention()
        self.query_proj = nn.Linear(d_model, self.d_head * num_heads)
        self.key_proj = nn.Linear(d_model, self.d_head * num_heads)
        self.value_proj = nn.Linear(d_model, self.d_head * num_heads)
        self.W = torch.nn.Parameter(torch.FloatTensor(self.d_head, self.d_head).uniform_(-0.1, 0.1))

    def forward(self, other, main):
        """
        Compute context vector using Multi-Head attention.

        Args:
            others (List[torch.Tensor]): List of tensors of shape (batch_size, num_heads, seq_len, embed_dim) representing
                                          the other modality inputs.
            main (torch.Tensor): A tensor of shape (batch_size, num_heads, seq_len, embed_dim) representing the main modality input.

        Returns:
            torch.Tensor: A tensor of shape (batch_size, seq_len, embed_dim) representing the context vector.

        """
        batch_size = main.size(0)
        main = main.unsqueeze(1)
        bsz, tgt_len, embed_dim = main.shape
        src_len, _, _ = main.shape
        
        main = main.contiguous().view(tgt_len, bsz * self.num_heads, self.d_head).transpose(0, 1)
        main = main.view(bsz, self.num_heads, tgt_len, self.d_head)
        others = []
        for mod in other:
            mod = mod.unsqueeze(1)
            mod = mod.contiguous().view(tgt_len, bsz * self.num_heads, self.d_head).transpose(0, 1)
            mod = mod.view(bsz, self.num_heads, tgt_len, self.d_head)
            others.append(mod)  
        context, attn = self.ovo_attn(others, main, self.W)
        context = context.contiguous().view(bsz * tgt_len, embed_dim)
        context = context.view(bsz, tgt_len,  context.size(1))
        
        return context