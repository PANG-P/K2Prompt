import torch
from torch import nn
import math

from einops import rearrange, repeat
from einops.layers.torch import Rearrange


# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)   # isinstance 判断是否为某个东西


# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# calculate formula
class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):   # multi-attention
        super().__init__()
        inner_dim = dim_head * heads  # 8*64
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1) # (B 256 512*3)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)  # k/q/v 分别(B 8 256 64)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# Encoder
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


class ViT(nn.Module):  # (B 64 256 256)
    def __init__(self, *, image_size=256, patch_size=16, num_classes=2, dim=256, depth=5, heads=8, mlp_dim=64, pool='cls', channels=64,
                 dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)   # copy into tuple
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        self.num_patches = (image_height // patch_height) * (image_width // patch_width)  # patch的数量
        patch_dim = channels * patch_height * patch_width
        
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),   # patch_dim = p1 * p2 * c
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))  # +1 是 tumor group的
        self.tumor_group = nn.Parameter(torch.randn(1, 1, dim))

        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.linear = nn.Linear(256, 1)      

        self.to_latent = nn.Identity()  # 恒等映射

        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.to_patch_embedding(img)  # 输出 (B 256 256)
        # b = x.shape[0] 

        # tumor_group = repeat(self.tumor_group, '1 1 d -> b 1 d', b=b)
        
        # x = torch.cat((tumor_group, x), dim=1)  # 输出 (B 256+1 256)
        
        
        x += self.pos_embedding[:, :(self.num_patches)]

        x = self.dropout(x)

        x = self.transformer(x)   # 输入 / 输出 (B 256 256)
        x = self.linear(x)

        b, hw, _ = x.shape
        h = int(math.sqrt(hw))
        w = int(math.sqrt(hw))

        x = x.view(b, _, h, w)

        return self.to_latent(x)  # (B 1 16 16)
