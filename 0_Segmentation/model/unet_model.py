""" Full assembly of the parts to form the complete network """

from .unet_parts import *
from .vit import ViT
from .border import Border
from .u2net import U2NET
import torch.nn.functional as F



class Conv_Up(nn.Module):
    def __init__(self, in_channels, out_channels, size = 16, image_size=256):
        super().__init__()

        self.conv_up = (nn.Sequential(   # image size 32 → 256
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor= image_size // size, mode='bilinear', align_corners=True)
        ))

    def forward(self, x):

        return self.conv_up(x)


class MultiScaleTrans_Test(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(MultiScaleTrans_Test, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.u2net = (U2NET(3, 1))

        self.up1 = (Up(512, 256)) 
        self.up2 = (Up(256, 128))  
        self.up3 = (Up(128, 64))
        self.up4 = (Up(64, 64, type=0))

        self.conv = (nn.Sequential( 
            nn.Conv2d(in_channels=256, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ))

        self.border = (Border(num_classes = 1))

        self.trans = (ViT(dim=256))
        self.trans_conv = (nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        ))

        self.out_conv_5 = (Conv_Up(in_channels=512, out_channels=1, size=16))
        self.out_conv_4 = (Conv_Up(in_channels=256, out_channels=1, size=32))
        self.out_conv_3 = (Conv_Up(in_channels=128, out_channels=1, size=64))
        self.out_conv_2 = (Conv_Up(in_channels=64, out_channels=1, size=128))
        self.out_conv_1 = (Conv_Up(in_channels=64, out_channels=1, size=256))

        self.conv_5 = (Conv_Up(in_channels=512, out_channels=64, size=16))
        self.conv_4 = (Conv_Up(in_channels=256, out_channels=64, size=32))
        self.conv_3 = (Conv_Up(in_channels=128, out_channels=64, size=64))
        self.conv_2 = (Conv_Up(in_channels=64, out_channels=64, size=128))
        self.conv_1 = (Conv_Up(in_channels=64, out_channels=64, size=256))

        self.catconv = (nn.Conv2d(in_channels=64*5, out_channels=64,kernel_size=3, padding=1))

        self.outc = (OutConv(128, n_classes))

    def forward(self, x):
        hx = x

        input_trans, d1, d2, d3, d4 = self.u2net(hx) # input (B 64 256 256) 

        # 接下来分两路运算 border 和 trans

        x_border, border_loss = self.border(d1) # (B 64 256 256) / (B 1 256 256)

        x = self.trans(input_trans)  # 输出 (B 1 16 16)
        out_layer5 = self.trans_conv(x)  # (B 512 16 16)

        # up() 是先upsample 再concat 做conv
        out_layer4 = self.up1(out_layer5, d4)   # 512 16 16 → 256 32 32
        out_layer3 = self.up2(out_layer4, d3) # 256 32 32 → 128 64 64
        out_layer2 = self.up3(out_layer3, d2) # 128 64 64 → 64 128 128
        out_layer1 = self.up4(out_layer2, d1) # 64 128 128 → 64 256 256

        out5 = self.conv_5(out_layer5)
        out4 = self.conv_4(out_layer4)
        out3 = self.conv_3(out_layer3)
        out2 = self.conv_2(out_layer2)
        out1 = self.conv_1(out_layer1)

        concat = torch.cat([out1, out2, out3, out4, out5], dim=1)
        out_concat = self.catconv(concat)

        out = torch.cat([x_border, out_concat], dim=1) # (B 128 256 256)
        
        logits = self.outc(out)

        out5 = self.out_conv_5(out_layer5)
        out4 = self.out_conv_4(out_layer4)
        out3 = self.out_conv_3(out_layer3)
        out2 = self.out_conv_2(out_layer2)
        out1 = self.out_conv_1(out_layer1)

        out = torch.cat([out1, out2, out3, out4, out5], dim=1)


        #  最后的输出应该是(B 1 256 256)
        return F.sigmoid(logits), F.sigmoid(border_loss), F.sigmoid(out1), F.sigmoid(out2), F.sigmoid(out3), F.sigmoid(out4), F.sigmoid(out5)

class MultiScaleTrans(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(MultiScaleTrans, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.u2net = (U2NET(3, 1))

        self.up1 = (Up(512, 256)) 
        self.up2 = (Up(256, 128))  
        self.up3 = (Up(128, 64))
        self.up4 = (Up(64, 64, type=0))

        self.conv = (nn.Sequential( 
            nn.Conv2d(in_channels=256, out_channels=64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ))

        self.border = (Border(num_classes = 1))

        self.trans = (ViT(dim=256))
        
        self.trans_conv = (nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        ))

        self.out_conv_5 = (Conv_Up(in_channels=512, out_channels=1, size=16))
        self.out_conv_4 = (Conv_Up(in_channels=256, out_channels=1, size=32))
        self.out_conv_3 = (Conv_Up(in_channels=128, out_channels=1, size=64))
        self.out_conv_2 = (Conv_Up(in_channels=64, out_channels=1, size=128))
        self.out_conv_1 = (Conv_Up(in_channels=64, out_channels=1, size=256))

        self.conv_5 = (Conv_Up(in_channels=512, out_channels=64, size=16))
        self.conv_4 = (Conv_Up(in_channels=256, out_channels=64, size=32))
        self.conv_3 = (Conv_Up(in_channels=128, out_channels=64, size=64))
        self.conv_2 = (Conv_Up(in_channels=64, out_channels=64, size=128))
        self.conv_1 = (Conv_Up(in_channels=64, out_channels=64, size=256))

        self.catconv = (nn.Conv2d(in_channels=64*5, out_channels=64,kernel_size=3, padding=1))

        self.outc = (OutConv(128, n_classes))

    def forward(self, x):
        hx = x

        input_trans, d1, d2, d3, d4 = self.u2net(hx) # input (B 64 256 256) 

        # 接下来分两路运算 border 和 trans

        x_border, border_loss = self.border(d1) # (B 64 256 256) / (B 1 256 256)

        x = self.trans(input_trans)  # 输出 (B 1 16 16)
        out_layer5 = self.trans_conv(x)  # (B 512 16 16)

        # up() 是先upsample 再concat 做conv
        out_layer4 = self.up1(out_layer5, d4)   # 512 16 16 → 256 32 32
        out_layer3 = self.up2(out_layer4, d3) # 256 32 32 → 128 64 64
        out_layer2 = self.up3(out_layer3, d2) # 128 64 64 → 64 128 128
        out_layer1 = self.up4(out_layer2, d1) # 64 128 128 → 64 256 256

        out5 = self.conv_5(out_layer5)
        out4 = self.conv_4(out_layer4)
        out3 = self.conv_3(out_layer3)
        out2 = self.conv_2(out_layer2)
        out1 = self.conv_1(out_layer1)

        concat = torch.cat([out1, out2, out3, out4, out5], dim=1)
        out_concat = self.catconv(concat)

        out = torch.cat([x_border, out_concat], dim=1) # (B 128 256 256)
        
        logits = self.outc(out)

        out5 = self.out_conv_5(out_layer5)
        out4 = self.out_conv_4(out_layer4)
        out3 = self.out_conv_3(out_layer3)
        out2 = self.out_conv_2(out_layer2)
        out1 = self.out_conv_1(out_layer1)

        out = torch.cat([out1, out2, out3, out4, out5], dim=1)


        #  最后的输出应该是(B 1 256 256)
        return F.sigmoid(logits), F.sigmoid(border_loss), F.sigmoid(out1), F.sigmoid(out2), F.sigmoid(out3), F.sigmoid(out4), F.sigmoid(out5)
