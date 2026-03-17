import torch
import torch.nn as nn
import torch.optim as optim

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.en = nn.Sequential(
            #1
            nn.Conv2d(64,64,kernel_size=3,padding=1),  # 64 256 256
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            #2
            nn.Conv2d(64,64,kernel_size=3,padding=1),   
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2,stride=2),       
            #3
            nn.Conv2d(64,128,kernel_size=3,padding=1),   # 128 128 128
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            #4
            nn.Conv2d(128,128,kernel_size=3,padding=1),  
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2,stride=2),
            #5
            nn.Conv2d(128,256,kernel_size=3,padding=1),   # 256 64 64
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            #6
            nn.Conv2d(256,256,kernel_size=3,padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            #7
            nn.Conv2d(256,256,kernel_size=3,padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2,stride=2),
            #8
            nn.Conv2d(256,512,kernel_size=3,padding=1),  # 512 32 32
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            #9
            nn.Conv2d(512,512,kernel_size=3,padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            #10
            nn.Conv2d(512,512,kernel_size=3,padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2,stride=2),     
            #11
            nn.Conv2d(512,512,kernel_size=3,padding=1),  # 512 16 16
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            #12
            nn.Conv2d(512,512,kernel_size=3,padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True)
        )

    def forward(self, x):

        return self.en(x)
    

class Decoder(nn.Module):
    def __init__(self,):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            #1
            nn.Conv2d(512,512,kernel_size=3,padding=1),  # 512 16 16 
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            nn.Conv2d(512,512,kernel_size=3,padding=1),   
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  
            #2
            nn.Conv2d(512,256,kernel_size=3,padding=1),  # 512 32 32
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            nn.Conv2d(256,256,kernel_size=3,padding=1),   
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  
            #3
            nn.Conv2d(256,128,kernel_size=3,padding=1),  # 256 64 64
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            nn.Conv2d(128,128,kernel_size=3,padding=1),   
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  
            #4
            nn.Conv2d(128,64,kernel_size=3,padding=1),  # 128 128 128
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            nn.Conv2d(64,64,kernel_size=3,padding=1),   
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)   # 输出 64 256 256

        )
    
    def forward(self, x):   # 输入 (B 512 16 16)
        return self.decoder(x)


class Border(nn.Module):
    def __init__(self, num_classes=1):
        super(Border, self).__init__()
        self.encod = Encoder()   # 输出 (B 512 16 16)
        self.decod = Decoder()

        self.out_loss= nn.Conv2d(64, num_classes, kernel_size=3,padding=1)

    def forward(self, x): 
        

        x_1 = self.decod(self.encod(x))    # (B 64 256 256) → (B 512 16 16) → (B 64 256 256)

        x = x + x_1  # 残差连接 B 64 256 256

        x_loss = self.out_loss(x) # B 1 256 256

        return x, x_loss
