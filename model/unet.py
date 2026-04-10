import torch
import torch.nn as nn
import torch.nn.functional as F
from model.utils import sinusoidal_embedding


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=None):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()
        
        if time_emb_dim is not None:
            self.time_emb = nn.Linear(time_emb_dim, out_channels)
        else:
            self.time_emb = None
            
    def forward(self, x, t=None):
        x = self.conv(x)
        x = self.norm(x)
        if self.time_emb is not None and t is not None:
            t_emb = self.time_emb(t)[:, :, None, None]
            x = x + t_emb
            
        x = self.act(x)
        return x
    
class TineyUNet1(nn.Module):
    def __init__(self,n_steps=1000, time_emb_dim=128):
        super().__init__()
        self.time_embed = nn.Embedding(n_steps, time_emb_dim)
        self.time_embed.weight.data = sinusoidal_embedding(n_steps, time_emb_dim)
        self.time_embed.requires_grad_(False)
        self.time_proj = nn.Sequential(
            nn.Linear(time_emb_dim, 28 * 28),
            nn.SiLU()
        )
        self.enc1 = ConvBlock(2, 32)
        self.down1 = nn.Conv2d(32, 64, 4, stride=2,padding=1)
        self.enc2 = ConvBlock(64, 64)
        self.down2 = nn.Conv2d(64, 128, 4, stride=2,padding=1)
        self.bottleneck = ConvBlock(128, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 4, stride=2,padding=1)
        self.dec1 = ConvBlock(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 4, stride=2,padding=1)
        self.dec2 = ConvBlock(64, 32)
        self.out_conv = nn.Conv2d(32, 1, 1)
        
    def forward(self, x, t):
        batch_size = x.size(0)
        t_emb = self.time_proj(self.time_embed(t)).view(batch_size, 1,28, 28)
        x = torch.cat([x, t_emb], dim=1)
        x1 = self.enc1(x)
        x1_d = self.down1(x1)
        x2 = self.enc2(x1_d)
        x2_d = self.down2(x2)
        x3 = self.bottleneck(x2_d)
        x3_u = self.up1(x3)
        x3_cat = torch.cat([x3_u, x2], dim=1)
        x3_dec = self.dec1(x3_cat)
        x3_u2 = self.up2(x3_dec)
        x3_cat2 = torch.cat([x3_u2, x1], dim=1)
        x3_dec2 = self.dec2(x3_cat2)
        return self.out_conv(x3_dec2)

class TineyUNet2(nn.Module):
    """时间嵌入分别注入到不同阶段的UNet架构"""
    def __init__(self, in_channels=1, out_channels=1, time_emb_dim=128):
        super().__init__()
        self.time_embed = nn.Embedding(1000, time_emb_dim)
        self.time_embed.weight.data = sinusoidal_embedding(1000, time_emb_dim)
        self.time_embed.requires_grad_(False)

        self.enc1 = ConvBlock(in_channels, 32, time_emb_dim)
        self.down1 = nn.Conv2d(32, 32, 2, stride=2)
        
        self.enc2 = ConvBlock(32, 64, time_emb_dim)
        self.down2 = nn.Conv2d(64, 64, 2, stride=2) 
        
        self.bottleneck = ConvBlock(64, 128, time_emb_dim)
        
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64, time_emb_dim) 
        
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ConvBlock(64, 32, time_emb_dim)
        self.out_conv = nn.Conv2d(32, out_channels, 1)
        
    def forward(self, x, t):
        t_emb = self.time_embed(t)

        x1 = self.enc1(x, t_emb)
        x2 = self.down1(x1)
        x2 = self.enc2(x2, t_emb)
        x3 = self.down2(x2)
        x3 = self.bottleneck(x3, t_emb)
        x3 = self.up1(x3)
        x3 = torch.cat([x3, x2], dim=1)
        x3 = self.dec1(x3, t_emb)
        x3 = self.up2(x3)
        x3 = torch.cat([x3, x1], dim=1)
        x3 = self.dec2(x3, t_emb)
        return self.out_conv(x3)
    
