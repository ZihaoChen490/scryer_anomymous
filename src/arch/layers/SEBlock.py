import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, mode, K_IMP, ratio=1):
        super(SEBlock, self).__init__()
        self.K_IMP = K_IMP  # Store K_IMP as attribute
        self.mode = mode
        self.ratio = ratio
        self.sigmoid = nn.Sigmoid()
        
        # Initialize with default K_IMP, will be dynamically adjusted
        self.avg_pooling = nn.AdaptiveAvgPool2d((K_IMP, 1))
        self.max_pooling = nn.AdaptiveMaxPool2d((K_IMP, 1))
        if mode == "max":
            self.global_pooling = self.max_pooling
        elif mode == "avg":
            self.global_pooling = self.avg_pooling

        # Initialize FC layer with default size
        self.fc = nn.Sequential(
            nn.Linear(K_IMP, K_IMP // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(K_IMP // ratio, K_IMP, bias=False),
        )

    def _create_dynamic_fc(self, K):
        """Create a new FC layer for the given K dimension"""
        return nn.Sequential(
            nn.Linear(K, K // self.ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(K // self.ratio, K, bias=False),
        ).to(next(self.parameters()).device)

    def forward(self, x):
        B, N, K, T = x.shape  # (B,N,K,T)
        
        # Handle dimension mismatch by creating dynamic pooling and FC
        if K != self.K_IMP:
            # Create new pooling layers for the current K dimension
            if self.mode == "max":
                current_pooling = nn.AdaptiveMaxPool2d((K, 1)).to(x.device)
            else:  # avg
                current_pooling = nn.AdaptiveAvgPool2d((K, 1)).to(x.device)
            
            # Create new FC layer for the current K dimension
            current_fc = self._create_dynamic_fc(K)
            
            # Apply pooling and FC
            v = current_pooling(x).view(B, N, K)  # squeeze
            v = current_fc(v).view(B, N, K, 1)
            v = self.sigmoid(v)
            return x * v  # (B,N,K,T)
        else:
            # Use the original FC layer when dimensions match
            v = self.global_pooling(x).view(B, N, K)  # squeeze
            v = self.fc(v).view(B, N, K, 1)
            v = self.sigmoid(v)
            return x * v  # (B,N,K,T)
    def get_gate(self, x):
        B, N, K, T = x.shape
        if self.mode == "max":
            v = x.abs().amax(dim=-1)   # [B,N,K]
        else:
            v = x.abs().mean(dim=-1)   # [B,N,K]
        gate = self.sigmoid(self.fc(v))  # [B,N,K]
        return gate

class CBAMBlock(nn.Module):
    def __init__(self, spatial_attention_kernel_size: int, K_IMP: int = None, ratio: int = 1):
        super(CBAMBlock, self).__init__()
        self.channel_attention_block = Channel_Attention_Module_FC(
            K_IMP, ratio=ratio)
        self.spatial_attention_block = Spatial_Attention_Module(
            kernel_size=spatial_attention_kernel_size)

    def forward(self, x):
        x = self.channel_attention_block(x)
        x = self.spatial_attention_block(x)
        return x


class Channel_Attention_Module_FC(nn.Module):
    def __init__(self, K_IMP, ratio=1):
        super(Channel_Attention_Module_FC, self).__init__()
        self.avg_pooling = nn.AdaptiveAvgPool2d((K_IMP, 1))
        self.max_pooling = nn.AdaptiveMaxPool2d((K_IMP, 1))
        self.fc = nn.Sequential(
            nn.Linear(K_IMP, K_IMP // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(K_IMP // ratio, K_IMP, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, N, K, _ = x.shape  # (B,N,K,T)
        avg_x = self.avg_pooling(x).view(B, N, K)
        max_x = self.max_pooling(x).view(B, N, K)
        v = self.fc(avg_x) + self.fc(max_x)
        v = self.sigmoid(v).view(B, N, K, 1)
        return x * v


class Spatial_Attention_Module(nn.Module):
    def __init__(self, kernel_size: int):
        super(Spatial_Attention_Module, self).__init__()
        self.avg_pooling = torch.mean
        self.max_pooling = torch.max

        # In order to keep the size of the front and rear images consistent
        # with calculate, k = 1 + 2p, k denote kernel_size, and p denote padding number
        # so, when p = 1 -> k = 3; p = 2 -> k = 5; p = 3 -> k = 7, it works. when p = 4 -> k = 9, it is too big to use in network

        # assert kernel_size in [3, 5, 7], "kernel size = 1 + 2 * padding, so kernel size must be 3, 5, 7"
        self.conv = nn.Conv2d(2, 1, kernel_size=(1, kernel_size), stride=1, padding=(
            0, (kernel_size - 1) // 2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # compress the C channel to 1 and keep the dimensions
        avg_x = self.avg_pooling(x, dim=2, keepdim=True)  # (B, N, 1, T)
        max_x, _ = self.max_pooling(x, dim=2, keepdim=True)  # (B, N, 1, T)
        # (B, N, 2, T) --> (B, 2, N, T) --> (B, 1, N, T)
        v = self.conv(torch.cat((max_x, avg_x), dim=2).permute(0, 2, 1, 3))
        # (B, 1, N, T) --> (B, N, 1, T)
        v = self.sigmoid(v.permute(0, 2, 1, 3))
        return x * v
