import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from model.unet import TineyUNet1,TineyUNet2
from model.cnn import CNN
from model.mlp import SimpleMLP
from model.resnet import ResNetForDDPM
from model.complexUnet import UNetWithAttention


def linear_beta_schedule(timesteps=1000, min_beta=0.0001, max_beta=0.02):
    """线性beta调度"""
    return torch.linspace(min_beta, max_beta, timesteps, dtype=torch.float32)

def cosine_beta_schedule(timesteps=1000, s=0.008):
    """余弦beta调度"""
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float32)
    alphas_cumprod = torch.cos((x / timesteps + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def sigmoid_beta_schedule(timesteps=1000, start=-3, end=3, tau=1, clamp_min=1e-5):
    """Sigmoid beta调度"""
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float32) / timesteps
    v_start = torch.tensor(start / tau, dtype=torch.float32).sigmoid()
    v_end = torch.tensor(end / tau, dtype=torch.float32).sigmoid()
    alphas_cumprod = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


class DDPM:
    """Denoising Diffusion Probabilistic Models"""
    def __init__(self, net=None, device=None, timesteps=1000, schedule='linear'):
        if net is None:
            net = TineyUNet1()

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Using device: {device}")
            
        self.device = device
        self.net = net.to(device)
        self.timesteps = timesteps
        self.schedule = schedule
        
        # beta调度
        if schedule == 'linear':
            betas = linear_beta_schedule(timesteps=timesteps)
        elif schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps=timesteps)
        elif schedule == 'sigmoid':
            betas = sigmoid_beta_schedule(timesteps=timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
            
        self.betas = betas.to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        # self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
    def q_sample(self, x0, t, noise=None):
        """扩散加噪： x_0 -> x_t"""
        if noise is None:
            noise = torch.randn_like(x0)
            
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod[t]).reshape(-1, 1, 1, 1)

        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1.0 - self.alphas_cumprod[t]).reshape(-1, 1, 1, 1)

        return sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, xt, t):
        '''去噪单步： xt->xt-1'''
        alpha = self.alphas[t].reshape(-1,1,1,1)
        beta = self.betas[t].reshape(-1,1,1,1)
        alpha_bar = self.alphas_cumprod[t].reshape(-1,1,1,1)
        predicted_noise = self.net(xt,t)
        # 最后一步不加噪声
        if t[0] > 0:
            noise = torch.randn_like(xt)
        else:
            noise = torch.zeros_like(xt)
            
        return (xt - beta/torch.sqrt(1-alpha_bar)*predicted_noise)/torch.sqrt(alpha) + torch.sqrt(beta)*noise

    @torch.no_grad()
    def p_sample_loop(self,shape=[1,1,28,28],xT = None,T=None,return_history=False):
        '''完整反向过程： xT->x0 '''
        if T is None:
            T = self.timesteps

        if xT is None:
            xT = torch.randn(shape, device=self.device)

        x = xT
        batch_size = shape[0]
        history = []

        for i in tqdm.tqdm(reversed(range(T)), desc="backward...", total=T):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)

            x = self.p_sample(x,t)
            
            if return_history:
                if i % 20 == 0 or i == 0:
                    curr_x = (x + 1) / 2
                    curr_x = torch.clamp(curr_x, 0, 1)
                    history.append(curr_x.cpu())
        if return_history:
            return x , history
        return x

    def train_losses(self, x0, t):
        '''计算xt -> xt-1的loss'''
        noise = torch.randn_like(x0)

        x_noisy = self.q_sample(x0, t, noise=noise)
        predicted_noise = self.net(x_noisy, t)
        loss = F.mse_loss(noise, predicted_noise)
        return loss

    def train(self, train_loader, epochs=10, lr=1e-3,save_path=None):
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        
        self.net.train()
        best_loss = float("inf")

        for epoch in range(epochs):
            epoch_loss = 0.0
            pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for step, (images, labels) in enumerate(pbar):
                optimizer.zero_grad()

                batch_size = images.shape[0]
                images = images.to(self.device)

                t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()

                loss = self.train_losses(images, t)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(images) / len(train_loader.dataset)
                pbar.set_postfix(epoch_loss=f"{epoch_loss:.4f}")

        if best_loss > epoch_loss and save_path is not None:
            best_loss = epoch_loss
            self.save_model(save_path)
        print(f"Epoch {epoch+1}/{epochs}, Average Loss: {epoch_loss:.4f}")

    def save_model(self, path):
        if not os.path.exists(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        torch.save({
            'model_state_dict': self.net.state_dict(),
            'timesteps': self.timesteps,
            'betas': self.betas,
            'alphas_cumprod': self.alphas_cumprod
        }, path)
        print(f"Model saved to {path}")

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {path}")

from data import get_loader
import os

def train_entry(ddpm,save_path=None,epochs=10, lr=1e-3):
    if save_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(base_dir, "data", "model", f"{ddpm.net.__class__.__name__}-{ddpm.schedule}.pth")

    train_loader = get_loader(batch_size=128)
    ddpm.train(epochs=epochs, lr=lr, train_loader=train_loader,save_path=save_path)
    print(f"Training completed and model saved to {save_path}")
    return ddpm

def load_or_train(ddpm, load_path=None,epochs=10, lr=1e-3):
    if load_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        load_path = os.path.join(base_dir, "data", "model", f"{ddpm.net.__class__.__name__}-{ddpm.schedule}.pth")

    if os.path.exists(load_path):
        ddpm.load_model(load_path)
    else:
        print(f"No pre-trained model found at {load_path}. Starting training...")
        ddpm = train_entry(ddpm, save_path=load_path, epochs=epochs, lr=lr)
    return ddpm

if __name__ == "__main__":
    # net = TineyUNet2()
    net = TineyUNet1()
    ddpm = DDPM(schedule='linear', net=net)
    ddpm = train_entry(ddpm, epochs=20, lr=1e-3)




# def train_all_model():
#     models = [SimpleMLP(),ResNetForDDPM() ,CNN(), TineyUNet1(), TineyUNet2(), UNetWithAttention()]
#     epochs = [5,20,20,20,20,20]
#     lrs = [1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]
#     for net, epoch, lr in zip(models, epochs, lrs):
#         ddpm = DDPM(schedule='linear', net=net)
#         train_entry(ddpm, epochs=epoch, lr=lr)