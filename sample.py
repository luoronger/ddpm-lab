from core import DDPM
import os
import torch
from core import load_or_train
from model.unet import TineyUNet1
from model.complexUnet import UNetWithAttention
import math

from visualize.fig import visualize_samples
from visualize.gif import create_gif



def sample(ddpm,num_samples = 64,output_dir=None):
    samples, history = ddpm.p_sample_loop(shape=(num_samples, 1, 28, 28), return_history=True)
    out_samples = (samples + 1) / 2
    out_samples = torch.clamp(out_samples, 0, 1)
    visualize_samples(out_samples, title="Generated Samples", nrow=math.ceil(math.sqrt(num_samples)))

    if output_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(base_dir, "output", f"{ddpm.net.__class__.__name__}-{ddpm.schedule}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    create_gif(history, filename=os.path.join(output_dir, "denoising.gif"), nrow=math.ceil(math.sqrt(num_samples)), duration=100)


if __name__ == "__main__":
    # net = UNetWithAttention()
    # net = TineyUNet2()
    net = TineyUNet1()
    ddpm = DDPM(schedule='linear', net=net)
    ddpm = load_or_train(ddpm, epochs=10, lr=1e-3)
    sample(ddpm, num_samples=64)