from core import DDPM
import os
from model.unet import TineyUNet1
from model.complexUnet import UNetWithAttention
from core import load_or_train
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image
import torch

def main(ddpm=None):
    if ddpm is None:
        # net = TineyUNet2()
        net = TineyUNet1()
        ddpm = DDPM(schedule='linear', net=net)
        ddpm = load_or_train(ddpm, epochs=10, lr=1e-3)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(base_dir, "input", "input.png")
    if os.path.exists(img_path):
        
        img = Image.open(img_path).convert("L")
        transform = T.Compose([
            T.Resize((28, 28)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])
        x0 = transform(img).unsqueeze(0).to(ddpm.device)

        # 调节t控制加噪程度 
        t_val =   300
        t = torch.tensor([t_val], device=ddpm.device)

        x_t = ddpm.q_sample(x0, t)
        x = ddpm.p_sample_loop(shape=x0.shape, xT=x_t, T=t_val)

        out_img = (x + 1) / 2
        out_img = torch.clamp(out_img, 0, 1)
        
        output_path = os.path.join(base_dir, "output", f"{ddpm.net.__class__.__name__}-{ddpm.schedule}")
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        save_image(out_img, os.path.join(output_path, "output.png"))
        print(f"处理 input.png 并保存至 {output_path}/output.png")


if __name__ == "__main__":
    main()