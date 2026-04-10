import numpy as np
from PIL import Image

def create_gif(history, filename="denoising.gif", nrow=4, duration=50):
    """GIF动画"""
    frames = []
    for batch_images in history:
        batch_images = batch_images.numpy()
        b, c, h, w = batch_images.shape
        grid = np.zeros((nrow * h, nrow * w))
        for i in range(min(nrow * nrow, b)):
            r, col = i // nrow, i % nrow
            grid[r * h:(r + 1) * h, col * w:(col + 1) * w] = batch_images[i, 0]
            
        img = Image.fromarray((grid * 255).astype(np.uint8))
        frames.append(img)
        
    frames.extend([frames[-1]] * 80)
    
    frames[0].save(
        filename,
        save_all=True,
        append_images=frames[1:],
        optimize=False,
        duration=duration,
        loop=0
    )
    print(f"Animation saved to {filename}")