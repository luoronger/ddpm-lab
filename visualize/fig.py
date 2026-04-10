import matplotlib.pyplot as plt

def visualize_samples(samples, title="Generated Samples", nrow=4):
    samples_np = samples.cpu().numpy()
    
    fig, axes = plt.subplots(nrow, nrow, figsize=(10, 10))
    for i in range(nrow * nrow):
        if i < len(samples_np):
            ax = axes[i // nrow, i % nrow]
            ax.imshow(samples_np[i, 0], cmap='gray')
            ax.axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()