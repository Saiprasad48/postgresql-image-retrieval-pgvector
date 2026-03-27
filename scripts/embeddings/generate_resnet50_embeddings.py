import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from torchvision import datasets, models, transforms


OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "embeddings.parquet"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64


def get_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    # Remove final classification layer, keep 2048-d penultimate features
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval()
    model.to(DEVICE)
    return model, weights


def get_transform(weights):
    return weights.transforms()


def main():
    model, weights = get_model()
    transform = get_transform(weights)

    dataset = datasets.CIFAR10(
        root="data/raw",
        train=True,
        download=False,
        transform=transform
    )

    class_names = dataset.classes

    rows = []
    batch_images = []
    batch_meta = []

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="Generating embeddings"):
            image, label = dataset[idx]

            batch_images.append(image)
            batch_meta.append(
                {
                    "image_id": idx + 1,
                    "label": class_names[label],
                    "path": f"cifar10_train_{idx}.png"
                }
            )

            if len(batch_images) == BATCH_SIZE or idx == len(dataset) - 1:
                batch_tensor = torch.stack(batch_images).to(DEVICE)
                features = model(batch_tensor)             # [B, 2048, 1, 1]
                features = features.squeeze(-1).squeeze(-1)  # [B, 2048]
                features = features.cpu().numpy().astype(np.float32)

                for meta, emb in zip(batch_meta, features):
                    row = {
                        "image_id": meta["image_id"],
                        "label": meta["label"],
                        "path": meta["path"],
                        "embedding": emb.tolist(),
                    }
                    rows.append(row)

                batch_images = []
                batch_meta = []

    df = pd.DataFrame(rows)
    df.to_parquet(OUTPUT_FILE, index=False)

    print(f"Saved {len(df)} embeddings to {OUTPUT_FILE}")
    print("Example row:")
    print(df.head(1).to_string())


if __name__ == "__main__":
    main()