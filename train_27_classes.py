# train_27_classes.py
import os, json, argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from models import Resnet50, DenseNet121Model, InceptionResNetModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 27   # 🔒 HARD LOCK

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = datasets.ImageFolder(args.data_dir)
    assert len(dataset.classes) == NUM_CLASSES, \
        f"Found {len(dataset.classes)} classes, expected 27"

    with open(os.path.join(args.out_dir, "class_names.json"), "w") as f:
        json.dump(dataset.classes, f, indent=2)

    train_len = int(0.7 * len(dataset))
    val_len = int(0.15 * len(dataset))
    test_len = len(dataset) - train_len - val_len
    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val_len, test_len])

    tf_train = transforms.Compose([
        transforms.Resize((299,299)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    tf_val = transforms.Compose([
        transforms.Resize((299,299)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds.dataset.transform = tf_train
    val_ds.dataset.transform = tf_val
    test_ds.dataset.transform = tf_val

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    MODELS = {
        "resnet50": Resnet50,
        "densenet121": DenseNet121Model,
        "inception": InceptionResNetModel
    }

    for name, cls in MODELS.items():
        model = cls(num_classes=NUM_CLASSES).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.CrossEntropyLoss()

        best = 0
        for e in range(10):
            model.train()
            for x,y in train_loader:
                x,y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()

            model.eval()
            correct = total = 0
            with torch.no_grad():
                for x,y in val_loader:
                    x,y = x.to(DEVICE), y.to(DEVICE)
                    p = model(x).argmax(1)
                    correct += (p==y).sum().item()
                    total += y.size(0)

            acc = correct/total
            if acc > best:
                best = acc
                torch.save(model.state_dict(),
                           f"{args.out_dir}/{name}_27cls.pth")

        print(f"{name} ✔ Best Val Acc: {best:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="weights")
    args = ap.parse_args()
    main(args)
