import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

dataset = torchvision.datasets.CIFAR10(
    root="data/raw",
    train=True,
    download=True,
    transform=transform
)

print("Dataset size:", len(dataset))
