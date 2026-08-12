import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18


# CONFIGURATION
MODEL_PATH = Path("models/dog_breed_resnet18_final.pth")

CLASS_NAMES = [
    "beagle",
    "german_shepherd",
    "golden_retriever",
    "labrador_retriever",
    "siberian_husky"
]

IMAGE_SIZE = 224

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)



# CREATE RESNET18


print("Creating ResNet18...", flush=True)

model = resnet18(weights=None)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    len(CLASS_NAMES)
)


# LOAD TRAINED MODEL


print("Loading trained model...", flush=True)

if not MODEL_PATH.exists():
    print(
        f"ERROR: Model file not found: {MODEL_PATH}"
    )
    sys.exit(1)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint)

model = model.to(device)

model.eval()

print("Model loaded successfully!", flush=True)
print(f"Device: {device}", flush=True)


# IMAGE PREPROCESSING


transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])



# PREDICTION FUNCTION


def predict(image_path):

    print(
        f"\nLoading image: {image_path}",
        flush=True
    )

    # Load image
    image = Image.open(
        image_path
    ).convert("RGB")

    print(
        f"Image loaded successfully: {image.size}",
        flush=True
    )

    # Preprocess
    image_tensor = transform(
        image
    ).unsqueeze(0)

    image_tensor = image_tensor.to(device)

    print(
        "Image preprocessing completed.",
        flush=True
    )

    # Model inference
    print(
        "Running model inference...",
        flush=True
    )

    with torch.no_grad():

        outputs = model(
            image_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    print(
        "Model inference completed.",
        flush=True
    )

    # Top predictions
    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=len(CLASS_NAMES)
    )

    predicted_index = top_indices[0].item()

    predicted_breed = CLASS_NAMES[
        predicted_index
    ]

    predicted_confidence = top_probabilities[
        0
    ].item()

    
    # DISPLAY RESULTS
    

    print("\n" + "=" * 55)
    print("          DOG BREED CLASSIFICATION")
    print("=" * 55)

    print(
        f"\nPredicted Breed: "
        f"{predicted_breed.replace('_', ' ').title()}"
    )

    print(
        f"Confidence: "
        f"{predicted_confidence * 100:.2f}%"
    )

    print("\nTop Predictions:")

    for rank, (
        probability,
        index
    ) in enumerate(
        zip(
            top_probabilities,
            top_indices
        ),
        start=1
    ):

        breed = CLASS_NAMES[
            index.item()
        ]

        print(
            f"{rank}. "
            f"{breed.replace('_', ' ').title()} "
            f"— {probability.item() * 100:.2f}%"
        )

    print("\n" + "=" * 55)


# COMMAND LINE INTERFACE


if __name__ == "__main__":

    print(
        "\nDog Breed Classification Inference",
        flush=True
    )

    if len(sys.argv) != 2:

        print("\nUsage:")
        print(
            'python predict.py "path/to/dog.jpg"'
        )

        print("\nExample:")
        print(
            'python predict.py "data\\test\\beagle\\n02088364_11391.jpg"'
        )

        sys.exit(1)

    image_path = Path(
        sys.argv[1]
    )

    if not image_path.exists():

        print(
            f"\nERROR: Image not found:"
            f"\n{image_path}"
        )

        sys.exit(1)

    try:

        predict(
            image_path
        )

    except Exception as error:

        print(
            "\nERROR DURING PREDICTION:"
        )

        print(
            type(error).__name__,
            ":",
            error
        )

        sys.exit(1)