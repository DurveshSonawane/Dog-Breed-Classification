import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
from pathlib import Path


MODEL_PATH = Path("models/dog_breed_resnet18_final.pth")

CLASS_NAMES = [
    "beagle",
    "german_shepherd",
    "golden_retriever",
    "labrador_retriever",
    "siberian_husky"
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


@st.cache_resource
def load_model():

    model = resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model = model.to(device)
    model.eval()

    return model


model = load_model()


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


st.set_page_config(
    page_title="Dog Breed Classifier",
    page_icon="🐕",
    layout="centered"
)


st.title("🐕 Dog Breed Classifier")

st.write(
    "Upload an image of a dog and the ResNet18 model "
    "will predict its breed."
)

uploaded_file = st.file_uploader(
    "Upload Dog Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button(
        "🔍 Predict Breed",
        use_container_width=True
    ):

        image_tensor = transform(
            image
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            outputs = model(
                image_tensor
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=len(CLASS_NAMES)
        )

        predicted_index = top_indices[0].item()

        predicted_breed = CLASS_NAMES[
            predicted_index
        ]

        confidence = top_probabilities[
            0
        ].item()

        st.success(
            f"Predicted Breed: "
            f"{predicted_breed.replace('_', ' ').title()}"
        )

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

        st.subheader("Top Predictions")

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

            st.write(
                f"**{rank}. "
                f"{breed.replace('_', ' ').title()}**"
                f" — {probability.item() * 100:.2f}%"
            )


st.divider()

st.caption(
    "Model: Fine-Tuned ResNet18 | "
    "5 Dog Breeds | "
    "Test Accuracy: 92.17%"
)