import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image

st.set_page_config(page_title="Explainable Image Classification", layout="wide")

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dir = "models"

# Custom CNN architecture
class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@st.cache_resource
def load_models():
    custom = CustomCNN()
    custom.load_state_dict(torch.load(
        f"{model_dir}/custom_cnn.pth",
        map_location=device,
        weights_only=True
    ))

    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 10)
    resnet.load_state_dict(torch.load(
        f"{model_dir}/resnet_model.pth",
        map_location=device,
        weights_only=True
    ))

    mobilenet = models.mobilenet_v2(weights=None)
    mobilenet.classifier[1] = nn.Linear(
        mobilenet.classifier[1].in_features, 10
    )
    mobilenet.load_state_dict(torch.load(
        f"{model_dir}/mobilenet_model.pth",
        map_location=device,
        weights_only=True
    ))

    return {
        "Custom CNN": custom.to(device).eval(),
        "ResNet18": resnet.to(device).eval(),
        "MobileNetV2": mobilenet.to(device).eval()
    }


# Grad-CAM
def generate_gradcam(image_tensor, model, target_layer):
    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor)
    class_idx = output.argmax(dim=1).item()

    model.zero_grad()
    output[0, class_idx].backward()

    grad = gradients[0]
    act = activations[0]

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=(224, 224), mode="bilinear", align_corners=False
    )

    cam = cam.squeeze().detach().cpu().numpy()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    fh.remove()
    bh.remove()

    return cam, class_idx


def get_target_layer(model, model_name):
    if model_name == "Custom CNN":
        return model.features[6]
    elif model_name == "ResNet18":
        return model.layer4[-1]
    else:
        return model.features[-1]


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

st.title("Explainable Deep Learning for Image Classification")
st.subheader("Comparative Study of CNN and Transfer Learning Models")

st.write(
    "Upload an image and compare predictions from Custom CNN, "
    "ResNet18 and MobileNetV2."
)

models_dict = load_models()

selected_model = st.selectbox(
    "Select Model",
    ["Custom CNN", "ResNet18", "MobileNetV2"]
)

uploaded_file = st.file_uploader(
    "Upload an image", type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Predict"):
        model = models_dict[selected_model]
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        predicted_idx = output.argmax(dim=1).item()
        predicted_class = CLASSES[predicted_idx]
        confidence = probabilities[predicted_idx].item() * 100

        st.success(f"Prediction: {predicted_class}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Class Probabilities")
        prob_dict = {
            CLASSES[i]: float(probabilities[i].item())
            for i in range(10)
        }
        st.bar_chart(prob_dict)

        st.subheader("Grad-CAM Explainability")

        target_layer = get_target_layer(model, selected_model)
        cam, _ = generate_gradcam(
            image_tensor, model, target_layer
        )

        original = np.array(image.resize((224, 224)))
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        st.image(
            overlay,
            caption="Grad-CAM Heatmap Overlay",
            width=400
        )
