import torch
import timm
import cv2
import os
import numpy as np
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ===== PATHS =====
MODEL_PATH = "best_model.pth"
TEST_FOLDER = "F:/Alzheimer_Test/test_images"
OUTPUT_FOLDER = "F:/Alzheimer_Test/output_heatmaps"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

classes = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"]

# ===== MODEL =====
model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=4)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# ===== TRANSFORM =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ===== VIT FIX =====
def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

target_layer = model.blocks[-1].norm1

cam = GradCAM(
    model=model,
    target_layers=[target_layer],
    reshape_transform=reshape_transform
)

print("\n===== PROCESSING =====\n")

for img_name in os.listdir(TEST_FOLDER):
    img_path = os.path.join(TEST_FOLDER, img_name)

    try:
        image = Image.open(img_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)

        # ===== PREDICTION =====
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence = torch.max(probs).item() * 100

        _, predicted = torch.max(outputs, 1)
        pred_class = classes[predicted.item()]

        if pred_class == "Non Demented":
            result = "No Alzheimer"
        else:
            result = f"Alzheimer ({pred_class})"

        print(f"{img_name} → {result} ({confidence:.2f}%)")

        # ===== CAM =====
        targets = [ClassifierOutputTarget(predicted.item())]
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
            eigen_smooth=True
        )[0]

        # ===== NORMALIZE =====
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() + 1e-8)

        # ===== 🔥 BRAIN MASK (STRICT) =====
        img_np = np.array(image.resize((224, 224)))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # threshold to isolate brain
        _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)

        # smooth mask edges
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        mask = mask / 255.0

        # apply mask (STRICT restriction)
        grayscale_cam = grayscale_cam * mask

        # ===== 🔥 SHARPEN HEATMAP =====
        grayscale_cam = np.power(grayscale_cam, 1.5)

        rgb_img = img_np / 255.0
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        # ===== SAVE IMAGE =====
        save_path = os.path.join(OUTPUT_FOLDER, f"cam_{img_name}")
        cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

        # ===== 🔥 SMART ANALYSIS =====
        active_pixels = np.sum(grayscale_cam > 0.5)
        total_pixels = grayscale_cam.size
        activation_ratio = active_pixels / total_pixels

        # ===== 🔥 POINT-WISE EXPLANATION =====
        explanation = []

        explanation.append(f"Prediction: {result}")
        explanation.append(f"Confidence: {confidence:.2f}%\n")

        explanation.append("Observations from Heatmap:")

        if activation_ratio < 0.15:
            explanation.append("- Low activation intensity observed.")
            explanation.append("- No strong abnormal focus regions detected.")
            explanation.append("- Brain structure appears normal.")
        elif activation_ratio < 0.35:
            explanation.append("- Moderate localized activations present.")
            explanation.append("- Possible early structural variations.")
        else:
            explanation.append("- High and widespread activation detected.")
            explanation.append("- Indicates strong structural irregularities.")
            explanation.append("- Suggestive of neurodegenerative patterns.")

        explanation.append("\nInterpretation:")
        if pred_class == "Non Demented":
            explanation.append("- Model predicts normal condition.")
            explanation.append("- Activations likely represent general anatomical attention.")
        else:
            explanation.append("- Model detects Alzheimer-related changes.")
            explanation.append(f"- Stage identified: {pred_class}")

        explanation.append("\nNote:")
        explanation.append("- Heatmap shows model attention, not exact disease boundary.")

        # ===== SAVE TEXT =====
        text_path = os.path.join(OUTPUT_FOLDER, f"{img_name}.txt")

        with open(text_path, "w") as f:
            for line in explanation:
                f.write(line + "\n")

    except Exception as e:
        print(f"{img_name} → Error: {e}")

print("\n✅ DONE — CLEAN HEATMAP + SMART REPORT READY")