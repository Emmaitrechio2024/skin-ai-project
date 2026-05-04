from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
import torch
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms, models
import torch.nn.functional as F

app = FastAPI()

# 🔥 Load model
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 4)
model.load_state_dict(torch.load('models/skin_model.pth', map_location="cpu"))
model.eval()

# 🔥 Transforms (MATCH TRAINING)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 🔥 Class labels (ORDER MUST MATCH TRAINING)
classes = ["clear", "mild", "moderate", "severe"]

# 🔥 Prediction function
def predict_image(image):
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)

        probs = F.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

        predicted_class = classes[pred.item()]

    return predicted_class, confidence.item()


# 🔥 API endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    prediction, confidence = predict_image(image)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 3)
    }


# 🔥 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)