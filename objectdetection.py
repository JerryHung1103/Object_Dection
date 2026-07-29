from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image
import torch
import cv2

MODEL_ID = "facebook/detr-resnet-50"
SCORE_THRESHOLD = 0.7
CAMERA_INDEX = 0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

processor = DetrImageProcessor.from_pretrained(MODEL_ID)
model = DetrForObjectDetection.from_pretrained(MODEL_ID)
model.to(device)
model.eval()

yellow = (0, 255, 255)  # BGR
font = cv2.FONT_HERSHEY_SIMPLEX
stroke = 2

stream = cv2.VideoCapture(CAMERA_INDEX)
if not stream.isOpened():
    raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}")

try:
    while True:
        grabbed, frame = stream.read()
        if not grabbed:
            print("Failed to grab frame from webcam.")
            break

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(img)

        inputs = processor(images=image, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=SCORE_THRESHOLD,
        )[0]

        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box = [round(i, 2) for i in box.tolist()]
            label_name = model.config.id2label[label.item()]
            print(
                f"Detected {label_name} with confidence "
                f"{round(score.item(), 3)} at location {box}"
            )

            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), yellow, stroke)
            cv2.putText(
                frame,
                label_name,
                (x1, max(y1 - 10, 20)),
                font,
                1,
                yellow,
                stroke,
                cv2.LINE_AA,
            )

        cv2.imshow("Object Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()
finally:
    stream.release()
    cv2.destroyAllWindows()
