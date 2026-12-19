import torch
from ultralytics import SAM
import time


DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "sam2.1_t.pt"


def load_segmentation_model():

    print(f"Processing device: {DEVICE}")
    print(f"Loading model: {MODEL_PATH}")

    start_time = time.perf_counter()

    model = SAM(MODEL_PATH)

    model.to(DEVICE)

    end_time = time.perf_counter()

    print("Model loaded successfully!")

    print(
        f"Loading time: "
        f"{end_time - start_time:.2f} seconds"
    )

    return model


if __name__ == "__main__":

    model = load_segmentation_model()

    model.info()