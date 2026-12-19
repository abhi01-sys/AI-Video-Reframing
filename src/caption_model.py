import torch
import time

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)


# --------------------------------
# 1. Configuration
# --------------------------------

MODEL_ID = "Salesforce/blip-image-captioning-base"

DEVICE = (
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


# --------------------------------
# 2. Load captioning model
# --------------------------------

def load_caption_model():

    print(f"Processing device: {DEVICE}")
    print(f"Loading model: {MODEL_ID}")

    start_time = time.perf_counter()

    processor = BlipProcessor.from_pretrained(
        MODEL_ID
    )

    model = (
        BlipForConditionalGeneration
        .from_pretrained(MODEL_ID)
    )

    model = model.to(DEVICE)

    model.eval()

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\nBLIP loaded successfully!")
    print(f"Loading time: {elapsed:.2f} sec")

    return processor, model


# --------------------------------
# 3. Model information
# --------------------------------

def print_model_info(model):

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print("\nBLIP MODEL INFORMATION")

    print(
        f"Architecture: "
        f"{model.__class__.__name__}"
    )

    print(f"Parameters: {parameters:,}")

    print(
        f"Parameter memory: "
        f"{memory / (1024 ** 2):.2f} MiB"
    )

    print(
        f"Device: "
        f"{next(model.parameters()).device}"
    )

    print(f"Training mode: {model.training}")


# --------------------------------
# 4. Main execution
# --------------------------------

if __name__ == "__main__":

    processor, model = load_caption_model()

    print_model_info(model)