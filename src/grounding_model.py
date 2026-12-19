import torch
import time

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)


# --------------------------------
# 1. Configuration
# --------------------------------

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

DEVICE = (
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


# --------------------------------
# 2. Load Grounding DINO
# --------------------------------

def load_grounding_model():

    print(f"Processing device: {DEVICE}")

    print(f"Loading model: {MODEL_ID}")

    start_time = time.perf_counter()

    # Load processor

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
    )

    # Load pretrained model

    model = (
        AutoModelForZeroShotObjectDetection
        .from_pretrained(MODEL_ID)
    )

    # Move model to processing device

    model = model.to(DEVICE)

    # Enable evaluation mode

    model.eval()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nGrounding DINO loaded successfully!")

    print(
        f"Loading time: {elapsed_time:.2f} sec"
    )

    return processor, model


# --------------------------------
# 3. Model information
# --------------------------------

def print_model_info(model):

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    parameter_memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print("\nMODEL INFORMATION")

    print(
        f"Architecture: "
        f"{model.__class__.__name__}"
    )

    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        f"Parameter memory: "
        f"{parameter_memory / (1024 ** 2):.2f} MiB"
    )

    print(
        f"Device: "
        f"{next(model.parameters()).device}"
    )

    print(f"Training mode: {model.training}")


# --------------------------------
# 4. Execute
# --------------------------------

if __name__ == "__main__":

    processor, model = load_grounding_model()

    print_model_info(model)