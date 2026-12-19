import torch
import time

from transformers import (
    CLIPModel,
    CLIPProcessor
)


# --------------------------------
# 1. Configuration
# --------------------------------

MODEL_ID = "openai/clip-vit-base-patch32"

DEVICE = (
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


# --------------------------------
# 2. Load CLIP model
# --------------------------------

def load_clip_model():

    print(f"Processing device: {DEVICE}")

    print(f"Loading model: {MODEL_ID}")

    start_time = time.perf_counter()

    processor = CLIPProcessor.from_pretrained(
        MODEL_ID
    )

    model = CLIPModel.from_pretrained(
        MODEL_ID
    )

    model = model.to(DEVICE)

    model.eval()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nCLIP loaded successfully!")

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

    parameter_memory = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    config = model.config

    print("\nCLIP MODEL INFORMATION")

    print(
        f"Architecture: "
        f"{model.__class__.__name__}"
    )

    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Parameter memory: "
        f"{parameter_memory / (1024 ** 2):.2f} MiB"
    )

    print(
        f"Embedding dimension: "
        f"{config.projection_dim}"
    )

    print(
        f"Image size: "
        f"{config.vision_config.image_size}"
    )

    print(
        f"Patch size: "
        f"{config.vision_config.patch_size}"
    )

    print(
        f"Device: "
        f"{next(model.parameters()).device}"
    )

    print(
        f"Training mode: {model.training}"
    )


# --------------------------------
# 4. Main execution
# --------------------------------

if __name__ == "__main__":

    processor, model = load_clip_model()

    print_model_info(model)