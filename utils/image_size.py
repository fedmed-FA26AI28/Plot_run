"""Pure-Python MedMNIST dataset and image resolution parsing helpers."""

from typing import Union

SUPPORTED_DATASETS = ("pathmnist", "bloodmnist", "organamnist")
SUPPORTED_IMAGE_SIZES = (28, 64, 128, 224)


def parse_image_size(img_size: Union[int, str, None]) -> int:
    """Parse and validate a MedMNIST image resolution (28, 64, 128, or 224)."""
    if img_size is None:
        return 28
    if isinstance(img_size, bool):
        raise ValueError(f"Unsupported image size '{img_size}'. Expected one of {SUPPORTED_IMAGE_SIZES}.")
    if isinstance(img_size, int):
        val = img_size
    else:
        raw = str(img_size).strip().lower()
        if not raw:
            return 28
        for sep in ("×", "x"):
            if sep in raw:
                parts = [p.strip() for p in raw.split(sep) if p.strip()]
                if len(parts) == 2 and parts[0] == parts[1] and parts[0].isdigit():
                    raw = parts[0]
                    break
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported image size '{img_size}'. Expected one of {SUPPORTED_IMAGE_SIZES}."
            ) from exc

    if val not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(
            f"Unsupported image size {val}. Supported MedMNIST sizes: {SUPPORTED_IMAGE_SIZES}."
        )
    return val
