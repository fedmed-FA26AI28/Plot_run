"""Data loading and preprocessing utilities for MedMNIST datasets (BloodMNIST, PathMNIST, OrganAMNIST)."""

import contextlib
import os
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as transforms
from medmnist import INFO
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from filelock import FileLock
except ImportError:
    FileLock = None

from utils.image_size import SUPPORTED_DATASETS, SUPPORTED_IMAGE_SIZES, parse_image_size


def _repeat_grayscale_to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel tensor across 3 RGB channels (picklable for Windows multiprocessing)."""
    return x.repeat(3, 1, 1)


def _resolve_medmnist_root(root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve and ensure the MedMNIST root storage directory exists."""
    if root is not None:
        root_dir = Path(root)
    else:
        from medmnist.info import DEFAULT_ROOT

        root_dir = Path(DEFAULT_ROOT) if DEFAULT_ROOT else Path.home() / ".medmnist"
    root_dir.mkdir(parents=True, exist_ok=True)
    return root_dir


def ensure_medmnist_mmap_cache(
    dataset_name: str = "bloodmnist",
    img_size: Union[int, str] = 28,
    splits: Iterable[str] = ("train", "test"),
    download: bool = True,
    root: Optional[Union[str, Path]] = None,
) -> Path:
    """Extract requested MedMNIST splits from .npz into uncompressed .npy files for true OS mmap."""
    data_flag = str(dataset_name).lower().strip()
    if data_flag not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Supported datasets: {SUPPORTED_DATASETS}."
        )
    if data_flag not in INFO:
        raise ValueError(f"Dataset {data_flag} not found in MedMNIST INFO.")

    resolved_size = parse_image_size(img_size)
    size_flag = "" if resolved_size == 28 else f"_{resolved_size}"
    info = INFO[data_flag]

    req_splits = tuple(dict.fromkeys(str(s).lower().strip() for s in splits))
    for sp in req_splits:
        if sp not in ("train", "val", "test"):
            raise ValueError(f"Unsupported MedMNIST split '{sp}'. Expected train, val, or test.")

    root_dir = _resolve_medmnist_root(root)
    npz_path = root_dir / f"{data_flag}{size_flag}.npz"
    cache_dir = root_dir / "_mmap_cache" / f"{data_flag}{size_flag}"

    def _missing_targets() -> list[Tuple[str, str, Path]]:
        missing = []
        for sp in req_splits:
            for kind in ("images", "labels"):
                target = cache_dir / f"{sp}_{kind}.npy"
                if not target.exists() or target.stat().st_size <= 0:
                    missing.append((sp, kind, target))
        return missing

    if not _missing_targets():
        return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_ctx = FileLock(str(cache_dir / ".extract.lock")) if FileLock is not None else contextlib.nullcontext()
    with lock_ctx:
        missing = _missing_targets()
        if not missing:
            return cache_dir

        expected_md5 = info.get(f"MD5{size_flag}")

        def _npz_is_valid() -> bool:
            if not npz_path.is_file() or npz_path.stat().st_size <= 0:
                return False
            if not zipfile.is_zipfile(npz_path):
                return False
            if download and expected_md5:
                from torchvision.datasets.utils import check_integrity

                return check_integrity(str(npz_path), expected_md5)
            return True

        if not _npz_is_valid():
            if not download:
                if npz_path.exists():
                    raise RuntimeError(
                        f"Corrupted or incomplete MedMNIST archive: {npz_path}. Delete it and rerun with download=True."
                    )
                raise RuntimeError(f"Dataset not found: {npz_path}. Set download=True to download it.")

            if npz_path.exists():
                print(
                    f"[MedMNIST] Existing archive {npz_path} is incomplete or corrupted; "
                    "removing and re-downloading..."
                )
                with contextlib.suppress(OSError):
                    npz_path.unlink()

            from torchvision.datasets.utils import download_url

            tmp_npz_path = root_dir / f"{npz_path.name}.{os.getpid()}.tmp"
            with contextlib.suppress(OSError):
                if tmp_npz_path.exists():
                    tmp_npz_path.unlink()
            try:
                download_url(
                    url=info[f"url{size_flag}"],
                    root=str(root_dir),
                    filename=tmp_npz_path.name,
                    md5=expected_md5,
                )
                os.replace(tmp_npz_path, npz_path)
            except BaseException:
                with contextlib.suppress(OSError):
                    if tmp_npz_path.exists():
                        tmp_npz_path.unlink()
                raise

        missing = _missing_targets()
        if missing:
            try:
                with zipfile.ZipFile(npz_path, "r") as zf:
                    archive_names = set(zf.namelist())
                    for sp, kind, target_path in missing:
                        member_name = f"{sp}_{kind}.npy"
                        if member_name not in archive_names:
                            alt_name = f"{sp}_{kind}"
                            if alt_name in archive_names:
                                member_name = alt_name
                            else:
                                raise KeyError(f"'{member_name}' not found inside {npz_path}")
                        tmp_path = cache_dir / f"{sp}_{kind}.npy.{os.getpid()}.tmp"
                        try:
                            with zf.open(member_name, "r") as src, open(tmp_path, "wb") as dst:
                                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                                dst.flush()
                            os.replace(tmp_path, target_path)
                        except BaseException:
                            if tmp_path.exists():
                                with contextlib.suppress(OSError):
                                    tmp_path.unlink()
                            raise
            except zipfile.BadZipFile as exc:
                raise RuntimeError(
                    f"Corrupted MedMNIST archive: {npz_path}. Delete it and rerun with download=True."
                ) from exc

    return cache_dir


class MmapMedMNISTDataset(Dataset):
    """Memory-mapped MedMNIST dataset backed by uncompressed .npy files."""

    def __init__(
        self,
        flag: str,
        split: str,
        cache_dir: Union[str, Path],
        size: int,
        info: dict,
        transform=None,
        target_transform=None,
        as_rgb: bool = False,
        mmap_mode: str = "r",
        root: Optional[Union[str, Path]] = None,
    ):
        self.flag = str(flag)
        self.split = str(split)
        self.size = int(size)
        self.size_flag = "" if self.size == 28 else f"_{self.size}"
        self.info = info
        self.root = str(root) if root is not None else None
        self.transform = transform
        self.target_transform = target_transform
        self.as_rgb = bool(as_rgb)

        cache_path = Path(cache_dir)
        self.imgs = np.load(cache_path / f"{self.split}_images.npy", mmap_mode=mmap_mode)
        self.labels = np.load(cache_path / f"{self.split}_labels.npy", mmap_mode=mmap_mode)

    def __len__(self) -> int:
        return int(self.imgs.shape[0])

    def __getitem__(self, index):
        img, target = self.imgs[index], self.labels[index].astype(int)
        img = Image.fromarray(img)

        if self.as_rgb:
            img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def get_medmnist_datasets(
    dataset_name: str = "bloodmnist",
    download: bool = True,
    augment: bool = True,
    random_crop: bool = True,
    random_flip: bool = True,
    crop_padding: Optional[int] = None,
    mmap_mode: Optional[str] = "r",
    load_val: bool = True,
    load_train: bool = True,
    img_size: Union[int, str] = 28,
    root: Optional[Union[str, Path]] = None,
):
    """Load and return MedMNIST dataset splits.

    Args:
        dataset_name (str): Name of the dataset ('bloodmnist', 'pathmnist', 'organamnist').
        download (bool): Automatically download data if not present locally.
        augment (bool): Master toggle for training set data augmentation (default: True).
        random_crop (bool): Apply RandomCrop with reflection padding to train set (default: True).
        random_flip (bool): Apply RandomHorizontalFlip to train set (default: True).
        crop_padding (int, optional): Padding size for RandomCrop (defaults to max(2, img_size // 14)).
        mmap_mode (str | None): Memory map mode ('r' for shared OS page cache, None for in-memory copy).
        load_val (bool): Whether to instantiate validation split (set False to conserve memory in clients).
        load_train (bool): Whether to instantiate training split (set False for evaluation-only callers like server).
        img_size (int | str): Image resolution (28, 64, 128, or 224).
        root (str | Path, optional): Optional root directory for MedMNIST dataset files.

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, num_classes)
    """
    data_flag = str(dataset_name).lower().strip()
    if data_flag not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Supported datasets: {SUPPORTED_DATASETS}."
        )
    if data_flag not in INFO:
        raise ValueError(f"Dataset {data_flag} not found in MedMNIST INFO.")

    resolved_size = parse_image_size(img_size)
    resolved_padding = (
        int(crop_padding) if crop_padding is not None else max(2, resolved_size // 14)
    )

    info = INFO[data_flag]
    num_classes = len(info['label'])
    n_channels = info.get('n_channels', 3)
    
    # Deferred import to prevent circular import with module namespace
    import medmnist as _medmnist
    DataClass = getattr(_medmnist, info['python_class'])

    # 1. Validation & Test transform: strictly deterministic (no augmentation)
    val_test_list = [transforms.ToTensor()]
    if n_channels == 1:
        val_test_list.append(transforms.Lambda(_repeat_grayscale_to_rgb))
    val_test_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    val_test_transform = transforms.Compose(val_test_list)

    # 2. Training transform: data augmentation (crop + flip) when enabled
    train_transform = None
    if load_train:
        train_list = []
        if augment:
            if random_crop:
                train_list.append(transforms.RandomCrop(resolved_size, padding=resolved_padding, padding_mode='reflect'))
            if random_flip:
                train_list.append(transforms.RandomHorizontalFlip(p=0.5))

        train_list.append(transforms.ToTensor())
        if n_channels == 1:
            train_list.append(transforms.Lambda(_repeat_grayscale_to_rgb))
        train_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
        train_transform = transforms.Compose(train_list)

    if mmap_mode is not None:
        needed_splits = tuple(
            s for s, flag in (("train", load_train), ("val", load_val), ("test", True)) if flag
        )
        try:
            cache_dir = ensure_medmnist_mmap_cache(
                dataset_name=data_flag,
                img_size=resolved_size,
                splits=needed_splits,
                download=download,
                root=root,
            )
            resolved_root = _resolve_medmnist_root(root)
            train_dataset = (
                MmapMedMNISTDataset(
                    flag=data_flag,
                    split="train",
                    cache_dir=cache_dir,
                    size=resolved_size,
                    info=info,
                    transform=train_transform,
                    mmap_mode=mmap_mode,
                    root=resolved_root,
                )
                if load_train
                else None
            )
            val_dataset = (
                MmapMedMNISTDataset(
                    flag=data_flag,
                    split="val",
                    cache_dir=cache_dir,
                    size=resolved_size,
                    info=info,
                    transform=val_test_transform,
                    mmap_mode=mmap_mode,
                    root=resolved_root,
                )
                if load_val
                else None
            )
            test_dataset = MmapMedMNISTDataset(
                flag=data_flag,
                split="test",
                cache_dir=cache_dir,
                size=resolved_size,
                info=info,
                transform=val_test_transform,
                mmap_mode=mmap_mode,
                root=resolved_root,
            )
            return train_dataset, val_dataset, test_dataset, num_classes
        except OSError as exc:
            print(f"[MedMNIST] Warning: Could not use mmap cache ({exc}); falling back to standard npz loading.")

    dc_kwargs = {"download": download, "size": resolved_size, "mmap_mode": mmap_mode}
    if root is not None:
        dc_kwargs["root"] = str(root)

    train_dataset = DataClass(split='train', transform=train_transform, **dc_kwargs) if load_train else None
    val_dataset = DataClass(split='val', transform=val_test_transform, **dc_kwargs) if load_val else None
    test_dataset = DataClass(split='test', transform=val_test_transform, **dc_kwargs)

    return train_dataset, val_dataset, test_dataset, num_classes


def get_medmnist_dataloaders(
    dataset_name: str = "bloodmnist",
    batch_size: int = 32,
    download: bool = True,
    num_workers: int = None,
    augment: bool = True,
    random_crop: bool = True,
    random_flip: bool = True,
    crop_padding: Optional[int] = None,
    img_size: Union[int, str] = 28,
):
    """Return PyTorch DataLoaders for centralized baseline training."""
    if num_workers is None:
        import sys
        num_workers = 0 if sys.platform == "win32" else 2
    train_dataset, val_dataset, test_dataset, num_classes = get_medmnist_datasets(
        dataset_name=dataset_name,
        download=download,
        augment=augment,
        random_crop=random_crop,
        random_flip=random_flip,
        crop_padding=crop_padding,
        img_size=img_size,
    )
    resolved_bs = int(batch_size)
    drop_last_train = len(train_dataset) > resolved_bs and (len(train_dataset) % resolved_bs == 1)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=resolved_bs,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=num_workers,
    )
    val_loader = DataLoader(dataset=val_dataset, batch_size=resolved_bs, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(dataset=test_dataset, batch_size=resolved_bs, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, num_classes


# Backward-compatible aliases for legacy scripts
get_bloodmnist_datasets = lambda download=True, **kwargs: get_medmnist_datasets("bloodmnist", download=download, **kwargs)
get_bloodmnist_dataloaders = lambda batch_size=32, download=True, num_workers=None, **kwargs: get_medmnist_dataloaders("bloodmnist", batch_size=batch_size, download=download, num_workers=num_workers, **kwargs)
