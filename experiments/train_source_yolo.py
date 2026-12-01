# Write code to train a yolov5s detector on the background-subtracted-frame-to-frame-difference frames from kenai-train

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import os
import argparse
import csv
from typing import Any, Dict, Iterable, List, Optional
from ultralytics import YOLO


class _CSVLogger:
    """Simple CSV logger that writes dictionaries with a stable header."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.fieldnames: Optional[List[str]] = None
        self._rows: List[Dict[str, Any]] = []
        self._header_written = False

    def log(self, row: Dict[str, Any]) -> None:
        if not row:
            return

        added_new_keys = False
        if self.fieldnames is None:
            self.fieldnames = list(row.keys())
            added_new_keys = True
        else:
            new_keys = [key for key in row.keys() if key not in self.fieldnames]
            if new_keys:
                self.fieldnames.extend(new_keys)
                added_new_keys = True

        self._rows.append(dict(row))

        if self.fieldnames is None:
            return

        if not self._header_written or added_new_keys:
            with open(self.path, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()
                for existing in self._rows:
                    writer.writerow(existing)
            self._header_written = True
        else:
            with open(self.path, "a", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writerow(row)


def _to_list(loss_items: Any) -> List[float]:
    if loss_items is None:
        return []

    if isinstance(loss_items, (list, tuple)):
        return [float(x) for x in loss_items]

    if hasattr(loss_items, "detach"):
        try:
            return [float(x) for x in loss_items.detach().cpu().tolist()]
        except Exception:
            try:
                return [float(loss_items.detach().cpu().item())]
            except Exception:
                return []

    if hasattr(loss_items, "tolist"):
        try:
            return [float(x) for x in loss_items.tolist()]
        except Exception:
            pass

    try:
        return [float(loss_items)]
    except Exception:
        return []


def _loss_component_dict(loss_items: Iterable[float], loss_names: Any) -> Dict[str, float]:
    items = list(loss_items)
    names = None
    if isinstance(loss_names, (list, tuple)) and len(loss_names) == len(items):
        names = [str(name) for name in loss_names]
    elif hasattr(loss_names, "__iter__"):
        names = [str(name) for name in list(loss_names)]
        if len(names) != len(items):
            names = None

    if names is None:
        names = [f"loss_{idx}" for idx in range(len(items))]

    return {name: float(value) for name, value in zip(names, items)}


def _resolve_learning_rate(trainer: Any) -> Optional[float]:
    optimizer = getattr(trainer, "optimizer", None)
    if optimizer:
        try:
            lr = optimizer.param_groups[0]["lr"]
            return float(lr)
        except Exception:
            pass

    lr = getattr(trainer, "lr", None)
    if isinstance(lr, (list, tuple)):
        try:
            return float(lr[0])
        except Exception:
            return None
    try:
        return None if lr is None else float(lr)
    except Exception:
        return None


def _is_number_like(value: Any) -> bool:
    return isinstance(value, (int, float)) or (
        hasattr(value, "item") and callable(value.item)
    )


def _to_number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "item"):
        try:
            return float(value.item())
        except Exception:
            return None
    return None


def _extract_metrics(metrics: Any) -> Dict[str, float]:
    flattened: Dict[str, float] = {}

    def _flatten(prefix: str, obj: Any) -> None:
        if obj is None:
            return

        if isinstance(obj, dict):
            iterable = obj.items()
        elif hasattr(obj, "items"):
            try:
                iterable = obj.items()
            except Exception:
                iterable = []
        elif hasattr(obj, "__dict__"):
            iterable = obj.__dict__.items()
        else:
            number = _to_number(obj)
            if number is not None and prefix:
                flattened[prefix] = number
            return

        for key, value in iterable:
            name = f"{prefix}_{key}" if prefix else str(key)
            if isinstance(value, (dict, list, tuple)) or hasattr(value, "__dict__"):
                if _is_number_like(value):
                    number = _to_number(value)
                    if number is not None:
                        flattened[name] = number
                else:
                    _flatten(name, value)
            else:
                number = _to_number(value)
                if number is not None:
                    flattened[name] = number

    _flatten("", metrics)
    return flattened

def train_yolov5(
    data_yaml_path,
    epochs=100,
    batch_size=16,
    weights='yolov5s.pt',
    image_size=640,
    project='yolo_train',
    name='baseline_denoise',
    seed=0
):
    """
    Train a YOLO detector using ultralytics with checkpointing and loss logging
    Args:
        data_yaml_path: Path to data.yaml file
        epochs: Number of training epochs
        batch_size: Batch size
        weights: Path to pretrained weights or model type (e.g., 'yolov8n.pt')
        image_size: Input image size
        project: Project name for logging
        name: Experiment name
    """
    save_dir = os.path.join(project, name)
    os.makedirs(save_dir, exist_ok=True)

    batch_logger = _CSVLogger(os.path.join(save_dir, "loss_per_batch.csv"))
    epoch_logger = _CSVLogger(os.path.join(save_dir, "loss_per_epoch.csv"))

    # Load a model
    model = YOLO(weights)  # load pretrained model

    def log_batch(trainer, split: str) -> None:
        """Log the loss items for a training or validation batch."""
        loss_items = _to_list(getattr(trainer, "loss_items", None))
        if not loss_items:
            return

        loss_names = getattr(trainer, "loss_names", None)
        component_losses = _loss_component_dict(loss_items, loss_names)

        row = {
            "split": split,
            "epoch": getattr(trainer, "epoch", None),
            "batch": getattr(trainer, "batch_i", None),
            "total_loss": sum(component_losses.values()),
            "learning_rate": _resolve_learning_rate(trainer),
        }
        row.update(component_losses)
        batch_logger.log(row)

    def on_train_batch_end(trainer) -> None:
        log_batch(trainer, split="train")

    def on_val_batch_end(trainer) -> None:
        validator = getattr(trainer, "validator", trainer)
        loss_items = _to_list(getattr(validator, "loss_items", None))
        if not loss_items:
            return

        loss_names = getattr(validator, "loss_names", None)
        component_losses = _loss_component_dict(loss_items, loss_names)
        row = {
            "split": "val",
            "epoch": getattr(trainer, "epoch", None),
            "batch": getattr(validator, "batch_i", None),
            "total_loss": sum(component_losses.values()),
            "learning_rate": _resolve_learning_rate(trainer),
        }
        row.update(component_losses)
        batch_logger.log(row)

    def on_fit_epoch_end(trainer) -> None:
        epoch = getattr(trainer, "epoch", None)
        train_metrics = _extract_metrics(getattr(trainer, "metrics", {}))
        if train_metrics:
            epoch_logger.log({"split": "train", "epoch": epoch, **train_metrics})

        validator = getattr(trainer, "validator", None)
        if validator is not None:
            val_metrics = _extract_metrics(getattr(validator, "metrics", {}))
            if val_metrics:
                epoch_logger.log({"split": "val", "epoch": epoch, **val_metrics})

    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_val_batch_end", on_val_batch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    # Train the model
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        project=project,
        name=name,
        device=0,  # GPU. Use 'cpu' for CPU training
        save=True,
        save_period=1,
        exist_ok=True, # Overwrite existing experiment
        save_dir=save_dir,
        plots=True, # save metrics plots
        save_json=True, # save metrics json
        verbose=False, # print training progress
        cos_lr=False, # disable cosine learning rate decay
        lr0=0.0025,
        lrf=0.01,
        seed=seed
    )    
    print(f'Results and model checkpoints saved to {save_dir}')
    return model, results




if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, help='path to data.yaml', default=f'{paths.CFC22_ROOT}/yolo_dataset/data.yaml')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--weights', type=str, default='yolov5s.pt') # pretrained imagenet weights
    parser.add_argument('--img-size', type=int, default=896)
    parser.add_argument('--project', type=str, default='yolo_train')
    parser.add_argument('--name', type=str, default='baseline_denoise')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    
    model, results = train_yolov5(
        args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weights=args.weights,
        image_size=args.img_size,
        project=args.project,
        name=args.name,
        seed=args.seed
    )
