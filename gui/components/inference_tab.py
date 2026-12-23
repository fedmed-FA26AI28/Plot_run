"""Dashboard workspace for post-training model inference and full validation-set evaluation."""

from __future__ import annotations

import math
import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

from gui import theme as T
from gui.config_manager import DATASETS, IMAGE_SIZES, PROJECT_ROOT, format_image_size, parse_image_size
from inference.engine import (
    DEFAULT_ROUTING_MODE,
    CheckpointInfo,
    DatasetEvaluationResult,
    ModelInferenceEngine,
    SinglePredictionResult,
    discover_checkpoints,
    export_evaluation_csv,
    export_evaluation_json,
    inspect_checkpoint,
)

ROUTING_MODE_TO_LABEL: Dict[str, str] = {
    "min_entropy": "Min Entropy",
}


class InferenceTab(ctk.CTkFrame):
    """Model Inference & Validation Evaluation tab (Single-Image Prediction + Full Val Set)."""

    def __init__(
        self,
        master,
        on_state_change: Optional[Callable[[], None]] = None,
        **kwargs,
    ):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.on_state_change = on_state_change
        self.engine = ModelInferenceEngine()

        self._checkpoints: List[CheckpointInfo] = []
        self._checkpoint_label_to_path: Dict[str, str] = {}
        self._custom_checkpoint_path: Optional[str] = None
        self._loaded_info: Optional[Dict[str, Any]] = None

        self._active_mode: str = "single"  # "single" or "eval"
        self._chart_mode: str = "counts"   # "counts", "normalized", or "bars"

        self._current_image_source: Any = None
        self._current_image_desc: str = ""
        self._current_ground_truth: Optional[int] = None
        self._current_sample_index: Optional[int] = None
        self._preview_ctk_image: Optional[ctk.CTkImage] = None

        self._last_single_result: Optional[SinglePredictionResult] = None
        self._last_eval_result: Optional[DatasetEvaluationResult] = None

        self._busy_lock = threading.Lock()
        self._is_loading_model: bool = False
        self._is_predicting: bool = False
        self._is_evaluating: bool = False
        self._cancel_event: Optional[threading.Event] = None
        self._inspect_seq: int = 0
        self._inspect_after_id: Optional[str] = None

        self._checkpoints_loaded: bool = False
        self._last_refresh_ts: float = 0.0
        self._refresh_seq: int = 0
        self._refresh_in_flight: bool = False

        self._resize_after_id: Optional[str] = None
        self._syncing_host: bool = False
        self._chart_initialized: bool = False
        self._last_chart_px: Tuple[int, int] = (0, 0)
        self.fig: Optional[Any] = None
        self.canvas: Optional[Any] = None
        self._expanded_chart_dialog: Optional[Any] = None

        self._summary_value_labels: Dict[str, ctk.CTkLabel] = {}
        self._prob_row_widgets: List[ctk.CTkFrame] = []
        self._table_row_widgets: List[ctk.CTkFrame] = []
        self._multibn_visible: bool = False

        self._build_ui()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        self._build_model_loader_card()
        self._build_mode_switcher_row()

        self.content_host = ctk.CTkFrame(self, fg_color="transparent")
        self.content_host.grid(row=2, column=0, sticky="nsew")
        self.content_host.grid_columnconfigure(0, weight=1)
        self.content_host.grid_rowconfigure(0, weight=1)

        self._build_single_image_panel()
        self._build_validation_eval_panel()

        self._apply_mode_visibility()

    def _build_model_loader_card(self):
        card = ctk.CTkFrame(
            self,
            fg_color=T.PANEL,
            corner_radius=12,
            border_width=1,
            border_color=T.BORDER,
        )
        card.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        # Row 1: Checkpoint picker + Refresh + Browse + Loaded Status Badge
        # Pack right-anchored action/status widgets BEFORE the expanding combo box.
        row1 = ctk.CTkFrame(card, fg_color="transparent")
        row1.pack(fill="x", padx=12, pady=(10, 4))

        ctk.CTkLabel(
            row1,
            text="Checkpoint:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
            width=72,
            anchor="w",
        ).pack(side="left", padx=(0, 6))

        self.lbl_model_status = ctk.CTkLabel(
            row1,
            text="Not Loaded",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
            fg_color=T.SURFACE,
            corner_radius=6,
            padx=10,
            pady=4,
        )
        self.lbl_model_status.pack(side="right")

        self.btn_browse_ckpt = ctk.CTkButton(
            row1,
            text="Browse .pth/.pt",
            width=104,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            command=self._browse_checkpoint,
        )
        self.btn_browse_ckpt.pack(side="right", padx=(0, 8))

        self.btn_refresh_ckpts = ctk.CTkButton(
            row1,
            text="Refresh",
            width=68,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            command=lambda: self.refresh_checkpoints(select_latest=False, force=True),
        )
        self.btn_refresh_ckpts.pack(side="right", padx=(0, 6))

        self.cmb_checkpoint = ctk.CTkComboBox(
            row1,
            values=["Open tab to scan checkpoints..."],
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
            command=self._on_checkpoint_selected,
        )
        self.cmb_checkpoint.pack(side="left", fill="x", expand=True, padx=(0, 6))

        # Row 2: Dataset + Size + Model Arch + Device + Load Model button
        # Pack btn_load_model FIRST on the right so narrow windows never clip it.
        row2 = ctk.CTkFrame(card, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=(4, 4))

        self.btn_load_model = ctk.CTkButton(
            row2,
            text="Load Model",
            width=108,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.PRIMARY,
            hover_color=T.PRIMARY_HOVER,
            text_color=T.ON_ACCENT,
            command=self._load_selected_model_async,
        )
        self.btn_load_model.pack(side="right", padx=(8, 0))

        ctk.CTkLabel(
            row2,
            text="Dataset:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
            width=54,
            anchor="w",
        ).pack(side="left", padx=(0, 4))

        self.cmb_dataset = ctk.CTkComboBox(
            row2,
            values=list(DATASETS),
            width=122,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
            command=lambda _v: self._notify_state_change(),
        )
        self.cmb_dataset.set("bloodmnist")
        self.cmb_dataset.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            row2,
            text="Size:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(0, 4))

        self.cmb_img_size = ctk.CTkComboBox(
            row2,
            values=list(IMAGE_SIZES),
            width=84,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
            command=lambda _v: self._on_img_size_changed(_v),
        )
        self.cmb_img_size.set("28x28")
        self.cmb_img_size.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            row2,
            text="Model:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(0, 4))

        self.cmb_model_arch = ctk.CTkComboBox(
            row2,
            values=["Auto", "baseline_bn", "baseline", "mobilenet_v3_small"],
            width=144,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
        )
        self.cmb_model_arch.set("Auto")
        self.cmb_model_arch.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            row2,
            text="Device:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(0, 4))

        self.cmb_device = ctk.CTkComboBox(
            row2,
            values=["Auto", "CUDA", "CPU"],
            width=80,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
        )
        self.cmb_device.set("Auto")
        self.cmb_device.pack(side="left", padx=(0, 6))

        # Row 2b: Dedicated wrapping checkpoint metadata hint row (never competes with Load Model)
        self.lbl_ckpt_hint = ctk.CTkLabel(
            card,
            text="Select a trained checkpoint and click Load Model.",
            font=ctk.CTkFont(size=11),
            text_color=T.MUTED,
            anchor="w",
            justify="left",
            wraplength=680,
        )
        self.lbl_ckpt_hint.pack(fill="x", padx=12, pady=(0, 8))
        card.bind(
            "<Configure>",
            lambda e: self.lbl_ckpt_hint.configure(
                wraplength=max(260, int(e.width / T.get_widget_scale(card)) - 32)
            ),
        )

        # Row 3 (hidden by default): Multi-BN Routing info strip
        self.multibn_row = ctk.CTkFrame(card, fg_color=T.SURFACE, corner_radius=8)
        self.multibn_row.pack(fill="x", padx=12, pady=(0, 10))

        self.lbl_multibn_info = ctk.CTkLabel(
            self.multibn_row,
            text="Multi-BN Wrapper (K=0 branches) · Routing: Min Entropy",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.ACCENT,
            anchor="w",
        )
        self.lbl_multibn_info.pack(side="left", padx=(10, 14), pady=6)

        self.multibn_row.pack_forget()

    def _build_mode_switcher_row(self):
        strip = ctk.CTkFrame(self, fg_color="transparent")
        strip.grid(row=1, column=0, sticky="ew", pady=(0, 8))

        ctk.CTkLabel(
            strip,
            text="INFERENCE INPUT MODE:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(2, 10))

        self.seg_input_mode = ctk.CTkSegmentedButton(
            strip,
            values=["Single Image Prediction", "Validation Set Evaluation"],
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.PANEL,
            selected_color=T.PRIMARY,
            selected_hover_color=T.PRIMARY_HOVER,
            unselected_color=T.PANEL,
            unselected_hover_color=T.SURFACE,
            text_color=T.TEXT,
            command=self._on_input_mode_changed,
        )
        self.seg_input_mode.set("Single Image Prediction")
        self.seg_input_mode.pack(side="left")

    def _build_single_image_panel(self):
        self.single_frame = ctk.CTkFrame(self.content_host, fg_color="transparent")
        self.single_frame.grid_columnconfigure(0, weight=42, uniform="single_cols")
        self.single_frame.grid_columnconfigure(1, weight=58, uniform="single_cols")
        self.single_frame.grid_rowconfigure(0, weight=1)

        # Left Card: Image Selection & Preview
        left_card = ctk.CTkFrame(
            self.single_frame,
            fg_color=T.PANEL,
            corner_radius=12,
            border_width=1,
            border_color=T.BORDER,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        ctk.CTkLabel(
            left_card,
            text="INPUT IMAGE & PREVIEW",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.TEXT,
        ).pack(anchor="w", padx=14, pady=(12, 6))

        btn_bar = ctk.CTkFrame(left_card, fg_color="transparent")
        btn_bar.pack(fill="x", padx=12, pady=(0, 8))

        self.btn_choose_image = ctk.CTkButton(
            btn_bar,
            text="Choose Image...",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            command=self._choose_single_image,
        )
        self.btn_choose_image.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_random_sample = ctk.CTkButton(
            btn_bar,
            text="Random Val Sample",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            command=self._load_random_val_sample_async,
        )
        self.btn_random_sample.pack(side="left", fill="x", expand=True, padx=4)

        self.btn_run_single = ctk.CTkButton(
            btn_bar,
            text="Predict",
            width=92,
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.PRIMARY,
            hover_color=T.PRIMARY_HOVER,
            text_color=T.ON_ACCENT,
            command=self._run_single_prediction_async,
        )
        self.btn_run_single.pack(side="right", padx=(4, 0))

        preview_box = ctk.CTkFrame(
            left_card,
            fg_color=T.SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=T.BORDER,
        )
        preview_box.pack(fill="both", expand=True, padx=12, pady=(2, 8))

        self.lbl_img_preview = ctk.CTkLabel(
            preview_box,
            text="No image selected\n\nChoose a local image (.png, .jpg, .npy)\nor load a Random Val Sample",
            font=ctk.CTkFont(size=11),
            text_color=T.MUTED,
            justify="center",
        )
        self.lbl_img_preview.pack(fill="both", expand=True, padx=10, pady=10)

        meta_box = ctk.CTkFrame(left_card, fg_color=T.SURFACE, corner_radius=8)
        meta_box.pack(fill="x", padx=12, pady=(0, 12))

        self.lbl_img_meta = ctk.CTkLabel(
            meta_box,
            text="Source: —  |  Preprocessing: deterministic normalize [-1, 1]",
            font=ctk.CTkFont(size=10),
            text_color=T.MUTED,
            anchor="w",
            justify="left",
        )
        self.lbl_img_meta.pack(fill="x", padx=10, pady=(6, 2))

        self.lbl_ground_truth = ctk.CTkLabel(
            meta_box,
            text="Ground Truth: External / Unknown",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
            anchor="w",
        )
        self.lbl_ground_truth.pack(fill="x", padx=10, pady=(0, 6))

        # Right Card: Top-1 Banner & Ranked Probabilities
        right_card = ctk.CTkFrame(
            self.single_frame,
            fg_color=T.PANEL,
            corner_radius=12,
            border_width=1,
            border_color=T.BORDER,
        )
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        ctk.CTkLabel(
            right_card,
            text="PREDICTION OUTPUT & CLASS CONFIDENCE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.TEXT,
        ).pack(anchor="w", padx=14, pady=(12, 6))

        banner = ctk.CTkFrame(
            right_card,
            fg_color=T.SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=T.BORDER,
        )
        banner.pack(fill="x", padx=12, pady=(0, 8))

        banner_top = ctk.CTkFrame(banner, fg_color="transparent")
        banner_top.pack(fill="x", padx=12, pady=(10, 2))

        ctk.CTkLabel(
            banner_top,
            text="TOP-1 PREDICTED CLASS",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=T.ACCENT,
        ).pack(side="left")

        self.lbl_pred_latency = ctk.CTkLabel(
            banner_top,
            text="Latency: —",
            font=ctk.CTkFont(family=T.MONO_FONT, size=10),
            text_color=T.MUTED,
        )
        self.lbl_pred_latency.pack(side="right")

        banner_mid = ctk.CTkFrame(banner, fg_color="transparent")
        banner_mid.pack(fill="x", padx=12, pady=(2, 10))

        self.lbl_pred_class = ctk.CTkLabel(
            banner_mid,
            text="—",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=T.TEXT,
            anchor="w",
        )
        self.lbl_pred_class.pack(side="left", fill="x", expand=True)

        self.lbl_pred_conf = ctk.CTkLabel(
            banner_mid,
            text="— %",
            font=ctk.CTkFont(family=T.MONO_FONT, size=14, weight="bold"),
            text_color=T.ON_ACCENT,
            fg_color=T.PRIMARY,
            corner_radius=6,
            padx=10,
            pady=4,
        )
        self.lbl_pred_conf.pack(side="right")

        self.lbl_pred_routing = ctk.CTkLabel(
            banner,
            text="",
            font=ctk.CTkFont(family=T.MONO_FONT, size=10),
            text_color=T.ACCENT,
            anchor="w",
        )
        self.lbl_pred_routing.pack(fill="x", padx=12, pady=(0, 8))
        self.lbl_pred_routing.pack_forget()

        ctk.CTkLabel(
            right_card,
            text="ALL-CLASS PROBABILITY RANKING",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=T.MUTED,
        ).pack(anchor="w", padx=14, pady=(2, 4))

        self.prob_scroll = ctk.CTkScrollableFrame(right_card, fg_color="transparent")
        self.prob_scroll.pack(fill="both", expand=True, padx=8, pady=(0, 10))

        self._prob_placeholder = ctk.CTkLabel(
            self.prob_scroll,
            text="Run a prediction to inspect class probabilities.",
            font=ctk.CTkFont(size=11),
            text_color=T.MUTED,
        )
        self._prob_placeholder.pack(pady=24)

    def _build_validation_eval_panel(self):
        self.eval_frame = ctk.CTkFrame(self.content_host, fg_color="transparent")
        self.eval_frame.grid_columnconfigure(0, weight=1)
        self.eval_frame.grid_rowconfigure(3, weight=1)

        # 1. Action Control Strip
        ctrl_card = ctk.CTkFrame(
            self.eval_frame,
            fg_color=T.PANEL,
            corner_radius=10,
            border_width=1,
            border_color=T.BORDER,
        )
        ctrl_card.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        ctrl_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        ctrl_row.pack(fill="x", padx=12, pady=8)

        # Pack export buttons FIRST on Right so narrow windows never clip them
        self.btn_export_json = ctk.CTkButton(
            ctrl_row,
            text="JSON",
            width=56,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            state="disabled",
            command=self._export_json_dialog,
        )
        self.btn_export_json.pack(side="right", padx=(4, 0))

        self.btn_export_csv = ctk.CTkButton(
            ctrl_row,
            text="CSV",
            width=54,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            state="disabled",
            command=self._export_csv_dialog,
        )
        self.btn_export_csv.pack(side="right", padx=4)

        self.btn_save_png = ctk.CTkButton(
            ctrl_row,
            text="Save PNG",
            width=74,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            state="disabled",
            command=self._save_chart_png,
        )
        self.btn_save_png.pack(side="right", padx=(8, 4))

        ctk.CTkLabel(
            ctrl_row,
            text="Split:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(0, 6))

        self.cmb_eval_split = ctk.CTkComboBox(
            ctrl_row,
            values=["Validation Set (val)", "Test Set (test)"],
            width=155,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
            button_color=T.PRIMARY,
            button_hover_color=T.PRIMARY_HOVER,
            command=lambda _v: self._notify_state_change(),
        )
        self.cmb_eval_split.set("Validation Set (val)")
        self.cmb_eval_split.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            ctrl_row,
            text="Batch:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.MUTED,
        ).pack(side="left", padx=(0, 6))

        self.entry_batch_size = ctk.CTkEntry(
            ctrl_row,
            width=52,
            height=28,
            font=ctk.CTkFont(family=T.MONO_FONT, size=11),
            fg_color=T.SURFACE,
            border_color=T.BORDER,
            text_color=T.TEXT,
        )
        self.entry_batch_size.insert(0, "64")
        self.entry_batch_size.pack(side="left", padx=(0, 8))

        self.btn_run_eval = ctk.CTkButton(
            ctrl_row,
            text="Run Evaluation",
            width=116,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.PRIMARY,
            hover_color=T.PRIMARY_HOVER,
            text_color=T.ON_ACCENT,
            command=self._run_dataset_evaluation_async,
        )
        self.btn_run_eval.pack(side="left", padx=(0, 6))

        self.btn_cancel_eval = ctk.CTkButton(
            ctrl_row,
            text="Cancel",
            width=68,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.DANGER,
            hover_color=T.DANGER_HOVER,
            text_color=T.ON_ACCENT,
            state="disabled",
            command=self.cancel_running,
        )
        self.btn_cancel_eval.pack(side="left", padx=(0, 8))

        # 2. Progress Row
        prog_row = ctk.CTkFrame(self.eval_frame, fg_color="transparent")
        prog_row.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        self.eval_progress = ctk.CTkProgressBar(
            prog_row,
            height=10,
            progress_color=T.PRIMARY,
            fg_color=T.SURFACE,
        )
        self.eval_progress.set(0.0)
        self.eval_progress.pack(side="left", fill="x", expand=True, padx=(2, 10))

        self.lbl_eval_progress = ctk.CTkLabel(
            prog_row,
            text="Ready — Load a model and click Run Evaluation",
            font=ctk.CTkFont(size=11),
            text_color=T.MUTED,
        )
        self.lbl_eval_progress.pack(side="right", padx=(0, 2))

        # 3. Summary Metrics Strip
        summary_strip = ctk.CTkFrame(self.eval_frame, fg_color="transparent")
        summary_strip.grid(row=2, column=0, sticky="ew", pady=(0, 6))

        chip_defs = [
            ("accuracy", "OVERALL ACC"),
            ("balanced_accuracy", "BALANCED ACC"),
            ("macro_precision", "MACRO PREC"),
            ("macro_recall", "MACRO RECALL"),
            ("macro_f1", "MACRO F1"),
            ("weighted_f1", "WEIGHTED F1"),
            ("loss", "AVG LOSS"),
            ("speed", "THROUGHPUT"),
        ]
        for idx, (key, title) in enumerate(chip_defs):
            summary_strip.grid_columnconfigure(idx, weight=1, uniform="sum_chips")
            chip = ctk.CTkFrame(
                summary_strip,
                fg_color=T.PANEL,
                corner_radius=8,
                border_width=1,
                border_color=T.BORDER,
            )
            chip.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 3, 0 if idx == len(chip_defs) - 1 else 3))

            ctk.CTkLabel(
                chip,
                text=title,
                font=ctk.CTkFont(size=9, weight="bold"),
                text_color=T.MUTED,
            ).pack(anchor="w", padx=8, pady=(5, 0))

            lbl_val = ctk.CTkLabel(
                chip,
                text="—",
                font=ctk.CTkFont(family=T.MONO_FONT, size=13, weight="bold"),
                text_color=T.TEXT,
            )
            lbl_val.pack(anchor="w", padx=8, pady=(0, 5))
            self._summary_value_labels[key] = lbl_val

        # 4. Results Body: Left Chart (54%) + Right Per-Class Metrics Table (46%)
        body = ctk.CTkFrame(self.eval_frame, fg_color="transparent")
        body.grid(row=3, column=0, sticky="nsew")
        body.grid_columnconfigure(0, weight=54, uniform="eval_body")
        body.grid_columnconfigure(1, weight=46, uniform="eval_body")
        body.grid_rowconfigure(0, weight=1)

        # Left Chart Card
        chart_card = ctk.CTkFrame(
            body,
            fg_color=T.PANEL,
            corner_radius=12,
            border_width=1,
            border_color=T.BORDER,
        )
        chart_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        chart_hdr = ctk.CTkFrame(chart_card, fg_color=T.SURFACE, height=38, corner_radius=6)
        chart_hdr.pack(fill="x", padx=8, pady=(8, 4))
        chart_hdr.pack_propagate(False)

        ctk.CTkLabel(
            chart_hdr,
            text="VISUALIZATION",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.TEXT,
        ).pack(side="left", padx=(10, 6))

        self.btn_expand_chart = ctk.CTkButton(
            chart_hdr,
            text="Expand",
            width=58,
            height=26,
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=T.PANEL,
            hover_color=T.BORDER,
            text_color=T.TEXT,
            border_width=1,
            border_color=T.BORDER,
            state="disabled",
            command=self._open_expanded_chart_dialog,
        )
        self.btn_expand_chart.pack(side="right", padx=(4, 8))

        self.seg_chart_mode = ctk.CTkSegmentedButton(
            chart_hdr,
            values=["CM (Counts)", "CM (%)", "Per-Class Bars"],
            height=26,
            font=ctk.CTkFont(size=10, weight="bold"),
            fg_color=T.PANEL,
            selected_color=T.PRIMARY,
            selected_hover_color=T.PRIMARY_HOVER,
            unselected_color=T.PANEL,
            unselected_hover_color=T.BORDER,
            text_color=T.TEXT,
            command=self._on_chart_mode_changed,
        )
        self.seg_chart_mode.set("CM (Counts)")
        self.seg_chart_mode.pack(side="right", padx=(4, 2))

        self.chart_host = ctk.CTkFrame(chart_card, fg_color="transparent")
        self.chart_host.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.chart_host.pack_propagate(False)
        self.chart_host.bind("<Configure>", self._on_chart_host_configure)

        # Right Per-Class Table Card
        table_card = ctk.CTkFrame(
            body,
            fg_color=T.PANEL,
            corner_radius=12,
            border_width=1,
            border_color=T.BORDER,
        )
        table_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        tbl_hdr = ctk.CTkFrame(table_card, fg_color=T.SURFACE, height=38, corner_radius=6)
        tbl_hdr.pack(fill="x", padx=8, pady=(8, 4))
        tbl_hdr.pack_propagate(False)

        ctk.CTkLabel(
            tbl_hdr,
            text="PER-CLASS METRICS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=T.TEXT,
        ).pack(side="left", padx=10)

        self.lbl_table_count = ctk.CTkLabel(
            tbl_hdr,
            text="0 Classes",
            font=ctk.CTkFont(size=10),
            text_color=T.MUTED,
        )
        self.lbl_table_count.pack(side="right", padx=10)

        self.th_frame = ctk.CTkFrame(table_card, fg_color=T.SURFACE, height=28, corner_radius=4)
        self.th_frame.pack(fill="x", padx=8, pady=(2, 2))
        self.th_frame.pack_propagate(False)

        self._table_columns = [
            ("Class", 0, 90, "w"),
            ("Supp", 1, 42, "e"),
            ("Corr", 2, 42, "e"),
            ("Acc%", 3, 52, "e"),
            ("Prec%", 4, 52, "e"),
            ("Rec%", 5, 52, "e"),
            ("F1%", 6, 52, "e"),
            ("Spec%", 7, 52, "e"),
        ]
        for col_name, col_idx, width, anchor in self._table_columns:
            self.th_frame.grid_columnconfigure(col_idx, weight=2 if col_idx == 0 else 1, uniform="inf_tbl_cols")
            ctk.CTkLabel(
                self.th_frame,
                text=col_name,
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=T.MUTED,
                width=width,
                anchor=anchor,
            ).grid(row=0, column=col_idx, padx=4, pady=2, sticky="ew")

        self.table_scroll = ctk.CTkScrollableFrame(table_card, fg_color="transparent", border_width=0)
        self.table_scroll.pack(fill="both", expand=True, padx=6, pady=(0, 8))

        self._table_placeholder = ctk.CTkLabel(
            self.table_scroll,
            text="Run Validation Set Evaluation to view per-class accuracy, precision, recall, F1, and specificity.",
            font=ctk.CTkFont(size=11),
            text_color=T.MUTED,
            wraplength=320,
            justify="center",
        )
        self._table_placeholder.pack(pady=30, padx=12)

    # ------------------------------------------------------------------
    # Appearance Mode & Matplotlib Figure Sizing
    # ------------------------------------------------------------------

    def _set_appearance_mode(self, mode):
        super()._set_appearance_mode(mode)
        if self.fig is not None and self.canvas is not None:
            self._redraw_evaluation_chart()
        dlg = self._expanded_chart_dialog
        if dlg is not None and dlg.winfo_exists():
            try:
                dlg.configure(fg_color=T.BACKGROUND)
                self._redraw_expanded_chart_dialog()
            except Exception:
                pass

    def _compute_initial_figsize(self, default_w: float = 5.4, default_h: float = 4.0) -> Tuple[float, float]:
        host = getattr(self, "chart_host", None)
        if host is not None and host.winfo_exists():
            hw = host.winfo_width()
            hh = host.winfo_height()
            if hw > 20 and hh > 20:
                try:
                    import sys

                    ratio = (
                        max(1.0, round(float(host.tk.call("tk", "scaling")) / (96.0 / 72.0), 2))
                        if sys.platform == "win32"
                        else 1.0
                    )
                except Exception:
                    ratio = 1.0
                eff_dpi = 100.0 * ratio
                return max(2.2, hw / eff_dpi), max(1.8, hh / eff_dpi)
        return default_w, default_h

    def _ensure_chart_figure(self):
        """Lazily import Matplotlib and build the evaluation FigureCanvasTkAgg on first use."""
        if self._chart_initialized and self.fig is not None and self.canvas is not None:
            return
        self._build_chart_figure()

    def _build_chart_figure(self):
        import matplotlib

        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        if self.canvas is not None:
            try:
                self.canvas.get_tk_widget().destroy()
            except Exception:
                pass

        fig_w, fig_h = self._compute_initial_figsize()
        self.fig = Figure(figsize=(fig_w, fig_h), dpi=100, facecolor=T.resolve(T.PANEL), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_host)
        tk_widget = self.canvas.get_tk_widget()
        tk_widget.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        tk_widget.bind("<Map>", lambda _e: self.after_idle(self.sync_canvas_layout), add="+")
        self._chart_initialized = True
        self._redraw_evaluation_chart()

    def _on_chart_host_configure(self, event=None):
        if self._syncing_host or not self._chart_initialized:
            return
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
            self._resize_after_id = None
        try:
            if self.winfo_exists():
                self._resize_after_id = self.after(20, self._sync_figure_to_host)
        except Exception:
            self._resize_after_id = None

    def sync_canvas_layout(self):
        """Force Matplotlib figure to fit host bounds when entering the tab."""
        if self._active_mode == "eval":
            self._ensure_chart_figure()
        self._sync_figure_to_host()

    def _sync_figure_to_host(self):
        self._resize_after_id = None
        if self._syncing_host:
            return
        host = getattr(self, "chart_host", None)
        canvas = self.canvas
        fig = self.fig
        if host is None or canvas is None or fig is None:
            return
        try:
            if not host.winfo_exists():
                return
            hw = int(host.winfo_width())
            hh = int(host.winfo_height())
        except Exception:
            return
        if hw <= 20 or hh <= 20:
            return

        dpival = float(getattr(fig, "dpi", 100.0) or 100.0)
        cur_w = fig.get_figwidth() * dpival
        cur_h = fig.get_figheight() * dpival
        try:
            photo_w = int(canvas._tkphoto.width())
            photo_h = int(canvas._tkphoto.height())
        except Exception:
            photo_w, photo_h = int(round(cur_w)), int(round(cur_h))

        if (
            abs(cur_w - hw) <= 2
            and abs(cur_h - hh) <= 2
            and abs(photo_w - hw) <= 2
            and abs(photo_h - hh) <= 2
        ):
            return

        self._syncing_host = True
        try:
            evt = type("_ResizeEvt", (), {"width": hw, "height": hh})()
            canvas.resize(evt)
        except Exception:
            try:
                fig.set_size_inches(max(2.0, hw / dpival), max(1.6, hh / dpival), forward=False)
                canvas.draw_idle()
            except Exception:
                pass
        finally:
            self._syncing_host = False

        if self._last_eval_result is not None and (
            abs(hw - self._last_chart_px[0]) >= 20 or abs(hh - self._last_chart_px[1]) >= 20
        ):
            self._last_chart_px = (hw, hh)
            self._redraw_evaluation_chart()

    # ------------------------------------------------------------------
    # Mode Switching & Checkpoint Discovery / Loading
    # ------------------------------------------------------------------

    def on_tab_activated(self):
        """Called when the user switches to the Model Inference workspace."""
        self.refresh_checkpoints(select_latest=not self._checkpoints_loaded, force=False)
        if self._active_mode == "eval":
            self.after_idle(self.sync_canvas_layout)

    def invalidate_checkpoints_cache(self):
        """Force the next checkpoint refresh to rescan disk."""
        self._checkpoints_loaded = False
        self._last_refresh_ts = 0.0

    def _on_input_mode_changed(self, choice: str):
        self._active_mode = "eval" if "Validation" in choice else "single"
        self._apply_mode_visibility()
        self._notify_state_change()

    def _apply_mode_visibility(self):
        if self._active_mode == "single":
            self.eval_frame.grid_forget()
            self.single_frame.grid(row=0, column=0, sticky="nsew")
        else:
            self.single_frame.grid_forget()
            self.eval_frame.grid(row=0, column=0, sticky="nsew")
            self._ensure_chart_figure()
            self.after_idle(self.sync_canvas_layout)

    def _on_chart_mode_changed(self, choice: str):
        if "%" in choice:
            self._chart_mode = "normalized"
        elif "Bars" in choice:
            self._chart_mode = "bars"
        else:
            self._chart_mode = "counts"
        self._redraw_evaluation_chart()
        self._redraw_expanded_chart_dialog()

    def _apply_checkpoint_list(
        self,
        checkpoints: List[CheckpointInfo],
        prev_choice: str,
        prev_path: Optional[str],
        select_latest: bool,
    ):
        self._checkpoints = checkpoints
        self._checkpoint_label_to_path.clear()
        ckpt_by_path: Dict[str, CheckpointInfo] = {}

        labels: List[str] = []
        for ckpt in self._checkpoints:
            tag = ckpt.category.upper()
            ds_part = f" · {ckpt.dataset_hint}" if ckpt.dataset_hint else ""
            label = f"[{tag}] {ckpt.display_name} ({ckpt.size_kb:.0f} KB{ds_part})"
            self._checkpoint_label_to_path[label] = ckpt.path
            ckpt_by_path[ckpt.path] = ckpt
            labels.append(label)

        if self._custom_checkpoint_path and os.path.isfile(self._custom_checkpoint_path):
            custom_lbl = f"[BROWSED] {Path(self._custom_checkpoint_path).name} ({self._custom_checkpoint_path})"
            if custom_lbl not in self._checkpoint_label_to_path:
                self._checkpoint_label_to_path[custom_lbl] = self._custom_checkpoint_path
                labels.insert(0, custom_lbl)

        if not labels:
            labels = ["No checkpoints found in results/"]

        self.cmb_checkpoint.configure(values=labels)

        selected_label = labels[0]
        if not select_latest and prev_path:
            for lbl, path in self._checkpoint_label_to_path.items():
                if path == prev_path:
                    selected_label = lbl
                    break
        elif not select_latest and prev_choice in labels:
            selected_label = prev_choice

        self.cmb_checkpoint.set(selected_label)
        selected_path = self._checkpoint_label_to_path.get(selected_label)
        if selected_path:
            ckpt_info = ckpt_by_path.get(selected_path)
            already_loaded = bool(
                self.engine.loaded_path
                and os.path.normcase(os.path.abspath(self.engine.loaded_path))
                == os.path.normcase(os.path.abspath(selected_path))
            )
            if not already_loaded and ckpt_info is not None:
                if ckpt_info.dataset_hint and ckpt_info.dataset_hint in DATASETS:
                    self.cmb_dataset.set(ckpt_info.dataset_hint)
                if ckpt_info.img_size_hint is not None:
                    self.cmb_img_size.set(format_image_size(ckpt_info.img_size_hint))
                if ckpt_info.model_hint:
                    self.cmb_model_arch.set(ckpt_info.model_hint)
            self._schedule_checkpoint_inspect(selected_path, delay_ms=180)
        elif self._loaded_info is None:
            self.lbl_ckpt_hint.configure(
                text="No checkpoints found in results/. Use Browse .pth/.pt to select a model.",
                text_color=T.MUTED,
            )

    def refresh_checkpoints(self, select_latest: bool = False, force: bool = False):
        """Asynchronously scan results/ for trained checkpoints and update selector without blocking UI."""
        now = time.monotonic()
        if not force and self._checkpoints_loaded and (now - self._last_refresh_ts) < 10.0:
            return
        if self._refresh_in_flight and not force:
            return

        self._refresh_seq += 1
        req_seq = self._refresh_seq
        self._refresh_in_flight = True

        prev_choice = self.cmb_checkpoint.get()
        prev_path = self._checkpoint_label_to_path.get(prev_choice)

        self.btn_refresh_ckpts.configure(state="disabled", text="...")
        if self._loaded_info is None and not self._checkpoints_loaded:
            self.lbl_ckpt_hint.configure(
                text="Scanning results/ for checkpoints...",
                text_color=T.MUTED,
            )

        def _worker():
            try:
                ckpts = discover_checkpoints(PROJECT_ROOT / "results")
            except Exception as exc:
                err_msg = str(exc)

                def _on_err():
                    if req_seq != self._refresh_seq:
                        return
                    self._refresh_in_flight = False
                    self.btn_refresh_ckpts.configure(state="normal", text="Refresh")
                    if self._loaded_info is None:
                        self.lbl_ckpt_hint.configure(
                            text=f"Checkpoint scan warning: {err_msg}",
                            text_color=T.WARNING,
                        )

                self._safe_after(_on_err)
                return

            def _on_ok():
                if req_seq != self._refresh_seq:
                    return
                self._refresh_in_flight = False
                self._checkpoints_loaded = True
                self._last_refresh_ts = time.monotonic()
                self.btn_refresh_ckpts.configure(state="normal", text="Refresh")
                self._apply_checkpoint_list(ckpts, prev_choice, prev_path, select_latest)

            self._safe_after(_on_ok)

        threading.Thread(target=_worker, daemon=True).start()

    def _browse_checkpoint(self):
        path = filedialog.askopenfilename(
            title="Select Trained PyTorch Model Checkpoint",
            initialdir=str(PROJECT_ROOT / "results") if (PROJECT_ROOT / "results").is_dir() else str(PROJECT_ROOT),
            filetypes=[("PyTorch Checkpoints", "*.pth *.pt"), ("All Files", "*.*")],
        )
        if not path or not os.path.isfile(path):
            return
        resolved = str(Path(path).resolve())
        self._custom_checkpoint_path = resolved
        custom_lbl = f"[BROWSED] {Path(resolved).name} ({resolved})"
        self._checkpoint_label_to_path[custom_lbl] = resolved

        current_vals = [
            v
            for v in (self.cmb_checkpoint.cget("values") or [])
            if v not in ("No checkpoints found in results/", "Open tab to scan checkpoints...")
        ]
        if custom_lbl not in current_vals:
            current_vals.insert(0, custom_lbl)
        self.cmb_checkpoint.configure(values=current_vals)
        self.cmb_checkpoint.set(custom_lbl)
        self._schedule_checkpoint_inspect(resolved, delay_ms=50)

    def _on_checkpoint_selected(self, choice: str):
        path = self._checkpoint_label_to_path.get(choice)
        if path:
            self._schedule_checkpoint_inspect(path, delay_ms=180)

    def _schedule_checkpoint_inspect(self, ckpt_path: str, delay_ms: int = 180):
        """Debounce checkpoint inspection so rapid selection/tab switches don't spawn redundant torch.load calls."""
        if self._inspect_after_id is not None:
            try:
                self.after_cancel(self._inspect_after_id)
            except Exception:
                pass
            self._inspect_after_id = None

        def _trigger():
            self._inspect_after_id = None
            try:
                if not self.winfo_exists() or not self.winfo_ismapped():
                    return
            except Exception:
                return
            self._inspect_checkpoint_hint(ckpt_path)

        try:
            if self.winfo_exists():
                self._inspect_after_id = self.after(delay_ms, _trigger)
        except Exception:
            self._inspect_after_id = None

    def _is_multibn_loaded(self) -> bool:
        return self.engine.is_multi_bn() or bool(
            isinstance(self._loaded_info, dict) and self._loaded_info.get("is_multi_bn")
        )

    def _selected_routing_mode(self) -> str:
        return DEFAULT_ROUTING_MODE

    def _set_multibn_controls_visible(
        self,
        visible: bool,
        num_branches: int = 0,
    ):
        self._multibn_visible = bool(visible)
        if not hasattr(self, "multibn_row"):
            return
        if visible:
            self.lbl_multibn_info.configure(
                text=f"Multi-BN Wrapper (K={int(num_branches)} branches) · Routing: Min Entropy"
            )
            if not self.multibn_row.winfo_manager():
                self.multibn_row.pack(fill="x", padx=12, pady=(0, 10))
        else:
            self.multibn_row.pack_forget()

    def _apply_loaded_model_info(self, info: Dict[str, Any]):
        """Update UI badges and Multi-BN controls after a checkpoint has been loaded."""
        self._loaded_info = info
        if info.get("dataset_name") in DATASETS:
            self.cmb_dataset.set(info["dataset_name"])
        if info.get("img_size") is not None:
            self.cmb_img_size.set(format_image_size(info["img_size"]))
        if info.get("model_name"):
            self.cmb_model_arch.set(info["model_name"])
        dev_label = str(info["device"]).upper()
        if info.get("is_multi_bn"):
            k_branches = int(info.get("num_bn_clients", 0))
            mbn_part = f" · Multi-BN (K={k_branches})"
            badge = f"Loaded · {info['img_size']}×{info['img_size']} · {dev_label}"
            self._set_multibn_controls_visible(
                True,
                num_branches=k_branches,
            )
        else:
            mbn_part = ""
            badge = f"Loaded · {info['img_size']}×{info['img_size']} · {dev_label}"
            self._set_multibn_controls_visible(False)

        self.lbl_model_status.configure(text=badge, text_color=T.SUCCESS, fg_color=T.SUCCESS_SURFACE)
        self.lbl_ckpt_hint.configure(
            text=(
                f"{info['filename']} · {info['model_name']}{mbn_part} · "
                f"{info['num_classes']} cls · {info['total_params']:,} params ready for inference."
            ),
            text_color=T.MUTED,
        )
        self._notify_state_change()

    def _inspect_checkpoint_hint(self, ckpt_path: str):
        """Quickly inspect checkpoint metadata on a background thread to prefill Dataset & Arch."""
        self._inspect_seq += 1
        req_seq = self._inspect_seq

        def _worker():
            try:
                info = inspect_checkpoint(ckpt_path)
            except Exception as exc:
                msg = f"Inspect warning: {exc}"

                def _on_warn():
                    if req_seq != self._inspect_seq:
                        return
                    current_path = self._checkpoint_label_to_path.get(self.cmb_checkpoint.get())
                    if current_path != ckpt_path:
                        return
                    self.lbl_ckpt_hint.configure(text=msg, text_color=T.WARNING)

                self._safe_after(_on_warn)
                return

            def _apply():
                if req_seq != self._inspect_seq:
                    return
                current_path = self._checkpoint_label_to_path.get(self.cmb_checkpoint.get())
                if current_path != ckpt_path:
                    return
                already_loaded = bool(
                    self.engine.loaded_path
                    and os.path.normcase(os.path.abspath(self.engine.loaded_path))
                    == os.path.normcase(os.path.abspath(ckpt_path))
                )
                if not already_loaded:
                    if info.inferred_dataset and info.inferred_dataset in DATASETS:
                        self.cmb_dataset.set(info.inferred_dataset)
                    self.cmb_img_size.set(format_image_size(info.img_size))
                    self.cmb_model_arch.set(info.model_name)
                    mbn_part = f" · Multi-BN (K={info.num_bn_clients})" if info.is_multi_bn else ""
                    hint = (
                        f"Detected {info.model_name}{mbn_part} · {info.num_classes} classes · {info.img_size}×{info.img_size} "
                        f"({info.inferred_dataset or 'unknown dataset'}) · format: {info.checkpoint_format}"
                    )
                    self.lbl_ckpt_hint.configure(text=hint, text_color=T.MUTED)
                    self._notify_state_change()

            self._safe_after(_apply)

        threading.Thread(target=_worker, daemon=True).start()

    def _load_selected_model_async(self):
        if self._is_loading_model or self._is_evaluating or self._is_predicting:
            return
        choice = self.cmb_checkpoint.get()
        ckpt_path = self._checkpoint_label_to_path.get(choice)
        if not ckpt_path or not os.path.isfile(ckpt_path):
            messagebox.showwarning("Checkpoint Required", "Please select or browse a valid .pth or .pt checkpoint file.")
            return

        dataset_val = self.cmb_dataset.get().strip().lower()
        arch_val = self.cmb_model_arch.get().strip().lower()
        device_val = self.cmb_device.get().strip().lower()
        selected_img_sz = self._selected_img_size()

        self._is_loading_model = True
        self.btn_load_model.configure(state="disabled", text="Loading...")
        self.lbl_model_status.configure(text="Loading...", text_color=T.WARNING, fg_color=T.SURFACE)

        def _worker():
            try:
                inspection = inspect_checkpoint(ckpt_path)
                load_img_size = None if inspection.img_size_fixed else selected_img_sz
                info = self.engine.load_model(
                    checkpoint_path=ckpt_path,
                    model_name=arch_val,
                    dataset_name=dataset_val,
                    device=device_val,
                    img_size=load_img_size,
                )
            except Exception as exc:
                err_msg = str(exc)

                def _on_err():
                    self._is_loading_model = False
                    self.btn_load_model.configure(state="normal", text="Load Model")
                    self.lbl_model_status.configure(text="Load Failed", text_color=T.ERROR, fg_color=T.ERROR_SURFACE)
                    self.lbl_ckpt_hint.configure(text=f"Error: {err_msg}", text_color=T.ERROR)
                    messagebox.showerror("Model Load Error", err_msg)
                    self._notify_state_change()

                self._safe_after(_on_err)
                return

            def _on_ok():
                self._is_loading_model = False
                self.btn_load_model.configure(state="normal", text="Load Model")
                self._apply_loaded_model_info(info)

            self._safe_after(_on_ok)

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Mode 1: Single Image Prediction
    # ------------------------------------------------------------------

    def _choose_single_image(self):
        path = filedialog.askopenfilename(
            title="Select Input Image for Prediction",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.npy"),
                ("All Files", "*.*"),
            ],
        )
        if not path or not os.path.isfile(path):
            return

        try:
            pil_img = self.engine.load_image_file(path)
        except Exception as exc:
            messagebox.showerror("Image Load Error", f"Could not open image:\n{exc}")
            return

        self._current_image_source = path
        self._current_image_desc = Path(path).name
        self._current_ground_truth = None
        self._current_sample_index = None
        self._update_image_preview(pil_img, self._current_image_desc, ground_truth=None)

        if self.engine.is_loaded():
            self._run_single_prediction_async()

    def _selected_img_size(self) -> int:
        if hasattr(self, "cmb_img_size"):
            try:
                return parse_image_size(self.cmb_img_size.get())
            except ValueError:
                return 28
        return 28

    def _on_img_size_changed(self, _val: str):
        src = self._current_image_source
        if src is not None:
            from PIL import Image

            pil_img: Optional[Any] = None
            if isinstance(src, Image.Image):
                pil_img = src
            elif isinstance(src, (str, Path)) and os.path.isfile(str(src)):
                try:
                    pil_img = self.engine.load_image_file(src)
                except Exception:
                    pil_img = None
            if pil_img is not None:
                self._update_image_preview(
                    pil_img,
                    self._current_image_desc or "Selected Image",
                    ground_truth=self._current_ground_truth,
                )
        self._notify_state_change()

    def _load_random_val_sample_async(self):
        ds = self.cmb_dataset.get().strip().lower()
        img_sz = self._selected_img_size()
        self.btn_random_sample.configure(state="disabled", text="Fetching...")

        def _worker():
            try:
                pil_img, label_int, idx, total = self.engine.get_dataset_sample(
                    ds, split="val", index=None, img_size=img_sz
                )
            except Exception as exc:
                err = str(exc)

                def _on_err():
                    self.btn_random_sample.configure(state="normal", text="Random Val Sample")
                    messagebox.showerror("Dataset Sample Error", f"Could not load sample from '{ds}':\n{err}")

                self._safe_after(_on_err)
                return

            def _on_ok():
                self.btn_random_sample.configure(state="normal", text="Random Val Sample")
                self._current_image_source = pil_img
                self._current_image_desc = f"{ds} ({img_sz}x{img_sz}) val #{idx} / {total}"
                self._current_ground_truth = label_int
                self._current_sample_index = idx
                self._update_image_preview(pil_img, self._current_image_desc, ground_truth=label_int, dataset_name=ds)
                if self.engine.is_loaded():
                    self._run_single_prediction_async()

            self._safe_after(_on_ok)

        threading.Thread(target=_worker, daemon=True).start()

    def _update_image_preview(
        self,
        pil_img: Any,
        source_label: str,
        ground_truth: Optional[int] = None,
        dataset_name: Optional[str] = None,
    ):
        from PIL import Image

        box_size = 220
        orig_w, orig_h = pil_img.size
        disp = pil_img.convert("RGB")
        max_dim = max(orig_w, orig_h)
        if max_dim > 0:
            scale = box_size / float(max_dim)
            new_size = (
                max(1, int(round(orig_w * scale))),
                max(1, int(round(orig_h * scale))),
            )
            resample = Image.Resampling.NEAREST if max_dim <= 64 else Image.Resampling.LANCZOS
            disp = disp.resize(new_size, resample)

        default_fixed = bool(self.engine.inspection.img_size_fixed) if self.engine.inspection is not None else False
        loaded_fixed = (
            bool(self._loaded_info.get("img_size_fixed", default_fixed))
            if isinstance(self._loaded_info, dict)
            else default_fixed
        )
        if loaded_fixed and isinstance(self._loaded_info, dict) and self._loaded_info.get("img_size"):
            target_sz = self._loaded_info["img_size"]
        else:
            target_sz = self._selected_img_size()
        self._preview_ctk_image = ctk.CTkImage(light_image=disp, dark_image=disp, size=disp.size)
        self.lbl_img_preview.configure(image=self._preview_ctk_image, text="")
        self.lbl_img_meta.configure(
            text=f"Source: {source_label}  |  Raw: {orig_w}×{orig_h} ({pil_img.mode})  →  {target_sz}×{target_sz} Norm [-1, 1]"
        )

        if ground_truth is not None:
            ds = dataset_name or self.cmb_dataset.get().strip().lower()
            from inference.engine import get_class_names

            full_names, _ = get_class_names(ds)
            gt_name = full_names[ground_truth] if ground_truth < len(full_names) else f"Class {ground_truth}"
            self.lbl_ground_truth.configure(
                text=f"Ground Truth: {gt_name} (Class {ground_truth})",
                text_color=T.TEXT,
            )
        else:
            self.lbl_ground_truth.configure(
                text="Ground Truth: External Image (Unknown)",
                text_color=T.MUTED,
            )

    def _run_single_prediction_async(self):
        if self._is_predicting or self._is_evaluating or self._is_loading_model:
            return
        if not self.engine.is_loaded():
            messagebox.showwarning("Model Not Loaded", "Please load a trained model checkpoint first.")
            return
        if self._current_image_source is None:
            messagebox.showwarning("No Input Image", "Please choose an image file or click Random Val Sample first.")
            return

        image_source = self._current_image_source
        ds = self.cmb_dataset.get().strip().lower()
        img_sz = self._selected_img_size()
        gt_idx = self._current_ground_truth
        src_desc = self._current_image_desc
        is_mbn = self._is_multibn_loaded()
        routing_mode = self._selected_routing_mode() if is_mbn else None

        self._is_predicting = True
        self.btn_run_single.configure(state="disabled", text="...")

        def _worker():
            try:
                res = self.engine.predict_image(
                    image_source=image_source,
                    dataset_name=ds,
                    img_size=img_sz,
                    routing_mode=routing_mode,
                )
            except Exception as exc:
                err = str(exc)

                def _on_err():
                    self._is_predicting = False
                    self.btn_run_single.configure(state="normal", text="Predict")
                    messagebox.showerror("Prediction Error", err)

                self._safe_after(_on_err)
                return

            def _on_ok():
                self._is_predicting = False
                self.btn_run_single.configure(state="normal", text="Predict")
                self.render_single_prediction(res, ground_truth=gt_idx, source_label=src_desc)

            self._safe_after(_on_ok)

        threading.Thread(target=_worker, daemon=True).start()

    def render_single_prediction(
        self,
        result: SinglePredictionResult,
        ground_truth: Optional[int] = None,
        source_label: Optional[str] = None,
    ):
        """Render a SinglePredictionResult into the preview, banner, and ranked class bars."""
        self._last_single_result = result
        if result.preview_image is not None:
            self._update_image_preview(
                result.preview_image,
                source_label or Path(result.image_source).name,
                ground_truth=ground_truth,
                dataset_name=result.dataset_name,
            )

        self.lbl_pred_class.configure(
            text=f"{result.predicted_label}  (Class {result.predicted_index})"
        )
        self.lbl_pred_conf.configure(text=f"{result.confidence * 100.0:.2f}%")
        self.lbl_pred_latency.configure(text=f"Latency: {result.latency_ms:.2f} ms")

        ri = result.routing_info
        if isinstance(ri, dict):
            mode = str(ri.get("routing_mode", DEFAULT_ROUTING_MODE))
            mode_lbl = ROUTING_MODE_TO_LABEL.get(mode, mode)
            k_branches = int(ri.get("num_branches", 0))
            ent = float(ri.get("selected_entropy", ri.get("mean_entropy", 0.0)))
            cid = ri.get("selected_client_id", ri.get("min_entropy_client_id", "?"))
            routing_txt = f"Routing: {mode_lbl} → Client {cid} | H={ent:.4f} | K={k_branches}"
            self.lbl_pred_routing.configure(text=routing_txt)
            if not self.lbl_pred_routing.winfo_manager():
                self.lbl_pred_routing.pack(fill="x", padx=12, pady=(0, 8))
        else:
            self.lbl_pred_routing.configure(text="")
            self.lbl_pred_routing.pack_forget()

        if ground_truth is not None:
            from inference.engine import get_class_names

            full_names, _ = get_class_names(result.dataset_name)
            gt_name = full_names[ground_truth] if ground_truth < len(full_names) else f"Class {ground_truth}"
            matched = int(result.predicted_index) == int(ground_truth)
            verdict = "MATCH" if matched else "MISMATCH"
            self.lbl_ground_truth.configure(
                text=f"Ground Truth: {gt_name} (Class {ground_truth}) — {verdict}",
                text_color=T.SUCCESS if matched else T.ERROR,
            )

        # Rebuild probability ranking rows
        if hasattr(self, "_prob_placeholder") and self._prob_placeholder is not None:
            try:
                self._prob_placeholder.destroy()
            except Exception:
                pass
            self._prob_placeholder = None

        for w in self._prob_row_widgets:
            w.destroy()
        self._prob_row_widgets.clear()

        for rank_idx, item in enumerate(result.probabilities):
            prob = float(item["probability"])
            is_top = rank_idx == 0

            row = ctk.CTkFrame(
                self.prob_scroll,
                fg_color=T.SURFACE if is_top else "transparent",
                corner_radius=6,
            )
            row.pack(fill="x", padx=4, pady=2)
            row.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                row,
                text=f"#{rank_idx + 1}",
                font=ctk.CTkFont(family=T.MONO_FONT, size=10, weight="bold"),
                text_color=T.ACCENT if is_top else T.MUTED,
                width=26,
                anchor="w",
            ).grid(row=0, column=0, padx=(8, 4), pady=5, sticky="w")

            ctk.CTkLabel(
                row,
                text=f"{item['short_label']} ({item['class_id']})",
                font=ctk.CTkFont(size=11, weight="bold" if is_top else "normal"),
                text_color=T.TEXT if is_top else T.MUTED,
                anchor="w",
            ).grid(row=0, column=1, padx=4, pady=5, sticky="ew")

            bar = ctk.CTkProgressBar(
                row,
                width=140,
                height=10,
                progress_color=T.PRIMARY if is_top else T.BLUE,
                fg_color=T.BORDER,
            )
            bar.set(max(0.0, min(1.0, prob)))
            bar.grid(row=0, column=2, padx=8, pady=5)

            ctk.CTkLabel(
                row,
                text=f"{prob * 100.0:6.2f}%",
                font=ctk.CTkFont(family=T.MONO_FONT, size=11, weight="bold" if is_top else "normal"),
                text_color=T.TEXT if is_top else T.MUTED,
                width=62,
                anchor="e",
            ).grid(row=0, column=3, padx=(4, 8), pady=5, sticky="e")

            self._prob_row_widgets.append(row)

        self._notify_state_change()

    # ------------------------------------------------------------------
    # Mode 2: Full Validation Set Evaluation
    # ------------------------------------------------------------------

    def _parse_batch_size(self) -> int:
        raw = self.entry_batch_size.get().strip()
        try:
            val = int(raw)
            return max(1, min(val, 1024))
        except ValueError:
            return 64

    def _selected_eval_split(self) -> str:
        choice = self.cmb_eval_split.get().lower()
        return "test" if "test" in choice else "val"

    def _run_dataset_evaluation_async(self):
        if self._is_evaluating or self._is_loading_model or self._is_predicting:
            return
        if not self.engine.is_loaded():
            messagebox.showwarning("Model Not Loaded", "Please load a trained model checkpoint first.")
            return

        ds = self.cmb_dataset.get().strip().lower()
        img_sz = self._selected_img_size()
        split = self._selected_eval_split()
        batch_size = self._parse_batch_size()
        is_mbn = self._is_multibn_loaded()
        routing_mode = self._selected_routing_mode() if is_mbn else None

        self._cancel_event = threading.Event()
        self._is_evaluating = True
        self.btn_run_eval.configure(state="disabled", text="Evaluating...")
        self.btn_cancel_eval.configure(state="normal")
        self.btn_load_model.configure(state="disabled")
        self.eval_progress.set(0.0)
        mbn_prep = (
            f" · Multi-BN {ROUTING_MODE_TO_LABEL.get(routing_mode or DEFAULT_ROUTING_MODE, routing_mode)}"
            if is_mbn
            else ""
        )
        self.lbl_eval_progress.configure(
            text=f"Preparing {ds} {img_sz}x{img_sz} ({split}){mbn_prep} dataset...",
            text_color=T.TEXT,
        )

        last_ui_pct = {"val": -1}

        def _on_progress(done: int, total: int):
            frac = done / total if total > 0 else 0.0
            pct = int(frac * 100)
            if pct == last_ui_pct["val"] and done < total:
                return
            last_ui_pct["val"] = pct

            def _upd():
                if not self._is_evaluating:
                    return
                self.eval_progress.set(frac)
                self.lbl_eval_progress.configure(
                    text=f"Evaluated {done:,} / {total:,} samples ({pct}%)"
                )

            self._safe_after(_upd)

        def _worker():
            try:
                res = self.engine.evaluate_dataset(
                    dataset_name=ds,
                    split=split,
                    batch_size=batch_size,
                    progress_cb=_on_progress,
                    cancel_event=self._cancel_event,
                    img_size=img_sz,
                    routing_mode=routing_mode,
                )
            except InterruptedError:
                def _on_cancel():
                    self._is_evaluating = False
                    self.btn_run_eval.configure(state="normal", text="Run Evaluation")
                    self.btn_cancel_eval.configure(state="disabled")
                    self.btn_load_model.configure(state="normal")
                    self.eval_progress.set(0.0)
                    self.lbl_eval_progress.configure(text="Evaluation cancelled.", text_color=T.WARNING)

                self._safe_after(_on_cancel)
                return
            except Exception as exc:
                err = str(exc)

                def _on_err():
                    self._is_evaluating = False
                    self.btn_run_eval.configure(state="normal", text="Run Evaluation")
                    self.btn_cancel_eval.configure(state="disabled")
                    self.btn_load_model.configure(state="normal")
                    self.eval_progress.set(0.0)
                    self.lbl_eval_progress.configure(text=f"Error: {err}", text_color=T.ERROR)
                    messagebox.showerror("Evaluation Error", err)

                self._safe_after(_on_err)
                return

            def _on_ok():
                self._is_evaluating = False
                self.btn_run_eval.configure(state="normal", text="Run Evaluation")
                self.btn_cancel_eval.configure(state="disabled")
                self.btn_load_model.configure(state="normal")
                self.render_evaluation_result(res)

            self._safe_after(_on_ok)

        threading.Thread(target=_worker, daemon=True).start()

    def cancel_running(self):
        """Signal any active validation-set evaluation thread to stop cleanly."""
        if self._cancel_event is not None:
            self._cancel_event.set()
        for attr in ("_inspect_after_id", "_resize_after_id"):
            timer_id = getattr(self, attr, None)
            if timer_id is not None:
                try:
                    self.after_cancel(timer_id)
                except Exception:
                    pass
                setattr(self, attr, None)
        dlg = self._expanded_chart_dialog
        if dlg is not None:
            try:
                if dlg.winfo_exists():
                    dlg.destroy()
            except Exception:
                pass
            self._expanded_chart_dialog = None

    def render_evaluation_result(self, result: DatasetEvaluationResult):
        """Update summary chips, confusion matrix / bar chart, and per-class metrics table."""
        self._last_eval_result = result
        self.eval_progress.set(1.0)
        routing_suffix = ""
        if isinstance(result.routing_info, dict):
            rmode = str(result.routing_info.get("routing_mode", DEFAULT_ROUTING_MODE))
            rmode_lbl = ROUTING_MODE_TO_LABEL.get(rmode, rmode)
            k_br = int(result.routing_info.get("num_branches", 0))
            routing_suffix = f" · Multi-BN {rmode_lbl} (K={k_br})"
        self.lbl_eval_progress.configure(
            text=(
                f"Done: {result.correct_samples:,} / {result.total_samples:,} correct "
                f"on {result.dataset_name} ({result.split}) in {result.elapsed_seconds:.2f}s{routing_suffix}"
            ),
            text_color=T.SUCCESS,
        )

        self.btn_save_png.configure(state="normal")
        self.btn_export_csv.configure(state="normal")
        self.btn_export_json.configure(state="normal")
        if hasattr(self, "btn_expand_chart"):
            self.btn_expand_chart.configure(state="normal")

        # Update summary chips
        self._summary_value_labels["accuracy"].configure(
            text=f"{result.accuracy * 100.0:.2f}%", text_color=T.SUCCESS
        )
        self._summary_value_labels["balanced_accuracy"].configure(
            text=f"{result.balanced_accuracy * 100.0:.2f}%", text_color=T.PRIMARY
        )
        self._summary_value_labels["macro_precision"].configure(
            text=f"{result.macro_precision * 100.0:.2f}%", text_color=T.TEXT
        )
        self._summary_value_labels["macro_recall"].configure(
            text=f"{result.macro_recall * 100.0:.2f}%", text_color=T.TEXT
        )
        self._summary_value_labels["macro_f1"].configure(
            text=f"{result.macro_f1 * 100.0:.2f}%", text_color=T.BLUE
        )
        self._summary_value_labels["weighted_f1"].configure(
            text=f"{result.weighted_f1 * 100.0:.2f}%", text_color=T.TEXT
        )
        self._summary_value_labels["loss"].configure(
            text=f"{result.loss:.4f}", text_color=T.WARNING
        )
        self._summary_value_labels["speed"].configure(
            text=f"{result.samples_per_sec:,.0f} img/s", text_color=T.MUTED
        )

        self._populate_per_class_table(result)
        self._ensure_chart_figure()
        self._redraw_evaluation_chart()
        dlg = self._expanded_chart_dialog
        if dlg is not None and dlg.winfo_exists():
            self._redraw_expanded_chart_dialog()
        self._notify_state_change()

    def _populate_per_class_table(self, result: DatasetEvaluationResult):
        if hasattr(self, "_table_placeholder") and self._table_placeholder is not None:
            try:
                self._table_placeholder.destroy()
            except Exception:
                pass
            self._table_placeholder = None

        for w in self._table_row_widgets:
            w.destroy()
        self._table_row_widgets.clear()

        self.lbl_table_count.configure(
            text=f"{result.num_classes} Classes · {result.total_samples:,} Samples"
        )

        def _add_row(values: Tuple[str, ...], highlight: bool = False, stripe: bool = False):
            bg = T.SELECTED if highlight else (T.SURFACE if stripe else "transparent")
            row = ctk.CTkFrame(self.table_scroll, fg_color=bg, corner_radius=4)
            row.pack(fill="x", padx=2, pady=1)

            for col_idx, (_, _, width, anchor) in enumerate(self._table_columns):
                row.grid_columnconfigure(col_idx, weight=2 if col_idx == 0 else 1, uniform="inf_tbl_cols")
                is_name = col_idx == 0
                font = ctk.CTkFont(
                    family=None if is_name else T.MONO_FONT,
                    size=10,
                    weight="bold" if (highlight or is_name) else "normal",
                )
                txt_col = T.SELECTED_TEXT if highlight else T.TEXT
                ctk.CTkLabel(
                    row,
                    text=values[col_idx],
                    font=font,
                    text_color=txt_col,
                    width=width,
                    anchor=anchor,
                ).grid(row=0, column=col_idx, padx=4, pady=3, sticky="ew")

            self._table_row_widgets.append(row)

        for idx, item in enumerate(result.per_class):
            _add_row(
                (
                    f"{item['short_label']}",
                    f"{item['support']}",
                    f"{item['correct']}",
                    f"{item['accuracy'] * 100.0:.1f}",
                    f"{item['precision'] * 100.0:.1f}",
                    f"{item['recall'] * 100.0:.1f}",
                    f"{item['f1_score'] * 100.0:.1f}",
                    f"{item['specificity'] * 100.0:.1f}",
                ),
                stripe=(idx % 2 == 1),
            )

        _add_row(
            (
                "Macro Avg",
                f"{result.total_samples}",
                f"{result.correct_samples}",
                f"{result.balanced_accuracy * 100.0:.1f}",
                f"{result.macro_precision * 100.0:.1f}",
                f"{result.macro_recall * 100.0:.1f}",
                f"{result.macro_f1 * 100.0:.1f}",
                "—",
            ),
            highlight=True,
        )
        _add_row(
            (
                "Weighted Avg",
                f"{result.total_samples}",
                f"{result.correct_samples}",
                f"{result.accuracy * 100.0:.1f}",
                f"{result.weighted_precision * 100.0:.1f}",
                f"{result.weighted_recall * 100.0:.1f}",
                f"{result.weighted_f1 * 100.0:.1f}",
                "—",
            ),
            highlight=True,
        )

    def _render_chart_on_figure(
        self,
        fig: Any,
        res: Optional[DatasetEvaluationResult],
        chart_mode: str,
    ):
        """Render Confusion Matrix or Per-Class Bars onto the provided Matplotlib Figure."""
        import numpy as np

        panel_bg = T.resolve(T.PANEL)
        surf_bg = T.resolve(T.SURFACE)
        text_col = T.resolve(T.TEXT)
        muted_col = T.resolve(T.MUTED)
        border_col = T.resolve(T.BORDER)

        fig.clear()
        fig.set_facecolor(panel_bg)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_facecolor(surf_bg)

        if res is None:
            ax.text(
                0.5,
                0.5,
                "Run Validation Set Evaluation\nto render Confusion Matrix & Per-Class Chart",
                ha="center",
                va="center",
                color=muted_col,
                fontsize=10,
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(border_col)
            return

        labels = list(res.short_class_names)
        n_cls = len(labels)

        if chart_mode in ("counts", "normalized"):
            raw_cm = np.asarray(res.confusion_matrix, dtype=int)
            if chart_mode == "normalized":
                mat = np.asarray(res.confusion_matrix_normalized, dtype=float) * 100.0
                title = f"Confusion Matrix (Row %) — {res.dataset_name.upper()} ({res.split})"
                vmax = 100.0
            else:
                mat = np.asarray(res.confusion_matrix, dtype=float)
                title = f"Confusion Matrix (Counts) — {res.dataset_name.upper()} ({res.split})"
                vmax = max(1.0, float(mat.max()))

            im = ax.imshow(mat, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax, aspect="auto")
            cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
            if chart_mode == "normalized":
                cbar.set_ticks([0, 25, 50, 75, 100])
                cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
            cbar.ax.tick_params(colors=muted_col, labelsize=7.5)
            cbar.outline.set_edgecolor(border_col)

            fig_w_pt = max(180.0, float(fig.get_figwidth()) * 72.0)
            fig_h_pt = max(140.0, float(fig.get_figheight()) * 72.0)
            cell_w_pt = (fig_w_pt * 0.66) / max(1, n_cls)
            cell_h_pt = (fig_h_pt * 0.58) / max(1, n_cls)

            cell_texts: List[List[str]] = []
            max_chars = 2
            for i in range(n_cls):
                row_txts: List[str] = []
                for j in range(n_cls):
                    val = float(mat[i, j])
                    if chart_mode == "normalized":
                        if raw_cm[i, j] == 0 or val < 0.05:
                            txt = "0"
                        elif val >= 99.95:
                            txt = "100"
                        elif cell_w_pt < 20.0:
                            txt = f"{val:.0f}"
                        else:
                            txt = f"{val:.1f}"
                    else:
                        txt = f"{int(round(val))}"
                    if len(txt) > max_chars:
                        max_chars = len(txt)
                    row_txts.append(txt)
                cell_texts.append(row_txts)

            ann_fs = max(5.5, min(10.5, (cell_w_pt * 0.82) / (max_chars * 0.60), cell_h_pt * 0.68))
            tick_fs = max(6.5, min(9.0, cell_h_pt * 0.58, 8.5 if fig_h_pt >= 220 else 7.2))
            title_fs = 10.0 if fig_w_pt >= 420 else (9.0 if fig_w_pt >= 320 else 8.0)
            axis_lbl_fs = 8.5 if fig_h_pt >= 220 else 7.5

            ax.set_title(title, color=text_col, fontsize=title_fs, fontweight="bold", pad=5)
            ax.set_xlabel("Predicted Label", color=muted_col, fontsize=axis_lbl_fs, fontweight="bold", labelpad=2)
            ax.set_ylabel("True Label", color=muted_col, fontsize=axis_lbl_fs, fontweight="bold", labelpad=3)

            ticks = np.arange(n_cls)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(
                labels,
                rotation=32,
                ha="right",
                rotation_mode="anchor",
                color=text_col,
                fontsize=tick_fs,
            )
            ax.set_yticklabels(labels, color=text_col, fontsize=tick_fs)
            ax.tick_params(axis="both", which="major", length=3, pad=2, colors=muted_col)

            # Subtle cell grid lines for crisp visual separation
            ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
            ax.grid(which="minor", color=border_col, linestyle="-", linewidth=0.6, alpha=0.45)
            ax.tick_params(which="minor", bottom=False, left=False)

            thresh = vmax * 0.50
            for i in range(n_cls):
                for j in range(n_cls):
                    val = float(mat[i, j])
                    is_zero = (raw_cm[i, j] == 0) if chart_mode == "normalized" else (int(round(val)) == 0)
                    if is_zero:
                        txt_color = "#64748b"
                        txt_alpha = 0.50
                        fw = "normal"
                    elif val > thresh:
                        txt_color = "#ffffff"
                        txt_alpha = 1.0
                        fw = "bold" if i == j else "normal"
                    else:
                        txt_color = "#0f172a"
                        txt_alpha = 1.0
                        fw = "bold" if i == j else "normal"
                    ax.text(
                        j,
                        i,
                        cell_texts[i][j],
                        ha="center",
                        va="center",
                        color=txt_color,
                        alpha=txt_alpha,
                        fontsize=ann_fs,
                        fontweight=fw,
                    )

            for sp in ax.spines.values():
                sp.set_color(border_col)
        else:
            x = np.arange(n_cls)
            width = 0.20
            accs = [p["accuracy"] * 100.0 for p in res.per_class]
            precs = [p["precision"] * 100.0 for p in res.per_class]
            recs = [p["recall"] * 100.0 for p in res.per_class]
            f1s = [p["f1_score"] * 100.0 for p in res.per_class]

            ax.bar(x - 1.5 * width, accs, width, label="Class Acc", color=T.resolve(T.SUCCESS))
            ax.bar(x - 0.5 * width, precs, width, label="Precision", color=T.resolve(T.BLUE))
            ax.bar(x + 0.5 * width, recs, width, label="Recall", color=T.resolve(T.WARNING))
            ax.bar(x + 1.5 * width, f1s, width, label="F1-Score", color=T.resolve(T.PURPLE))

            ax.set_title(
                f"Per-Class Metrics (%) — {res.dataset_name.upper()} ({res.split})",
                color=text_col,
                fontsize=10,
                fontweight="bold",
                pad=8,
            )
            ax.set_ylabel("Score (%)", color=muted_col, fontsize=9, fontweight="bold")
            ax.set_ylim(0, 108)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=32, ha="right", rotation_mode="anchor", color=text_col, fontsize=8)
            ax.tick_params(axis="y", colors=muted_col, labelsize=8)
            ax.grid(True, axis="y", color=border_col, alpha=0.45, linestyle="--", linewidth=0.7)
            leg = ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor=panel_bg, edgecolor=border_col)
            for txt in leg.get_texts():
                txt.set_color(text_col)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(border_col)

    def _redraw_evaluation_chart(self):
        if self.fig is None or self.canvas is None:
            return
        self._render_chart_on_figure(self.fig, self._last_eval_result, self._chart_mode)
        self.canvas.draw_idle()

    def _open_expanded_chart_dialog(self):
        """Open a large resizable window displaying the active evaluation chart."""
        if self._last_eval_result is None:
            return

        dlg = self._expanded_chart_dialog
        if dlg is not None:
            try:
                if dlg.winfo_exists():
                    dlg.deiconify()
                    dlg.lift()
                    dlg.focus_set()
                    self._redraw_expanded_chart_dialog()
                    return
            except Exception:
                pass
            self._expanded_chart_dialog = None

        import matplotlib

        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        dlg = ctk.CTkToplevel(self)
        self._expanded_chart_dialog = dlg
        dlg.title("Evaluation Visualization — Expanded View")
        T.fit_window_to_screen(dlg, 960, 740, min_w=640, min_h=480, parent=self.winfo_toplevel())
        dlg.configure(fg_color=T.BACKGROUND)

        top_bar = ctk.CTkFrame(dlg, fg_color=T.PANEL, height=44, corner_radius=8, border_width=1, border_color=T.BORDER)
        top_bar.pack(fill="x", padx=12, pady=(12, 6))
        top_bar.pack_propagate(False)

        ctk.CTkLabel(
            top_bar,
            text="EVALUATION VISUALIZATION",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=T.TEXT,
        ).pack(side="left", padx=12)

        ctk.CTkButton(
            top_bar,
            text="Save PNG",
            width=84,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.PRIMARY,
            hover_color=T.PRIMARY_HOVER,
            text_color=T.ON_ACCENT,
            command=self._save_chart_png,
        ).pack(side="right", padx=(6, 10))

        mode_map = {"counts": "CM (Counts)", "normalized": "CM (%)", "bars": "Per-Class Bars"}

        def _on_dlg_mode(choice: str):
            self._on_chart_mode_changed(choice)
            self.seg_chart_mode.set(choice)
            self._redraw_expanded_chart_dialog()

        seg_dlg = ctk.CTkSegmentedButton(
            top_bar,
            values=["CM (Counts)", "CM (%)", "Per-Class Bars"],
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=T.SURFACE,
            selected_color=T.PRIMARY,
            selected_hover_color=T.PRIMARY_HOVER,
            unselected_color=T.SURFACE,
            unselected_hover_color=T.BORDER,
            text_color=T.TEXT,
            command=_on_dlg_mode,
        )
        seg_dlg.set(mode_map.get(self._chart_mode, "CM (Counts)"))
        seg_dlg.pack(side="right", padx=6)

        host = ctk.CTkFrame(dlg, fg_color=T.PANEL, corner_radius=10, border_width=1, border_color=T.BORDER)
        host.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        dlg_fig = Figure(figsize=(8.8, 6.2), dpi=100, facecolor=T.resolve(T.PANEL), layout="constrained")
        dlg_canvas = FigureCanvasTkAgg(dlg_fig, master=host)
        dlg_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        dlg._chart_fig = dlg_fig
        dlg._chart_canvas = dlg_canvas
        dlg._seg_mode = seg_dlg
        dlg._syncing = False
        dlg._resize_id = None

        def _sync_dlg_fig():
            dlg._resize_id = None
            if getattr(dlg, "_syncing", False) or not dlg.winfo_exists():
                return
            hw = int(host.winfo_width()) - 16
            hh = int(host.winfo_height()) - 16
            if hw <= 40 or hh <= 40:
                return
            dpival = float(getattr(dlg_fig, "dpi", 100.0) or 100.0)
            cur_w = dlg_fig.get_figwidth() * dpival
            cur_h = dlg_fig.get_figheight() * dpival
            if abs(cur_w - hw) <= 4 and abs(cur_h - hh) <= 4:
                return
            dlg._syncing = True
            try:
                evt = type("_ResizeEvt", (), {"width": hw, "height": hh})()
                dlg_canvas.resize(evt)
                self._redraw_expanded_chart_dialog()
            except Exception:
                pass
            finally:
                dlg._syncing = False

        def _on_host_cfg(_e=None):
            if dlg._resize_id is not None:
                try:
                    dlg.after_cancel(dlg._resize_id)
                except Exception:
                    pass
            if dlg.winfo_exists():
                dlg._resize_id = dlg.after(40, _sync_dlg_fig)

        host.bind("<Configure>", _on_host_cfg)

        def _on_close_dlg():
            if dlg._resize_id is not None:
                try:
                    dlg.after_cancel(dlg._resize_id)
                except Exception:
                    pass
                dlg._resize_id = None
            self._expanded_chart_dialog = None
            try:
                dlg.destroy()
            except Exception:
                pass

        dlg.protocol("WM_DELETE_WINDOW", _on_close_dlg)
        self._redraw_expanded_chart_dialog()

    def _redraw_expanded_chart_dialog(self):
        dlg = self._expanded_chart_dialog
        if dlg is None:
            return
        try:
            if not dlg.winfo_exists():
                self._expanded_chart_dialog = None
                return
            dlg_fig = getattr(dlg, "_chart_fig", None)
            dlg_canvas = getattr(dlg, "_chart_canvas", None)
            seg_dlg = getattr(dlg, "_seg_mode", None)
            if dlg_fig is None or dlg_canvas is None:
                return
            if seg_dlg is not None:
                mode_map = {"counts": "CM (Counts)", "normalized": "CM (%)", "bars": "Per-Class Bars"}
                seg_dlg.set(mode_map.get(self._chart_mode, "CM (Counts)"))
            self._render_chart_on_figure(dlg_fig, self._last_eval_result, self._chart_mode)
            dlg_canvas.draw_idle()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Export Helpers
    # ------------------------------------------------------------------

    def _save_chart_png(self):
        if self._last_eval_result is None:
            return
        res = self._last_eval_result
        default_name = f"{res.dataset_name}_{res.split}_{self._chart_mode}.png"
        path = filedialog.asksaveasfilename(
            title="Save Evaluation Chart PNG",
            initialdir=str(PROJECT_ROOT / "results") if (PROJECT_ROOT / "results").is_dir() else str(PROJECT_ROOT),
            initialfile=default_name,
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")],
            defaultextension=".png",
        )
        if not path:
            return
        try:
            self.fig.savefig(path, dpi=180, facecolor=T.resolve(T.PANEL))
            messagebox.showinfo("Saved PNG", f"Saved chart image to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Save Error", f"Failed to save PNG:\n{exc}")

    def _export_csv_dialog(self):
        if self._last_eval_result is None:
            return
        res = self._last_eval_result
        path = filedialog.asksaveasfilename(
            title="Export Validation Evaluation CSV",
            initialdir=str(PROJECT_ROOT / "results") if (PROJECT_ROOT / "results").is_dir() else str(PROJECT_ROOT),
            initialfile=f"{res.dataset_name}_{res.split}_evaluation.csv",
            filetypes=[("CSV File", "*.csv"), ("All Files", "*.*")],
            defaultextension=".csv",
        )
        if not path:
            return
        try:
            saved = export_evaluation_csv(res, path)
            messagebox.showinfo("Export Complete", f"Saved evaluation CSV report to:\n{saved}")
        except Exception as exc:
            messagebox.showerror("Export Error", f"Failed to export CSV:\n{exc}")

    def _export_json_dialog(self):
        if self._last_eval_result is None:
            return
        res = self._last_eval_result
        path = filedialog.asksaveasfilename(
            title="Export Validation Evaluation JSON",
            initialdir=str(PROJECT_ROOT / "results") if (PROJECT_ROOT / "results").is_dir() else str(PROJECT_ROOT),
            initialfile=f"{res.dataset_name}_{res.split}_evaluation.json",
            filetypes=[("JSON File", "*.json"), ("All Files", "*.*")],
            defaultextension=".json",
        )
        if not path:
            return
        try:
            saved = export_evaluation_json(res, path)
            messagebox.showinfo("Export Complete", f"Saved evaluation JSON report to:\n{saved}")
        except Exception as exc:
            messagebox.showerror("Export Error", f"Failed to export JSON:\n{exc}")

    # ------------------------------------------------------------------
    # Dashboard KPI Integration & Safe Scheduling
    # ------------------------------------------------------------------

    def get_kpi_summary(self) -> Dict[str, Any]:
        """Return summary values for the dashboard's 4 top KPI cards."""
        if self._loaded_info is not None:
            model_val = self._loaded_info.get("filename", "Loaded")
            mbn_tag = (
                f" · Multi-BN (K={self._loaded_info.get('num_bn_clients', 0)})"
                if self._loaded_info.get("is_multi_bn")
                else ""
            )
            model_sub = (
                f"{self._loaded_info.get('model_name', 'model')}{mbn_tag} · "
                f"{str(self._loaded_info.get('device', 'cpu')).upper()}"
            )
            num_cls = self._loaded_info.get("num_classes", "?")
        else:
            model_val = "Not Loaded"
            model_sub = "Select checkpoint & load"
            num_cls = None

        ds = self.cmb_dataset.get().strip().upper() if hasattr(self, "cmb_dataset") else "BLOODMNIST"
        img_sz = self._selected_img_size()
        sz_label = f"{img_sz}x{img_sz}"
        ds_val = f"{ds} · {sz_label}" if num_cls is None else f"{ds} ({num_cls} cls · {sz_label})"
        if self._active_mode == "single":
            ds_sub = "Mode: Single Image Prediction"
        else:
            ds_sub = f"Mode: Full {self._selected_eval_split().upper()} Set"

        ev = self._last_eval_result
        sp = self._last_single_result

        if self._active_mode == "eval" and ev is not None:
            acc_title = "OVERALL ACCURACY"
            acc_val = f"{ev.accuracy * 100.0:.2f} %"
            acc_sub = f"Balanced Acc: {ev.balanced_accuracy * 100.0:.2f}%"
            metric_title = "MACRO F1 / LOSS"
            metric_val = f"{ev.macro_f1 * 100.0:.2f} %"
            metric_sub = f"Loss: {ev.loss:.4f} · {ev.total_samples:,} samples"
        elif self._active_mode == "single" and sp is not None:
            acc_title = "TOP-1 PREDICTION"
            acc_val = f"{sp.predicted_short_label}"
            acc_sub = f"Class {sp.predicted_index} · Conf: {sp.confidence * 100.0:.2f}%"
            metric_title = "CONFIDENCE / LATENCY"
            metric_val = f"{sp.confidence * 100.0:.2f} %"
            metric_sub = f"Inference time: {sp.latency_ms:.2f} ms"
        elif ev is not None:
            acc_title = "OVERALL ACCURACY"
            acc_val = f"{ev.accuracy * 100.0:.2f} %"
            acc_sub = f"Balanced Acc: {ev.balanced_accuracy * 100.0:.2f}%"
            metric_title = "MACRO F1 / LOSS"
            metric_val = f"{ev.macro_f1 * 100.0:.2f} %"
            metric_sub = f"Loss: {ev.loss:.4f} · {ev.total_samples:,} samples"
        else:
            acc_title = "TOP-1 PREDICTION" if self._active_mode == "single" else "OVERALL ACCURACY"
            acc_val = "—"
            acc_sub = "Waiting for inference"
            metric_title = "CONFIDENCE / LATENCY" if self._active_mode == "single" else "MACRO F1 / LOSS"
            metric_val = "—"
            metric_sub = "Waiting for results"

        return {
            "model_val": model_val,
            "model_sub": model_sub,
            "dataset_val": ds_val,
            "dataset_sub": ds_sub,
            "acc_title": acc_title,
            "acc_val": acc_val,
            "acc_sub": acc_sub,
            "metric_title": metric_title,
            "metric_val": metric_val,
            "metric_sub": metric_sub,
        }

    def _notify_state_change(self):
        if self.on_state_change is not None:
            try:
                self.on_state_change()
            except Exception:
                pass

    def _safe_after(self, fn: Callable[[], None]):
        try:
            if self.winfo_exists():
                self.after(0, fn)
        except (tk.TclError, RuntimeError):
            pass
