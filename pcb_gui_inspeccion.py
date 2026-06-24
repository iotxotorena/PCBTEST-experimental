#!/usr/bin/env python3
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

try:
    from PIL import Image, ImageTk
except ImportError:
    raise SystemExit(
        "Falta Pillow.\n"
        "Instálalo con:\n"
        "  python3 -m pip install pillow\n"
    )


class PCBInspectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("pcbTest")
        self.root.geometry("1280x920")
        self.root.minsize(980, 720)

        self.app_dir = Path(__file__).resolve().parent
        self.pipeline_script = self.app_dir / "pcb_realtime_pipeline.sh"
        self.camera_test_script = self.app_dir / "pcb_camera_test.sh"
        self.config_path = self.app_dir / "gui_config.json"

        default_model = self.find_default_model()
        default_homography_config = self.find_default_homography_config()

        self.default_config = {
            "output_dir": str(self.app_dir / "results" / "gui_pcb_inspection"),
            "reference_root": str(self.app_dir / "referenceBoard"),
            "reference_subdir": "",
            "homography_config": str(default_homography_config),
            "orientation_template": str(self.app_dir / "keypoints" / "serigrafia.png"),
            "model_root": str(default_model.parent) if default_model else str(self.app_dir / "weights"),
            "model_file": default_model.name if default_model else "",
            "model_path": str(default_model) if default_model else "",
            "camera_source": "0",
            "camera_width": 0,
            "camera_height": 0,
            "homography_method": "hough",
            "yolo_conf": 0.49,
            "max_center_distance": 0.035,
            "max_center_distance_relaxed": 0.060,
            "green_mask_check_enabled": False,
            "green_mask_border_margin_px": 3,
            "green_mask_min_green_pixels": 20,
            "duration": 0.0,
            "limit": 1,
            "interval": 0.0,
            "treat_extra_as_error": False,
            "history_enabled": True,
            "history_copy_artifacts": True,
            "operator": "",
            "history_operator": "",
            "history_notes": "",
            "orientation_enabled": True,
            "orientation_mode": "each_frame",
            "orientation_every_n": 10,
            "orientation_variants": "normal,rot180",
            "orientation_expected_quadrant": "",
            "orientation_min_score": 0.45,
            "orientation_min_scale": 0.62,
            "orientation_max_scale": 0.68,
            "orientation_scale_step": 0.02,
            "orientation_early_stop_score": 0.85,
            "orientation_downscale_width": 640,
            "allow_low_orientation_score": False,
        }

        self.config = self.load_config()
        self.output_dir = Path(self.config["output_dir"])
        self.refresh_paths()

        self.current_image = None
        self.current_photo = None

        # Previsualización en vivo durante el análisis.
        # Panel izquierdo: imagen corregida por homografía.
        # Panel derecho: imagen de fallos si existe; si no, overlay/imagen disponible.
        self.corrected_preview_image = None
        self.corrected_preview_photo = None
        self.failures_preview_image = None
        self.failures_preview_photo = None
        self.corrected_preview_title = "Imagen corregida"
        self.failures_preview_title = "Fallos"
        self.last_live_corrected_mtime = 0.0
        self.last_live_failures_mtime = 0.0
        self.last_live_summary_row_count = 0

        self.camera_test_image = None
        self.camera_test_photo = None

        self.worker_thread = None
        self.camera_test_thread = None
        self.current_process = None
        self.process_lock = threading.Lock()
        self.stop_requested = False
        self.processing_mode = None
        self.history_recorded_row_count = 0
        self.history_saved_count_current_run = 0
        self.history_lock = threading.Lock()

        self.is_processing = False
        self.last_run_start_time = 0.0
        self.last_camera_test_start_time = 0.0

        self.create_widgets()
        self.apply_config_to_widgets()
        self.refresh_paths()
        self.check_environment()

    def find_default_model(self):
        candidates = [
            self.app_dir / "weights" / "best.pt",
            self.app_dir / "train37" / "weights" / "best.pt",
        ]

        for p in candidates:
            if p.exists() and p.is_file():
                return p.resolve()

        search_dirs = [
            self.app_dir / "weights",
            self.app_dir / "train37" / "weights",
            self.app_dir,
        ]

        for folder in search_dirs:
            if folder.is_dir():
                pt_files = sorted(folder.glob("*.pt"), key=lambda x: x.name.lower())
                if pt_files:
                    return pt_files[0].resolve()

        return None

    def find_default_homography_config(self):
        candidates = [
            self.app_dir / "config_homografia.json",
            self.app_dir / "config_fiduciales.json",
        ]

        for p in candidates:
            if p.exists():
                return p.resolve()

        return self.app_dir / "config_homografia.json"

    def load_config(self):
        if not self.config_path.exists():
            config = dict(self.default_config)
            self.migrate_reference_config(config)
            self.migrate_model_config(config)
            return config

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            # Migración desde versiones anteriores:
            # antes se llamaba fiducial_config.
            if "homography_config" not in loaded and "fiducial_config" in loaded:
                loaded["homography_config"] = loaded["fiducial_config"]

            config = dict(self.default_config)
            config.update(loaded)
            self.migrate_reference_config(config)
            self.migrate_model_config(config)
            return config

        except Exception:
            config = dict(self.default_config)
            self.migrate_reference_config(config)
            self.migrate_model_config(config)
            return config

    def migrate_reference_config(self, config):
        """Migra configuraciones antiguas basadas en reference_dir.

        Versión antigua:
            reference_dir = .../referenceBoard

        Versión nueva:
            reference_root = .../referenceBoard
            reference_subdir = nombre_de_la_placa
        """
        root_default = str(self.app_dir / "referenceBoard")

        if "reference_root" not in config or not config.get("reference_root"):
            old_reference_dir = config.get("reference_dir", "")

            if old_reference_dir:
                old_path = Path(old_reference_dir).expanduser()

                # Si old_path era una referencia concreta, ahora su padre será el root
                # y old_path.name será la subcarpeta seleccionada.
                if self.is_valid_reference_folder(old_path):
                    config["reference_root"] = str(old_path.parent.resolve())
                    config["reference_subdir"] = old_path.name
                else:
                    # Si old_path ya era el contenedor referenceBoard, lo mantenemos como root.
                    config["reference_root"] = str(old_path.resolve())
                    config.setdefault("reference_subdir", "")
            else:
                config["reference_root"] = root_default
                config.setdefault("reference_subdir", "")

        # Mantener reference_dir como campo derivado para compatibilidad con versiones antiguas.
        active = self.get_active_reference_dir_from_config(config)
        config["reference_dir"] = str(active)

    def migrate_model_config(self, config):
        """Migra configuraciones antiguas basadas en model_path.

        Versión antigua:
            model_path = /ruta/completa/best.pt

        Versión nueva:
            model_root = /ruta/carpeta_modelos
            model_file = best.pt
            model_path = campo derivado para compatibilidad
        """
        default_model = self.find_default_model()

        if "model_root" not in config or not config.get("model_root"):
            old_model_path = str(config.get("model_path", "")).strip()

            if old_model_path:
                old_path = Path(old_model_path).expanduser()
                config["model_root"] = str(old_path.parent.resolve())
                config["model_file"] = old_path.name
            elif default_model:
                config["model_root"] = str(default_model.parent.resolve())
                config["model_file"] = default_model.name
            else:
                config["model_root"] = str((self.app_dir / "weights").resolve())
                config["model_file"] = ""

        if "model_file" not in config:
            old_model_path = str(config.get("model_path", "")).strip()
            if old_model_path:
                config["model_file"] = Path(old_model_path).name
            else:
                config["model_file"] = ""

        active = self.get_active_model_path_from_config(config)
        config["model_path"] = str(active) if active is not None else ""

    def get_active_reference_dir_from_config(self, config):
        root = Path(config.get("reference_root", self.app_dir / "referenceBoard")).expanduser()
        subdir = str(config.get("reference_subdir", "")).strip()

        if subdir:
            return (root / subdir).resolve()

        return root.resolve()

    def save_config(self):
        if not self.read_config_from_widgets(validate=True):
            return

        self.refresh_paths()

        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=4)

            self.write_info(f"Configuración guardada en: {self.config_path}\n")

        except Exception as e:
            messagebox.showerror(
                "Error",
                f"No se pudo guardar la configuración:\n{self.config_path}\n\n{e}"
            )

    def refresh_paths(self):
        self.output_dir = Path(self.config["output_dir"]).expanduser()

        self.raw_image_path = self.output_dir / "raw" / "latest_raw.jpg"
        self.corrected_image_path = self.output_dir / "corrected" / "latest_corrected.jpg"
        self.failures_image_path = self.output_dir / "overlay_failures" / "latest_failures.jpg"
        self.normal_overlay_path = self.output_dir / "overlay" / "latest_result.jpg"
        self.summary_csv_path = self.output_dir / "summary_realtime.csv"
        self.comparison_csv_path = self.output_dir / "comparison" / "latest_comparison.csv"
        self.components_csv_path = self.output_dir / "components" / "latest_components.csv"

        self.camera_test_image_path = self.output_dir / "camera_test" / "latest_camera_test.jpg"

        self.history_dir = self.output_dir / "history"
        self.history_artifacts_dir = self.history_dir / "artifacts"
        self.history_csv_path = self.history_dir / "inspection_history.csv"

    def get_reference_root(self):
        return Path(
            self.config.get("reference_root", self.app_dir / "referenceBoard")
        ).expanduser().resolve()

    def get_reference_subdir(self):
        return str(self.config.get("reference_subdir", "")).strip()

    def get_active_reference_dir(self):
        return self.get_active_reference_dir_from_config(self.config)

    def get_model_root(self):
        return Path(
            self.config.get("model_root", self.app_dir / "weights")
        ).expanduser().resolve()

    def get_model_file(self):
        return str(self.config.get("model_file", "")).strip()

    def get_active_model_path_from_config(self, config):
        model_root = Path(config.get("model_root", self.app_dir / "weights")).expanduser()
        model_file = str(config.get("model_file", "")).strip()

        if model_file:
            return (model_root / model_file).resolve()

        old_model_path = str(config.get("model_path", "")).strip()
        if old_model_path:
            return Path(old_model_path).expanduser().resolve()

        return None

    def get_active_model_path(self):
        return self.get_active_model_path_from_config(self.config)

    def get_active_model_path_from_widgets(self):
        if not hasattr(self, "model_root_var") or not hasattr(self, "model_file_var"):
            return self.get_active_model_path()

        root_text = self.model_root_var.get().strip()
        model_file = self.model_file_var.get().strip()

        if not root_text or not model_file:
            return None

        return (Path(root_text).expanduser() / model_file).resolve()

    def list_model_files(self):
        if hasattr(self, "model_root_var"):
            root_text = self.model_root_var.get().strip()
        else:
            root_text = str(self.get_model_root())

        root = Path(root_text).expanduser()

        if not root.is_dir():
            return []

        return [p.name for p in sorted(root.glob("*.pt"), key=lambda x: x.name.lower()) if p.is_file()]

    def refresh_model_files(self):
        if not hasattr(self, "model_file_combo"):
            return

        models = self.list_model_files()
        self.model_file_combo["values"] = models

        current = self.model_file_var.get().strip()

        if current in models:
            selected = current
        elif self.get_model_file() in models:
            selected = self.get_model_file()
        elif models:
            selected = models[0]
        else:
            selected = ""

        self.model_file_var.set(selected)
        self.config["model_file"] = selected

        root_text = self.model_root_var.get().strip() if hasattr(self, "model_root_var") else str(self.get_model_root())
        if root_text:
            self.config["model_root"] = str(Path(root_text).expanduser().resolve())

        active = self.get_active_model_path_from_widgets()
        self.config["model_path"] = str(active) if active is not None else ""
        self.update_active_model_label()

    def update_active_model_label(self):
        if not hasattr(self, "active_model_label"):
            return

        active = self.get_active_model_path_from_widgets()

        if active is not None and active.is_file() and active.suffix.lower() == ".pt":
            text = f"Modelo activo: {active}"
            foreground = "#006400"
        else:
            text = (
                f"Modelo activo no válido: {active if active is not None else '(sin seleccionar)'}\n"
                "Debe seleccionarse un fichero .pt dentro de la carpeta de modelos."
            )
            foreground = "#aa0000"

        self.active_model_label.configure(text=text, foreground=foreground)

    def browse_model_root(self):
        initial = self.model_root_var.get().strip() if hasattr(self, "model_root_var") else str(self.get_model_root())

        path = filedialog.askdirectory(
            title="Seleccionar carpeta de modelos YOLO .pt",
            initialdir=initial
        )

        if path:
            self.model_root_var.set(str(Path(path).expanduser().resolve()))
            self.config["model_root"] = self.model_root_var.get()
            self.refresh_model_files()

    def on_model_file_changed(self, event=None):
        self.config["model_file"] = self.model_file_var.get().strip()
        active = self.get_active_model_path_from_widgets()
        self.config["model_path"] = str(active) if active is not None else ""
        self.update_active_model_label()

    def is_valid_reference_folder(self, folder):
        folder = Path(folder).expanduser()

        notes_path = folder / "notes.json"
        classes_path = folder / "classes.txt"
        image_dir = folder / "image"
        labels_dir = folder / "labels"

        if not notes_path.is_file():
            return False

        if not classes_path.is_file():
            return False

        if not image_dir.is_dir():
            return False

        if not labels_dir.is_dir():
            return False

        label_files = list(labels_dir.glob("*.txt"))

        return len(label_files) == 1

    def list_reference_subfolders(self):
        root = self.get_reference_root()

        if not root.is_dir():
            return []

        valid_refs = []

        for item in sorted(root.iterdir(), key=lambda x: x.name.lower()):
            if item.is_dir() and self.is_valid_reference_folder(item):
                valid_refs.append(item.name)

        return valid_refs

    def refresh_reference_subfolders(self):
        if not hasattr(self, "reference_subdir_combo"):
            return

        refs = self.list_reference_subfolders()
        self.reference_subdir_combo["values"] = refs

        current = self.reference_subdir_var.get().strip()

        if current in refs:
            selected = current
        elif self.get_reference_subdir() in refs:
            selected = self.get_reference_subdir()
        elif refs:
            selected = refs[0]
        else:
            selected = ""

        self.reference_subdir_var.set(selected)
        self.config["reference_subdir"] = selected
        self.update_active_reference_label()

    def update_active_reference_label(self):
        if not hasattr(self, "active_reference_label"):
            return

        root_text = self.reference_root_var.get().strip() if hasattr(self, "reference_root_var") else str(self.get_reference_root())
        subdir_text = self.reference_subdir_var.get().strip() if hasattr(self, "reference_subdir_var") else self.get_reference_subdir()

        root = Path(root_text).expanduser()
        active = root / subdir_text if subdir_text else root

        if self.is_valid_reference_folder(active):
            text = f"Referencia activa: {active}"
            foreground = "#006400"
        else:
            text = (
                f"Referencia activa no válida: {active}\n"
                "Debe contener classes.txt, notes.json, image/ y labels/ con un único fichero .txt"
            )
            foreground = "#aa0000"

        self.active_reference_label.configure(text=text, foreground=foreground)

    def browse_reference_root(self):
        initial = self.reference_root_var.get().strip() if hasattr(self, "reference_root_var") else str(self.get_reference_root())

        path = filedialog.askdirectory(
            title="Seleccionar carpeta referenceBoard",
            initialdir=initial
        )

        if path:
            self.reference_root_var.set(str(Path(path).expanduser().resolve()))
            self.config["reference_root"] = self.reference_root_var.get()
            self.refresh_reference_subfolders()

    def on_reference_subdir_changed(self, event=None):
        self.config["reference_subdir"] = self.reference_subdir_var.get().strip()
        self.update_active_reference_label()

    def create_config_variables(self):
        self.output_dir_var = tk.StringVar()
        self.reference_root_var = tk.StringVar()
        self.reference_subdir_var = tk.StringVar()
        self.homography_config_var = tk.StringVar()
        self.orientation_template_var = tk.StringVar()
        self.model_root_var = tk.StringVar()
        self.model_file_var = tk.StringVar()

        self.camera_source_var = tk.StringVar()
        self.camera_width_var = tk.IntVar()
        self.camera_height_var = tk.IntVar()

        self.homography_method_var = tk.StringVar()
        self.yolo_conf_var = tk.DoubleVar()
        self.max_center_distance_var = tk.DoubleVar()
        self.max_center_distance_relaxed_var = tk.DoubleVar()
        self.green_mask_check_enabled_var = tk.BooleanVar()
        self.green_mask_border_margin_px_var = tk.IntVar()
        self.green_mask_min_green_pixels_var = tk.IntVar()
        self.duration_var = tk.DoubleVar()
        self.limit_var = tk.IntVar()
        self.interval_var = tk.DoubleVar()
        self.treat_extra_as_error_var = tk.BooleanVar()
        self.history_enabled_var = tk.BooleanVar()
        self.history_copy_artifacts_var = tk.BooleanVar()
        self.operator_var = tk.StringVar()
        self.history_operator_var = tk.StringVar()
        self.history_notes_var = tk.StringVar()

        self.orientation_enabled_var = tk.BooleanVar()
        self.orientation_mode_var = tk.StringVar()
        self.orientation_every_n_var = tk.IntVar()
        self.orientation_variants_var = tk.StringVar()
        self.orientation_expected_quadrant_var = tk.StringVar()
        self.orientation_min_score_var = tk.DoubleVar()
        self.orientation_min_scale_var = tk.DoubleVar()
        self.orientation_max_scale_var = tk.DoubleVar()
        self.orientation_scale_step_var = tk.DoubleVar()
        self.orientation_early_stop_score_var = tk.DoubleVar()
        self.orientation_downscale_width_var = tk.IntVar()
        self.allow_low_orientation_score_var = tk.BooleanVar()

    def create_widgets(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.create_config_variables()

        self.notebook = ttk.Notebook(self.root)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.tab_inspection = ttk.Frame(self.notebook)
        self.tab_routes = ttk.Frame(self.notebook)
        self.tab_camera = ttk.Frame(self.notebook)
        self.tab_inspection_config = ttk.Frame(self.notebook)
        self.tab_green_mask = ttk.Frame(self.notebook)
        self.tab_capture_control = ttk.Frame(self.notebook)
        self.tab_history = ttk.Frame(self.notebook)
        self.tab_orientation_config = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_inspection, text="Inspección")
        self.notebook.add(self.tab_routes, text="Rutas")
        self.notebook.add(self.tab_camera, text="Cámara")
        self.notebook.add(self.tab_inspection_config, text="Configuración de inspección")
        self.notebook.add(self.tab_green_mask, text="Control máscara verde")
        self.notebook.add(self.tab_capture_control, text="Control capturas")
        self.notebook.add(self.tab_history, text="Histórico")
        self.notebook.add(self.tab_orientation_config, text="Orientación placa")

        self.create_inspection_tab()
        self.create_routes_tab()
        self.create_camera_tab()
        self.create_inspection_config_tab()
        self.create_green_mask_tab()
        self.create_capture_control_tab()
        self.create_history_tab()
        self.create_orientation_config_tab()

    def create_inspection_tab(self):
        self.tab_inspection.columnconfigure(0, weight=1)
        self.tab_inspection.rowconfigure(1, weight=1)

        top_frame = ttk.Frame(self.tab_inspection, padding=10)
        top_frame.grid(row=0, column=0, sticky="ew")
        top_frame.columnconfigure(7, weight=1)

        self.btn_analyze = ttk.Button(
            top_frame,
            text="Analizar placa",
            command=self.start_analysis
        )
        self.btn_analyze.grid(row=0, column=0, padx=(0, 10))

        self.btn_open_folder = ttk.Button(
            top_frame,
            text="Abrir resultados",
            command=self.open_results_folder
        )
        self.btn_open_folder.grid(row=0, column=1, padx=(0, 10))

        self.btn_show_raw = ttk.Button(
            top_frame,
            text="Raw",
            command=self.show_raw_image
        )
        self.btn_show_raw.grid(row=0, column=2, padx=(0, 10))

        self.btn_show_corrected = ttk.Button(
            top_frame,
            text="Corregida",
            command=self.show_corrected_image
        )
        self.btn_show_corrected.grid(row=0, column=3, padx=(0, 10))

        self.btn_show_failures = ttk.Button(
            top_frame,
            text="Fallos",
            command=self.show_failures_image
        )
        self.btn_show_failures.grid(row=0, column=4, padx=(0, 10))

        self.btn_show_overlay = ttk.Button(
            top_frame,
            text="Overlay completo",
            command=self.show_normal_overlay_image
        )
        self.btn_show_overlay.grid(row=0, column=5, padx=(0, 10))

        self.btn_open_history = ttk.Button(
            top_frame,
            text="Abrir histórico",
            command=self.open_history_folder
        )
        self.btn_open_history.grid(row=0, column=6, padx=(0, 10))

        self.status_label = tk.Label(
            top_frame,
            text="ESPERANDO",
            font=("Arial", 18, "bold"),
            bg="#444444",
            fg="white",
            padx=15,
            pady=8
        )
        self.status_label.grid(row=0, column=7, sticky="e")

        image_frame = ttk.Frame(self.tab_inspection, padding=(10, 0, 10, 10))
        image_frame.grid(row=1, column=0, sticky="nsew")
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(1, weight=1)

        self.failures_preview_label = ttk.Label(
            image_frame,
            text="Fallos / overlay",
            font=("Arial", 11, "bold")
        )
        self.failures_preview_label.grid(row=0, column=0, sticky="w", pady=(0, 4))

        self.failures_canvas = tk.Canvas(
            image_frame,
            bg="#202020",
            highlightthickness=0
        )
        self.failures_canvas.grid(row=1, column=0, sticky="nsew")
        self.failures_canvas.bind("<Configure>", self.on_canvas_resize)

        # Alias mantenido por compatibilidad con el visor antiguo.
        self.image_canvas = self.failures_canvas

        bottom_frame = ttk.Frame(self.tab_inspection, padding=10)
        bottom_frame.grid(row=2, column=0, sticky="ew")
        bottom_frame.columnconfigure(0, weight=1)

        self.info_text = tk.Text(
            bottom_frame,
            height=10,
            wrap="word",
            font=("Consolas", 10)
        )
        self.info_text.grid(row=0, column=0, sticky="ew")

        scrollbar = ttk.Scrollbar(
            bottom_frame,
            orient="vertical",
            command=self.info_text.yview
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.info_text.configure(yscrollcommand=scrollbar.set)

        self.write_info("GUI preparada.\n")
        self.write_info(f"Carpeta programa: {self.app_dir}\n")
        self.write_info(f"Config GUI:       {self.config_path}\n")

    def create_routes_tab(self):
        self.tab_routes.columnconfigure(0, weight=1)
        self.tab_routes.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_routes, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)

        row = 0

        title = ttk.Label(
            main,
            text="Rutas del proyecto",
            font=("Arial", 18, "bold")
        )
        title.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text=(
                "Aquí se configuran los ficheros y carpetas que necesita el sistema. "
                "La carpeta referenceBoard puede contener varias subcarpetas, una por cada placa de referencia. "
                "El modelo YOLO se selecciona eligiendo una carpeta de modelos y después un fichero .pt disponible."
            ),
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(main, text="Carpeta modelos YOLO *").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.model_root_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Button(main, text="Examinar", command=self.browse_model_root).grid(row=row, column=2, sticky="e")
        row += 1

        ttk.Label(main, text="Modelo YOLO .pt *").grid(row=row, column=0, sticky="w", pady=8)
        self.model_file_combo = ttk.Combobox(
            main,
            textvariable=self.model_file_var,
            state="readonly",
            width=40
        )
        self.model_file_combo.grid(row=row, column=1, sticky="w", padx=10)
        self.model_file_combo.bind("<<ComboboxSelected>>", self.on_model_file_changed)
        ttk.Button(main, text="Actualizar lista", command=self.refresh_model_files).grid(row=row, column=2, sticky="e")
        row += 1

        self.active_model_label = ttk.Label(
            main,
            text="Modelo activo:"
        )
        self.active_model_label.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 12))
        row += 1

        row = self.add_path_selector(
            main,
            row,
            "Carpeta de salida",
            self.output_dir_var,
            self.browse_output_dir,
            required=True
        )

        ttk.Label(main, text="Carpeta referenceBoard *").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.reference_root_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Button(main, text="Examinar", command=self.browse_reference_root).grid(row=row, column=2, sticky="e")
        row += 1

        ttk.Label(main, text="Subcarpeta / placa de referencia *").grid(row=row, column=0, sticky="w", pady=8)
        self.reference_subdir_combo = ttk.Combobox(
            main,
            textvariable=self.reference_subdir_var,
            state="readonly",
            width=40
        )
        self.reference_subdir_combo.grid(row=row, column=1, sticky="w", padx=10)
        self.reference_subdir_combo.bind("<<ComboboxSelected>>", self.on_reference_subdir_changed)
        ttk.Button(main, text="Actualizar lista", command=self.refresh_reference_subfolders).grid(row=row, column=2, sticky="e")
        row += 1

        self.active_reference_label = ttk.Label(
            main,
            text="Referencia activa:"
        )
        self.active_reference_label.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 12))
        row += 1

        row = self.add_path_selector(
            main,
            row,
            "config_homografia.json",
            self.homography_config_var,
            self.browse_homography_config,
            required=True
        )

        row = self.add_path_selector(
            main,
            row,
            "Serigrafía orientación",
            self.orientation_template_var,
            self.browse_orientation_template,
            required=True
        )

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)

        ttk.Button(
            buttons,
            text="Guardar configuración",
            command=self.save_config
        ).grid(row=0, column=0, padx=(0, 10))

        ttk.Button(
            buttons,
            text="Aplicar sin guardar",
            command=self.apply_config_without_saving
        ).grid(row=0, column=1, padx=(0, 10))

        ttk.Button(
            buttons,
            text="Restaurar valores por defecto",
            command=self.restore_default_config
        ).grid(row=0, column=2, padx=(0, 10))

        row += 1

        help_text = tk.Text(
            main,
            height=12,
            wrap="word",
            font=("Consolas", 10)
        )
        help_text.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(20, 0))

        help_text.insert(
            "end",
            "Estructura esperada de referenceBoard:\n"
            "- referenceBoard/PLACA_A/classes.txt\n"
            "- referenceBoard/PLACA_A/notes.json\n"
            "- referenceBoard/PLACA_A/image/\n"
            "- referenceBoard/PLACA_A/labels/UN_SOLO_FICHERO.txt\n\n"
            "Ejemplo:\n"
            "referenceBoard/\n"
            "├── placa_A/\n"
            "│   ├── classes.txt\n"
            "│   ├── notes.json\n"
            "│   ├── image/\n"
            "│   └── labels/\n"
            "│       └── referencia.txt\n"
            "└── placa_B/\n"
            "    ├── classes.txt\n"
            "    ├── notes.json\n"
            "    ├── image/\n"
            "    └── labels/\n"
            "        └── referencia.txt\n\n"
            "Notas:\n"
            "- La GUI muestra la carpeta referenceBoard raíz y permite elegir la subcarpeta activa.\n"
            "- El pipeline recibe como reference-dir la subcarpeta seleccionada.\n"
            "- config_homografia.json define el tamaño de salida de la imagen corregida por homografía.\n"
            "- El modelo se puede llamar como quieras y puede estar fuera del programa.\n"
            "- Si usas .engine, debe ser compatible con TensorRT/CUDA de la máquina actual.\n"
        )
        help_text.configure(state="disabled")

        self.refresh_model_files()
        self.refresh_reference_subfolders()

    def create_camera_tab(self):
        self.tab_camera.columnconfigure(0, weight=1)
        self.tab_camera.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_camera, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)

        row = 0

        title = ttk.Label(
            main,
            text="Configuración de cámara",
            font=("Arial", 18, "bold")
        )
        title.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text=(
                "Aquí se configura qué cámara debe usar OpenCV dentro del contenedor Docker. "
                "El botón TEST hace una captura instantánea y la muestra debajo."
            ),
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(main, text="Fuente de cámara").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.camera_source_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Label(main, text="Ej: 0, 1, /dev/video0, /dev/video2").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Ancho cámara").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(
            main,
            from_=0,
            to=4096,
            increment=1,
            textvariable=self.camera_width_var,
            width=10
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = automático").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Alto cámara").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(
            main,
            from_=0,
            to=4096,
            increment=1,
            textvariable=self.camera_height_var,
            width=10
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = automático").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=16)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)

        self.btn_camera_test = ttk.Button(
            buttons,
            text="TEST cámara",
            command=self.start_camera_test
        )
        self.btn_camera_test.grid(row=0, column=0, padx=(0, 10))

        ttk.Button(
            buttons,
            text="Guardar configuración",
            command=self.save_config
        ).grid(row=0, column=1, padx=(0, 10))

        ttk.Button(
            buttons,
            text="Aplicar sin guardar",
            command=self.apply_config_without_saving
        ).grid(row=0, column=2, padx=(0, 10))

        ttk.Button(
            buttons,
            text="Restaurar valores por defecto",
            command=self.restore_default_config
        ).grid(row=0, column=3, padx=(0, 10))

        row += 1

        self.camera_test_status_label = ttk.Label(
            main,
            text="Última captura de prueba: sin capturar todavía",
            font=("Arial", 11, "bold")
        )
        self.camera_test_status_label.grid(row=row, column=0, columnspan=3, sticky="w", pady=(12, 8))
        row += 1

        main.rowconfigure(row, weight=1)

        preview_frame = ttk.Frame(main)
        preview_frame.grid(row=row, column=0, columnspan=3, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.camera_test_canvas = tk.Canvas(
            preview_frame,
            bg="#202020",
            highlightthickness=0,
            height=320
        )
        self.camera_test_canvas.grid(row=0, column=0, sticky="nsew")
        self.camera_test_canvas.bind("<Configure>", self.on_camera_test_canvas_resize)

    def create_inspection_config_tab(self):
        self.tab_inspection_config.columnconfigure(0, weight=1)
        self.tab_inspection_config.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_inspection_config, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)

        row = 0

        title = ttk.Label(
            main,
            text="Configuración de inspección",
            font=("Arial", 18, "bold")
        )
        title.grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text=(
                "Parámetros principales de homografía, detección YOLO y comparación. "
                "Los controles largos se han separado en pestañas específicas."
            ),
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(main, text="Método de homografía").grid(row=row, column=0, sticky="w", pady=8)
        homography_combo = ttk.Combobox(
            main,
            textvariable=self.homography_method_var,
            values=["hough", "lines", "box"],
            state="readonly",
            width=15
        )
        homography_combo.grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Recomendado: hough").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Confianza mínima YOLO").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(
            main,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.yolo_conf_var,
            width=10,
            format="%.2f"
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Subir si hay muchos EXTRA. Ej: 0.49").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Distancia máxima centro").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(
            main,
            from_=0.0,
            to=1.0,
            increment=0.005,
            textvariable=self.max_center_distance_var,
            width=10,
            format="%.3f"
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Subir si salen MISPLACED injustos. Ej: 0.035").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Distancia máxima centro relajada").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(
            main,
            from_=0.0,
            to=1.0,
            increment=0.005,
            textvariable=self.max_center_distance_relaxed_var,
            width=10,
            format="%.3f"
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Ejemplo: 0.060").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Checkbutton(
            main,
            text="Considerar EXTRA como fallo de placa",
            variable=self.treat_extra_as_error_var
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(8, 8))
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)

        ttk.Button(buttons, text="Guardar configuración", command=self.save_config).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(buttons, text="Aplicar sin guardar", command=self.apply_config_without_saving).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(buttons, text="Restaurar valores por defecto", command=self.restore_default_config).grid(row=0, column=2, padx=(0, 10))
        row += 1

        help_text = tk.Text(main, height=8, wrap="word", font=("Consolas", 10))
        help_text.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(20, 0))
        help_text.insert(
            "end",
            "Ajustes rápidos:\n"
            "- Muchos falsos positivos / EXTRA: subir Confianza mínima YOLO.\n"
            "- Muchos MISSING reales: bajar un poco la confianza o revisar iluminación.\n"
            "- Muchos MISPLACED: subir distancias de centro o revisar homografía.\n"
            "- EXTRA como fallo solo cuando el modelo sea muy fiable.\n"
        )
        help_text.configure(state="disabled")

    def create_green_mask_tab(self):
        self.tab_green_mask.columnconfigure(0, weight=1)
        self.tab_green_mask.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_green_mask, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        row = 0

        ttk.Label(main, text="Control de máscara verde", font=("Arial", 18, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text="Controla si una placa debe descartarse cuando la máscara verde toca el borde de la imagen.",
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Checkbutton(
            main,
            text="Descartar imagen si la máscara verde toca el borde",
            variable=self.green_mask_check_enabled_var
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 8))
        ttk.Label(main, text="Desactivado = no bloquea; recomendado si hay reflejos").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Margen del borde máscara verde (px)").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0, to=100, increment=1, textvariable=self.green_mask_border_margin_px_var, width=10).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Más alto = más sensible al borde. Ej: 3").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Mínimo píxeles verdes en borde").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0, to=10000, increment=1, textvariable=self.green_mask_min_green_pixels_var, width=10).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Más alto = menos agresivo. Ej: 20, 50, 100").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Button(buttons, text="Guardar configuración", command=self.save_config).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(buttons, text="Aplicar sin guardar", command=self.apply_config_without_saving).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(buttons, text="Restaurar valores por defecto", command=self.restore_default_config).grid(row=0, column=2, padx=(0, 10))

    def create_capture_control_tab(self):
        self.tab_capture_control.columnconfigure(0, weight=1)
        self.tab_capture_control.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_capture_control, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        row = 0

        ttk.Label(main, text="Control de capturas", font=("Arial", 18, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text="Controla batch, modo infinito e intervalo entre placas. El pipeline respeta el intervalo antes de capturar la siguiente imagen y descarta frames antiguos del buffer de cámara.",
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(main, text="Límite de capturas").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0, to=999999, increment=1, textvariable=self.limit_var, width=10).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = infinito hasta pulsar Parar").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Duración").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.0, to=999999.0, increment=1.0, textvariable=self.duration_var, width=10, format="%.1f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = no usar duración").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Intervalo entre capturas").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.0, to=3600.0, increment=0.5, textvariable=self.interval_var, width=10, format="%.1f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Ej: 30 = una placa cada 30 segundos").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Button(buttons, text="Guardar configuración", command=self.save_config).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(buttons, text="Aplicar sin guardar", command=self.apply_config_without_saving).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(buttons, text="Restaurar valores por defecto", command=self.restore_default_config).grid(row=0, column=2, padx=(0, 10))

    def create_history_tab(self):
        self.tab_history.columnconfigure(0, weight=1)
        self.tab_history.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_history, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        row = 0

        ttk.Label(main, text="Histórico de inspecciones", font=("Arial", 18, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Checkbutton(main, text="Guardar cada placa inspeccionada en CSV histórico", variable=self.history_enabled_var).grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 4))
        row += 1

        ttk.Checkbutton(main, text="Copiar imágenes y CSV de cada inspección al histórico", variable=self.history_copy_artifacts_var).grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 8))
        row += 1

        ttk.Label(main, text="Operator / operario / puesto").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.operator_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Label(main, text="Se guarda en cada registro histórico").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Notas histórico").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.history_notes_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Label(main, text="Opcional: lote, turno, observación...").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Ruta: results/gui_pcb_inspection/history/inspection_history.csv", wraplength=1000).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 8))
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Button(buttons, text="Guardar configuración", command=self.save_config).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(buttons, text="Aplicar sin guardar", command=self.apply_config_without_saving).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(buttons, text="Restaurar valores por defecto", command=self.restore_default_config).grid(row=0, column=2, padx=(0, 10))

    def create_orientation_config_tab(self):
        self.tab_orientation_config.columnconfigure(0, weight=1)
        self.tab_orientation_config.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_orientation_config, padding=24)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        row = 0

        ttk.Label(main, text="Configuración de orientación de la placa", font=("Arial", 18, "bold")).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Label(
            main,
            text="Optimiza la búsqueda de orientación por serigrafía. Para máxima velocidad en útil/cámara fija, puedes desactivarla o calcularla solo cada N placas.",
            wraplength=1000
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(0, 20))
        row += 1

        ttk.Checkbutton(main, text="Activar orientación por serigrafía", variable=self.orientation_enabled_var).grid(row=row, column=0, columnspan=3, sticky="w", pady=8)
        row += 1

        ttk.Label(main, text="Modo de orientación").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Combobox(
            main,
            textvariable=self.orientation_mode_var,
            values=["each_frame", "first_frame", "every_n_frames", "disabled"],
            state="readonly",
            width=18
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="each_frame, first_frame, every_n_frames o disabled").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Recalcular cada N placas").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=1, to=10000, increment=1, textvariable=self.orientation_every_n_var, width=10).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Solo se usa con every_n_frames").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Variantes a probar").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(main, textvariable=self.orientation_variants_var).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Label(main, text="Ej: normal,rot180  |  normal,rot180,flip_horizontal,flip_vertical").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Cuadrante esperado").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Combobox(
            main,
            textvariable=self.orientation_expected_quadrant_var,
            values=["", "tl", "tr", "br", "bl"],
            state="readonly",
            width=10
        ).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Opcional. tl=arriba izq., tr=arriba dcha.").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=16)
        row += 1

        ttk.Label(main, text="Score mínimo").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.0, to=1.0, increment=0.01, textvariable=self.orientation_min_score_var, width=10, format="%.2f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Ej: 0.45").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Escala mínima").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.01, to=5.0, increment=0.01, textvariable=self.orientation_min_scale_var, width=10, format="%.2f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Recomendado si tu escala buena era ~0.65: 0.62").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Escala máxima").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.01, to=5.0, increment=0.01, textvariable=self.orientation_max_scale_var, width=10, format="%.2f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Ej: 0.68").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Paso de escala").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.001, to=1.0, increment=0.005, textvariable=self.orientation_scale_step_var, width=10, format="%.3f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="Mayor = más rápido. Ej: 0.02").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Score parada temprana").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0.0, to=1.0, increment=0.01, textvariable=self.orientation_early_stop_score_var, width=10, format="%.2f").grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = desactivado. Ej: 0.85").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(main, text="Ancho imagen para buscar orientación").grid(row=row, column=0, sticky="w", pady=8)
        ttk.Spinbox(main, from_=0, to=4096, increment=20, textvariable=self.orientation_downscale_width_var, width=10).grid(row=row, column=1, sticky="w", padx=10)
        ttk.Label(main, text="0 = tamaño completo. Ej: 640 para acelerar").grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Checkbutton(main, text="Permitir score bajo de orientación", variable=self.allow_low_orientation_score_var).grid(row=row, column=0, columnspan=3, sticky="w", pady=8)
        row += 1

        ttk.Separator(main).grid(row=row, column=0, columnspan=3, sticky="ew", pady=20)
        row += 1

        buttons = ttk.Frame(main)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Button(buttons, text="Guardar configuración", command=self.save_config).grid(row=0, column=0, padx=(0, 10))
        ttk.Button(buttons, text="Aplicar sin guardar", command=self.apply_config_without_saving).grid(row=0, column=1, padx=(0, 10))
        ttk.Button(buttons, text="Restaurar valores por defecto", command=self.restore_default_config).grid(row=0, column=2, padx=(0, 10))

    def add_path_selector(self, parent, row, label, variable, command, required=False):
        suffix = " *" if required else ""
        ttk.Label(parent, text=label + suffix).grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=10)
        ttk.Button(parent, text="Examinar", command=command).grid(row=row, column=2, sticky="e")
        return row + 1

    def browse_model_file(self):
        # Compatibilidad con versiones antiguas de la GUI.
        self.browse_model_root()

    def browse_output_dir(self):
        path = filedialog.askdirectory(title="Seleccionar carpeta de salida")
        if path:
            self.output_dir_var.set(str(Path(path).resolve()))

    def browse_reference_dir(self):
        # Compatibilidad con versiones antiguas de la GUI.
        self.browse_reference_root()

    def browse_homography_config(self):
        path = filedialog.askopenfilename(
            title="Seleccionar config_homografia.json",
            filetypes=[("JSON", "*.json"), ("Todos", "*.*")]
        )
        if path:
            self.homography_config_var.set(str(Path(path).resolve()))

    def browse_orientation_template(self):
        path = filedialog.askopenfilename(
            title="Seleccionar imagen de serigrafía",
            filetypes=[
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.webp"),
                ("Todos", "*.*"),
            ]
        )
        if path:
            self.orientation_template_var.set(str(Path(path).resolve()))

    def apply_config_to_widgets(self):
        self.output_dir_var.set(str(self.config["output_dir"]))
        self.reference_root_var.set(str(self.config.get("reference_root", self.app_dir / "referenceBoard")))
        self.reference_subdir_var.set(str(self.config.get("reference_subdir", "")))
        self.homography_config_var.set(str(self.config["homography_config"]))
        self.orientation_template_var.set(str(self.config["orientation_template"]))
        self.model_root_var.set(str(self.config.get("model_root", self.app_dir / "weights")))
        self.model_file_var.set(str(self.config.get("model_file", "")))

        self.camera_source_var.set(str(self.config["camera_source"]))
        self.camera_width_var.set(int(self.config["camera_width"]))
        self.camera_height_var.set(int(self.config["camera_height"]))

        self.homography_method_var.set(str(self.config["homography_method"]))
        self.yolo_conf_var.set(float(self.config["yolo_conf"]))
        self.max_center_distance_var.set(float(self.config["max_center_distance"]))
        self.max_center_distance_relaxed_var.set(float(self.config["max_center_distance_relaxed"]))
        self.green_mask_check_enabled_var.set(bool(self.config.get("green_mask_check_enabled", False)))
        self.green_mask_border_margin_px_var.set(int(self.config.get("green_mask_border_margin_px", 3)))
        self.green_mask_min_green_pixels_var.set(int(self.config.get("green_mask_min_green_pixels", 20)))
        self.duration_var.set(float(self.config["duration"]))
        self.limit_var.set(int(self.config["limit"]))
        self.interval_var.set(float(self.config["interval"]))
        self.treat_extra_as_error_var.set(bool(self.config["treat_extra_as_error"]))
        self.history_enabled_var.set(bool(self.config.get("history_enabled", True)))
        self.history_copy_artifacts_var.set(bool(self.config.get("history_copy_artifacts", True)))
        operator_value = str(self.config.get("operator") or self.config.get("history_operator", ""))
        self.operator_var.set(operator_value)
        self.history_operator_var.set(operator_value)
        self.history_notes_var.set(str(self.config.get("history_notes", "")))

        self.orientation_enabled_var.set(bool(self.config.get("orientation_enabled", True)))
        self.orientation_mode_var.set(str(self.config.get("orientation_mode", "each_frame")))
        self.orientation_every_n_var.set(int(self.config.get("orientation_every_n", 10)))
        self.orientation_variants_var.set(str(self.config.get("orientation_variants", "normal,rot180")))
        self.orientation_expected_quadrant_var.set(str(self.config.get("orientation_expected_quadrant", "")))
        self.orientation_min_score_var.set(float(self.config.get("orientation_min_score", 0.45)))
        self.orientation_min_scale_var.set(float(self.config.get("orientation_min_scale", 0.62)))
        self.orientation_max_scale_var.set(float(self.config.get("orientation_max_scale", 0.68)))
        self.orientation_scale_step_var.set(float(self.config.get("orientation_scale_step", 0.02)))
        self.orientation_early_stop_score_var.set(float(self.config.get("orientation_early_stop_score", 0.85)))
        self.orientation_downscale_width_var.set(int(self.config.get("orientation_downscale_width", 640)))
        self.allow_low_orientation_score_var.set(bool(self.config.get("allow_low_orientation_score", False)))

        self.refresh_model_files()
        self.refresh_reference_subfolders()

    def read_config_from_widgets(self, validate=False):
        try:
            output_dir = Path(self.output_dir_var.get().strip()).expanduser()
            reference_root = Path(self.reference_root_var.get().strip()).expanduser()
            reference_subdir = self.reference_subdir_var.get().strip()
            active_reference_dir = reference_root / reference_subdir if reference_subdir else reference_root
            homography_config = Path(self.homography_config_var.get().strip()).expanduser()
            orientation_template = Path(self.orientation_template_var.get().strip()).expanduser()
            model_root = Path(self.model_root_var.get().strip()).expanduser()
            model_file = self.model_file_var.get().strip()
            active_model_path = model_root / model_file if model_file else None

            limit = int(self.limit_var.get())
            duration = float(self.duration_var.get())
            interval = float(self.interval_var.get())
            green_mask_border_margin_px = int(self.green_mask_border_margin_px_var.get())
            green_mask_min_green_pixels = int(self.green_mask_min_green_pixels_var.get())
            orientation_every_n = int(self.orientation_every_n_var.get())
            orientation_min_score = float(self.orientation_min_score_var.get())
            orientation_min_scale = float(self.orientation_min_scale_var.get())
            orientation_max_scale = float(self.orientation_max_scale_var.get())
            orientation_scale_step = float(self.orientation_scale_step_var.get())
            orientation_early_stop_score = float(self.orientation_early_stop_score_var.get())
            orientation_downscale_width = int(self.orientation_downscale_width_var.get())

            if limit < 0:
                messagebox.showerror(
                    "Límite no válido",
                    "El límite de capturas no puede ser negativo. Usa 0 para modo infinito."
                )
                self.notebook.select(self.tab_capture_control)
                return False

            if green_mask_border_margin_px < 0:
                messagebox.showerror(
                    "Máscara verde no válida",
                    "El margen del borde de la máscara verde no puede ser negativo."
                )
                self.notebook.select(self.tab_green_mask)
                return False

            if green_mask_min_green_pixels < 0:
                messagebox.showerror(
                    "Máscara verde no válida",
                    "El mínimo de píxeles verdes en borde no puede ser negativo."
                )
                self.notebook.select(self.tab_green_mask)
                return False

            if orientation_every_n < 1:
                messagebox.showerror("Orientación no válida", "Recalcular cada N placas debe ser como mínimo 1.")
                self.notebook.select(self.tab_orientation_config)
                return False

            if orientation_min_score < 0 or orientation_min_score > 1:
                messagebox.showerror("Orientación no válida", "El score mínimo debe estar entre 0 y 1.")
                self.notebook.select(self.tab_orientation_config)
                return False

            if orientation_min_scale <= 0 or orientation_max_scale <= 0 or orientation_scale_step <= 0:
                messagebox.showerror("Orientación no válida", "Las escalas y el paso deben ser mayores que 0.")
                self.notebook.select(self.tab_orientation_config)
                return False

            if orientation_early_stop_score < 0 or orientation_early_stop_score > 1:
                messagebox.showerror("Orientación no válida", "El score de parada temprana debe estar entre 0 y 1. Usa 0 para desactivarlo.")
                self.notebook.select(self.tab_orientation_config)
                return False

            if orientation_downscale_width < 0:
                messagebox.showerror("Orientación no válida", "El ancho de búsqueda no puede ser negativo. Usa 0 para tamaño completo.")
                self.notebook.select(self.tab_orientation_config)
                return False

            if validate:
                if not model_root.exists() or not model_root.is_dir():
                    messagebox.showerror(
                        "Carpeta de modelos no encontrada",
                        f"No existe la carpeta de modelos:\n{model_root}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not model_file:
                    messagebox.showerror(
                        "Modelo requerido",
                        "Debes seleccionar un modelo YOLO .pt de la carpeta de modelos."
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if active_model_path is None or not active_model_path.exists() or not active_model_path.is_file():
                    messagebox.showerror(
                        "Modelo no encontrado",
                        f"No existe el modelo:\n{active_model_path}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if active_model_path.suffix.lower() != ".pt":
                    messagebox.showerror(
                        "Modelo no válido",
                        f"El modelo seleccionado debe ser un fichero .pt:\n{active_model_path}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not reference_root.exists() or not reference_root.is_dir():
                    messagebox.showerror(
                        "referenceBoard no encontrado",
                        f"No existe la carpeta raíz referenceBoard:\n{reference_root}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not self.is_valid_reference_folder(active_reference_dir):
                    messagebox.showerror(
                        "Referencia no válida",
                        "La subcarpeta de referencia seleccionada no es válida.\n\n"
                        "Debe contener:\n"
                        "- classes.txt\n"
                        "- notes.json\n"
                        "- image/\n"
                        "- labels/ con un único fichero .txt\n\n"
                        f"Referencia activa:\n{active_reference_dir}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not homography_config.exists() or not homography_config.is_file():
                    messagebox.showerror(
                        "Config de homografía no encontrada",
                        f"No existe el fichero:\n{homography_config}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not orientation_template.exists() or not orientation_template.is_file():
                    messagebox.showerror(
                        "Serigrafía no encontrada",
                        f"No existe la imagen:\n{orientation_template}"
                    )
                    self.notebook.select(self.tab_routes)
                    return False

                if not self.camera_source_var.get().strip():
                    messagebox.showerror(
                        "Cámara no configurada",
                        "Debes indicar una fuente de cámara: 0, 1, /dev/video0..."
                    )
                    self.notebook.select(self.tab_camera)
                    return False

            self.config["output_dir"] = str(output_dir.resolve())
            self.config["reference_root"] = str(reference_root.resolve())
            self.config["reference_subdir"] = reference_subdir
            self.config["reference_dir"] = str(active_reference_dir.resolve())
            self.config["homography_config"] = str(homography_config.resolve())
            self.config["orientation_template"] = str(orientation_template.resolve())
            self.config["model_root"] = str(model_root.resolve())
            self.config["model_file"] = model_file
            self.config["model_path"] = str(active_model_path.resolve()) if active_model_path is not None else ""

            self.config["camera_source"] = self.camera_source_var.get().strip()
            self.config["camera_width"] = int(self.camera_width_var.get())
            self.config["camera_height"] = int(self.camera_height_var.get())

            self.config["homography_method"] = self.homography_method_var.get().strip()
            self.config["yolo_conf"] = float(self.yolo_conf_var.get())
            self.config["max_center_distance"] = float(self.max_center_distance_var.get())
            self.config["max_center_distance_relaxed"] = float(self.max_center_distance_relaxed_var.get())
            self.config["green_mask_check_enabled"] = bool(self.green_mask_check_enabled_var.get())
            self.config["green_mask_border_margin_px"] = green_mask_border_margin_px
            self.config["green_mask_min_green_pixels"] = green_mask_min_green_pixels
            self.config["duration"] = duration
            self.config["limit"] = limit
            self.config["interval"] = interval
            self.config["treat_extra_as_error"] = bool(self.treat_extra_as_error_var.get())
            self.config["history_enabled"] = bool(self.history_enabled_var.get())
            self.config["history_copy_artifacts"] = bool(self.history_copy_artifacts_var.get())
            operator_value = self.operator_var.get().strip()
            self.config["operator"] = operator_value
            self.config["history_operator"] = operator_value
            self.config["history_notes"] = self.history_notes_var.get().strip()

            self.config["orientation_enabled"] = bool(self.orientation_enabled_var.get())
            self.config["orientation_mode"] = self.orientation_mode_var.get().strip()
            self.config["orientation_every_n"] = orientation_every_n
            self.config["orientation_variants"] = self.orientation_variants_var.get().strip()
            self.config["orientation_expected_quadrant"] = self.orientation_expected_quadrant_var.get().strip()
            self.config["orientation_min_score"] = orientation_min_score
            self.config["orientation_min_scale"] = orientation_min_scale
            self.config["orientation_max_scale"] = orientation_max_scale
            self.config["orientation_scale_step"] = orientation_scale_step
            self.config["orientation_early_stop_score"] = orientation_early_stop_score
            self.config["orientation_downscale_width"] = orientation_downscale_width
            self.config["allow_low_orientation_score"] = bool(self.allow_low_orientation_score_var.get())

            self.update_active_model_label()
            self.update_active_reference_label()

            return True

        except Exception as e:
            messagebox.showerror("Configuración inválida", str(e))
            return False

    def apply_config_without_saving(self):
        if not self.read_config_from_widgets(validate=True):
            return

        self.refresh_paths()
        self.write_info("Configuración aplicada sin guardar.\n")
        self.write_current_config_to_info()

    def restore_default_config(self):
        self.config = dict(self.default_config)
        self.apply_config_to_widgets()
        self.refresh_paths()
        self.write_info("Valores por defecto restaurados. Pulsa guardar si quieres conservarlos.\n")

    def check_environment(self):
        if not self.app_dir.exists():
            self.set_status("ERROR", "#aa0000")
            self.write_info(f"ERROR: no existe {self.app_dir}\n")
            return

        if not self.pipeline_script.exists():
            self.set_status("ERROR", "#aa0000")
            self.write_info(f"ERROR: no existe {self.pipeline_script}\n")
            return

        if not self.camera_test_script.exists():
            self.write_info(f"AVISO: no existe {self.camera_test_script}. El botón TEST cámara no funcionará.\n")

        self.write_info("Entorno correcto.\n")
        self.write_current_config_to_info()

    def write_current_config_to_info(self):
        active_reference_dir = self.get_active_reference_dir()

        self.write_info("\nConfiguración actual:\n")
        self.write_info(f"  app_dir:                       {self.app_dir}\n")
        self.write_info(f"  output_dir:                    {self.config['output_dir']}\n")
        self.write_info(f"  reference_root:                {self.config.get('reference_root', '')}\n")
        self.write_info(f"  reference_subdir:              {self.config.get('reference_subdir', '')}\n")
        self.write_info(f"  reference_dir activa:          {active_reference_dir}\n")
        self.write_info(f"  homography_config:             {self.config['homography_config']}\n")
        self.write_info(f"  orientation_template:          {self.config['orientation_template']}\n")
        self.write_info(f"  model_path:                    {self.config['model_path']}\n")
        self.write_info(f"  camera_source:                 {self.config['camera_source']}\n")
        self.write_info(f"  camera_width:                  {self.config['camera_width']}\n")
        self.write_info(f"  camera_height:                 {self.config['camera_height']}\n")
        self.write_info(f"  homography_method:             {self.config['homography_method']}\n")
        self.write_info(f"  yolo_conf:                     {self.config['yolo_conf']}\n")
        self.write_info(f"  max_center_distance:           {self.config['max_center_distance']}\n")
        self.write_info(f"  max_center_distance_relaxed:   {self.config['max_center_distance_relaxed']}\n")
        self.write_info(f"  green_mask_check_enabled:      {self.config.get('green_mask_check_enabled', False)}\n")
        self.write_info(f"  green_mask_border_margin_px:   {self.config.get('green_mask_border_margin_px', 3)}\n")
        self.write_info(f"  green_mask_min_green_pixels:   {self.config.get('green_mask_min_green_pixels', 20)}\n")
        self.write_info(f"  limit:                         {self.config['limit']}\n")
        self.write_info(f"  duration:                      {self.config['duration']}\n")
        self.write_info(f"  interval:                      {self.config['interval']}\n")
        self.write_info(f"  treat_extra_as_error:          {self.config['treat_extra_as_error']}\n")
        self.write_info(f"  history_enabled:               {self.config.get('history_enabled', True)}\n")
        self.write_info(f"  history_copy_artifacts:        {self.config.get('history_copy_artifacts', True)}\n")
        self.write_info(f"  history_operator:              {self.config.get('history_operator', '')}\n")
        self.write_info(f"  history_notes:                 {self.config.get('history_notes', '')}\n")
        self.write_info(f"  history_csv:                   {self.history_csv_path}\n")

    def write_info(self, text):
        self.info_text.insert("end", text)
        self.info_text.see("end")
        self.root.update_idletasks()

    def clear_info(self):
        self.info_text.delete("1.0", "end")

    def set_status(self, text, color):
        self.status_label.configure(text=text, bg=color)

    def set_buttons_state(self, state):
        if self.processing_mode == "analysis":
            self.btn_analyze.configure(state="normal", text="Parar análisis")
        elif self.processing_mode == "stopping":
            self.btn_analyze.configure(state="disabled", text="Parando...")
        else:
            self.btn_analyze.configure(state=state, text="Analizar placa")

        other_state = "disabled" if self.is_processing else state

        self.btn_open_folder.configure(state=other_state)
        self.btn_show_raw.configure(state=other_state)
        self.btn_show_corrected.configure(state=other_state)
        self.btn_show_failures.configure(state=other_state)
        self.btn_show_overlay.configure(state=other_state)
        if hasattr(self, "btn_open_history"):
            self.btn_open_history.configure(state=other_state)

        if hasattr(self, "btn_camera_test"):
            self.btn_camera_test.configure(state=other_state)

    def clear_canvas(self):
        self.current_image = None
        self.current_photo = None
        self.corrected_preview_image = None
        self.corrected_preview_photo = None
        self.failures_preview_image = None
        self.failures_preview_photo = None
        self.last_live_corrected_mtime = 0.0
        self.last_live_failures_mtime = 0.0
        self.last_live_summary_row_count = 0

        if hasattr(self, "failures_canvas"):
            self.failures_canvas.delete("all")

    def clear_camera_test_canvas(self):
        self.camera_test_image = None
        self.camera_test_photo = None
        self.camera_test_canvas.delete("all")

    def clean_previous_latest_outputs(self):
        paths_to_remove = [
            self.raw_image_path,
            self.corrected_image_path,
            self.failures_image_path,
            self.normal_overlay_path,
            self.comparison_csv_path,
            self.components_csv_path,
        ]

        for p in paths_to_remove:
            try:
                if p.exists():
                    p.unlink()
            except Exception as e:
                self.write_info(f"AVISO: no pude borrar {p}: {e}\n")

        failed_dir = self.output_dir / "failed"
        if failed_dir.exists():
            try:
                for p in failed_dir.glob("latest*"):
                    if p.is_file():
                        p.unlink()
            except Exception as e:
                self.write_info(f"AVISO: no pude limpiar failed/: {e}\n")

        try:
            if self.summary_csv_path.exists():
                self.summary_csv_path.unlink()
        except Exception as e:
            self.write_info(f"AVISO: no pude borrar summary_realtime.csv: {e}\n")

    def clean_previous_camera_test_outputs(self):
        try:
            if self.camera_test_image_path.exists():
                self.camera_test_image_path.unlink()
        except Exception as e:
            self.write_info(f"AVISO: no pude borrar captura de test anterior: {e}\n")

    def start_camera_test(self):
        if self.is_processing:
            return

        if not self.camera_test_script.exists():
            messagebox.showerror(
                "Error",
                f"No encuentro el script de test de cámara:\n{self.camera_test_script}"
            )
            return

        if not self.read_config_from_widgets(validate=False):
            return

        if not self.camera_source_var.get().strip():
            messagebox.showerror(
                "Cámara no configurada",
                "Debes indicar una fuente de cámara: 0, 1, /dev/video0..."
            )
            self.notebook.select(self.tab_camera)
            return

        self.refresh_paths()
        self.camera_test_image_path.parent.mkdir(parents=True, exist_ok=True)
        self.clean_previous_camera_test_outputs()
        self.clear_camera_test_canvas()

        self.is_processing = True
        self.processing_mode = "camera_test"
        self.set_buttons_state("disabled")
        self.set_status("TEST CÁMARA...", "#005a9c")
        self.camera_test_status_label.configure(text="Capturando imagen de prueba...")

        self.last_camera_test_start_time = time.time()

        self.write_info("\nIniciando TEST de cámara...\n")
        self.write_info(f"  Cámara:      {self.config['camera_source']}\n")
        self.write_info(f"  Resolución:  {self.config['camera_width']}x{self.config['camera_height']}\n")
        self.write_info(f"  Salida:      {self.camera_test_image_path}\n\n")

        self.camera_test_thread = threading.Thread(
            target=self.run_camera_test_once,
            daemon=True
        )
        self.camera_test_thread.start()

    def run_camera_test_once(self):
        start_time = time.perf_counter()

        cmd = [
            str(self.camera_test_script),
            "--camera-source", str(self.config["camera_source"]),
            "--camera-width", str(int(self.config["camera_width"])),
            "--camera-height", str(int(self.config["camera_height"])),
            "--output-path", str(self.camera_test_image_path),
        ]

        try:
            process = subprocess.run(
                cmd,
                cwd=str(self.app_dir),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False
            )

            elapsed = time.perf_counter() - start_time

            self.root.after(
                0,
                lambda: self.on_camera_test_finished(process.returncode, process.stdout, elapsed, cmd)
            )

        except Exception as e:
            self.root.after(
                0,
                lambda: self.on_camera_test_error(str(e))
            )

    def on_camera_test_error(self, error_text):
        self.is_processing = False
        self.processing_mode = None
        self.set_buttons_state("normal")
        self.set_status("ERROR CÁMARA", "#aa0000")
        self.camera_test_status_label.configure(text="ERROR en test de cámara")
        self.write_info("\nERROR ejecutando test de cámara:\n")
        self.write_info(error_text + "\n")

    def on_camera_test_finished(self, returncode, output, elapsed, cmd):
        self.is_processing = False
        self.processing_mode = None
        self.set_buttons_state("normal")

        self.write_info("Comando TEST cámara:\n")
        self.write_info(" ".join(cmd) + "\n\n")

        self.write_info("Salida TEST cámara:\n")
        self.write_info(output)
        self.write_info("\n")
        self.write_info(f"Tiempo TEST cámara: {elapsed:.3f} s\n\n")

        if returncode != 0:
            self.set_status("ERROR CÁMARA", "#aa0000")
            self.camera_test_status_label.configure(text="ERROR: no se pudo capturar imagen")
            return

        if not self.camera_test_image_path.exists():
            self.set_status("SIN CAPTURA", "#aa0000")
            self.camera_test_status_label.configure(text="ERROR: no se generó imagen de test")
            self.write_info(f"No existe la captura esperada:\n{self.camera_test_image_path}\n")
            return

        if not self.is_camera_test_file_new():
            self.set_status("CAPTURA ANTIGUA", "#aa0000")
            self.camera_test_status_label.configure(text="ERROR: la imagen de test no parece nueva")
            return

        self.set_status("CÁMARA OK", "#008000")
        self.camera_test_status_label.configure(
            text=f"Captura OK: {self.camera_test_image_path}"
        )
        self.load_camera_test_image(self.camera_test_image_path)

    def is_camera_test_file_new(self):
        try:
            return self.camera_test_image_path.stat().st_mtime >= self.last_camera_test_start_time - 1.0
        except Exception:
            return False

    def start_analysis(self):
        if self.is_processing:
            if self.processing_mode == "analysis":
                self.stop_analysis()
            return

        if not self.pipeline_script.exists():
            messagebox.showerror(
                "Error",
                f"No encuentro el script:\n{self.pipeline_script}"
            )
            return

        if not self.read_config_from_widgets(validate=True):
            return

        self.refresh_paths()

        self.is_processing = True
        self.processing_mode = "analysis"
        self.stop_requested = False
        self.set_buttons_state("disabled")
        self.set_status("PROCESANDO...", "#b36b00")
        self.clear_info()
        self.clear_canvas()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clean_previous_latest_outputs()

        self.history_recorded_row_count = 0
        self.history_saved_count_current_run = 0
        if bool(self.config.get("history_enabled", True)):
            self.history_dir.mkdir(parents=True, exist_ok=True)
            if bool(self.config.get("history_copy_artifacts", True)):
                self.history_artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.last_run_start_time = time.time()

        limit = int(self.config.get("limit", 1))

        if limit == 0:
            self.write_info("Iniciando análisis continuo/infinito. Pulsa 'Parar análisis' para detenerlo.\n")
        else:
            self.write_info(f"Iniciando análisis. Límite de capturas: {limit}\n")

        self.write_info("Se borran los latest anteriores para evitar imágenes antiguas.\n")
        if bool(self.config.get("history_enabled", True)):
            self.write_info(f"Histórico activo: {self.history_csv_path}\n")
            if bool(self.config.get("history_copy_artifacts", True)):
                self.write_info(f"Copias histórico: {self.history_artifacts_dir}\n")
        else:
            self.write_info("Histórico desactivado.\n")
        self.write_info("\n")
        self.write_current_config_to_info()
        self.write_info("\n")

        self.worker_thread = threading.Thread(
            target=self.run_pipeline_once,
            daemon=True
        )
        self.worker_thread.start()

    def stop_analysis(self):
        if not self.is_processing or self.processing_mode != "analysis":
            return

        self.stop_requested = True
        self.processing_mode = "stopping"
        self.set_buttons_state("disabled")
        self.set_status("PARANDO...", "#666666")
        self.write_info("\nSolicitud de parada recibida. Deteniendo el pipeline...\n")

        threading.Thread(target=self.terminate_current_process, daemon=True).start()

    def terminate_current_process(self):
        with self.process_lock:
            process = self.current_process

        if process is None or process.poll() is not None:
            return

        try:
            # El pipeline se lanza como grupo de procesos para poder parar también Docker
            # y los procesos hijos que queden colgados.
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception as e:
            self.root.after(0, lambda: self.write_info(f"AVISO parando proceso: {e}\n"))
            try:
                process.terminate()
            except Exception:
                pass

        try:
            process.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            pass

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

    def build_pipeline_command(self):
        active_reference_dir = self.get_active_reference_dir()
        active_model_path = self.get_active_model_path()

        cmd = [
            str(self.pipeline_script),
            "--camera-source", str(self.config["camera_source"]),
            "--camera-width", str(int(self.config["camera_width"])),
            "--camera-height", str(int(self.config["camera_height"])),
            "--output-dir", str(self.output_dir),
            "--reference-dir", str(active_reference_dir),
            "--config", str(Path(self.config["homography_config"])),
            "--component-model", str(active_model_path),
            "--limit", str(int(self.config["limit"])),
            "--interval", str(float(self.config["interval"])),
            "--homography-method", str(self.config["homography_method"]),
            "--conf", str(float(self.config["yolo_conf"])),
            "--max-center-distance", str(float(self.config["max_center_distance"])),
            "--max-center-distance-relaxed", str(float(self.config["max_center_distance_relaxed"])),
            "--border-margin-px", str(int(self.config.get("green_mask_border_margin_px", 3))),
            "--border-min-green-pixels", str(int(self.config.get("green_mask_min_green_pixels", 20))),
        ]

        if bool(self.config.get("orientation_enabled", True)) and self.config.get("orientation_mode", "each_frame") != "disabled":
            cmd.extend([
                "--orientation-template", str(Path(self.config["orientation_template"])),
                "--orientation-mode", str(self.config.get("orientation_mode", "each_frame")),
                "--orientation-every-n", str(int(self.config.get("orientation_every_n", 10))),
                "--orientation-variants", str(self.config.get("orientation_variants", "normal,rot180")),
                "--orientation-min-score", str(float(self.config.get("orientation_min_score", 0.45))),
                "--orientation-min-scale", str(float(self.config.get("orientation_min_scale", 0.62))),
                "--orientation-max-scale", str(float(self.config.get("orientation_max_scale", 0.68))),
                "--orientation-scale-step", str(float(self.config.get("orientation_scale_step", 0.02))),
                "--orientation-early-stop-score", str(float(self.config.get("orientation_early_stop_score", 0.85))),
                "--orientation-downscale-width", str(int(self.config.get("orientation_downscale_width", 640))),
            ])

            expected_quadrant = str(self.config.get("orientation_expected_quadrant", "")).strip()
            if expected_quadrant:
                cmd.extend(["--orientation-expected-quadrant", expected_quadrant])

            if bool(self.config.get("allow_low_orientation_score", False)):
                cmd.append("--allow-low-orientation-score")
        else:
            cmd.append("--no-orientation")

        # En el pipeline, --allow-mask-touch-border significa:
        # "no rechazar la imagen aunque la máscara verde toque el borde".
        # Por eso se envía cuando el control de máscara verde está desactivado.
        if not bool(self.config.get("green_mask_check_enabled", False)):
            cmd.append("--allow-mask-touch-border")

        # Pedimos al pipeline que conserve histórico propio si lo soporta.
        # La GUI también genera su propio CSV histórico y copia los últimos artefactos.
        if bool(self.config.get("history_enabled", True)) and bool(self.config.get("history_copy_artifacts", True)):
            cmd.append("--save-history")

        duration = float(self.config["duration"])
        if duration > 0:
            cmd.extend(["--duration", str(duration)])

        return cmd

    def run_pipeline_once(self):
        start_time = time.perf_counter()
        cmd = self.build_pipeline_command()
        output_lines = []
        returncode = -1

        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(self.app_dir),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
                bufsize=1,
            )

            with self.process_lock:
                self.current_process = process

            def read_process_output():
                try:
                    if process.stdout is None:
                        return
                    for line in process.stdout:
                        output_lines.append(line)
                except Exception as e:
                    output_lines.append(f"\nAVISO leyendo salida del proceso: {e}\n")

            stdout_thread = threading.Thread(
                target=read_process_output,
                daemon=True,
            )
            stdout_thread.start()

            last_history_check = 0.0
            last_live_update = 0.0

            while process.poll() is None:
                now = time.perf_counter()

                if now - last_history_check >= 0.5:
                    self.save_new_history_rows(
                        run_status="running",
                        gui_total_time_s=now - start_time,
                    )
                    last_history_check = now

                if now - last_live_update >= 0.5:
                    self.root.after(0, self.update_live_preview_during_processing)
                    last_live_update = now

                time.sleep(0.1)

            returncode = process.returncode
            stdout_thread.join(timeout=2)
            elapsed = time.perf_counter() - start_time

            # Última pasada para registrar filas que se hayan escrito justo al terminar.
            final_status = "stopped" if self.stop_requested else "finished"
            self.save_new_history_rows(
                run_status=final_status,
                gui_total_time_s=elapsed,
            )
            self.root.after(0, self.update_live_preview_during_processing)

            with self.process_lock:
                self.current_process = None

            output = "".join(output_lines)

            if self.stop_requested:
                self.root.after(
                    0,
                    lambda: self.on_pipeline_stopped(returncode, output or "", elapsed, cmd)
                )
            else:
                self.root.after(
                    0,
                    lambda: self.on_pipeline_finished(returncode, output or "", elapsed, cmd)
                )

        except Exception as e:
            with self.process_lock:
                self.current_process = None

            self.root.after(
                0,
                lambda: self.on_pipeline_error(str(e))
            )

    def on_pipeline_error(self, error_text):
        self.is_processing = False
        self.processing_mode = None
        self.stop_requested = False
        self.set_buttons_state("normal")
        self.set_status("ERROR", "#aa0000")
        self.write_info("\nERROR ejecutando el pipeline:\n")
        self.write_info(error_text + "\n")

    def on_pipeline_stopped(self, returncode, output, elapsed, cmd):
        self.is_processing = False
        self.processing_mode = None
        self.stop_requested = False
        self.set_buttons_state("normal")
        self.set_status("DETENIDO", "#555555")

        self.write_info("\nPipeline detenido por el usuario.\n")
        self.write_info("Comando ejecutado:\n")
        self.write_info(" ".join(cmd) + "\n\n")
        self.write_info("Salida del pipeline hasta la parada:\n")
        self.write_info(output)
        self.write_info("\n")
        self.write_info(f"Tiempo hasta parada: {elapsed:.3f} s\n")
        self.write_info(f"Código de salida: {returncode}\n")
        if bool(self.config.get("history_enabled", True)):
            self.write_info(f"Filas añadidas al histórico en esta ejecución: {self.history_saved_count_current_run}\n")
            self.write_info(f"Histórico CSV: {self.history_csv_path}\n")

        summary = self.read_last_summary()
        if summary is not None:
            self.write_info("\nÚltimo resumen disponible antes de parar:\n")
            self.show_summary_info(summary)

            self.update_live_preview_during_processing()

    def on_pipeline_finished(self, returncode, output, elapsed, cmd):
        self.is_processing = False
        self.processing_mode = None
        self.stop_requested = False
        self.set_buttons_state("normal")

        self.write_info("Comando ejecutado:\n")
        self.write_info(" ".join(cmd) + "\n\n")

        self.write_info("Salida del pipeline:\n")
        self.write_info(output)
        self.write_info("\n")
        self.write_info(f"Tiempo total GUI/pipeline: {elapsed:.3f} s\n")
        if bool(self.config.get("history_enabled", True)):
            self.write_info(f"Filas añadidas al histórico en esta ejecución: {self.history_saved_count_current_run}\n")
            self.write_info(f"Histórico CSV: {self.history_csv_path}\n")
        self.write_info("\n")

        if returncode != 0:
            self.set_status("ERROR PIPELINE", "#aa0000")
            self.write_info(f"El pipeline terminó con código: {returncode}\n")
            self.show_failure_text_if_exists()
            return

        summary = self.read_last_summary()

        if summary is None:
            self.set_status("SIN RESUMEN", "#aa0000")
            self.write_info("No he podido leer un resumen nuevo.\n")
            self.show_failure_text_if_exists()
            return

        if not self.corrected_image_path.exists() and not self.failures_image_path.exists():
            self.set_status("SIN IMAGEN", "#aa0000")
            self.write_info("El pipeline terminó, pero no se generó imagen corregida ni imagen de fallos.\n")
            self.write_info(f"Esperado corregida: {self.corrected_image_path}\n")
            self.write_info(f"Esperado fallos:    {self.failures_image_path}\n")
            self.show_failure_text_if_exists()
            return

        if self.corrected_image_path.exists() and not self.is_file_newer_than_start(self.corrected_image_path):
            self.write_info("AVISO: latest_corrected.jpg existe, pero puede ser antiguo.\n")

        if self.failures_image_path.exists() and not self.is_file_newer_than_start(self.failures_image_path):
            self.write_info("AVISO: latest_failures.jpg existe, pero puede ser antiguo.\n")

        self.update_status_from_summary(summary)
        self.update_live_preview_during_processing()
        self.show_summary_info(summary)

    def get_history_columns(self):
        return [
            "inspection_id",
            "timestamp",
            "hostname",
            "operator",
            "run_status",
            "board_status",
            "pipeline_status",
            "frame_idx",
            "ok",
            "missing",
            "misplaced",
            "extra",
            "detections",
            "reference_root",
            "reference_name",
            "reference_dir",
            "model_root",
            "model_file",
            "model_path",
            "camera_source",
            "camera_width",
            "camera_height",
            "homography_method",
            "yolo_conf",
            "max_center_distance",
            "max_center_distance_relaxed",
            "treat_extra_as_error",
            "green_mask_check_enabled",
            "border_margin_px",
            "border_min_green_pixels",
            "limit",
            "duration",
            "interval",
            "homography_time_s",
            "orientation_time_s",
            "yolo_time_s",
            "comparison_time_s",
            "total_time_s",
            "gui_total_time_s",
            "raw_image",
            "corrected_image",
            "failures_image",
            "overlay_image",
            "components_csv",
            "comparison_csv",
            "summary_csv",
            "notes",
        ]

    def read_all_summary_rows(self):
        if not self.summary_csv_path.exists():
            return []

        try:
            with open(self.summary_csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                return list(reader)
        except Exception:
            # Puede ocurrir si el pipeline está escribiendo justo en ese momento.
            # En el siguiente ciclo de monitorización se volverá a intentar.
            return []

    def calculate_board_status(self, summary):
        missing = self.to_int(summary.get("missing", 0))
        misplaced = self.to_int(summary.get("misplaced", 0))
        extra = self.to_int(summary.get("extra", 0))

        treat_extra_as_error = bool(self.config.get("treat_extra_as_error", False))

        if missing == 0 and misplaced == 0:
            if extra > 0 and treat_extra_as_error:
                return "MAL"
            if extra > 0:
                return "OK*"
            return "OK"

        return "MAL"

    def make_inspection_id(self, summary, row_index):
        now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        frame_idx = str(summary.get("frame_idx", "")).strip()

        if frame_idx:
            return f"{now}_f{frame_idx}_r{row_index:06d}"

        return f"{now}_r{row_index:06d}"

    def get_summary_artifact_path(self, summary, candidate_keys, fallback_path):
        """Devuelve una ruta de artefacto asociada a la fila del summary.

        Esto permite trazabilidad frame a frame si pcb_realtime_pipeline.py escribe
        rutas únicas por captura en summary_realtime.csv. Si esas columnas no existen,
        se usa el latest como compatibilidad, pero en ese caso la trazabilidad perfecta
        depende de que la GUI copie antes de que el siguiente frame sobrescriba latest.
        """
        for key in candidate_keys:
            value = summary.get(key, "")
            if value:
                candidate = Path(str(value)).expanduser()
                if not candidate.is_absolute():
                    candidate = self.output_dir / candidate
                if candidate.exists():
                    return candidate
        return Path(fallback_path)

    def copy_history_artifact(self, source_path, inspection_id, suffix):
        if not bool(self.config.get("history_copy_artifacts", True)):
            return ""

        source = Path(source_path)

        try:
            self.history_artifacts_dir.mkdir(parents=True, exist_ok=True)

            # El pipeline escribe los latest mientras la GUI los está leyendo.
            # Por eso no damos el fichero por perdido al primer intento: esperamos
            # un poco a que exista, tenga tamaño y parezca estable.
            last_error = None
            for _ in range(10):
                try:
                    if source.exists() and source.is_file() and source.stat().st_size > 0:
                        size_1 = source.stat().st_size
                        time.sleep(0.05)
                        size_2 = source.stat().st_size
                        mtime_2 = source.stat().st_mtime

                        # Si el tamaño no cambia, normalmente el fichero ya está cerrado.
                        if size_1 == size_2 and mtime_2 >= self.last_run_start_time - 1.0:
                            extension = source.suffix.lower() or ".dat"
                            destination = self.history_artifacts_dir / f"{inspection_id}_{suffix}{extension}"
                            shutil.copy2(source, destination)
                            return str(destination.resolve())

                    time.sleep(0.1)

                except Exception as e:
                    last_error = e
                    time.sleep(0.1)

            if last_error:
                return ""

        except Exception:
            return ""

        return ""

    def build_history_record(self, summary, row_index, run_status, gui_total_time_s=None):
        inspection_id = self.make_inspection_id(summary, row_index)
        active_reference_dir = self.get_active_reference_dir()
        active_model_path = self.get_active_model_path()

        # Trazabilidad frame a frame:
        # Si el pipeline escribe rutas únicas en summary_realtime.csv, usamos esas rutas.
        # Si no existen, se usa latest como fallback de compatibilidad.
        raw_source = self.get_summary_artifact_path(
            summary,
            ["raw_image", "raw_path", "raw_file"],
            self.raw_image_path,
        )
        corrected_source = self.get_summary_artifact_path(
            summary,
            ["corrected_image", "corrected_path", "corrected_file"],
            self.corrected_image_path,
        )
        failures_source = self.get_summary_artifact_path(
            summary,
            ["failures_image", "failures_path", "failures_file", "overlay_failures_image"],
            self.failures_image_path,
        )
        overlay_source = self.get_summary_artifact_path(
            summary,
            ["overlay_image", "overlay_path", "overlay_file", "result_image"],
            self.normal_overlay_path,
        )
        components_source = self.get_summary_artifact_path(
            summary,
            ["components_csv", "components_path", "components_file"],
            self.components_csv_path,
        )
        comparison_source = self.get_summary_artifact_path(
            summary,
            ["comparison_csv", "comparison_path", "comparison_file"],
            self.comparison_csv_path,
        )

        raw_copy = self.copy_history_artifact(raw_source, inspection_id, "raw")
        corrected_copy = self.copy_history_artifact(corrected_source, inspection_id, "corrected")
        failures_copy = self.copy_history_artifact(failures_source, inspection_id, "failures")
        overlay_copy = self.copy_history_artifact(overlay_source, inspection_id, "overlay")
        components_copy = self.copy_history_artifact(components_source, inspection_id, "components")
        comparison_copy = self.copy_history_artifact(comparison_source, inspection_id, "comparison")

        record = {
            "inspection_id": inspection_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "hostname": socket.gethostname(),
            "operator": str(self.config.get("operator") or self.config.get("history_operator", "")),
            "run_status": run_status,
            "board_status": self.calculate_board_status(summary),
            "pipeline_status": summary.get("status", ""),
            "frame_idx": summary.get("frame_idx", ""),
            "ok": summary.get("ok", ""),
            "missing": summary.get("missing", ""),
            "misplaced": summary.get("misplaced", ""),
            "extra": summary.get("extra", ""),
            "detections": summary.get("detections", ""),
            "reference_root": str(self.get_reference_root()),
            "reference_name": self.get_reference_subdir(),
            "reference_dir": str(active_reference_dir),
            "model_root": str(self.get_model_root()),
            "model_file": self.get_model_file(),
            "model_path": str(active_model_path) if active_model_path is not None else "",
            "camera_source": self.config.get("camera_source", ""),
            "camera_width": self.config.get("camera_width", ""),
            "camera_height": self.config.get("camera_height", ""),
            "homography_method": self.config.get("homography_method", ""),
            "yolo_conf": self.config.get("yolo_conf", ""),
            "max_center_distance": self.config.get("max_center_distance", ""),
            "max_center_distance_relaxed": self.config.get("max_center_distance_relaxed", ""),
            "treat_extra_as_error": self.config.get("treat_extra_as_error", ""),
            "green_mask_check_enabled": self.config.get("green_mask_check_enabled", ""),
            "border_margin_px": self.config.get("green_mask_border_margin_px", ""),
            "border_min_green_pixels": self.config.get("green_mask_min_green_pixels", ""),
            "limit": self.config.get("limit", ""),
            "duration": self.config.get("duration", ""),
            "interval": self.config.get("interval", ""),
            "homography_time_s": summary.get("homography_time_s", ""),
            "orientation_time_s": summary.get("orientation_time_s", ""),
            "yolo_time_s": summary.get("yolo_time_s", ""),
            "comparison_time_s": summary.get("comparison_time_s", ""),
            "total_time_s": summary.get("total_time_s", ""),
            "gui_total_time_s": f"{gui_total_time_s:.3f}" if gui_total_time_s is not None else "",
            "raw_image": raw_copy or str(raw_source),
            "corrected_image": corrected_copy or str(corrected_source),
            "failures_image": failures_copy or str(failures_source),
            "overlay_image": overlay_copy or str(overlay_source),
            "components_csv": components_copy or str(components_source),
            "comparison_csv": comparison_copy or str(comparison_source),
            "summary_csv": str(self.summary_csv_path),
            "notes": str(self.config.get("history_notes", "")),
        }

        return record

    def append_history_records(self, records):
        if not records:
            return 0

        columns = self.get_history_columns()
        self.history_dir.mkdir(parents=True, exist_ok=True)

        file_exists = self.history_csv_path.exists()

        with open(self.history_csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)

            if not file_exists:
                writer.writeheader()

            for record in records:
                writer.writerow({col: record.get(col, "") for col in columns})

        return len(records)


    def essential_history_artifacts_ready(self):
        if not bool(self.config.get("history_copy_artifacts", True)):
            return True

        # Para que el histórico guarde imágenes reales y no solo rutas latest,
        # esperamos al menos a que exista la imagen corregida de esta ejecución.
        try:
            return (
                self.corrected_image_path.exists()
                and self.corrected_image_path.is_file()
                and self.corrected_image_path.stat().st_size > 0
                and self.corrected_image_path.stat().st_mtime >= self.last_run_start_time - 1.0
            )
        except Exception:
            return False

    def save_new_history_rows(self, run_status="running", gui_total_time_s=None):
        if not bool(self.config.get("history_enabled", True)):
            return 0

        with self.history_lock:
            rows = self.read_all_summary_rows()

            if not rows:
                return 0

            if not self.essential_history_artifacts_ready():
                return 0

            if self.history_recorded_row_count >= len(rows):
                return 0

            new_rows = rows[self.history_recorded_row_count:]
            records = []

            for offset, summary in enumerate(new_rows):
                row_index = self.history_recorded_row_count + offset + 1
                records.append(
                    self.build_history_record(
                        summary,
                        row_index=row_index,
                        run_status=run_status,
                        gui_total_time_s=gui_total_time_s,
                    )
                )

            written = self.append_history_records(records)
            self.history_recorded_row_count += len(new_rows)
            self.history_saved_count_current_run += written
            return written

    def show_failure_text_if_exists(self):
        failed_dir = self.output_dir / "failed"
        error_file = failed_dir / "latest_error.txt"

        if error_file.exists():
            try:
                self.write_info("\nÚltimo error del pipeline:\n")
                self.write_info(error_file.read_text(encoding="utf-8"))
                self.write_info("\n")
            except Exception as e:
                self.write_info(f"No pude leer {error_file}: {e}\n")

    def is_file_newer_than_start(self, path):
        try:
            return path.stat().st_mtime >= self.last_run_start_time - 1.0
        except Exception:
            return False

    def read_last_summary(self):
        if not self.summary_csv_path.exists():
            return None

        try:
            with open(self.summary_csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            if not rows:
                return None

            return rows[-1]

        except Exception as e:
            self.write_info(f"ERROR leyendo resumen: {e}\n")
            return None

    def update_status_from_summary(self, summary):
        missing = self.to_int(summary.get("missing", 0))
        misplaced = self.to_int(summary.get("misplaced", 0))
        extra = self.to_int(summary.get("extra", 0))

        treat_extra_as_error = bool(self.config.get("treat_extra_as_error", False))

        if missing == 0 and misplaced == 0:
            if extra > 0 and treat_extra_as_error:
                self.set_status("PLACA MAL", "#b00000")
            elif extra > 0:
                self.set_status("PLACA OK*", "#008000")
            else:
                self.set_status("PLACA OK", "#008000")
        else:
            self.set_status("PLACA MAL", "#b00000")

    def show_summary_info(self, summary):
        status = summary.get("status", "").strip()
        ok = self.to_int(summary.get("ok", 0))
        missing = self.to_int(summary.get("missing", 0))
        misplaced = self.to_int(summary.get("misplaced", 0))
        extra = self.to_int(summary.get("extra", 0))

        treat_extra_as_error = bool(self.config.get("treat_extra_as_error", False))
        gui_ok = missing == 0 and misplaced == 0 and not (extra > 0 and treat_extra_as_error)

        self.write_info("Resumen del último análisis:\n")
        self.write_info(f"  status pipeline:  {status}\n")
        self.write_info(f"  status GUI:       {'PLACA OK' if gui_ok else 'PLACA MAL'}\n")
        self.write_info(f"  frame_idx:        {summary.get('frame_idx', '')}\n")
        self.write_info(f"  OK:               {ok}\n")
        self.write_info(f"  MISSING:          {missing}\n")
        self.write_info(f"  MISPLACED:        {misplaced}\n")
        self.write_info(f"  EXTRA:            {extra}\n")
        self.write_info(f"  detections:       {summary.get('detections', '')}\n")

        self.write_info("\nConfiguración usada:\n")
        self.write_info(f"  Modelo:                 {self.config['model_path']}\n")
        self.write_info(f"  Cámara:                 {self.config['camera_source']}\n")
        self.write_info(f"  Resolución cámara:      {self.config['camera_width']}x{self.config['camera_height']}\n")
        self.write_info(f"  Config homografía:      {self.config['homography_config']}\n")
        self.write_info(f"  YOLO conf:              {self.config['yolo_conf']}\n")
        self.write_info(f"  max center distance:    {self.config['max_center_distance']}\n")
        self.write_info(f"  relaxed center dist:    {self.config['max_center_distance_relaxed']}\n")
        self.write_info(f"  homography method:      {self.config['homography_method']}\n")
        self.write_info(f"  máscara verde activa:   {self.config.get('green_mask_check_enabled', False)}\n")
        self.write_info(f"  margen máscara verde:   {self.config.get('green_mask_border_margin_px', 3)} px\n")
        self.write_info(f"  min verdes en borde:    {self.config.get('green_mask_min_green_pixels', 20)}\n")
        self.write_info(f"  EXTRA como fallo:       {self.config['treat_extra_as_error']}\n")
        self.write_info(f"  histórico activo:       {self.config.get('history_enabled', True)}\n")
        self.write_info(f"  histórico artefactos:   {self.config.get('history_copy_artifacts', True)}\n")

        if extra > 0 and not treat_extra_as_error:
            self.write_info("\nAVISO:\n")
            self.write_info("  Hay detecciones EXTRA, pero no se consideran fallo de placa.\n")

        self.write_info("\nTiempos:\n")
        self.write_info(f"  homography:       {summary.get('homography_time_s', '')} s\n")
        self.write_info(f"  orientation:      {summary.get('orientation_time_s', '')} s\n")
        self.write_info(f"  yolo:             {summary.get('yolo_time_s', '')} s\n")
        self.write_info(f"  comparison:       {summary.get('comparison_time_s', '')} s\n")
        self.write_info(f"  total:            {summary.get('total_time_s', '')} s\n")

        self.write_info("\nFicheros:\n")
        self.write_info(f"  raw:              {self.raw_image_path}\n")
        self.write_info(f"  corrected:        {self.corrected_image_path}\n")
        self.write_info(f"  failures image:   {self.failures_image_path}\n")
        self.write_info(f"  overlay completo: {self.normal_overlay_path}\n")
        self.write_info(f"  comparison csv:   {self.comparison_csv_path}\n")
        self.write_info(f"  components csv:   {self.components_csv_path}\n")
        self.write_info(f"  history csv:      {self.history_csv_path}\n")

    def show_raw_image(self):
        self.load_image(self.raw_image_path, title="Raw")

    def show_corrected_image(self):
        self.load_image(self.corrected_image_path, title="Imagen corregida")

    def show_failures_image(self):
        self.load_image(self.failures_image_path, title="Fallos / overlay")

    def show_normal_overlay_image(self):
        self.load_image(self.normal_overlay_path, title="Overlay completo")

    def load_image(self, image_path, panel=None, title=None, log=True):
        """Carga una imagen en el visor único.

        Aunque se mantenga el parámetro panel por compatibilidad, la GUI solo muestra
        un visor: el overlay de fallos, o la imagen solicitada al pulsar un botón.
        """
        image_path = Path(image_path)

        if title is None:
            title = image_path.name

        if not image_path.exists():
            if log:
                self.write_info(f"No existe imagen: {image_path}\n")
            return False

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB").copy()

            self.failures_preview_image = image
            self.failures_preview_title = title
            if hasattr(self, "failures_preview_label"):
                self.failures_preview_label.configure(text=title)
            self.render_failures_preview_image()

            # Compatibilidad con el antiguo visor único.
            self.current_image = image

            mtime = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(image_path.stat().st_mtime)
            )
            if log:
                self.write_info(f"Imagen mostrada: {image_path}\n")
                self.write_info(f"Fecha imagen:    {mtime}\n")
            return True

        except Exception as e:
            if log:
                self.write_info(f"ERROR abriendo imagen {image_path}: {e}\n")
            return False

    def update_live_preview_during_processing(self):
        """Actualiza el visor único durante ejecuciones largas o infinitas.

        Se muestra latest_failures.jpg cuando existe. Si todavía no está disponible,
        se usa latest_result.jpg como alternativa. También actualiza el estado OK/MAL
        usando la última fila de summary_realtime.csv.
        """
        summary = self.read_last_summary()
        if summary is not None:
            self.update_status_from_summary(summary)

        try:
            overlay_path = None
            overlay_title = "Fallos / overlay"

            if self.failures_image_path.exists() and self.failures_image_path.stat().st_size > 0:
                overlay_path = self.failures_image_path
                overlay_title = "Fallos / overlay"
            elif self.normal_overlay_path.exists() and self.normal_overlay_path.stat().st_size > 0:
                overlay_path = self.normal_overlay_path
                overlay_title = "Overlay completo"

            if overlay_path is not None:
                mtime = overlay_path.stat().st_mtime
                if mtime >= self.last_run_start_time - 1.0 and mtime > self.last_live_failures_mtime:
                    if self.load_image(overlay_path, title=overlay_title, log=False):
                        self.last_live_failures_mtime = mtime
        except Exception as e:
            self.write_info(f"AVISO actualizando overlay en vivo: {e}\n")

    def load_camera_test_image(self, image_path):
        image_path = Path(image_path)

        if not image_path.exists():
            self.write_info(f"No existe imagen test cámara: {image_path}\n")
            return

        try:
            with Image.open(image_path) as img:
                self.camera_test_image = img.convert("RGB").copy()

            self.render_camera_test_image()

            mtime = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(image_path.stat().st_mtime)
            )

            self.write_info(f"Imagen TEST cámara mostrada: {image_path}\n")
            self.write_info(f"Fecha imagen TEST:           {mtime}\n")

        except Exception as e:
            self.write_info(f"ERROR abriendo imagen de test {image_path}: {e}\n")

    def render_preview_image(self, canvas, image, photo_attr_name):
        if image is None:
            return

        canvas_w = canvas.winfo_width()
        canvas_h = canvas.winfo_height()

        if canvas_w <= 5 or canvas_h <= 5:
            return

        img_w, img_h = image.size

        scale = min(canvas_w / img_w, canvas_h / img_h)
        new_w = max(1, int(img_w * scale))
        new_h = max(1, int(img_h * scale))

        resized = image.resize((new_w, new_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(resized)
        setattr(self, photo_attr_name, photo)

        canvas.delete("all")

        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2

        canvas.create_image(
            x,
            y,
            anchor="nw",
            image=photo
        )

    def render_corrected_preview_image(self):
        # Compatibilidad con versiones anteriores: ya no hay segundo visor.
        return

    def render_failures_preview_image(self):
        if hasattr(self, "failures_canvas"):
            self.render_preview_image(
                self.failures_canvas,
                self.failures_preview_image,
                "failures_preview_photo"
            )

    def render_image(self):
        self.render_failures_preview_image()

    def render_camera_test_image(self):
        if self.camera_test_image is None:
            return

        canvas_w = self.camera_test_canvas.winfo_width()
        canvas_h = self.camera_test_canvas.winfo_height()

        if canvas_w <= 5 or canvas_h <= 5:
            return

        img_w, img_h = self.camera_test_image.size

        scale = min(canvas_w / img_w, canvas_h / img_h)
        new_w = max(1, int(img_w * scale))
        new_h = max(1, int(img_h * scale))

        resized = self.camera_test_image.resize((new_w, new_h), Image.LANCZOS)
        self.camera_test_photo = ImageTk.PhotoImage(resized)

        self.camera_test_canvas.delete("all")

        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2

        self.camera_test_canvas.create_image(
            x,
            y,
            anchor="nw",
            image=self.camera_test_photo
        )

    def on_canvas_resize(self, event):
        self.render_image()

    def on_camera_test_canvas_resize(self, event):
        self.render_camera_test_image()

    def open_results_folder(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            subprocess.Popen(["xdg-open", str(self.output_dir)])
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"No se pudo abrir la carpeta:\n{self.output_dir}\n\n{e}"
            )

    def open_history_folder(self):
        self.history_dir.mkdir(parents=True, exist_ok=True)

        try:
            subprocess.Popen(["xdg-open", str(self.history_dir)])
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"No se pudo abrir la carpeta de histórico:\n{self.history_dir}\n\n{e}"
            )

    @staticmethod
    def to_int(value):
        try:
            if value is None or value == "":
                return 0
            return int(float(value))
        except Exception:
            return 0


def main():
    root = tk.Tk()
    PCBInspectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
