#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from procesar_pcb_homografia_yolo import (
    cargar_tamano_desde_config,
    calcular_homografia,
    elegir_orientacion_por_serigrafia,
    dibujar_debug_homografia,
    dibujar_template_debug,
)

from comparar_yolo_reference import (
    cargar_referencia,
    comparar_una_imagen,
    resumen_rows,
    escribir_csv,
    dibujar_overlay,
)


STOP_REQUESTED = False


def signal_handler(sig, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("")
    print("Parada solicitada. Cerrando proceso...")


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def parse_camera_source(value):
    value = str(value)
    if value.isdigit():
        return int(value)
    return value


def try_set_camera_low_buffer(cap):
    """Intenta reducir el búfer de cámara.

    En algunas cámaras/backend V4L2 funciona y evita frames antiguos.
    En otros backends OpenCV ignora este ajuste, por eso además se hace
    un vaciado activo antes de cada captura.
    """
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass


def capture_fresh_frame(cap, flush_frames=8, flush_seconds=0.25):
    """Devuelve un frame reciente descartando antes frames antiguos del búfer.

    Problema que soluciona:
    si el intervalo entre inspecciones es grande, por ejemplo 30 s, algunos
    backends de cámara pueden devolver primero imágenes acumuladas en el búfer.
    Esta función lee y descarta varios frames antes de quedarse con el último,
    de forma que la imagen procesada sea lo más actual posible.
    """
    flush_frames = max(0, int(flush_frames))
    flush_seconds = max(0.0, float(flush_seconds))

    ret = False
    frame = None
    frames_read = 0
    t0 = time.perf_counter()

    # Lecturas rápidas para vaciar el búfer del driver/OpenCV.
    for _ in range(flush_frames):
        if STOP_REQUESTED:
            break

        ok, candidate = cap.read()
        if ok and candidate is not None:
            ret = True
            frame = candidate
            frames_read += 1
        else:
            time.sleep(0.01)

    # Ventana corta de refresco: captura frames nuevos durante unos ms y usa el último.
    end_time = time.perf_counter() + flush_seconds
    while not STOP_REQUESTED and time.perf_counter() < end_time:
        ok, candidate = cap.read()
        if ok and candidate is not None:
            ret = True
            frame = candidate
            frames_read += 1
        else:
            time.sleep(0.01)

    elapsed = time.perf_counter() - t0
    return ret, frame, frames_read, elapsed


def crear_carpetas(output_dir):
    dirs = {
        "raw": output_dir / "raw",
        "corrected": output_dir / "corrected",
        "overlay": output_dir / "overlay",
        "overlay_failures": output_dir / "overlay_failures",
        "components": output_dir / "components",
        "comparison": output_dir / "comparison",
        "json": output_dir / "json",
        "failed": output_dir / "failed",
        "yolo_runs": output_dir / "yolo_runs",
        "debug": output_dir / "debug",
        "debug_mask": output_dir / "debug" / "mask",
        "debug_homography": output_dir / "debug" / "homography",
        "debug_orientation": output_dir / "debug" / "orientation",
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    return dirs


def get_model_name(names, class_id):
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    if isinstance(names, list) and class_id < len(names):
        return str(names[class_id])

    return str(class_id)


def result_to_detections(result, corrected_frame, model, class_map):
    img_h, img_w = corrected_frame.shape[:2]
    detections = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    for i, box in enumerate(result.boxes):
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())

        original_name = get_model_name(model.names, class_id)
        reference_name = class_map.get(class_id, original_name)

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        x_center_px = (x1 + x2) / 2.0
        y_center_px = (y1 + y2) / 2.0
        width_px = x2 - x1
        height_px = y2 - y1

        detections.append({
            "det_idx": i,
            "class_id": class_id,
            "class_name": str(reference_name),
            "class_name_original": str(original_name),
            "confidence": confidence,
            "x1_px": x1,
            "y1_px": y1,
            "x2_px": x2,
            "y2_px": y2,
            "x_center_px": x_center_px,
            "y_center_px": y_center_px,
            "width_px": width_px,
            "height_px": height_px,
            "xc": x_center_px / img_w,
            "yc": y_center_px / img_h,
            "w": width_px / img_w,
            "h": height_px / img_h,
        })

    return detections


def escribir_componentes_csv(path, detections):
    fieldnames = [
        "det_idx",
        "class_id",
        "class_name",
        "class_name_original",
        "confidence",
        "x1_px",
        "y1_px",
        "x2_px",
        "y2_px",
        "x_center_px",
        "y_center_px",
        "width_px",
        "height_px",
        "x_center_norm",
        "y_center_norm",
        "width_norm",
        "height_norm",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for det in detections:
            writer.writerow({
                "det_idx": det["det_idx"],
                "class_id": det["class_id"],
                "class_name": det["class_name"],
                "class_name_original": det["class_name_original"],
                "confidence": f"{det['confidence']:.6f}",
                "x1_px": f"{det['x1_px']:.2f}",
                "y1_px": f"{det['y1_px']:.2f}",
                "x2_px": f"{det['x2_px']:.2f}",
                "y2_px": f"{det['y2_px']:.2f}",
                "x_center_px": f"{det['x_center_px']:.2f}",
                "y_center_px": f"{det['y_center_px']:.2f}",
                "width_px": f"{det['width_px']:.2f}",
                "height_px": f"{det['height_px']:.2f}",
                "x_center_norm": f"{det['xc']:.6f}",
                "y_center_norm": f"{det['yc']:.6f}",
                "width_norm": f"{det['w']:.6f}",
                "height_norm": f"{det['h']:.6f}",
            })


def append_csv(path, fieldnames, row):
    write_header = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def guardar_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def escribir_imagen_atomica(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")

    ok = cv2.imwrite(str(tmp), image)
    if not ok:
        raise RuntimeError(f"No se pudo escribir imagen: {path}")

    tmp.replace(path)
    return path


def copiar_archivo_atomico(src, dst):
    src = Path(src)
    dst = Path(dst)

    if not src.exists() or not src.is_file():
        return False

    if src.resolve() == dst.resolve():
        return True

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.tmp{dst.suffix}")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return True


def crear_stem(args, run_id, frame_idx):
    # Para trazabilidad perfecta, cada frame tiene SIEMPRE nombre único.
    # Los ficheros latest_* se actualizan aparte para la GUI en vivo.
    return f"{run_id}_frame_{frame_idx:06d}"


def crear_rutas_frame(dirs, stem):
    return {
        "raw": dirs["raw"] / f"{stem}_raw.jpg",
        "corrected": dirs["corrected"] / f"{stem}_corrected.jpg",
        "overlay": dirs["overlay"] / f"{stem}_result.jpg",
        "failures": dirs["overlay_failures"] / f"{stem}_failures.jpg",
        "components_csv": dirs["components"] / f"{stem}_components.csv",
        "comparison_csv": dirs["comparison"] / f"{stem}_comparison.csv",
        "json": dirs["json"] / f"{stem}.json",
        "mask_debug": dirs["debug_mask"] / f"{stem}_mask.png",
        "homography_debug": dirs["debug_homography"] / f"{stem}_homography_debug.jpg",
        "orientation_debug": dirs["debug_orientation"] / f"{stem}_orientation_debug.jpg",
    }


def crear_rutas_latest(dirs):
    return crear_rutas_frame(dirs, "latest")


def actualizar_latest(paths, latest_paths):
    """Mantiene los ficheros latest para la GUI en vivo.

    Cuando --save-history está activo, cada frame se guarda con nombre único.
    Después se copian esos artefactos a latest_* para que la GUI pueda mostrar
    la inspección más reciente mientras el proceso sigue funcionando.
    """
    for key in [
        "raw",
        "corrected",
        "overlay",
        "failures",
        "components_csv",
        "comparison_csv",
        "json",
        "mask_debug",
        "homography_debug",
        "orientation_debug",
    ]:
        src = paths.get(key)
        dst = latest_paths.get(key)
        if src and dst:
            copiar_archivo_atomico(src, dst)




def normalizar_lista_variantes(texto):
    permitidas = ["normal", "rot180", "flip_horizontal", "flip_vertical"]
    if not texto:
        return permitidas

    valores = []
    for item in str(texto).replace(";", ",").split(","):
        item = item.strip()
        if item in permitidas and item not in valores:
            valores.append(item)

    return valores or permitidas


def aplicar_orientacion(image, variant):
    if variant == "normal":
        return image
    if variant == "rot180":
        return cv2.rotate(image, cv2.ROTATE_180)
    if variant == "flip_horizontal":
        return cv2.flip(image, 1)
    if variant == "flip_vertical":
        return cv2.flip(image, 0)
    return image


def calcular_cuadrante(cx, cy, width, height):
    left = cx < width / 2.0
    top = cy < height / 2.0
    if top and left:
        return "tl"
    if top and not left:
        return "tr"
    if not top and left:
        return "bl"
    return "br"


def generar_escalas(min_scale, max_scale, scale_step):
    if scale_step <= 0:
        return [float(min_scale)]

    if max_scale < min_scale:
        min_scale, max_scale = max_scale, min_scale

    scales = []
    s = float(min_scale)
    while s <= float(max_scale) + 1e-9:
        scales.append(round(s, 6))
        s += float(scale_step)

    if not scales:
        scales = [float(min_scale)]

    return scales


def buscar_template_multiescala(image, template, args):
    """Búsqueda local rápida de serigrafía.

    El rango de escala se interpreta respecto a la imagen corregida original.
    Si se usa downscale para acelerar, la plantilla se escala internamente por
    scale * resize_factor y las coordenadas se devuelven en tamaño original.
    """
    if image is None or template is None:
        raise RuntimeError("No hay imagen o plantilla para orientación")

    image_h, image_w = image.shape[:2]
    resize_factor = 1.0
    search_img = image

    downscale_width = int(getattr(args, "orientation_downscale_width", 0) or 0)
    if downscale_width > 0 and image_w > downscale_width:
        resize_factor = downscale_width / float(image_w)
        new_h = max(1, int(round(image_h * resize_factor)))
        search_img = cv2.resize(image, (downscale_width, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(search_img, cv2.COLOR_BGR2GRAY) if len(search_img.shape) == 3 else search_img
    tpl_gray_original = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if len(template.shape) == 3 else template

    search_h, search_w = gray.shape[:2]
    tpl_h, tpl_w = tpl_gray_original.shape[:2]

    best = None
    scales_tested = 0
    scales_valid = 0

    for user_scale in generar_escalas(args.orientation_min_scale, args.orientation_max_scale, args.orientation_scale_step):
        scales_tested += 1
        effective_scale = float(user_scale) * resize_factor

        tw = max(1, int(round(tpl_w * effective_scale)))
        th = max(1, int(round(tpl_h * effective_scale)))

        if tw < 4 or th < 4:
            continue
        if tw >= search_w or th >= search_h:
            continue

        scales_valid += 1
        tpl = cv2.resize(tpl_gray_original, (tw, th), interpolation=cv2.INTER_AREA)

        result = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        x1_s, y1_s = max_loc
        x2_s, y2_s = x1_s + tw, y1_s + th

        x1 = int(round(x1_s / resize_factor))
        y1 = int(round(y1_s / resize_factor))
        x2 = int(round(x2_s / resize_factor))
        y2 = int(round(y2_s / resize_factor))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        quadrant = calcular_cuadrante(cx, cy, image_w, image_h)

        score_total = float(max_val)
        expected = getattr(args, "orientation_expected_quadrant", None)
        if expected:
            if quadrant == expected:
                score_total += 0.02
            else:
                score_total -= 0.05

        candidate = {
            "score": float(max_val),
            "score_total": float(score_total),
            "scale": float(user_scale),
            "effective_scale": float(effective_scale),
            "box": [x1, y1, x2, y2],
            "quadrant": quadrant,
            "resize_factor": resize_factor,
            "scales_valid": scales_valid,
            "scales_tested": scales_tested,
        }

        if best is None or candidate["score_total"] > best["score_total"]:
            best = candidate

    if best is None:
        raise RuntimeError("No se ha podido calcular orientación: ninguna escala válida para template matching")

    best["scales_valid"] = scales_valid
    best["scales_tested"] = scales_tested
    return best


def dibujar_debug_orientacion_rapida(image, detection, text, output_path):
    debug = image.copy()
    box = detection.get("box") or [0, 0, 0, 0]
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 255), 3)
    cv2.putText(
        debug,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    escribir_imagen_atomica(output_path, debug)


def deber_recalcular_orientacion(args, frame_idx, orientation_state):
    mode = getattr(args, "orientation_mode", "each_frame")

    if args.no_orientation or mode == "disabled":
        return False

    if not orientation_state.get("selected_variant"):
        return True

    if mode == "each_frame":
        return True

    if mode == "first_frame":
        return False

    if mode == "every_n_frames":
        every_n = max(1, int(getattr(args, "orientation_every_n", 10) or 10))
        return (frame_idx - 1) % every_n == 0

    return True


def orientar_frame_optimizado(corrected, orientation_template, args, frame_idx, orientation_state, orientation_debug_path):
    """Aplica orientación rápida y reutilizable.

    Modos:
    - disabled/no-orientation: no corrige orientación.
    - each_frame: busca la orientación en todos los frames.
    - first_frame: busca una vez y reutiliza.
    - every_n_frames: recalcula cada N frames y reutiliza entre medias.
    """
    if args.no_orientation or getattr(args, "orientation_mode", "each_frame") == "disabled" or orientation_template is None:
        return corrected, 0.0, None, None

    t0 = time.perf_counter()
    recalcular = deber_recalcular_orientacion(args, frame_idx, orientation_state)

    if not recalcular and orientation_state.get("selected_variant"):
        variant = orientation_state["selected_variant"]
        oriented = aplicar_orientacion(corrected, variant)
        elapsed = time.perf_counter() - t0
        info = {
            "selected_variant": variant,
            "score": orientation_state.get("score", ""),
            "scale": orientation_state.get("scale", ""),
            "quadrant": orientation_state.get("quadrant", ""),
            "elapsed_seconds": elapsed,
            "reused": True,
            "mode": getattr(args, "orientation_mode", "each_frame"),
        }
        return oriented, elapsed, info, None

    variants = normalizar_lista_variantes(getattr(args, "orientation_variants", ""))
    all_results = []
    best = None
    early_stop_score = float(getattr(args, "orientation_early_stop_score", 0.0) or 0.0)

    for variant in variants:
        candidate_image = aplicar_orientacion(corrected, variant)
        det = buscar_template_multiescala(candidate_image, orientation_template, args)
        det["variant"] = variant
        all_results.append(det)

        if best is None or det["score_total"] > best["score_total"]:
            best = det

        if early_stop_score > 0 and det["score"] >= early_stop_score:
            best = det
            break

    if best is None:
        raise RuntimeError("No se ha podido determinar la orientación")

    if best["score"] < args.orientation_min_score and not args.allow_low_orientation_score:
        raise RuntimeError(
            f"Orientación no fiable: score={best['score']:.3f} < min_score={args.orientation_min_score:.3f}"
        )

    variant = best["variant"]
    oriented = aplicar_orientacion(corrected, variant)
    elapsed = time.perf_counter() - t0

    orientation_state["selected_variant"] = variant
    orientation_state["score"] = best["score"]
    orientation_state["scale"] = best["scale"]
    orientation_state["quadrant"] = best["quadrant"]

    info = {
        "selected_variant": variant,
        "score": best["score"],
        "scale": best["scale"],
        "quadrant": best["quadrant"],
        "elapsed_seconds": elapsed,
        "reused": False,
        "mode": getattr(args, "orientation_mode", "each_frame"),
        "variants_tested": len(all_results),
        "downscale_width": getattr(args, "orientation_downscale_width", 0),
        "early_stop_score": early_stop_score,
    }

    text = (
        f"{variant} | score={best['score']:.3f} | scale={best['scale']:.2f} | "
        f"q={best['quadrant']} | t={elapsed:.2f}s"
    )
    dibujar_debug_orientacion_rapida(oriented, best, text, orientation_debug_path)

    serializable_results = []
    for r in all_results:
        serializable_results.append({
            "variant": r["variant"],
            "score": r["score"],
            "score_total": r["score_total"],
            "scale": r["scale"],
            "quadrant": r["quadrant"],
            "scales_valid": r["scales_valid"],
            "scales_tested": r["scales_tested"],
        })

    return oriented, elapsed, info, serializable_results

def procesar_frame(
    frame,
    frame_idx,
    args,
    dirs,
    model,
    reference,
    orientation_template,
    out_width,
    out_height,
    run_id,
    orientation_state,
):
    total_t0 = time.perf_counter()
    timestamp_iso = datetime.now().isoformat(timespec="milliseconds")

    stem = crear_stem(args, run_id, frame_idx)
    paths = crear_rutas_frame(dirs, stem)
    latest_paths = crear_rutas_latest(dirs)

    raw_path = paths["raw"]
    corrected_path = paths["corrected"]
    overlay_path = paths["overlay"]
    failures_path = paths["failures"]
    components_csv_path = paths["components_csv"]
    comparison_csv_path = paths["comparison_csv"]
    json_path = paths["json"]

    mask_debug_path = paths["mask_debug"]
    homography_debug_path = paths["homography_debug"]
    orientation_debug_path = paths["orientation_debug"]

    escribir_imagen_atomica(raw_path, frame)
    copiar_archivo_atomico(raw_path, latest_paths["raw"])

    hom_t0 = time.perf_counter()

    hom = calcular_homografia(
        image=frame,
        out_width=out_width,
        out_height=out_height,
        min_area_ratio=args.min_area_ratio,
        side_frac=args.side_frac,
        homography_method=args.homography_method,
        reject_mask_touch_border=not args.allow_mask_touch_border,
        border_margin_px=args.border_margin_px,
        border_min_green_pixels=args.border_min_green_pixels,
    )

    homography_time = time.perf_counter() - hom_t0

    escribir_imagen_atomica(mask_debug_path, hom["mask"])

    dibujar_debug_homografia(
        image=frame,
        principal=hom["principal"],
        hull=hom["hull"],
        box=hom["box"],
        corners_raw=hom["corners_raw"],
        corners_ordered=hom["corners_ordered"],
        output_path=homography_debug_path,
        method=hom["method"],
        lados_pts=hom["lados_pts"],
        lineas=hom["lineas"],
    )

    corrected = hom["corrected"]

    corrected, orientation_time, orientation_info, orientation_all_results = orientar_frame_optimizado(
        corrected=corrected,
        orientation_template=orientation_template,
        args=args,
        frame_idx=frame_idx,
        orientation_state=orientation_state,
        orientation_debug_path=orientation_debug_path,
    )

    escribir_imagen_atomica(corrected_path, corrected)
    copiar_archivo_atomico(corrected_path, latest_paths["corrected"])

    yolo_t0 = time.perf_counter()

    results = model.predict(
        source=corrected,
        imgsz=args.imgsz,
        conf=args.conf,
        verbose=False,
        save=False,
        project=str(dirs["yolo_runs"]),
        name=stem,
        exist_ok=True,
    )

    yolo_time = time.perf_counter() - yolo_t0

    result = results[0]

    detections = result_to_detections(
        result=result,
        corrected_frame=corrected,
        model=model,
        class_map=reference["class_map"],
    )

    escribir_componentes_csv(components_csv_path, detections)

    compare_t0 = time.perf_counter()

    comparison_rows = comparar_una_imagen(
        reference_boxes=reference["boxes"],
        detections=detections,
        match_by=args.match_by,
        min_iou=args.min_iou,
        max_center_distance=args.max_center_distance,
        max_center_distance_relaxed=args.max_center_distance_relaxed,
    )

    image_summary = resumen_rows(comparison_rows)

    escribir_csv(comparison_csv_path, comparison_rows)
    dibujar_overlay(corrected_path, comparison_rows, overlay_path, image_summary)

    # En algunas versiones de dibujar_overlay se genera también el overlay de fallos
    # en overlay_failures/. Si no aparece, usamos el overlay completo como fallback
    # para que la GUI siempre tenga una imagen que mostrar y el histórico quede completo.
    if not failures_path.exists() and overlay_path.exists():
        copiar_archivo_atomico(overlay_path, failures_path)

    compare_time = time.perf_counter() - compare_t0

    total_time = time.perf_counter() - total_t0

    data = {
        "run_id": run_id,
        "frame_idx": frame_idx,
        "timestamp": timestamp_iso,
        "status": image_summary["status"],
        "summary": image_summary,
        "paths": {
            "raw": str(raw_path),
            "corrected": str(corrected_path),
            "overlay": str(overlay_path),
            "overlay_failures": str(failures_path),
            "components_csv": str(components_csv_path),
            "comparison_csv": str(comparison_csv_path),
            "json": str(json_path),
            "mask_debug": str(mask_debug_path),
            "homography_debug": str(homography_debug_path),
            "orientation_debug": str(orientation_debug_path) if orientation_template is not None else None,
        },
        "latest_paths": {
            "raw": str(latest_paths["raw"]),
            "corrected": str(latest_paths["corrected"]),
            "overlay": str(latest_paths["overlay"]),
            "overlay_failures": str(latest_paths["failures"]),
            "components_csv": str(latest_paths["components_csv"]),
            "comparison_csv": str(latest_paths["comparison_csv"]),
            "json": str(latest_paths["json"]),
        },
        "timing": {
            "homography_seconds": homography_time,
            "orientation_seconds": orientation_time,
            "yolo_seconds": yolo_time,
            "comparison_seconds": compare_time,
            "total_seconds": total_time,
        },
        "homography": {
            "method": hom["method"],
            "corners_ordered": hom["corners_ordered"].tolist(),
            "mask_border_check": hom["border_info"],
        },
        "orientation": orientation_info,
        "orientation_all_results": orientation_all_results,
        "detections_count": len(detections),
        "params": {
            "component_model": args.component_model,
            "conf": args.conf,
            "max_center_distance": args.max_center_distance,
            "max_center_distance_relaxed": args.max_center_distance_relaxed,
        },
    }

    guardar_json(json_path, data)

    # Actualizamos latest al final de cada frame, cuando todos los artefactos únicos
    # ya existen. Esto evita que la GUI registre un frame con imágenes incompletas.
    actualizar_latest(paths, latest_paths)

    return {
        "run_id": run_id,
        "frame_idx": frame_idx,
        "timestamp": timestamp_iso,
        "status": image_summary["status"],
        "ok": image_summary["ok"],
        "missing": image_summary["missing"],
        "misplaced": image_summary["misplaced"],
        "extra": image_summary["extra"],
        "detections": len(detections),
        "raw_path": raw_path,
        "corrected_path": corrected_path,
        "overlay_path": overlay_path,
        "failures_path": failures_path,
        "components_csv_path": components_csv_path,
        "comparison_csv_path": comparison_csv_path,
        "json_path": json_path,
        "mask_debug_path": mask_debug_path,
        "homography_debug_path": homography_debug_path,
        "orientation_debug_path": orientation_debug_path if orientation_template is not None else "",
        "homography_time": homography_time,
        "orientation_time": orientation_time,
        "yolo_time": yolo_time,
        "comparison_time": compare_time,
        "total_time": total_time,
    }

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline en tiempo real: cámara → homografía → YOLO → comparación referenceBoard → CSV + imagen."
    )

    parser.add_argument("--camera-source", default="0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--orientation-template", default=None)
    parser.add_argument("--no-orientation", action="store_true")

    parser.add_argument("--component-model", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.49)

    parser.add_argument("--homography-method", choices=["box", "lines", "hough"], default="hough")
    parser.add_argument("--min-area-ratio", type=float, default=0.02)
    parser.add_argument("--side-frac", type=float, default=0.18)

    parser.add_argument("--allow-mask-touch-border", action="store_true")
    parser.add_argument("--border-margin-px", type=int, default=3)
    parser.add_argument("--border-min-green-pixels", type=int, default=20)

    parser.add_argument("--orientation-expected-quadrant", choices=["tl", "tr", "br", "bl"], default=None)
    parser.add_argument("--orientation-min-score", type=float, default=0.45)
    parser.add_argument("--orientation-min-scale", type=float, default=0.55)
    parser.add_argument("--orientation-max-scale", type=float, default=0.80)
    parser.add_argument("--orientation-scale-step", type=float, default=0.03)
    parser.add_argument("--orientation-mode", choices=["each_frame", "first_frame", "every_n_frames", "disabled"], default="each_frame")
    parser.add_argument("--orientation-every-n", type=int, default=10)
    parser.add_argument("--orientation-variants", default="normal,rot180,flip_horizontal,flip_vertical")
    parser.add_argument("--orientation-early-stop-score", type=float, default=0.0)
    parser.add_argument("--orientation-downscale-width", type=int, default=0)
    parser.add_argument("--allow-low-orientation-score", action="store_true")

    parser.add_argument("--match-by", choices=["name", "id"], default="name")
    parser.add_argument("--min-iou", type=float, default=0.20)
    parser.add_argument("--max-center-distance", type=float, default=0.035)
    parser.add_argument("--max-center-distance-relaxed", type=float, default=0.060)

    parser.add_argument("--interval", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--warmup-frames", type=int, default=5)

    parser.add_argument("--camera-flush-frames", type=int, default=8)
    parser.add_argument("--camera-flush-seconds", type=float, default=0.25)
    parser.add_argument("--no-camera-flush", action="store_true")

    parser.add_argument("--camera-width", type=int, default=0)
    parser.add_argument("--camera-height", type=int, default=0)

    parser.add_argument("--save-history", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dirs = crear_carpetas(output_dir)

    summary_csv_path = output_dir / "summary_realtime.csv"

    summary_fieldnames = [
        "run_id",
        "frame_idx",
        "timestamp",
        "status",
        "ok",
        "missing",
        "misplaced",
        "extra",
        "detections",
        "capture_time_s",
        "camera_flush_frames",
        "camera_flush_time_s",
        "homography_time_s",
        "orientation_time_s",
        "yolo_time_s",
        "comparison_time_s",
        "total_time_s",
        "raw_image",
        "corrected_image",
        "failures_image",
        "overlay_image",
        "overlay",
        "homography_debug",
        "orientation_debug",
        "mask_debug",
        "components_csv",
        "comparison_csv",
        "json_file",
        "error_file",
        "message",
    ]

    out_width, out_height = cargar_tamano_desde_config(args.config)

    print("")
    print("Cargando referencia:")
    print(f"  {args.reference_dir}")

    reference = cargar_referencia(Path(args.reference_dir))

    print(f"  cajas referencia: {len(reference['boxes'])}")
    print(f"  clases:           {len(reference['class_map'])}")

    orientation_template = None

    if not args.no_orientation and args.orientation_mode != "disabled":
        if args.orientation_template is None:
            raise RuntimeError("Se ha pedido orientación, pero no se ha indicado --orientation-template")

        orientation_template_path = Path(args.orientation_template)

        if not orientation_template_path.exists():
            raise RuntimeError(f"No existe orientation-template: {orientation_template_path}")

        orientation_template = cv2.imread(str(orientation_template_path))

        if orientation_template is None:
            raise RuntimeError(f"No se pudo abrir orientation-template: {orientation_template_path}")

    print("")
    print("Cargando modelo YOLO:")
    print(f"  {args.component_model}")

    model = YOLO(args.component_model, task="detect")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    source = parse_camera_source(args.camera_source)

    print("")
    print("Abriendo cámara:")
    print(f"  source: {source}")

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara/fuente: {args.camera_source}")

    try_set_camera_low_buffer(cap)

    if args.camera_width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)

    if args.camera_height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)

    for _ in range(max(0, args.warmup_frames)):
        cap.read()

    print("")
    print("Pipeline en marcha.")
    print("Pulsa Ctrl+C para parar.")
    print("")
    print(f"  run-id:                      {run_id}")
    print(f"  output-dir:                  {output_dir}")
    print(f"  reference-dir:               {args.reference_dir}")
    print(f"  config:                      {args.config}")
    print(f"  component-model:             {args.component_model}")
    print(f"  debug-dir:                   {dirs['debug']}")
    print(f"  save-history:                {args.save_history}")
    print(f"  interval:                    {args.interval}s")
    print(f"  camera-flush:                {not args.no_camera_flush}")
    print(f"  camera-flush-frames:         {args.camera_flush_frames}")
    print(f"  camera-flush-seconds:        {args.camera_flush_seconds}s")
    print(f"  duration:                    {args.duration}s")
    print(f"  limit:                       {args.limit}")
    print(f"  orientation-mode:            {args.orientation_mode}")
    print(f"  orientation-every-n:         {args.orientation_every_n}")
    print(f"  orientation-variants:        {args.orientation_variants}")
    print(f"  orientation-scale-range:     {args.orientation_min_scale}-{args.orientation_max_scale} step {args.orientation_scale_step}")
    print(f"  orientation-early-stop:      {args.orientation_early_stop_score}")
    print(f"  orientation-downscale-width: {args.orientation_downscale_width}")
    print(f"  homography-method:           {args.homography_method}")
    print(f"  conf:                        {args.conf}")
    print(f"  max-center-distance:         {args.max_center_distance}")
    print(f"  max-center-distance-relaxed: {args.max_center_distance_relaxed}")
    print("")

    start_time = time.perf_counter()
    frame_idx = 0
    orientation_state = {
        "selected_variant": None,
        "score": None,
        "scale": None,
        "quadrant": None,
    }

    # Control estricto del intervalo.
    # Si interval=30, no se inicia la siguiente captura/procesado hasta que
    # hayan pasado 30 segundos desde el inicio de la captura anterior.
    # La primera captura es inmediata. Si el procesado tarda más que el intervalo,
    # la siguiente captura puede empezar inmediatamente porque el intervalo ya ha pasado.
    next_capture_time = start_time

    try:
        while not STOP_REQUESTED:
            now = time.perf_counter()

            if args.duration > 0 and (now - start_time) >= args.duration:
                break

            if args.limit > 0 and frame_idx >= args.limit:
                break

            if args.interval > 0 and now < next_capture_time:
                sleep_time = min(0.1, next_capture_time - now)
                time.sleep(sleep_time)
                continue

            loop_t0 = time.perf_counter()

            capture_t0 = time.perf_counter()

            if args.no_camera_flush:
                ret, frame = cap.read()
                camera_flush_frames = 0
                camera_flush_time = 0.0
            else:
                ret, frame, camera_flush_frames, camera_flush_time = capture_fresh_frame(
                    cap,
                    flush_frames=args.camera_flush_frames,
                    flush_seconds=args.camera_flush_seconds,
                )

            capture_time = time.perf_counter() - capture_t0

            if args.interval > 0:
                next_capture_time = loop_t0 + args.interval

            if not ret or frame is None:
                print("No se pudo capturar frame.")
                time.sleep(0.2)
                continue

            frame_idx += 1

            try:
                result = procesar_frame(
                    frame=frame,
                    frame_idx=frame_idx,
                    args=args,
                    dirs=dirs,
                    model=model,
                    reference=reference,
                    orientation_template=orientation_template,
                    out_width=out_width,
                    out_height=out_height,
                    run_id=run_id,
                    orientation_state=orientation_state,
                )

                append_csv(summary_csv_path, summary_fieldnames, {
                    "run_id": result["run_id"],
                    "frame_idx": frame_idx,
                    "timestamp": result["timestamp"],
                    "status": result["status"],
                    "ok": result["ok"],
                    "missing": result["missing"],
                    "misplaced": result["misplaced"],
                    "extra": result["extra"],
                    "detections": result["detections"],
                    "capture_time_s": f"{capture_time:.3f}",
                    "camera_flush_frames": camera_flush_frames,
                    "camera_flush_time_s": f"{camera_flush_time:.3f}",
                    "homography_time_s": f"{result['homography_time']:.3f}",
                    "orientation_time_s": f"{result['orientation_time']:.3f}",
                    "yolo_time_s": f"{result['yolo_time']:.3f}",
                    "comparison_time_s": f"{result['comparison_time']:.3f}",
                    "total_time_s": f"{result['total_time']:.3f}",
                    "raw_image": str(result["raw_path"]),
                    "corrected_image": str(result["corrected_path"]),
                    "failures_image": str(result["failures_path"]),
                    "overlay_image": str(result["overlay_path"]),
                    "overlay": str(result["overlay_path"]),
                    "homography_debug": str(result["homography_debug_path"]),
                    "orientation_debug": str(result["orientation_debug_path"]),
                    "mask_debug": str(result["mask_debug_path"]),
                    "components_csv": str(result["components_csv_path"]),
                    "comparison_csv": str(result["comparison_csv_path"]),
                    "json_file": str(result["json_path"]),
                    "error_file": "",
                    "message": "",
                })

                print(
                    f"[{frame_idx:06d}] {result['status']} | "
                    f"OK={result['ok']} "
                    f"MISSING={result['missing']} "
                    f"MISPLACED={result['misplaced']} "
                    f"EXTRA={result['extra']} | "
                    f"cap={capture_time:.3f}s "
                    f"flush={camera_flush_frames}/{camera_flush_time:.3f}s "
                    f"hom={result['homography_time']:.3f}s "
                    f"ori={result['orientation_time']:.3f}s "
                    f"yolo={result['yolo_time']:.3f}s "
                    f"cmp={result['comparison_time']:.3f}s "
                    f"total={result['total_time']:.3f}s"
                )

                print(f"    overlay:     {result['overlay_path']}")
                print(f"    homography:  {result['homography_debug_path']}")
                if result["orientation_debug_path"]:
                    print(f"    orientation: {result['orientation_debug_path']}")

            except Exception as e:
                status = "SKIP" if "Imagen descartada" in str(e) else "FAIL"

                error_stem = crear_stem(args, run_id, frame_idx)

                failed_path = dirs["failed"] / f"{error_stem}_error.txt"
                raw_failed_path = dirs["failed"] / f"{error_stem}_raw.jpg"
                latest_failed_path = dirs["failed"] / "latest_error.txt"
                latest_failed_raw_path = dirs["failed"] / "latest_raw.jpg"

                escribir_imagen_atomica(raw_failed_path, frame)
                copiar_archivo_atomico(raw_failed_path, latest_failed_raw_path)

                failed_path.parent.mkdir(parents=True, exist_ok=True)
                with open(failed_path, "w", encoding="utf-8") as f:
                    f.write(str(e))
                    f.write("\n")
                copiar_archivo_atomico(failed_path, latest_failed_path)

                append_csv(summary_csv_path, summary_fieldnames, {
                    "run_id": run_id,
                    "frame_idx": frame_idx,
                    "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    "status": status,
                    "ok": "",
                    "missing": "",
                    "misplaced": "",
                    "extra": "",
                    "detections": "",
                    "capture_time_s": f"{capture_time:.3f}",
                    "camera_flush_frames": camera_flush_frames,
                    "camera_flush_time_s": f"{camera_flush_time:.3f}",
                    "homography_time_s": "",
                    "orientation_time_s": "",
                    "yolo_time_s": "",
                    "comparison_time_s": "",
                    "total_time_s": "",
                    "raw_image": str(raw_failed_path),
                    "corrected_image": "",
                    "failures_image": "",
                    "overlay_image": "",
                    "overlay": "",
                    "homography_debug": "",
                    "orientation_debug": "",
                    "mask_debug": "",
                    "components_csv": "",
                    "comparison_csv": "",
                    "json_file": "",
                    "error_file": str(failed_path),
                    "message": str(e),
                })

                print(f"[{frame_idx:06d}] {status}: {e}")

            # El intervalo se controla al inicio del bucle mediante next_capture_time.
            # No dormimos aquí para evitar doble espera y para que la parada responda rápido.

    finally:
        cap.release()

    total_elapsed = time.perf_counter() - start_time

    print("")
    print("Pipeline terminado.")
    print(f"Frames procesados: {frame_idx}")
    print(f"Tiempo total:      {total_elapsed:.3f}s")
    print(f"Resumen CSV:       {summary_csv_path}")
    print(f"Última imagen:     {dirs['overlay'] / 'latest_result.jpg'}")
    print(f"Últimos fallos:    {dirs['overlay_failures'] / 'latest_failures.jpg'}")
    print("")


if __name__ == "__main__":
    main()
