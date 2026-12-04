import argparse
import logging
import os
import re
import warnings
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from threading import Lock
from time import perf_counter

warnings.filterwarnings("ignore")

import torch
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

logger = logging.getLogger(__name__)
STATS_FILENAME = "GDino-Detection-Stats.csv"
DEFAULT_MIN_SIZE_RATIO = 0.03
DEFAULT_MAX_SIZE_RATIO = 0.15
DEFAULT_IOU_THRESHOLD = 0.4


def _path_key(path):
    return os.path.normcase(os.path.abspath(path))


def _image_basename(path):
    return os.path.splitext(os.path.basename(path))[0]


def _box_area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def _load_detection_stats(stats_path):
    try:
        stats = pd.read_csv(stats_path, dtype=str, keep_default_na=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None

    if "filename" not in stats.columns:
        raise ValueError(f"Missing filename column in {stats_path}")
    return stats


def _backup_detection_stats(stats_path):
    if os.path.isfile(stats_path):
        with open(stats_path, "rb") as source, NamedTemporaryFile(
            dir=os.path.dirname(stats_path), prefix=f"{STATS_FILENAME}.", suffix=".bak", delete=False,
        ) as backup:
            copyfileobj(source, backup)
        logger.info("Backed up detection statistics to %s", backup.name)


def _save_detection_stats(stats_path, stats):
    temp_stats = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=os.path.dirname(stats_path), suffix=".tmp", delete=False,
    )
    try:
        with temp_stats:
            stats.to_csv(temp_stats, index=False)
        os.replace(temp_stats.name, stats_path)
    finally:
        if os.path.exists(temp_stats.name):
            os.unlink(temp_stats.name)


class Detection:
    def __init__(self, image_paths, output_dir, model_id="IDEA-Research/grounding-dino-base", dino_prompt="a beetle.", metadata_file=None):
        self.image_paths = image_paths
        self.output_dir = output_dir
        self.model_id = model_id
        self.dino_prompt = dino_prompt
        self.metadata_file = metadata_file
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        # Share the processors and run one model call at a time.
        self._inference_lock = Lock()
        self.df = self._load_metadata() if metadata_file else None
        logger.info("Loading Grounding DINO model %s on %s", model_id, self.device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        logger.info("Grounding DINO is ready")
        self.llava_processor, self.llava_model = self.setup_llava_model()
        self.imagenet_mean = [123.675, 116.28, 103.53]
        
    def setup_llava_model(self):
        model_name = "llava-hf/llava-v1.6-mistral-7b-hf"
        logger.info("Loading LLaVA model %s on %s", model_name, self.device)
        processor = LlavaNextProcessor.from_pretrained(model_name, use_fast=True)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(self.device)
        logger.info("LLaVA is ready")
        return processor, model

    def _load_metadata(self):
        logger.info("Loading ground-truth metadata from %s", self.metadata_file)
        if self.metadata_file.endswith('.csv'):
            df = pd.read_csv(self.metadata_file)
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        elif self.metadata_file.endswith('.json'):
            df = pd.read_json(self.metadata_file)
        else:
            raise ValueError("Metadata file must be CSV or JSON")
        logger.info("Loaded %d metadata rows", len(df))
        return df

    def compute_iou(self, box1, box2):
        x1, y1, x2, y2 = box1
        x1g, y1g, x2g, y2g = box2
        xi1 = max(x1, x1g)
        yi1 = max(y1, y1g)
        xi2 = min(x2, x2g)
        yi2 = min(y2, y2g)
        inter_width = max(0, xi2 - xi1)
        inter_height = max(0, yi2 - yi1)
        intersection = inter_width * inter_height
        union = _box_area(box1) + _box_area(box2) - intersection
        return intersection / union if union > 0 else 0

    def compute_containment_ratio(self, small_box, large_box):
        sx1, sy1, sx2, sy2 = small_box
        lx1, ly1, lx2, ly2 = large_box
        xi1 = max(sx1, lx1)
        yi1 = max(sy1, ly1)
        xi2 = min(sx2, lx2)
        yi2 = min(sy2, ly2)
        inter_width = max(0, xi2 - xi1)
        inter_height = max(0, yi2 - yi1)
        intersection = inter_width * inter_height
        small_area = _box_area(small_box)
        return intersection / small_area if small_area > 0 else 0

    def _is_containment_duplicate(self, box1, box2, containment_threshold=0.6, size_ratio_threshold=0.75):
        area1 = _box_area(box1)
        area2 = _box_area(box2)
        if area1 > area2:
            box1, box2 = box2, box1
            area1, area2 = area2, area1
        return (
            area1 < area2 * size_ratio_threshold
            and self.compute_containment_ratio(box1, box2) > containment_threshold
        )

    def filter_contained_boxes(self, detections, containment_threshold=0.6, size_ratio_threshold=0.75):
        if len(detections) <= 1:
            return detections

        # Check the larger boxes first so a high score on a small box cannot hide containment.
        by_area = sorted(enumerate(detections), key=lambda item: _box_area(item[1]["box"]), reverse=True)
        keep = []
        for index, detection in by_area:
            if not any(
                self._is_containment_duplicate(detection["box"], kept["box"], containment_threshold, size_ratio_threshold)
                for _, kept in keep
            ):
                keep.append((index, detection))

        keep.sort(key=lambda item: (-item[1]["score"], item[0]))
        return [detection for _, detection in keep]

    def filter_overlapping_boxes(self, detections, iou_threshold=DEFAULT_IOU_THRESHOLD):
        if len(detections) <= 1:
            return detections
        sorted_detections = sorted(detections, key=lambda x: x['score'], reverse=True)
        keep = []
        for detection in sorted_detections:
            box = detection['box']
            should_keep = True
            for kept_detection in keep:
                kept_box = kept_detection['box']
                if self.compute_iou(box, kept_box) > iou_threshold:
                    should_keep = False
                    break
            if should_keep:
                keep.append(detection)
        return keep

    def _filter_duplicate_boxes(self, detections, previous=()):
        if previous:
            previous_boxes = [detection["box"] for detection in previous]
            detections = [
                detection for detection in detections
                if not any(
                    self.compute_iou(detection["box"], box) > DEFAULT_IOU_THRESHOLD
                    or self._is_containment_duplicate(detection["box"], box)
                    for box in previous_boxes
                )
            ]
        return self.filter_contained_boxes(self.filter_overlapping_boxes(detections))
    
    def extract_ground_truth(self, image_path):
        if self.df is None:
            return None
        base_name = os.path.basename(image_path)
        image_rows = self.df[self.df['imageID'] == base_name]
        if not image_rows.empty:
            val = image_rows['NumberOfBeetlesInTray'].iloc[0]
            if np.isinf(val):
                val = np.nan
            if pd.notna(val):
                return int(val)
            else:
                return None
        return None

    def whiteout_boxes(self, image, boxes):
        image_np = np.array(image)
        for box in boxes:
            x1, y1, x2, y2 = [int(coord) for coord in box]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(image_np.shape[1], x2), min(image_np.shape[0], y2)
            image_np[y1:y2, x1:x2, :] = self.imagenet_mean
        return Image.fromarray(image_np.astype(np.uint8))

    def get_bounding_region(self, boxes, image_width, image_height, padding=50):
        if not boxes:
            return 0, 0, image_width, image_height
        x1s = [box[0] for box in boxes]
        y1s = [box[1] for box in boxes]
        x2s = [box[2] for box in boxes]
        y2s = [box[3] for box in boxes]
        x1 = max(0, min(x1s) - padding)
        y1 = max(0, min(y1s) - padding)
        x2 = min(image_width, max(x2s) + padding)
        y2 = min(image_height, max(y2s) + padding)
        return x1, y1, x2, y2

    def _predict_boxes(self, image, text, threshold):
        with self._inference_lock, torch.no_grad():
            inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            detections = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=threshold,
                target_sizes=[image.size[::-1]],
            )
            return [
                (box, score)
                for result in detections
                for box, score in zip(result["boxes"].tolist(), result["scores"].tolist())
            ]

    def count_x_in_image(self, image):
        logger.info("Running LLaVA beetle presence check")
        try:
            long_side = 336
            w, h = image.size
            
            if w >= h:
                new_w = long_side
                new_h = round(h * long_side / w)
            else:
                new_h = long_side
                new_w = round(w * long_side / h)
            resized_image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Can you see any Beetles in this image? Please look at the image carefully and provide only the 'YES' or 'NO' answer."}
                    ],
                },
            ]
            with self._inference_lock, torch.no_grad():
                prompt = self.llava_processor.apply_chat_template(conversation, add_generation_prompt=True)
                inputs = self.llava_processor(text=prompt, images=resized_image, return_tensors="pt").to(self.device)
                output = self.llava_model.generate(**inputs, max_new_tokens=100, do_sample=False)
                response = self.llava_processor.decode(output[0], skip_special_tokens=True)
            assistant_response = response.split("ASSISTANT:")[-1].strip()
            answer = assistant_response.split()[-1]
            logger.info("LLaVA presence check returned %s", answer)
            return answer
        except Exception:
            logger.exception("LLaVA processing failed. Using NO for the presence check.")
            return "NO"  # Default to NO on error to avoid blocking automation

    def _detect_image(
        self, image_number, image_path, actual_count, *, text, threshold, min_size_ratio, max_size_ratio
    ):
        logger.info("Processing image %d (%s)", image_number, image_path)
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        img_width, img_height = image.size
        logger.debug("Image dimensions %d x %d", img_width, img_height)
        img_area = img_width * img_height
        base_name = _image_basename(image_path)
        actual_display = actual_count if actual_count is not None else "N/A"
        all_filtered_boxes = []
        current_image = image.copy()
        region = None
        check_flag = 0
        merge_flag = 0

        # Initial Grounding DINO run
        logger.info("Running initial Grounding DINO pass")
        candidates = self._predict_boxes(current_image, text, threshold)
        filtered_boxes = []
        for box, score in candidates:
            x1, y1, x2, y2 = box
            box_area = (x2 - x1) * (y2 - y1)
            size_ratio = box_area / img_area
            if min_size_ratio <= size_ratio <= max_size_ratio:
                filtered_boxes.append({'box': box, 'score': score, 'size_ratio': size_ratio})
        logger.debug(
            "Initial pass returned %d candidate boxes and %d passed the size filter",
            len(candidates), len(filtered_boxes),
        )
        filtered_boxes = self._filter_duplicate_boxes(filtered_boxes)
        all_filtered_boxes.extend(filtered_boxes)
        detected_count = len(all_filtered_boxes)
        logger.info("Initial pass kept %d boxes (ground truth %s)", detected_count, actual_display)

        # Whiteout detected boxes
        if filtered_boxes:
            current_image = self.whiteout_boxes(current_image, [det['box'] for det in filtered_boxes])
            region = self.get_bounding_region([det['box'] for det in filtered_boxes], img_width, img_height)

        if actual_count is not None:
            retry = 0
            while detected_count < actual_count:
                retry += 1
                logger.info(
                    "Running Grounding DINO retry %d (detected %d of %d)",
                    retry, detected_count, actual_count,
                )
                if region:
                    logger.debug("Searching masked region %s", region)
                    x1, y1, x2, y2 = region
                    region_image = current_image.crop((x1, y1, x2, y2))
                else:
                    logger.debug("Searching the full masked image")
                    region_image = current_image
                candidates = self._predict_boxes(region_image, text, threshold)
                new_boxes = []
                for box, score in candidates:
                    x1_b, y1_b, x2_b, y2_b = box
                    box_area = (x2_b - x1_b) * (y2_b - y1_b)
                    size_ratio = box_area / img_area
                    if size_ratio <= max_size_ratio:
                        if region:
                            x1_b += x1
                            x2_b += x1
                            y1_b += y1
                            y2_b += y1
                        new_boxes.append({
                            'box': [x1_b, y1_b, x2_b, y2_b],
                            'score': score,
                            'size_ratio': size_ratio
                        })
                logger.debug(
                    "Retry %d returned %d candidate boxes and %d passed the size filter",
                    retry, len(candidates), len(new_boxes),
                )
                new_boxes = self._filter_duplicate_boxes(new_boxes, previous=all_filtered_boxes)
                if not new_boxes:
                    logger.info("Retry %d kept no new boxes. Stopping retries.", retry)
                    break
                all_filtered_boxes.extend(new_boxes)
                detected_count = len(all_filtered_boxes)
                logger.info(
                    "Retry %d added %d boxes (detected %d of %d)",
                    retry, len(new_boxes), detected_count, actual_count,
                )
                current_image = self.whiteout_boxes(current_image, [det['box'] for det in new_boxes])
                region = self.get_bounding_region([det['box'] for det in all_filtered_boxes], img_width, img_height)

            llava_response = self.count_x_in_image(current_image).upper()
            check_flag = int(llava_response == "YES")
            merge_flag = int(detected_count > actual_count and llava_response == "NO")

        detection_coords = [det['box'] for det in all_filtered_boxes]
        count_record = {
            "filename": base_name + ".png",
            "actual": actual_count,
            "detected": detected_count,
            "Check?": check_flag,
            "Merge?": merge_flag,
            "detections": detection_coords
        }

        return image, all_filtered_boxes, count_record

    @contextmanager
    def _save_image_outputs(self, image, base_name, detections):
        crop_dir = os.path.join(self.output_dir, base_name)
        annotated_name = f"{base_name}.png"
        annotated_path = os.path.join(self.output_dir, annotated_name)

        with TemporaryDirectory(dir=self.output_dir, prefix=".detection-") as staging_dir:
            staged_files = []
            img_width, img_height = image.size
            for i, detection in enumerate(detections, 1):
                x1, y1, x2, y2 = [int(coord) for coord in detection["box"]]
                bounds = max(0, x1), max(0, y1), min(img_width, x2), min(img_height, y2)
                filename = f"{base_name}_{i}.png"
                staged_path = os.path.join(staging_dir, f"{filename}.tmp")
                image.crop(bounds).save(staged_path, format="PNG")
                staged_files.append((staged_path, os.path.join(crop_dir, filename)))

            preview_image = image
            if detections:
                preview_image = image.copy()
                draw = ImageDraw.Draw(preview_image)
                for detection in detections:
                    x1, y1, x2, y2 = detection["box"]
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
                    draw.text((x1, y1 - 20), f"{detection['score']:.2f}", fill="red")
            staged_path = os.path.join(staging_dir, f"{annotated_name}.tmp")
            preview_image.save(staged_path, format="PNG")
            staged_files.append((staged_path, annotated_path))

            os.makedirs(crop_dir, exist_ok=True)
            crop_pattern = re.compile(rf"{re.escape(os.path.normcase(base_name))}_[1-9][0-9]*\.png")
            with os.scandir(crop_dir) as entries:
                previous_files = [
                    entry.path for entry in entries
                    if crop_pattern.fullmatch(os.path.normcase(entry.name))
                    and (entry.is_file(follow_symlinks=False) or entry.is_symlink())
                ]
            if os.path.isfile(annotated_path) or os.path.islink(annotated_path):
                previous_files.append(annotated_path)

            # Restore the previous files if publication or the CSV save fails.
            retired_files = []
            with ExitStack() as rollback:
                if previous_files:
                    retired_dir = mkdtemp(dir=self.output_dir, prefix=".detection-old-")
                    rollback.callback(os.rmdir, retired_dir)
                    for path in previous_files:
                        retired_path = os.path.join(retired_dir, f"{os.path.basename(path)}.tmp")
                        os.rename(path, retired_path)
                        rollback.callback(os.rename, retired_path, path)
                        retired_files.append(retired_path)

                for staged_path, output_path in staged_files:
                    os.rename(staged_path, output_path)
                    rollback.callback(os.rename, output_path, staged_path)
                    logger.debug("Saved detection image to %s", output_path)

                yield
                rollback.pop_all()

            if retired_files:
                for path in retired_files:
                    os.unlink(path)
                os.rmdir(retired_dir)

    def _iter_detections(self, detect_image, workers):
        images = enumerate(self.image_paths, start=1)
        if workers == 1:
            for image_number, image_path in images:
                yield detect_image(image_number, image_path, self.extract_ground_truth(image_path))
            return

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="image") as executor:
            pending = OrderedDict()
            # Queue extra jobs while results are collected in input order.
            max_pending = 2 * workers
            try:
                for image_number, image_path in images:
                    output_name = os.path.normcase(_image_basename(image_path))
                    # Images with the same output name must write in input order.
                    while len(pending) >= max_pending or output_name in pending:
                        _, future = pending.popitem(last=False)
                        yield future.result()

                    actual_count = self.extract_ground_truth(image_path)
                    pending[output_name] = executor.submit(detect_image, image_number, image_path, actual_count)

                for future in pending.values():
                    yield future.result()
            finally:
                for future in pending.values():
                    future.cancel()

    def detect_objects(
        self, text=None, threshold=0.2,
        min_size_ratio=DEFAULT_MIN_SIZE_RATIO, max_size_ratio=DEFAULT_MAX_SIZE_RATIO,
        *, workers=1, resume_stats=True,
    ):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if text is None:
            text = self.dino_prompt

        os.makedirs(self.output_dir, exist_ok=True)
        stats_path = os.path.join(self.output_dir, STATS_FILENAME)
        previous_stats = _load_detection_stats(stats_path) if resume_stats else None
        if previous_stats is not None:
            previous_filenames = previous_stats["filename"].map(os.path.normcase)
            logger.info("Loaded %d existing statistics rows from %s", len(previous_stats), stats_path)

        results = {}
        count_records = {}
        updated_filenames = set()
        stats_lock = Lock()
        logger.info("Processing images with up to %d workers", workers)
        logger.debug(
            "Grounding DINO prompt %r, score threshold %.2f, initial minimum box area ratio %g, maximum box area ratio %g",
            text, threshold, min_size_ratio, max_size_ratio,
        )

        def detect_and_save(image_number, image_path, actual_count):
            image_started = perf_counter()
            image, boxes, record = self._detect_image(
                image_number, image_path, actual_count, text=text, threshold=threshold,
                min_size_ratio=min_size_ratio, max_size_ratio=max_size_ratio,
            )
            base_name = _image_basename(image_path)
            with self._save_image_outputs(image, base_name, boxes):
                with stats_lock:
                    if not count_records:
                        _backup_detection_stats(stats_path)

                    filename = os.path.normcase(record["filename"])
                    ordered_records = sorted([*count_records.items(), (image_number, record)])
                    stats_to_save = pd.DataFrame(row for _, row in ordered_records)
                    if previous_stats is not None:
                        kept_stats = previous_stats.loc[~previous_filenames.isin(updated_filenames | {filename})]
                        stats_to_save = pd.concat([kept_stats, stats_to_save], ignore_index=True)
                    _save_detection_stats(stats_path, stats_to_save)
                    count_records[image_number] = record
                    updated_filenames.add(filename)

            actual_display = actual_count if actual_count is not None else "N/A"
            logger.info(
                "Finished %s in %.1fs (ground truth %s, detected %d, check %d, merge %d)",
                base_name, perf_counter() - image_started, actual_display,
                record["detected"], record["Check?"], record["Merge?"],
            )
            return image_path, boxes, record

        for image_path, boxes, _ in self._iter_detections(detect_and_save, workers):
            results[image_path] = boxes

        count_df = pd.DataFrame(count_records[number] for number in sorted(count_records))
        if count_records:
            logger.info("Saved detection statistics to %s", stats_path)
        return results, count_df


def main():
    parser = argparse.ArgumentParser(description="Grounding DINO Object Detection with LLaVA")
    parser.add_argument("--image-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-dir", required=True, help="Directory to save detection results")
    parser.add_argument("--model-id", default="IDEA-Research/grounding-dino-base", help="Model identifier for Grounding DINO")
    parser.add_argument("--dino-prompt", default="a beetle.", help="Prompt for object detection with Grounding DINO")
    parser.add_argument(
        "--min-size-ratio", type=float, default=DEFAULT_MIN_SIZE_RATIO, metavar="FRACTION",
        help="Minimum box area as a fraction of the full image area on the initial pass (default: %(default)s)",
    )
    parser.add_argument(
        "--max-size-ratio", type=float, default=DEFAULT_MAX_SIZE_RATIO, metavar="FRACTION",
        help="Maximum box area as a fraction of the full image area on all passes (default: %(default)s)",
    )
    parser.add_argument("--metadata-file", default="/fs/ess/PAS2136/CarabidImaging/allIndividuals.csv", help="Path to CSV/JSON file with ground truth data")
    parser.add_argument(
        "--limit", type=int, metavar="N",
        help="Process at most N images (sorted by path unless --images is supplied)",
    )
    parser.add_argument(
        "--images", nargs="+", metavar="PATH",
        help="Process these images in the given order, using absolute paths or paths relative to --image-dir",
    )
    parser.add_argument(
        "--start-from", metavar="PATH",
        help="Start at this image and continue with the remaining selected images. "
        "Use the path from the log or a path relative to --image-dir.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Process selected images that are missing from the existing statistics CSV",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of image workers sharing one set of models (default: 1)",
    )
    parser.add_argument(
        "--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args()

    if not 0 < args.max_size_ratio <= 1:
        parser.error("--max-size-ratio must be greater than 0 and at most 1")
    if not 0 <= args.min_size_ratio <= args.max_size_ratio:
        parser.error("--min-size-ratio must be at least 0 and at most --max-size-ratio")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.workers < 1:
        parser.error("--workers must be a positive integer")

    log_prefix = "%(asctime)s %(levelname)s"
    if args.workers > 1:
        log_prefix += " [%(threadName)s]"
    logging.basicConfig(format=f"{log_prefix} %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    logger.setLevel(args.log_level)
    logger.info("Scanning %s for images", args.image_dir)
    image_paths = [
        os.path.join(root, file)
        for root, _, files in os.walk(args.image_dir)
        for file in files
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    if not image_paths:
        parser.error(f"no JPG, JPEG, or PNG images found in {args.image_dir}")

    discovered_paths = image_paths
    if args.images:
        available_paths = {_path_key(path): path for path in image_paths}
        requested_paths = {
            _path_key(os.path.join(args.image_dir, path)): path
            for path in args.images
        }
        missing = [name for path, name in requested_paths.items() if path not in available_paths]
        if missing:
            parser.error(f"images not found under {args.image_dir}: {', '.join(missing)}")
        image_paths = [available_paths[path] for path in requested_paths]

    if args.limit is not None and not args.images:
        image_paths.sort()

    if args.start_from is not None:
        positions = {_path_key(image_path): index for index, image_path in enumerate(image_paths)}
        start_index = positions.get(_path_key(os.path.join(args.image_dir, args.start_from)))
        if start_index is None:
            start_index = positions.get(_path_key(args.start_from))
        if start_index is None:
            parser.error(f"--start-from image is not in the selected images: {args.start_from}")
        logger.info("Starting at %s (skipping %d earlier images)", image_paths[start_index], start_index)
        image_paths = image_paths[start_index:]

    if args.resume:
        stats = _load_detection_stats(os.path.join(args.output_dir, STATS_FILENAME))
        if stats is not None:
            name_counts = Counter(os.path.normcase(f"{_image_basename(path)}.png") for path in discovered_paths)
            saved_names = stats["filename"].map(os.path.normcase)
            completed_names = {name for name in saved_names if name_counts[name] == 1}
            remaining = [
                path for path in image_paths
                if os.path.normcase(f"{_image_basename(path)}.png") not in completed_names
            ]
            logger.info("Skipping %d images with saved statistics", len(image_paths) - len(remaining))
            image_paths = remaining
        if not image_paths:
            logger.info("All selected images already have saved statistics")
            return

    if args.limit is not None:
        image_paths = image_paths[:args.limit]

    logger.info(
        "Selected %d of %d images. Output directory %s", len(image_paths), len(discovered_paths), args.output_dir,
    )

    detector = Detection(
        image_paths=image_paths,
        output_dir=args.output_dir,
        model_id=args.model_id,
        dino_prompt=args.dino_prompt,
        metadata_file=args.metadata_file
    )

    started = perf_counter()
    _, count_df = detector.detect_objects(
        min_size_ratio=args.min_size_ratio, max_size_ratio=args.max_size_ratio, workers=args.workers,
    )
    elapsed = perf_counter() - started
    logger.info("Processed %d images in %.1fs (%.2f images/s)", len(count_df), elapsed, len(count_df) / elapsed)


if __name__ == "__main__":
    main()
