import pandas as pd
import ast
from PIL import Image, ImageDraw, ImageFont
import os
import argparse

def sort_boxes(boxes):
    if not boxes:
        return []

    boxes.sort(key=lambda box: box[1])
    all_rows = []
    current_row = [boxes[0]]

    for i in range(1, len(boxes)):
        current_box = boxes[i]
        prev_box = current_row[-1]

        if current_box[1] < (prev_box[1] + (prev_box[3] - prev_box[1]) * 0.5):
            current_row.append(current_box)
        else:
            all_rows.append(current_row)
            current_row = [current_box]
    all_rows.append(current_row)

    sorted_boxes = []
    for row in all_rows:
        row.sort(key=lambda box: box[0])
        sorted_boxes.extend(row)

    return sorted_boxes

def main(input_dir, output_dir, detection_csv_path, metadata_csv_path, name_field):
    os.makedirs(output_dir, exist_ok=True)

    font = ImageFont.truetype("/usr/share/fonts/truetype/arial/arial.ttf", 100)

    detections_df = pd.read_csv(detection_csv_path)
    metadata_df = pd.read_csv(metadata_csv_path)

    required_metadata_cols = ["imageID", "Order", name_field]
    for col in required_metadata_cols:
        if col not in metadata_df.columns:
            raise ValueError(f"Missing required metadata column: {col}")

    print(f"Finish reading CSVs, processing {len(detections_df)} images...")
    num_images = 0
    num_crops = 0

    for index, row in detections_df.iterrows():
        if row["actual"] != row["detected"]:
            print(f"\nSkipping {row['filename']}: actual != detected")
            continue

        filename = row["filename"]
        detections_str = row["detections"]

        base_filename = os.path.splitext(filename)[0]
        
        image_metadata = metadata_df[
            metadata_df["imageID"].str.replace(r"\.[^.]+$", "", regex=True) == base_filename
        ].copy()

        if image_metadata.empty:
            print(f"\nSkipping {filename}: no metadata rows found")
            continue

        boxes = ast.literal_eval(detections_str)
        sorted_boxes = sort_boxes(boxes)

        if len(sorted_boxes) != len(image_metadata):
            print(f"\nSkipping {filename}: {len(sorted_boxes)} detections but {len(image_metadata)} metadata rows")
            continue

        image_metadata = image_metadata.sort_values("Order")

        image_path = os.path.join(input_dir, filename)
        if not os.path.exists(image_path):
            for file in os.listdir(input_dir):
                if os.path.splitext(filename)[0] == os.path.splitext(file)[0]:
                    image_path = os.path.join(input_dir, file)
                    break
            else:
                print(f"\nCan't find image '{os.path.splitext(filename)[0]}', skip.")
                continue

        original_ext = os.path.splitext(image_path)[1]

        print(f"\nProcessing {index}: {filename}")

        with Image.open(image_path) as img:
            img_to_draw = img.copy()
            draw = ImageDraw.Draw(img_to_draw)

            for i, (box, (_, meta_row)) in enumerate(zip(sorted_boxes, image_metadata.iterrows())):
                label = str(meta_row[name_field])
                output_name = str(meta_row[name_field])

                draw.rectangle(box, outline="red", width=5)
                draw.text((box[0], box[1]), label, fill="red", font=font)

                cropped_image = img.crop(box)
                cropped_image_path = os.path.join(output_dir, f"{output_name}{original_ext}")
                cropped_image.save(cropped_image_path)

                num_crops += 1

            annotated_name = os.path.splitext(filename)[0] + "_annotated" + original_ext
            annotated_path = os.path.join(output_dir, annotated_name)
            img_to_draw.save(annotated_path)

            print(f"-> Annotated image saved.")
            print(f"-> {len(sorted_boxes)} cropped images saved.")

        num_images += 1

    print(f"\nAll done, {num_images} images processed.")
    print(f"{num_crops} cropped images saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop tray detections and name crops using metadata")
    parser.add_argument("--input-dir", default="/Input/Images/Trays", help="Directory containing tray images")
    parser.add_argument("--output-dir", default="/Output/Trays_Cropped", help="Directory to save cropped images")
    parser.add_argument("--detection-csv", default="/Output/GDino-Detection-Stats.csv", help="Path to GDino-Detection-Stats.csv")
    parser.add_argument("--metadata-file", default="/Input/allIndividuals.csv", help="Path to allIndividuals.csv")
    parser.add_argument("--name-field", default="catalogNumber", help="Metadata column to use for cropped image filenames")
    args = parser.parse_args()

    main(args.input_dir, args.output_dir, args.detection_csv, args.metadata_file, args.name_field)