# BeetleFlow: An Integrative Deep Learning Pipeline for Beetle Image Processing [![DOI](https://zenodo.org/badge/1066041497.svg)](https://doi.org/10.5281/zenodo.21251293)

![main figure](assets/pipeline.png)

## 🗓️ TODO
- [ ] Update data source
- [ ] Provide checkpoint downloads
- [ ] Add installation guide

## 📊 Dataset and Checkpoints
Dataset for beetle part segmentation is available [here](data/) (both 5-class and 9-class).

Mask2Former checkpoints for beetle part segmentation are available [here](https://huggingface.co/imageomics/BeetleFlow) (both 5-class and 9-class).

## 🧑‍💻 Usage

### Detection

```bash
python pipeline/1_detection/1_detection_beetles.py \
    --image-dir=/path/to/input/tray/image/dir \
    --output-dir=/path/to/output/dir \
    --metadata-file /path/to/all/individual/metadata.csv
    
python pipeline/1_detection/2_stat_report.py \
    --output-dir=/path/to/output/detections \
    
python pipeline/1_detection/3_crop_all_beetles.py \
    --input-dir=/path/to/input/tray/image/dir \
    --output-dir=/path/to/output/dir \
    --detection-csv=/path/to/output/detections/GDino-Detection-Stats.csv \
    --metadata-file=/path/to/all/individual/metadata.csv \
    --name-field=fieldNameInMetadataForRenamingCroppedImages
```

### Cropping

```bash
python pipeline/2_cropping/1_sort_and_crop.py \
  --input-dir /path/to/input/tray/image/dir \
  --output-dir /path/to/output/dir \
  --csv-file /path/to/output/dir/GDino-Detection-Stats.csv
  
python pipeline/2_cropping/2_match_metadata.py \
  --main-csv-path /path/to/all/individual/metadata.csv \
  --main-folder-path /path/to/output/dir
  
python pipeline/2_cropping/3_check_matching.py \
  --main-folder-path /path/to/output/dir
```

### Segmentation

Download the checkpoints, then run:
```bash
python batch_inference.py \
    --input_dir /path/to/cropped/images/dir \
    --output_dir /path/to/output/dir \
    --model ./checkpoints/5-class # or 9-class
```

## License

Though the code in this repository is shared under an [MIT License](https://github.com/Imageomics/BeetleFlow/blob/main/LICENSE), the data (images) are licensed under [Creative Commons Attribution (CC BY) 4.0](https://creativecommons.org/licenses/by/4.0/). Appropriate citation for images is provided below.

## Acknowledgments

This work was in part conceived at [Funcapalooza](https://github.com/Imageomics/FuncaPalooza-2025).

This work uses data from the [Beetles as Sentinel Taxa: Predicting drought conditions from NEON specimen imagery dataset](https://huggingface.co/datasets/imageomics/sentinel-beetles). If you make use of the data, please be sure to cite the original source:

BibTeX:
```tex
@misc{East-beetles-2025,
  author = {Alyson East and Michael Belitz and Leah Cotton and Jacqueline Dominguez and Isabelle Betancourt and 
    S M Rayeed and Fangxun Liu and David Carlyn and Connor Kilrain and Jiaman Wu and Chandra Earl and Hilmar Lapp 
    and Kayla I. Perry and Charles Stewart and Matthew J. Thompson and Elizabeth G. Campolongo and Wei-Lun Chao and
    Eric R. Sokol and Sydne Record},
  title = {Beetles as Sentinel Taxa: Predicting drought conditions from {NEON} specimen imagery (Revision 5026be7)},
  year = {2026},
  url = {https://huggingface.co/datasets/imageomics/sentinel-beetles},
  doi = {10.57967/hf/8716},
  publisher = {Hugging Face}
}
```

Please be sure to also cite the original data sources (specimen collection and metadata) and include the NEON acknowledgements (provided below).
```tex
@misc{NEON-pinned-beetles,
  doi = {10.48443/CD21-Q875},
  url = {https://data.neonscience.org/data-products/DP1.10022.001/RELEASE-2025},
  author = {{National Ecological Observatory Network (NEON)}},
  keywords = {diversity, taxonomy, community composition, species composition, population, invertebrates, abundance, beetles, Carabidae, insects, DNA sequences, COI, DNA barcoding, ground beetles, pitfall traps, material samples, archived samples, bet, introduced species, invasive species, native species, biodiversity},
  language = {en},
  title = {Ground beetles sampled from pitfall traps (DP1.10022.001)},
  publisher = {National Ecological Observatory Network (NEON)},
  year = {2025}
}
```
```tex
@misc{NEON-field-metadata,
  url = {https://www.neonscience.org/field-sites/exports/NEON_Field_Site_Metadata_20250625},
  author = {{National Ecological Observatory Network (NEON)}},
  language = {en},
  title = {{NEON} Field Site Metadata},
  publisher = {National Ecological Observatory Network (NEON)},
  year = {2025},
  note = {Dataset accessed from https://data.neonscience.org/api/v0/locations/sites on June 25, 2025}
}
```
