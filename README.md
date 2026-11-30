# HEC figure reproduction

Reproduce paper figures from the released High-Entropy Ceramics package.

## Setup

```bash
cd "Revision/Analysis"
python -m pip install -r requirements.txt
```

## Run

Open `reproduce_figures.ipynb` in Jupyter / VS Code and run all cells, or:

```bash
jupyter nbconvert --to notebook --execute reproduce_figures.ipynb --inplace
```

## Outputs

Figures are written to `outputs/`:

| File | Description |
|------|-------------|
| `pie_chart_anions_structure.png` | Anion and crystal-structure distributions |
| `figure_4_oxide_frequency.png` | Figure 4. Element frequency in high-entropy oxides |
| `figure_5a_tsne_outlier.png` | Figure 5a. t-SNE map highlighting Ge as the top A-site outlier |
| `figure_5b_distance_histogram.png` | Figure 5b. Embedding-centroid dissimilarity distance histogram |
| `rdf_wasserstein_normalized_panel_c.png` | Normalized RDF distortion by structure prototype |
| `figure_6_lattice_distortion.png` | Figure 6. Rock-salt mean absolute percent distortion by material type (box + bars) |
| `figure_s1_sqs_vs_random.png` | Figure S1. SQS versus simple-random rock-salt distortion |
| `figure_s2_force_tolerance.png` | Figure S2. Rock-salt distortion at 0.1 and 0.05 eV/Å |
| `figure_s3_ensemble_distortion.png` | Figure S3. Ten random decorations compared with DFT |
| `figure_s4_pie_chart_anions_structure.png` | Figure S4. Anion and crystal-structure distributions for compositions with configurational entropy > 1.6 |
| `figure_s5_oxide_frequency.png` | Figure S5. Element frequency in high-entropy oxides with configurational entropy > 1.6 |

## Data

| Path | Role |
|------|------|
| `../Frontend/data/hec-dataset-v1.0.csv` | Curated composition database (717 entries) |
| `d:/GitHub/research-gateway/public/data/hec/v1.0/dataset.csv` | Same compositions plus `configurational_entropy` (Figures S4–S5) |
| `data/distance.csv` | Precomputed most-dissimilar element distances for equimolar compositions |
| `data/element-vectors.csv` | Element embedding vectors used for the t-SNE panel |
| `data/rdf-wasserstein-normalized.csv` | Precomputed RDF Wasserstein distortion metrics for relaxed supercells |
| `data/sqs_vs_random.csv` | Figure S1. SQS and simple-random distortion, with carbonitrides folded by the dominant anion |
| `data/force_tolerance_0.1_vs_0.05.csv` | Figures 6 and S2. Distortion at 0.1 and 0.05 eV/Å. Chalcogenides are omitted |
| `data/ensemble_distortion.csv` | Figure S3. Ten decorations per composition (`source=ensemble`) and the plotted DFT cells (`source=dft`) |

The distance, element-vector, RDF, and rock-salt distortion files are released analysis intermediates required to regenerate the paper figures without re-running the full embedding or structure-relaxation stacks.
