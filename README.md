# Climate Analysis NumPy System

A Python data science pipeline demonstrating NumPy-based climate pattern recognition, statistical analysis, and automated scientific visualizations over a reproducible synthetic dataset (5 years, 20 weather stations).

## Features

- **Signal Processing:** Uses Fast Fourier Transforms (FFT) to detect annual climate cycles.
- **Dimensionality Reduction:** Implements Principal Component Analysis (PCA) to uncover spatial temperature patterns across 20 weather stations.
- **Statistical Modeling:** Applies linear regression to estimate annual warming trends (°C/year) and identify extreme events.
- **Automated Reporting:** Generates 6 high-resolution visualization suites covering temporal, spatial, and spectral patterns.

## Generated Outputs

Running the pipeline produces six visualization files:

| Output File | Description |
| --- | --- |
| `01_climate_overview.png` | Temperature overview, seasonal patterns, and distributions |
| `02_statistical_analysis.png` | Correlations, linear trends, and extreme events |
| `03_temporal_analysis.png` | Detailed time series and anomaly detection |
| `04_fourier_analysis.png` | Frequency-domain (FFT) analysis and signal processing |
| `05_pca_analysis.png` | Principal component analysis results |
| `06_spatial_analysis.png` | Spatial patterns and climate zones |

## Tech Stack

- Python
- NumPy
- Matplotlib
- Seaborn
- Pandas

## Getting Started

```bash
git clone https://github.com/vritika110/climate-analysis-numpy-system.git
cd climate-analysis-numpy-system
pip install -r requirements.txt
python climate_analysis.py
```

## License

Licensed under the [MIT License](LICENSE).
