# BLI Fitting

A Python CLI for loading Octet BLI CSV exports, processing association and dissociation traces, fitting kinetic models, and generating publication-ready plots.

## Experimental phases

The script assumes the following fixed phase boundaries:

| Phase | Time |
|---|---:|
| Baseline 1 | 0–60 s |
| Binder loading | 60–360 s |
| Baseline 2 | 360–420 s |
| Association | 420–720 s |
| Dissociation | 720–1020 s |

The CSV must contain an `X Values` header row, concentration metadata, and a 0 µM reference trace.

## Installation

```powershell
python -m pip install -r requirements.txt