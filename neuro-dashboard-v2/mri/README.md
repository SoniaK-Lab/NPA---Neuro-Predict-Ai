# OpenNeuro structural MRI example

The example uses a real T1-weighted MRI from OpenNeuro ds000114, version 1.0.2.
The dataset is marked CC0 in dataset_description.json. It is a test–retest
motor/language/attention dataset. No Alzheimer’s or Parkinson’s diagnosis is
assigned to this example.

Source: https://s3.amazonaws.com/openneuro.org/ds000114/sub-01/ses-test/anat/sub-01_ses-test_T1w.nii.gz

Dataset DOI: https://doi.org/10.18112/openneuro.ds000114.v1.0.2

Please cite Gorgolewski et al., A test-retest fMRI dataset for motor, language
and spatial attention functions, Scientific Data (2013).
https://doi.org/10.1186/2047-217X-2-6

## Reproduce

From the dashboard source directory, install Python dependencies and run

```sh
python3 -m pip install nibabel numpy pillow
python3 mri/fetch_mri.py
python3 build.py
```

The original NIfTI is downloaded to `mri/raw/` and verified by SHA-256.
It is excluded from Git to avoid redistributing a full head image. The
dashboard embeds one display-only superior slice, with intensity scaling
and in-plane aspect correction. It is not a segmentation or clinical result.
