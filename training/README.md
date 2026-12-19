# Alzheimer MRI baseline training on GitHub Actions

This workflow downloads the public Kaggle dataset at run time, trains a small CPU CNN, and uploads the checkpoint and metrics as a GitHub Actions artifact. The 380 MB dataset and model weights are not committed to Git.

## 1. Configure Kaggle credentials

Create an API token in Kaggle account settings. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret** and add:

- `KAGGLE_USERNAME`: your Kaggle username
- `KAGGLE_KEY`: the API key from your Kaggle token

Never commit `kaggle.json`, the API key, or any private/controlled patient data.

## 2. Run the workflow

Open **Actions → Train Alzheimer MRI baseline → Run workflow**. Choose epochs and batch size (defaults: 8 and 32). The workflow uses a standard `ubuntu-latest` runner and therefore trains on CPU, not GPU.

Dataset slug: `uraninjo/augmented-alzheimer-mri-dataset`.

## 3. Retrieve outputs

When the run finishes, download the artifact named `npa-alzheimer-training-<run number>`. It contains:

- `alzheimer_cnn.pt`: model checkpoint
- `metrics.json`: class labels, validation metrics, confusion matrix, and training history

The artifact is temporary (14-day retention). It is not automatically deployed or registered as a production model.

## Scientific limitations

- The Kaggle dataset is useful for prototyping only. Confirm its provenance, class definitions, duplicate images, and license before research redistribution or publication.
- If the extracted dataset includes augmented images, an image-level random split can put near-duplicate images in both training and validation. The script prints a warning and labels metrics exploratory. Subject-level splitting requires participant identifiers and must be implemented before reporting research-grade performance.
- MRI image categories are not necessarily equivalent to a confirmed Alzheimer's disease diagnosis.
- This workflow does not establish clinical validity, external validation, TRL 5, or readiness for clinical use.
- GitHub-hosted standard runners do not provide a GPU. For larger 3D MRI models, use a dedicated GPU environment instead.
