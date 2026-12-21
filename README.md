# mosaic-preprocessing

<p align="center">
<img src="https://github.com/blahner/mosaic-preprocessing/blob/main/assets/mosaic_logo.png" width="50%" alt="MOSAIC Logo">
</p>
    
This repository serves two purposes: (1) share the preprocessing code for the eight datasets used in the original MOSAIC [publication](https://www.biorxiv.org/content/10.64898/2025.11.28.690060v1) and (2) provide a template repository for others to preprocess their fMRI dataset to be MOSAIC-compliant. If a researcher wants to add their dataset to MOSAIC they should send an email to mosaicfmri@gmail.com. Currently, adding datasets will be done on a case-by-case basis in close coordination with the authors while we work out a more automated process. The general workflow to add a dataset to MOSAIC is detailed in this README.

Additional links:  
- [MOSAIC Manuscript](https://www.biorxiv.org/content/10.64898/2025.11.28.690060v1)
- [MOSAIC dataset (fMRI and model weights)](https://aws.amazon.com/marketplace/pp/prodview-vsoockzeptxzw#resources)
- [Links to starter code](https://aws.amazon.com/marketplace/pp/prodview-vsoockzeptxzw#resources)
- [MOSAIC python package for easy download](https://github.com/murtylab/mosaic-dataset)
- [Manuscript code (coming soon)](TODO)

## Getting started
This repository details the preprocessing for the following datasets:

- [BOLD5000](https://openneuro.org/datasets/ds001499)
- [BOLD Moments Dataset (BMD)](https://openneuro.org/datasets/ds005165)
- [Generic Object Decoding (GOD)](https://openneuro.org/datasets/ds001246)
- [Deeprecon](https://openneuro.org/datasets/ds001506)
- [Human Actions Dataset (HAD)](https://openneuro.org/datasets/ds004488)
- [THINGS](https://openneuro.org/datasets/ds004192)
- [Natural Object Dataset (NOD)](https://openneuro.org/datasets/ds004496)
- [Natural Scenes Dataset (NSD)](https://registry.opendata.aws/nsd/)

I found it easiest to separate dataset-specific folders (e.g., like what you would download from OpenNeuro) from an aggregated MOSAIC dataset folder like:
```
./datasets/
├── <fMRI DATASET A>/
├── <fMRI DATASET B>/
├── <fMRI DATASET Z>/
├── MOSAIC/
```

The central MOSAIC folder will look like:
```
./datasets/MOSAIC/
├── stimuli/
├── testtrain/
├── hdf5_files/
├── participants/
```

If you want to preprocess your own dataset or re-implement the dataset preprocessing of the eight datasets above, continue to create your environment. Otherwise, skip to the "I want to use the originally published MOSAIC dataset" section.

This project uses [uv](https://docs.astral.sh/uv/) to manage its Python environment. Install uv (see [other install options](https://docs.astral.sh/uv/getting-started/installation/)):
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then create the environment. `uv sync` reads `pyproject.toml`/`uv.lock`, downloads Python 3.11 if you don't already have it, and installs every dependency (including [GLMsingle](https://github.com/cvnlab/GLMsingle) at tag 1.2, the version used for the initial release of MOSAIC) into a project-local `.venv/`:
```
cd /your/path/to/mosaic-preprocessing
uv sync
```

Because `uv.lock` is checked in, everyone who runs `uv sync` gets a byte-for-byte identical environment. Note that the original manuscript environment was installed from an unpinned requirements list, so the lock records a known-good resolution rather than an exact recreation of the versions the author happened to have; GLMsingle specifically is pinned to tag 1.2, the version used for the initial MOSAIC release. (GLMsingle's package metadata always reports `0.0.1` no matter which tag is installed, so the lock file is the authoritative record of what you actually have.)

Run anything in that environment with `uv run`, which always resolves to this project's `.venv` regardless of what else is on your `PATH`:
```
uv run python -c "from glmsingle.glmsingle import GLM_single; print('GLMsingle OK')"
grep -A2 'name = "glmsingle"' uv.lock  #shows the pinned tag and commit
```
You can also `source .venv/bin/activate` and call `python` directly, but the pipeline shell scripts in this repo use `uv run` so they don't depend on you having activated anything.

Jupyter notebooks: in VS Code, select the `.venv` interpreter as the kernel; from a terminal, `uv run --with jupyterlab jupyter lab` (JupyterLab itself isn't a project dependency, only the `ipykernel` the notebooks need).

To add or remove a dependency later, use `uv add <package>` / `uv remove <package>` rather than editing `pyproject.toml` by hand — both update `uv.lock` for you.

Set up your .env file
```
cp .env.example .env
```
The .env file defines paths to your project directory, datasets, tmp directories for fMRIPrep, etc.

The path to the datasets should be set as an environment variable DATASET_ROOT.
Your path to this repository will likely be in a different directory entirely and set as an environment variable PROJECT_ROOT. 'source' your .env file.

If you want to run the fMRIPrep scripts, follow [fMRIPrep's installation guide](https://fmriprep.org/en/stable/installation.html). The provided scripts run fMRIPrep in a docker container. Note that the environment variable FREESURFER_HOME is used in the fMRIPrep scripts and can be set in either this project's .env file or in your shell RC file (e.g., ~/.bashrc, ~/.zshrc) since it may apply to more than just this project.

fMRIPrep and GLMsingle runs take hours. If you're driving this pipeline through Claude Code on a remote server (e.g. via [Remote Control](https://docs.claude.com/en/docs/claude-code) from the mobile app) and want to disconnect your terminal/SSH session without killing the job, start Claude Code inside `tmux` (or `screen`) first so it survives the disconnect:
```
tmux new-session -d -s claude "claude remote-control --name 'My Project'"
```

[Human Connectome Workbench](https://www.humanconnectome.org/software/connectome-workbench) and [HCP-utils](https://rmldj.github.io/hcp-utils/) provide useful functions for preprocessing, visualization, and analysis, especially in the fsLR32k space. Follow their installation instructions linked above.

You can use the MOSAIC dataset as-is from the MOSAIC [manuscript](TODO) or you can preprocess your own dataset to add to it. See the relevant sections below

## I want to use the originally published MOSAIC dataset
To use the version of MOSAIC with 8 datasets in the original manuscript published [here](https://www.biorxiv.org/content/10.64898/2025.11.28.690060v1), you can download the fMRI data from this [S3 bucket](https://aws.amazon.com/marketplace/pp/prodview-vsoockzeptxzw#resources). Note that we release task beta value data, task timeseries data, and resting state timeseries data. Here we describe task beta value data:
1. Download the subject-specific fMRI data from the eight datasets (DATASET) above in ./fMRIPrepv23_2_0/task_fMRI/betas/GLMsinglev1_2/DATASET/*.hdf5
2. Download the train-test json splits from ./train_test_splits/ 
3. Download the stimulus sets from their original source (see detailed instructions below).

a. Since it is common for stimulus sets to not be under a Creative Commons license, we do not host or distribute any stimulus sets. We provide a single script that automates downloads where possible and prints step-by-step instructions for datasets that require manual registration or browser-based downloads:

```
source .env && bash src/stimulusSetPreparation/download_stimuli.sh
```

**Prerequisites:** Set `DATASETS_ROOT` and `PROJECT_ROOT` in your `.env` file before running. Install the AWS CLI, which the script uses to download NOD and NSD from public S3 buckets (no AWS account needed). Without it, those two datasets are skipped and listed as manual downloads:
```
uv tool install awscli   #installs `aws` into ~/.local/bin, isolated from the project environment
aws --version            #check it is on your PATH
```

The script handles each dataset as follows:
- **BOLD5000**: auto-downloads `BOLD5000_Stimuli.zip` (~1.2 GB) via `curl` from the Dropbox link on https://bold5000-dataset.github.io/website/download.html
- **BOLD Moments Dataset (BMD)**: auto-downloads `annotations.json` from OpenNeuro and the password-protected `stimulus_set.zip` (~3 GB, includes the videos and pre-extracted frames) from https://boldmomentsdataset.csail.mit.edu/stimuli_metadata/, then prints instructions to read the terms of use in `stimuli_access.txt` (which ends with the password), unzip it, and move its contents into `BOLDMomentsDataset/derivatives/stimuli_metadata/`
- **Generic Object Decoding (GOD) + Deeprecon** (shared set of 1250 natural ImageNet images, stored once under `GenericObjectDecoding/`): prints instructions for the Kamitani Lab request form (https://forms.gle/ujvA34948Xg49jdn9, linked from https://github.com/KamitaniLab/GenericObjectDecoding). The reply email is immediate and contains a Google Drive link and zip password; download with `uv tool run gdown <FILE_ID>` (the ID from the Drive link), unzip, and move the extracted `images/` folder into `GenericObjectDecoding/derivatives/stimuli_metadata/`.
- **Deeprecon artificial shapes + letters**: auto-downloads the 50 images and all four stimulus-ID maps from the [Deep Image Reconstruction figshare](https://figshare.com/articles/dataset/Deep_Image_Reconstruction/7033577) via `curl`
- **Human Actions Dataset (HAD)**: auto-downloads the 21600 stimulus videos (~2.2 GB) from OpenNeuro, pinned to the ds004488 v1.1.1 snapshot used for MOSAIC. Each file is fetched by the S3 version ID listed in `src/fmriDatasetPreparation/datasets/HumanActionsDataset/download/had_stimuli_v1.1.1_manifest.tsv` and verified against its md5
- **THINGS**: auto-downloads the password-protected `images_THINGS.zip` (~5 GB, all 26,107 THINGS images) from https://osf.io/jum2f/, then prints instructions to read the license terms in `password_images.txt` (which ends with the password), unzip it, and rename the extracted `object_images/` folder to `images/`. Re-running the script then copies the 8740 images shown in THINGS-fMRI (listed in `src/fmriDatasetPreparation/datasets/THINGS_fmri/download/THINGS_fmri_filenames.txt`) into `experimental_images/`
- **Natural Object Dataset (NOD)**: auto-downloads via `aws s3 sync` from OpenNeuro
- **Natural Scenes Dataset (NSD)**: auto-downloads via `aws s3 cp` from the NSD S3 bucket (~39 GB for the stimuli HDF5, plus the NSD synthetic stimuli HDF5s needed in step b)

For every manual step, the script prints the exact commands to run. It skips any dataset (and any individual file) that is already present, so it is safe to re-run after completing manual downloads; re-run it until the summary reports that all stimuli are ready.

INPUTS: None  
OUTPUTS: stimulus set downloaded in each dataset-specific folder.

b. Next, do some light preprocessing to extract the video frames from HAD, save nsd synthetic stimuli in own folders. BMD needs no frame extraction: its `stimulus_set.zip` already includes every video's frames (`frames/`) and middle frames (`frames_middle/`) in the naming format step c expects.
```
uv run python src/stimulusSetPreparation/video_frame_extraction/extract_frames_had.py
src/stimulusSetPreparation/compile_datasets/save_nsdsynthetic_stimuli.ipynb
```

INPUTS: HAD mp4 videos and NSD synthetic stimuli .hdf5 files in dataset-specific folders  
OUTPUTS: jpg video frames and jpg nsd synthetic stimuli in dataset-specific folder

c. Next, move all stimuli into MOSAIC stimulus folder. Only run this once steps a and b are complete for all eight datasets: `copy_dataset_stim.sh` copies every dataset in a fixed order and checks each dataset's expected file counts. Here, the order you move the stimuli into this folder might matter if the stimuli share the same filename. For some datasets, this script also changes the stimulus filenames from a dataset-specific naming convention used in the dataset's release to an original source filename. For example, BMD releases videos named 0001.mp4 to 1102.mp4, for example, but in this script these filenames are reverted back to its original filename from the source Multi-Moments in Time dataset.
```
bash src/stimulusSetPreparation/compile_datasets/copy_dataset_stim.sh
```

INPUTS: stimuli in their dataset specific folder  
OUTPUTS: stimuli in the MOSAIC stimuli folder

Some models do not accept .tif or .tiff file formats as inputs, so the last line of `copy_dataset_stim.sh` runs `convert_tiff2jpg.py`, which saves .jpg copies of the Deeprecon artificial (.tiff) and letter (.tif) stimuli to `MOSAIC/stimuli/tiff2jpg/` with the same filename stems. The DreamSim step reads these jpgs alongside `MOSAIC/stimuli/raw/`.

If you are still having trouble downloading and processing the stimuli, send an email to mosaicfmri@gmail.com with subject line MOSAIC STIMULUS SET for help.

## I want to add my own fMRI dataset to MOSAIC
Adding datasets to MOSAIC is currently done on a case by case basis in close coordination with the study authors as we work out how to make this process more automatic. In the meantime, the general workflow to adding your own dataset will look like below.

To add your own fMRI dataset to MOSAIC, you must preprocess it in a specific format in order to make it compatible with the other datasets in MOSAIC. We demonstrate this preprocessing here using the original 8 MOSAIC datasets as an example. MOSAIC preprocessing can be divided in two stages: fMRI and stimulus set. Here we describe the preprocessing for the initial set of 8 datasets in the MOSAIC manuscript. If you want to add a ninth dataset that is MOSAIC-compatible with the other eight, for example, follow this pipeline. Otherwise, feel free to preprocess datasets with other pipelines, recognizing that they will not be MOSAIC compatible with the initial eight.

If you just want to use the MOSAIC data published in the original mansucript, follow the instructions in "I want to use the originally published MOSAIC dataset" above then continue to the "Merging hdf5 files into a MOSAIC" section below.

### Stimulus set preprocessing
1. Follow the steps above to download the stimulus sets and move them into a shared MOSAIC stimuli folder.

INPUTS: None  
OUTPUTS: All stimuli are in a shared stimuli folder in your MOSAIC dataset directory

2. Extract [DreamSim](https://arxiv.org/abs/2306.09344) embeddings for each stimulus and save. Download the stimuli from the original fMRI dataset publication. MOSAIC does not directly provide the stimuli due to copyright.

INPUTS: folder with stimuli in your MOSAIC dataset directory  
OUTPUTS: folder with dreamsim embeddings as .npy files for each stimulus

```
uv run python src/stimulusSetPreparation/extract_embeddings/dreamsim_embeddings.py
```

3. (Optional) Define dataset-specific train-test splits if not already done. If a dataset already defines a train-test split in its original publication, we highly recommend using preserving this split. If a dataset does not define a train-test split and one is not defined elsewhere, define your own in such a way that each subject has a non-overlapping train-test split. Sometimes this procedure requires additional code with file artifacts (see NOD below) and other times it does not (see HAD).

INPUTS: DreamSim embedding pickle file (or can vary based on how you want to determine test/train split)  
OUTPUTS: pickle file containing list of stimuli in test and train splits (but can also vary based on your method).

As an example, neither HAD nor NOD defined test train splits. HAD was simple enough to define based on the experimental runs because they regularly clycled through action categories per run. NOD was a bit trickier, and our method required these scripts that used dreamsim embeddings.
```
uv run python src/stimulusSetPreparation/extract_dataset_stiminfo/nod_testtrain_splits/make_imagenet_splits_rdm.py
uv run python src/stimulusSetPreparation/extract_dataset_stiminfo/nod_testtrain_splits/make_coco_splits_rdm.py
```

4. Extract detailed stimulus information into a .tsv file. Required columns are
    - filename (original filename of the stimulus)
    - alias (different filename that is dataset-specific)
    - source (original stimulus source, e.g., ImageNet)
    - test_train (whether this stimulus is in the dataset's test or train split)
    - sub-XX reps (how many times sub-XX viewed this stimulus. Each subject is its own column)

INPUTS: events files downloaded in BIDS format (e.g., what you would download from OpenNeuro)  
OUTPUTS: .tsv file with stimulus information

```
uv run python src/stimulusSetPreparation/extract_dataset_stiminfo/extract_<DATASET>_stiminfo.py
```

MOSAIC emphasizes diligent data provenance. Especially as we train AI models on this data, we want to keep track of exactly which stimuli are used.

5. Define train-test splits. Each individual subject's test-train splits should not be used in MOSAIC because, when aggregating across datasets, it is common for the same stimulus or a highly similar stimulus (e.g., a crop) to be in the train set of one dataset and test set of another. We want independent test-train splits. Thus, curating this test-train split heavily depends on which datasets are being used in MOSAIC. To preserve the original test-train splits for legacy comparisons, if a stimulus is defined as "test" in dataset A, it will not flip to "train" when curating the aggregated split (and vice versa).

INPUTS: Dataset specific .tsv files from step 4.  
OUTPUTS: train.json, test.json, and artificial.json files for the aggregated dataset MOSAIC collection

```
src/stimulusSetPreparation/compile_datasets/compile_stiminfo_acrossdatasets.ipynb #this notebook creates a 'merged_stiminfo.tsv' file
uv run python src/stimulusSetPreparation/compile_datasets/make_testtrain_splits.py 
src/stimulusSetPreparation/compile_datasets/testtrain_stats.ipynb #this notebook gives some stats about the composition of your test-train splits
```

You can change the similarity threshold for your train-test split to be more or less strict depending on the needs of your analysis. Change the variable OUTLIER_CUTOFF in src/stimulusSetPreparation/compile_datasets/make_testtrain_splits.py to do this. Please read the manuscript's "Recommended Use and Limitations" section for guidance on choosing an appropriate train-test split.

### fMRI responses
For each fMRI dataset separately:

1. Download the raw data from the original publication. Organize in [BIDS](https://bids.neuroimaging.io/) format if not done so already.

INPUTS: None  
OUTPUTS: Folder with raw fMRI data in BIDS format.

```
bash src/fmriDatasetPreparation/datasets/<DATASET>/download/download_<DATASET>.sh
```

2. Preprocess the data using your pipeline of choice (here, [fMRIPrep](https://fmriprep.org/en/stable/) version 23.2.0). Make sure to keep all arguments the same across datasets, such as registration space, reference slice etc.

INPUTS: Folder with raw fMRI data in BIDS format.  
OUTPUTS: fMRIPrep derivatives

```
bash src/fmriDatasetPreparation/datasets/<DATASET>/fmriprep/run_fmriprep_single.sh
```

3. Estimate single trial betas using a General Linear Model (here, using [GLMsingle](https://elifesciences.org/articles/77599) version 1.2). Again, make sure version is consistent across datasets.

INPUTS: fMRIPrep derivatives  
OUTPUTS: GLMsingle outputs of single trial beta estimates, pickle file of stimulus order corresponding to the beta estimates

```
uv run python src/fmriDatasetPreparation/datasets/<DATASET>/GLM/glmsingle_<DATASET>.py
```

4. Normalize single-trial beta estimates by dataset-specific train-test splits. This step uses the stimulus information .tsv file from "stimulus set preprocessing" step 3.

INPUTS: GLMsingle outputs of single trial beta estimates, .tsv file from "stimulus set preprocessing" step 3  
OUTPUTS: train and test (and artificial) pickle files with normalized beta estimates. Each pickle file has tuple (betas, stimorder)

```
uv run python src/fmriDatasetPreparation/datasets/<DATASET>/GLM/organize_betas_<DATASET>.py
```

5. Compute noise ceiling estimates per voxel using the method detailed in the Natural Scenes Dataset [manuscript](https://www.nature.com/articles/s41593-021-00962-x). 

INPUTS: train and test pickle files with normalized beta estimates.  
OUTPUTS: npy files of noise ceiling estimates per vertex. image of noise ceiling estimates on a flatmap (optional)

Run the notebook located in:
```
src/fmriDatasetPreparation/datasets/<DATASET>/validation/noiseceiling_<DATASET>.ipynb
```

6. Compile fMRI data into one .hdf5 file for each subject individually. Verify the file is MOSAIC compliant (see 'how to make your MOSAIC upload MOSAIC compliant' below).

INPUTS: beta estimate pickle files from step 4, noise ceiling npy files from step 5, subject information, GitHub repository url.  
OUTPUTS: .hdf5 file

```
uv run python src/fmriDatasetPreparation/create_hdf5/create_hdf5_pkl.py --subjectID_dataset sub-XX_DATASET --owner_name "firstName lastName" --owner_email youremail@email.com
```

Note that the .hdf5 files include all single trial beta estimates. Subsequent stimulus set filtering when you aggregate subjects/datasets into your MOSAIC dataset will output train and test set .json files that will simply not reference the stimuli and fMRI trials that get filtered out. But the .hdf5 files themselves are agnostic to this stimulus set filtering.

#### fMRI Validation
Finally, share some preprocessing validation reports. We recommend sharing fMRIPrep's output (or the equivalent if you are using a different pipeline), noise ceiling estimates, and quality check movie summaries.

fMRIPrep v23.2.0 (MOSAIC manuscript):
- [fMRIPrep reports](https://drive.google.com/drive/folders/1HM_YeygB6IgxbGx_IalKFN66slG4Lxmo?usp=sharing)
- [Noise ceiling estimates](https://drive.google.com/drive/folders/1CC2D9s9oI6UTaTbLdfmpp9VIPZAt9Uys?usp=sharing)
- [preprocessing quality check movie](https://drive.google.com/drive/folders/1H0K-bM_7Z7_IO7oeg2oZfPes768Hhk6L?usp=sharing)

fMRIPrep v25.2.5 (current pipeline):
- [fMRIPrep reports, noise ceiling estimates, and quality check movies](https://drive.google.com/drive/folders/1w0QPFR4zFlxuy4r3Myx5U0dkY_3zUzLO?usp=drive_link)

The quality check movies and the noise ceiling estimates are a good way to get quick looks at the fMRI data quality at various stages of preprocessing. The fMRIPrep reports offer detailed and interactive .html reports for deeper dives into preprocessing quality.

### Upload single subject hdf5 files to the MOSAIC website
Reach out to mosaicfmri@gmail.com for help uploading your dataset to the MOSAIC S3 bucket.
For a fMRI dataset of n subjects, you will need n+1 files:

1. n .hdf5 files, one for each of the n subjects.
2. One .tsv file containing the detailed stimulus set information.

Do not upload the stimuli themselves. Most stimulus sets have copyright restrictions with varying terms and conditions. MOSAIC does not have the rights to redistribute these stimulus sets, so please download them from the original source that should be detailed in the fMRI dataset's original publication.

## Merging hdf5 files into a MOSAIC
** You can also use the python package [mosaic-dataset](https://github.com/murtylab/mosaic-dataset) to merge hdf5 files too **

At this step, you have either preprocessed your own datsets into single subject .hdf5 files, or you have downloaded single subject .hdf5 files from the MOSAIC data management portal. While you don't have to merge them, merging them into a single .hdf5 file is helpful for many analyses, like model training.

I found it helpful to have two copies of MOSAIC data - one for experiments that access individual trials (like model training) and one for experiments that access data in chunks/batches (like loading all subject data at once). I show how to do both. Either one will work for any case, but depending on the access patterns you expect to use, one will just be faster. 

Assuming the single subject hdf5 files are in /your/path/to/datasets/MOSAIC/hdf5_files/single_subject

For frequently accessing individual trials:
```
uv run python src/fmriDatasetPreparation/create_hdf5/merge_hdf5_ind.py --input_dir /your/path/to/datasets/MOSAIC/hdf5_files/single_subject ---output_dir /your/path/to/datasets/MOSAIC/hdf5_files/merged --output_file mosaic_ind.hdf5
```

For frequently accessing chunks:
```
uv run python src/fmriDatasetPreparation/create_hdf5/merge_hdf5_chunks.py --input_dir /your/path/to/datasets/MOSAIC/hdf5_files/single_subject ---output_dir /your/path/to/datasets/MOSAIC/hdf5_files/merged --output_file mosaic_chunks.hdf5
```

## Why hdf5 files?
The hdf5 hierarchical [format](https://docs.h5py.org/en/stable/quick.html) is a very handy way of managing large amounts of data. Most useful is the property that you can load a subset of a vector into memory. For example, we store the full 91282 vertices from the whole brain but often times only want to laod and analyze a few hundred or thousand vertices corresponding to an ROI. HDF5 files allow you to load that small subset into memory without loading the full response vector, resulting in significant computational savings.

Additionally, hdf5 files handle concurrent reads nicely for multi-thread processing and allow you to store metadata ('attributes') right next to the data. A single file with
all the data, although large, is much easier to organize and share than hundreds of thousands of individual files.

## Citation
If you use MOSAIC, please cite the original MOSAIC manuscript and the orginal publications of each of the datasets.

```
MOSAIC: A scalable framework for fMRI dataset aggregation and modeling of human vision
Benjamin Lahner, Mayukh Deb, N. Apurva Ratan Murty, Aude Oliva
bioRxiv 2025.11.28.690060; doi: https://doi.org/10.64898/2025.11.28.690060
```
