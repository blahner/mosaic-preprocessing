set -e
#make sure you source your .env file before sourcing this script to access the necessary environment variables
ROOT=${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/NaturalScenesDataset/temporal_filtering
for subj in {01..08}; do
    if [ ! -f "${DATASETS_ROOT}/NaturalScenesDataset/derivatives/fmriprep/sub-${subj}_anat.html" ]; then
        echo "sub-${subj} has no completed fMRIPrep outputs yet - skipping"
        continue
    fi
    echo "Running temporal filtering for sub-${subj}"
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/nsd_temporal_filter.py -s ${subj} -t 'nsdcore' -v
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/nsd_temporal_filter.py -s ${subj} -t 'rest' -v
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/nsd_temporal_filter.py -s ${subj} -t 'nsdsynthetic' -v
    echo "Finished subject ${subj}"
done
echo "Finished temporal filtering for all subjects in the loop"
