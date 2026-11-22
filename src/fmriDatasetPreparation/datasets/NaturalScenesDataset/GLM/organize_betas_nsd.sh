set -e
#make sure you source your .env file before sourcing this script to access the necessary environment variables
ROOT=${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/NaturalScenesDataset/GLM
DERIV="${DATASETS_ROOT}/NaturalScenesDataset/derivatives"
for subj in {01..08}; do
    if [ ! -f "${DERIV}/GLM/sub-${subj}/ses-nsdsynthetic/sub-${subj}_ses-nsdsynthetic_conditionOrderDM.pkl" ]; then
        echo "sub-${subj} has no GLMsingle outputs yet - skipping"
        continue
    fi
    echo "organizing betas for sub-${subj}"
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/organize_betas_nsd.py -s ${subj}
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/organize_betas_nsdsynthetic.py -s ${subj}
    echo "Finished subject ${subj}"
done
echo "Finished organizing betas for all subjects in the loop"
