set -e
#make sure you source your .env file before sourcing this script to access the necessary environment variables
ROOT="${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/NaturalScenesDataset/GLM"
DERIV="${DATASETS_ROOT}/NaturalScenesDataset/derivatives"
for sub in {01..08}; do
    if [ ! -d "${DERIV}/fmriprep/sub-${sub}/ses-nsdsynthetic" ]; then
        echo "sub-${sub} has no fMRIPrep nsdsynthetic outputs yet - skipping"
        continue
    fi
    # skip subjects that already finished so the loop can be safely re-run (e.g. after a reboot)
    if [ -f "${DERIV}/GLM/sub-${sub}/ses-nsdsynthetic/sub-${sub}_ses-nsdsynthetic_conditionOrderDM.pkl" ]; then
        echo "sub-${sub} nsdsynthetic already done - skipping"
        continue
    fi
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/glmsingle_nsdsynthetic.py -s ${sub} --verbose
done
