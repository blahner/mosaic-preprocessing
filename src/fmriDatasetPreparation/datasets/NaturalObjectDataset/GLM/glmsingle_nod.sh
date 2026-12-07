set -e
#make sure you source your .env file before sourcing this script to access the necessary environment variables
ROOT="${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/NaturalObjectDataset/GLM"
GLM_ROOT="${DATASETS_ROOT}/NaturalObjectDataset/derivatives/GLM"
for sub in {01..30}; do
    # skip subjects that already finished so the loop can be safely re-run (e.g. after a reboot)
    if [ -f "${GLM_ROOT}/sub-${sub}/sessiongroup-01/sub-${sub}_sessiongroup-01_conditionOrderDM.pkl" ]; then
        echo "sub-${sub} already done - skipping"
        continue
    fi
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/glmsingle_nod.py -s $sub -v
done
echo "Finished GLM for all subjects in the loop"
