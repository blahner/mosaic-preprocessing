set -e
#make sure you source your .env file before sourcing this script to access the necessary environment variables
#usage: bash glmsingle_nsd.sh <subject number>  (runs every nsdcore session that fMRIPrep has produced for that subject)
ROOT="${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/NaturalScenesDataset/GLM"
DERIV="${DATASETS_ROOT}/NaturalScenesDataset/derivatives"
sub=$(printf "%02d" $((10#$1)))
for ses_dir in "${DERIV}"/fmriprep/sub-${sub}/ses-nsd[0-9][0-9]; do
    ses=${ses_dir##*ses-nsd}
    # skip sessions that already finished so the loop can be safely re-run (e.g. after a reboot)
    if [ -f "${DERIV}/GLM/sub-${sub}/ses-nsd${ses}/sub-${sub}_ses-nsd${ses}_task-nsdcore_conditionOrderDM.pkl" ]; then
        echo "sub-${sub} ses-nsd${ses} already done - skipping"
        continue
    fi
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/glmsingle_nsd.py -s ${sub} -i ${ses}
done
