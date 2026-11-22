set -e
ROOT=${PROJECT_ROOT}/src/fmriDatasetPreparation/datasets/HumanActionsDataset/GLM
GLM_ROOT="${DATASETS_ROOT}/HumanActionsDataset/derivatives/GLM"
for subj in {01..30}; do
    # skip subjects that already finished so the loop can be safely re-run (e.g. after a reboot)
    if [ -f "${GLM_ROOT}/sub-${subj}/ses-action01/sub-${subj}_ses-action01_task-action_conditionOrderDM.pkl" ]; then
        echo "sub-${subj} already done - skipping"
        continue
    fi
    echo "Starting glm estimation for sub-${subj}"
    echo "Running GLMsingle"
    uv run --project "${PROJECT_ROOT}" python ${ROOT}/glmsingle_had.py -s ${subj} -v
    echo "Finished subject ${subj}"
done
echo "Finished GLM for all subjects in the loop"
