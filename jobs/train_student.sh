#!/bin/sh
# Student training on Eddie (SGE). Submit from the repository root; arguments go to src.student.train:
#   qsub jobs/train_student.sh --method esd --dataset banking77 --k_shot 1 --seed 104 --preset
#
# Runs in the dissertation: seeds 104-108; budgets k = 1, 2, 4, 8, 16 (Banking77) and
# k = 4, 8, 16, 32, 64, 128 (SST-5) per class, plus full data (--k_shot 0).
#$ -N train_student
#$ -cwd
#$ -q gpu
#$ -l gpu=1
#$ -l l40s=true
#$ -l h_rt=24:00:00
#$ -pe sharedmem 4
#$ -l h_rss=32G
#$ -R y

. /etc/profile.d/modules.sh
module load cuda/12.1
module load anaconda
source activate llm_env

python -m src.student.train "$@"
