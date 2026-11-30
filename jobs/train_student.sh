#!/bin/bash
# Student training on Eddie as an SGE array job: task i runs line i of a run list.
#   mkdir -p logs
#   qsub -t 1-65 jobs/train_student.sh jobs/runs/esd.txt        # ESD, all label budgets x seeds 104-108
#   qsub -t 1-65 jobs/train_student.sh jobs/runs/ce.txt         # standard fine-tuning
#   qsub -t 1-50 jobs/train_student.sh jobs/runs/ablations.txt  # KD-only, CDA+CE, CDA+KD, gamma=0, alpha=0
#$ -N train_student
#$ -S /bin/bash
#$ -cwd
#$ -o logs/
#$ -e logs/
#$ -q gpu
#$ -l gpu=1
#$ -l l40s=true
#$ -l h_rt=24:00:00
#$ -pe sharedmem 2
#$ -l h_rss=8G
#$ -P ppls_slpgpu
#$ -R y

. /etc/profile.d/modules.sh
module load cuda/12.1
module load anaconda
source activate llm_env

python -m src.student.train $(sed -n "${SGE_TASK_ID}p" "$1")
