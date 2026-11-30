#!/bin/bash
# Teacher signal extraction on Eddie (SGE). Submit from the repository root:
#   mkdir -p logs
#   qsub jobs/extract_teacher_signal.sh banking77   # ~14 h for 3,046 originals
#   qsub jobs/extract_teacher_signal.sh sst5        # ~5 h for 1,000 originals
#$ -N teacher_signal
#$ -S /bin/bash
#$ -cwd
#$ -o logs/
#$ -e logs/
#$ -q gpu
#$ -l gpu=2
#$ -l l40s=true
#$ -l h_rt=24:00:00
#$ -pe sharedmem 8
#$ -l h_rss=32G
#$ -R y

. /etc/profile.d/modules.sh
module load cuda/12.1
module load anaconda
source activate llm_env

python -m src.teacher.extract_teacher_signal --dataset "$1"
