#!/bin/bash -l
#SBATCH --job-name=$job_name
#SBATCH --output=$log_dir/%x_%j.out
#SBATCH --time=$time
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=$cpus
$mem_line
$gpu_line
$partition_line
$account_line
$qos_line
$extra_sbatch

set -eo pipefail
$env_setup
$activate
$extra_lines
set -u
cd "$project_dir"
echo "[$$(date)] host=$$(hostname) job=$${SLURM_JOB_ID:-local}"
$command
echo "[$$(date)] done"
