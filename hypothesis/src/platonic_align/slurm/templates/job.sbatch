#!/bin/bash
#SBATCH --job-name=$job_name
#SBATCH --output=$log_dir/$job_name.%j.out
#SBATCH --error=$log_dir/$job_name.%j.err
#SBATCH --time=$time
#SBATCH --cpus-per-task=$cpus
#SBATCH --mem=$mem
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
echo "[$$(date)] host=$$(hostname) job=$$SLURM_JOB_ID"
$command
echo "[$$(date)] done"
