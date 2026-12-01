#!/bin/bash
# SLURM submission template for SPINE production (S3DF)
# This is a Jinja2 template - variables in double braces will be substituted

#SBATCH --account={{ account }}
#SBATCH --partition={{ partition }}

{% if nodes|default(1)|int > 1 %}
#SBATCH --nodes={{ nodes }}
#SBATCH --ntasks={{ nodes }}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node={{ gpus }}
{% else %}
#SBATCH --ntasks=1
#SBATCH --gpus={{ gpus }}
{% endif %}
#SBATCH --cpus-per-task={{ cpus_per_task }}
{% if mem_per_node is defined %}
#SBATCH --mem={{ mem_per_node }}
{% else %}
#SBATCH --mem-per-cpu={{ mem_per_cpu }}
{% endif %}
#SBATCH --time={{ time }}
{% if continuation_attempt %}
{% if continuation_attempt.request.min_time %}
#SBATCH --time-min={{ continuation_attempt.request.min_time }}
{% endif %}
#SBATCH --signal=B:USR2@{{ continuation_policy.checkpoint_margin }}
{% endif %}
{% if exclusive %}
#SBATCH --exclusive
{% endif %}
{% if exclude %}
#SBATCH --exclude={{ exclude }}
{% endif %}

{% if array_spec %}
#SBATCH --array={{ array_spec }}
{% endif %}

#SBATCH --job-name={{ job_name }}
{% if array_spec %}
#SBATCH --output={{ log_dir }}/{{ job_name }}_%A_%a.out
#SBATCH --error={{ log_dir }}/{{ job_name }}_%A_%a.err
{% else %}
#SBATCH --output={{ stdout_path }}
#SBATCH --error={{ stderr_path }}
{% endif %}

{% if dependency %}
#SBATCH --dependency={{ dependency }}
#SBATCH --kill-on-invalid-dep=yes
{% endif %}

# Job metadata
echo "=================================="
echo "{{ command_label|default('SPINE Production Job') }} (S3DF)"
echo "=================================="
echo "Job ID: $SLURM_JOB_ID"
{% if array_spec %}
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
{% endif %}
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"
echo "Config: {{ config }}"
{% if output %}
echo "Output: {{ output }}"
{% elif output_args %}
echo "Output directory: {{ output_dir }}"
echo "Output suffix: {{ output_suffix }}"
{% else %}
echo "Output: defined in config"
{% endif %}
echo "=================================="
echo

# Load environment from configure.sh
if [ -z ${SPINE_PROD_BASEDIR+x} ]; then
    source {{ basedir }}/configure.sh
fi

{% if file_list_pattern and array_spec %}
# Get file list for this array task
TASK_DIR="{{ task_dir_pattern | replace('*', '${SLURM_ARRAY_TASK_ID}') }}"
TASK_FILE_LIST="{{ file_list_pattern | replace('*', '${SLURM_ARRAY_TASK_ID}') }}"

# Verify first file exists
FIRST_FILE=$(head -n 1 "$TASK_FILE_LIST")
if [[ ! -f "$FIRST_FILE" ]]; then
    echo "ERROR: Input file not found: $FIRST_FILE"
    exit 1
fi

echo "Processing file list: $TASK_FILE_LIST"
echo "Files in this task:"
cat "$TASK_FILE_LIST"
echo
{% elif file_list_pattern %}
# Single job: use the single file list
{% if task_dir_pattern %}
TASK_DIR="{{ task_dir_pattern | replace('*', '1') }}"
TASK_FILE_LIST="{{ file_list_pattern | replace('*', '1') }}"
{% else %}
TASK_FILE_LIST="{{ file_list_pattern }}"
{% endif %}
FIRST_FILE=$(head -n 1 "$TASK_FILE_LIST")
if [[ ! -f "$FIRST_FILE" ]]; then
    echo "ERROR: Input file not found: $FIRST_FILE"
    exit 1
fi

echo "Processing file list: $TASK_FILE_LIST"
echo "Files in this task:"
cat "$TASK_FILE_LIST"
echo
{% else %}
{% if input_manifest %}
echo "Using input file list: {{ input_manifest }}"
{% else %}
echo "Using input files defined in the config"
{% endif %}
echo
{% endif %}

{% if nodes|default(1)|int > 1 %}
# One scheduler task per node; torchrun starts the local GPU workers.
{% if site == 'anl' %}
export MASTER_ADDR=$(head -n 1 "$PBS_NODEFILE")
{% else %}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
{% endif %}
if [ -z "$MASTER_ADDR" ]; then
    echo "ERROR: Cannot determine the distributed rendezvous node" >&2
    exit 1
fi
{% endif %}


# Cap the number Numba threads to 64 (what OpenBLAS was compiled with)
export NUMBA_NUM_THREADS=64
echo "NUMBA_NUM_THREADS set to $NUMBA_NUM_THREADS"
{% if expandable_segments %}
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:+${PYTORCH_CUDA_ALLOC_CONF},}expandable_segments:True"
echo "PYTORCH_CUDA_ALLOC_CONF set to $PYTORCH_CUDA_ALLOC_CONF"
{% endif %}

# S3DF: Use Singularity
BIND_PATHS="{{ bind_paths or '/sdf/' }}"
{% if cvmfs %}
BIND_PATHS="$BIND_PATHS,/cvmfs/"
{% endif %}
SINGULARITY_INNER_CMD=""
{% if larcv_path or flashmatch_path %}
SINGULARITY_INNER_CMD="unset which; "
{% if larcv_path %}
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD source {{ (larcv_path ~ '/configure.sh')|tojson }}; "
{% endif %}
{% if flashmatch_path %}
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD source {{ (flashmatch_path ~ '/configure.sh')|tojson }}; "
{% endif %}
{% endif %}
# Ignore Python packages installed in the mounted user home.
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD export PYTHONNOUSERSITE=1; "
# Validate the configuration API inside the selected runtime.
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD python3 \"{{ sprod_entry }}\" _check-version {% if continuation_attempt %}--require-continuation {% endif %}{{ spine_cmd|default('spine', true) }} || exit \$?; "
{% if cache_repository %}
# Fence this logical cache stage before any task publishes a shard. Every
# array task repeats the same idempotent registration with one shared ID.
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD export SPINE_CACHE_PUBLICATION_ID={{ cache_publication_id_shell }}; {{ cache_begin_cmd }} begin {{ cache_repository_shell }} {{ cache_stage_shell }} --publication-id {{ cache_publication_id_shell }} || exit 1; "
{% endif %}
{% if custom_command %}
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD exec {{ custom_command }}"
{% else %}
SINGULARITY_INNER_CMD="$SINGULARITY_INNER_CMD exec {% if nodes|default(1)|int > 1 %}python3 \"{{ sprod_entry }}\" _distributed --nodes {{ nodes }} --gpus-per-node {{ gpus }} --scheduler slurm -- {% endif %}{{ spine_cmd|default('spine', true) }}{% if file_list_pattern and not named_source_args %} -S $TASK_FILE_LIST{% endif %} {{ output_args }} -c {{ config }} --log-dir {{ spine_log_dir|default(log_dir) }}{% if spine_cli_overrides %} {{ spine_cli_overrides }}{% endif %}"
{% endif %}
SINGULARITY_CMD="singularity exec --bind $BIND_PATHS --nv $SPINE_CONTAINER_PATH bash -c '$SINGULARITY_INNER_CMD'"
{% if nodes|default(1)|int > 1 %}
RUN_CMD="srun --nodes={{ nodes }} --ntasks={{ nodes }} --ntasks-per-node=1 --kill-on-bad-exit=1 -c ${SLURM_CPUS_PER_TASK:-{{ cpus_per_task }}} $SINGULARITY_CMD"
{% else %}
RUN_CMD="$SINGULARITY_CMD"
{% endif %}

{% if continuation_attempt %}
# Keep the batch shell responsive and forward only to the supervisor.
# Ampere provides Python 3.9 here. Do not inherit a login-node venv interpreter:
# its shared libraries may be unavailable on compute nodes.
/usr/bin/python3 -I {{ sprod_entry|tojson }} _runtime \
    {% if continuation_dir %}--continuation-dir {{ continuation_dir|tojson }} {% endif %}{{ continuation_run_dir|tojson }} {{ continuation_attempt.token|tojson }} \
    -- bash -c "$RUN_CMD" &
CONTINUATION_PID=$!
CONTINUATION_INTERRUPTED=0
trap 'CONTINUATION_INTERRUPTED=1; kill -USR2 "$CONTINUATION_PID"' USR2
trap 'CONTINUATION_INTERRUPTED=1; kill -USR1 "$CONTINUATION_PID"' USR1
trap 'CONTINUATION_INTERRUPTED=1; kill -TERM "$CONTINUATION_PID"' TERM INT
while true; do
    CONTINUATION_INTERRUPTED=0
    wait "$CONTINUATION_PID"
    EXIT_STATUS=$?
    if [[ $CONTINUATION_INTERRUPTED -eq 1 && $EXIT_STATUS -gt 128 ]]; then
        continue
    fi
    break
done
trap - USR1 USR2 TERM INT
{% elif graceful_stop_file %}
# Translate the scheduler signal into a filesystem request. SPINE rank zero
# polls this marker at safe minibatch boundaries; no signal crosses the
# container boundary or reaches DDP/DataLoader children.
SPINE_PROD_GRACEFUL_STOP_FILE={{ graceful_stop_file|tojson }}
SPINE_PROD_WORKLOAD_PID=""
SPINE_PROD_STOP_REQUESTED=0
request_graceful_stop() {
    SPINE_PROD_STOP_REQUESTED=1
    if touch -- "$SPINE_PROD_GRACEFUL_STOP_FILE"; then
        echo "Requested graceful SPINE completion through $SPINE_PROD_GRACEFUL_STOP_FILE"
    else
        echo "ERROR: Could not create graceful-stop marker: $SPINE_PROD_GRACEFUL_STOP_FILE" >&2
    fi
}
trap request_graceful_stop USR1

# Run in the background so the batch shell can process SIGUSR1.
echo "Running: $RUN_CMD"
echo
eval "exec $RUN_CMD" &
SPINE_PROD_WORKLOAD_PID=$!
while true; do
    SPINE_PROD_STOP_REQUESTED=0
    wait "$SPINE_PROD_WORKLOAD_PID"
    EXIT_STATUS=$?
    if [[ $SPINE_PROD_STOP_REQUESTED -eq 1 && $EXIT_STATUS -gt 128 ]]; then
        continue
    fi
    break
done
trap - USR1
{% else %}
echo "Running: $RUN_CMD"
echo
eval "$RUN_CMD"
EXIT_STATUS=$?
{% endif %}

{% if output_manifest and task_output_dir and task_output_manifest %}
# Publish the files actually produced by this successful task into one
# attempt-level manifest. The lock serializes concurrent array tasks.
if [[ $EXIT_STATUS -eq 0 ]]; then
    SPINE_PROD_TASK_OUTPUT_DIR={{ task_output_dir|tojson }}
    SPINE_PROD_TASK_OUTPUT_MANIFEST={{ task_output_manifest|tojson }}
    SPINE_PROD_OUTPUT_MANIFEST={{ output_manifest|tojson }}
    if ! find "$SPINE_PROD_TASK_OUTPUT_DIR" -maxdepth 1 -type f -print | sort \
        > "$SPINE_PROD_TASK_OUTPUT_MANIFEST"; then
        echo "ERROR: Could not inventory task outputs" >&2
        EXIT_STATUS=1
    elif ! (
        flock -x 9
        sort -u "$SPINE_PROD_OUTPUT_MANIFEST" "$SPINE_PROD_TASK_OUTPUT_MANIFEST" \
            > "$SPINE_PROD_OUTPUT_MANIFEST.tmp.$$"
        mv "$SPINE_PROD_OUTPUT_MANIFEST.tmp.$$" "$SPINE_PROD_OUTPUT_MANIFEST"
    ) 9>"$SPINE_PROD_OUTPUT_MANIFEST.lock"; then
        echo "ERROR: Could not update output manifest" >&2
        EXIT_STATUS=1
    fi
fi
{% endif %}

echo
echo "=================================="
echo "Finished: $(date)"
echo "Exit status: $EXIT_STATUS"
echo "=================================="

exit $EXIT_STATUS
