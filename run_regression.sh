#!/bin/bash
# The complete regression of DistributedBridge: every kind of test, each on a machine that can run it, in parallel. Run
# it before every commit, push, pull request or release. A change is tested only when every part passes.
#
#   part     what                                                                          where
#   julia    Pkg.test(): the serial Julia suite and the harness checks                     CPU host
#   mpi      test/mpi/run.jl: every MPI worker on 1-4 ranks, each with a hard timeout      CPU host with MPI
#   python   tests/ (unittest): the Python package, partitions, slab scatter/gather over    host with PyTorch
#            gloo and (with GPUs) NCCL. PyTorch is required here: without it the part fails     (and GPUs)
#            instead of skipping the distributed tests
#   integration  test/integration/workers.jl: the Julia client against a Python worker        host with Julia
#            (tests/worker_fixture.py) of 1 process and of 3 gloo ranks under torchrun            and PyTorch
#
# usage: ./run_regression.sh OUTPUT_DIR [PART...]        (no PART: every part)
# Each part writes OUTPUT_DIR/<part>.log; the summary at the end lists PASS/FAIL per part, and the exit status is 0
# only when every requested part passed. A part still running after REGRESSION_PART_TIMEOUT seconds (3600) is killed
# and fails (also when the host cannot be reached: ssh itself is bounded). Settings come from the environment, or from a file named by REGRESSION_ENV (sourced first). A part runs
# on this machine unless its host is given; other hosts are reached by ssh and must see the repository at the same path.
#   REGRESSION_CPU_HOST, REGRESSION_PYTHON_HOST   hosts of the Julia/MPI parts and of the Python and integration parts
#   REGRESSION_JULIA (julia), REGRESSION_PYTHON (python3)   the interpreters there
#   REGRESSION_CPU_SETUP, REGRESSION_PYTHON_SETUP (true)    shell commands run first on those hosts (with errexit)
#   REGRESSION_MPI_TIMEOUT (300)                            seconds per MPI case
#   REGRESSION_PYTHON_GPUS (none)       CUDA devices of the python part (CUDA_VISIBLE_DEVICES); without, GPU tests skip
#   REGRESSION_REQUIRE_GPUS (0)         the python part fails (instead of skipping) GPU tests that need up to this many
set -o nounset -o pipefail

output=${1:?usage: run_regression.sh OUTPUT_DIR [PART...]}; shift
parts=("$@"); [[ ${#parts[@]} -eq 0 ]] && parts=(julia mpi python integration)
# the site file and the setup commands run with errexit: any failing command in them stops the regression (a setup
# command runs through eval, so its status, including that of a failed && list, counts, and a comment in it cannot
# reach the test command)
if [[ -n "${REGRESSION_ENV:-}" ]]; then
    [[ -r "${REGRESSION_ENV}" ]] || { echo "REGRESSION_ENV=${REGRESSION_ENV} cannot be read" >&2; exit 2; }
    set -o errexit; source "${REGRESSION_ENV}"; set +o errexit
fi
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "${output}"; output=$(cd "${output}" && pwd)

cpu_host=${REGRESSION_CPU_HOST:-}; cpu_setup=${REGRESSION_CPU_SETUP:-true}; julia=${REGRESSION_JULIA:-julia}
python_host=${REGRESSION_PYTHON_HOST:-}; python_setup=${REGRESSION_PYTHON_SETUP:-true}
python=${REGRESSION_PYTHON:-python3}
part_timeout=${REGRESSION_PART_TIMEOUT:-3600}; mpi_timeout=${REGRESSION_MPI_TIMEOUT:-300}
python_gpus=${REGRESSION_PYTHON_GPUS-}; require_gpus=${REGRESSION_REQUIRE_GPUS:-0}

# bounded LIMIT COMMAND...: COMMAND, sent SIGTERM after LIMIT seconds and SIGKILL 30 s later (needs no timeout command)
bounded() {
    local limit=$1; shift
    "$@" & local pid=$!
    ( sleep "${limit}" >/dev/null 2>&1 & wait $!; kill -TERM "${pid}" 2>/dev/null && echo "PART_TIMED_OUT after ${limit} s"
      sleep 30 >/dev/null 2>&1 & wait $!; kill -KILL "${pid}" 2>/dev/null ) 2>/dev/null &
    local watchdog=$!
    wait "${pid}"; local status=$?
    pkill -P "${watchdog}" 2>/dev/null; kill "${watchdog}" 2>/dev/null; wait "${watchdog}" 2>/dev/null
    return ${status}
}

# run HOST COMMAND: the command in a login shell on HOST, or here when HOST is empty. On the host, timeout kills the
# command and everything it started after part_timeout seconds; here, the whole call (ssh included) is bounded a minute
# later, so an unreachable or stalled host fails the part too.
run() {
    local command="echo \"host \$(hostname)\"
        command -v timeout >/dev/null || { echo 'no timeout command on this host' >&2; exit 2; }
        timeout --kill-after=30 ${part_timeout} bash -lc $(printf %q "set -o pipefail; $2")
        status=\$?; [[ \$status -eq 124 || \$status -eq 137 ]] && echo 'PART_TIMED_OUT after ${part_timeout} s' >&2
        exit \$status"
    if [[ -z "$1" ]]; then
        bounded $((part_timeout + 60)) bash -lc "${command}"
    else
        bounded $((part_timeout + 60)) ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 \
            -o ServerAliveCountMax=4 "$1" "bash -lc $(printf %q "${command}")"
    fi
}

part_julia() {
    run "${cpu_host}" "set -e; eval $(printf %q "${cpu_setup}"); set +e; cd ${repository} && ${julia} --project=. --startup-file=no -e 'using Pkg; Pkg.test()'"
}

part_mpi() {
    run "${cpu_host}" "set -e; eval $(printf %q "${cpu_setup}"); set +e; cd ${repository} && ${julia} --project=. --startup-file=no test/mpi/run.jl ${mpi_timeout}"
}

# the Julia parts share one environment: resolve and precompile it once, before they start in parallel
if [[ " ${parts[*]} " == *" julia "* || " ${parts[*]} " == *" mpi "* ]]; then
    echo "preparing the Julia environment -> ${output}/prepare.log"
    run "${cpu_host}" "set -e; eval $(printf %q "${cpu_setup}"); set +e; cd ${repository} && ${julia} --project=. --startup-file=no \
        -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); println(Sys.BINDIR, \" Julia \", VERSION)'" > "${output}/prepare.log" 2>&1 ||
        { echo "preparing the Julia environment failed: ${output}/prepare.log" >&2; exit 1; }
fi

part_python() {
    run "${python_host}" "set -e; eval $(printf %q "${python_setup}"); set +e; cd ${repository} && ${python} -c 'import sys; print(sys.executable, sys.version)' &&
        CUDA_VISIBLE_DEVICES=${python_gpus} DISTRIBUTED_BRIDGE_REQUIRE_TORCH=1 DISTRIBUTED_BRIDGE_REQUIRE_GPUS=${require_gpus} \
        PYTHONPATH=${repository}/python ${python} -m unittest discover -v -s tests"
}

# The Julia client launches the Python worker itself: Python gets the Python host's setup through a wrapper, and Julia
# runs without the library path that setup may set (the site's libraries are not Julia's). The worker runs on CPUs.
part_integration() {
    local wrapper=${output}/integration-python.sh
    printf '#!/bin/bash\nset -e\n%s\nset +e\nexport CUDA_VISIBLE_DEVICES=\nexec %s "$@"\n' "${python_setup}" "${python}" > "${wrapper}"
    chmod +x "${wrapper}"
    run "${python_host}" "cd ${repository} && env -u LD_LIBRARY_PATH ${julia} --project=. --startup-file=no \
            -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' &&
        for ranks in 1 3; do
            echo \"=== integration, \${ranks} rank(s)\"
            env -u LD_LIBRARY_PATH timeout --kill-after=30 900 ${julia} --project=. --startup-file=no \
                test/integration/workers.jl ${wrapper} \${ranks} || exit 1
        done"
}

pids=()        # indexed like parts (bash 3 has no associative arrays)
for part in "${parts[@]}"; do
    declare -F "part_${part}" >/dev/null || { echo "unknown part ${part} (julia mpi python integration)" >&2; exit 2; }
    echo "starting ${part} -> ${output}/${part}.log"
    "part_${part}" > "${output}/${part}.log" 2>&1 &
    pids+=($!)
done
failed=0; : > "${output}/summary.txt"
for i in "${!parts[@]}"; do
    part=${parts[$i]}
    if wait "${pids[$i]}"; then result=PASS; else result=FAIL; failed=$((failed+1)); fi
    printf '%-8s %s  %s\n' "${part}" "${result}" "${output}/${part}.log" | tee -a "${output}/summary.txt"
done
[[ ${failed} -eq 0 ]] && echo "REGRESSION_OK" || echo "REGRESSION_FAILED parts=${failed}"
exit $(( failed > 0 ))
