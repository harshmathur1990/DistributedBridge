# Running commands, and MPI programs on several ranks, with a hard timeout, so a deadlock becomes a reported failure.

"""
    run_bounded(command; timeout) -> (status, output)

Runs `command` with stdout and stderr captured. `status` is `:ok` (exit 0), `:failed` (any other exit) or `:timeout`:
after `timeout` seconds the process gets SIGTERM, and SIGKILL 10 s later. The command runs in its own process group,
and whatever of that group is still running when the command ends (ranks that outlive their launcher) is killed with
it. Output still held open by a process that left the group is waited for at most 10 s.

Where GNU `timeout` exists (Linux), it enforces the limit: it puts the command in its own process group and signals
that group. That group is outside this process's, so a part timeout of run_regression.sh that ends this Julia process
does not reach it; a watchdog inside the group therefore ends the group (TERM, then KILL 10 s later) within about a
second of this process's death. Elsewhere the command is detached into its own session and this function enforces the
limit.

A run counts as a timeout only when it lasted at least `timeout` seconds: an exit status of 124 or 137 or a SIGKILL
before that (the OOM killer, a crash, an external kill) is a failure.
"""
function run_bounded(command::Cmd; timeout::Real)
    gnu_timeout = Sys.islinux() && Sys.which("timeout") !== nothing
    # either way the first process is the leader of a new process group, so its pid is the group id
    command = gnu_timeout ?
        Cmd(Cmd(["timeout", "--kill-after=10", string(ceil(Int, timeout)), "bash", "-c", _WATCHDOG, "_",
                 string(getpid()), command.exec...]); env = command.env, dir = command.dir) :
        Cmd(command; detach = true)
    pipe = Pipe()
    started = time()
    process = run(pipeline(ignorestatus(command); stdout = pipe, stderr = pipe); wait = false)
    group = getpid(process)
    close(pipe.in)
    reader = @async read(pipe, String)
    # GNU timeout ends by itself; the margin only guards against it hanging
    timed_out = timedwait(() -> process_exited(process), timeout + (gnu_timeout ? 30 : 0); pollint = 0.2) === :timed_out
    if timed_out
        _signal(group, "TERM")
        timedwait(() -> process_exited(process), 10; pollint = 0.2) === :timed_out && _signal(group, "KILL")
    end
    wait(process)
    # GNU timeout exits 124 after SIGTERM worked; when it had to send SIGKILL to the group it is killed with it. Both
    # count only once the limit was reached, since a command can also exit 124 or 137, or be killed, by itself.
    timed_out |= gnu_timeout && time() - started >= timeout &&
                 (process.exitcode in (124, 137) || process.termsignal == 9)
    _signal(group, "KILL")               # the rest of the group, if any
    if timedwait(() -> istaskdone(reader), 10; pollint = 0.2) === :ok
        output = fetch(reader)
    else
        close(pipe)
        output = "(output still held open by a process outside this group)"
    end
    status = timed_out ? :timeout : success(process) ? :ok : :failed
    return status, output
end

# Runs inside the case's process group, before the command (exec'd in its place): a background loop that, once the
# supervising Julia process (pid $1) is gone, sends TERM to the whole group and KILL 10 s later. It ignores TERM itself,
# so that it survives its own TERM to send the KILL. When the case ends normally, the supervisor kills the group, and
# this loop with it.
const _WATCHDOG = raw"""
supervisor=$1; shift
( trap '' TERM; exec >/dev/null 2>&1
  while kill -0 "$supervisor" 2>/dev/null; do sleep 1; done
  kill -TERM 0; sleep 10; kill -KILL 0 ) &
exec "$@"
"""

# every process of the process group `group`
function _signal(group::Integer, signal::AbstractString)
    run(pipeline(ignorestatus(`kill -s $signal -- -$group`); stderr = devnull))
    return nothing
end

"""
    run_ranks(mpiexec, script, ranks; timeout, threads = 1, args = String[]) -> (status, output)

Runs the Julia `script` on `ranks` MPI ranks with this project, as `run_bounded` does.
"""
function run_ranks(mpiexec::Cmd, script::AbstractString, ranks::Integer; timeout::Real, threads::Integer = 1,
                   args = String[])
    julia = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --startup-file=no --threads=$threads`
    return run_bounded(`$mpiexec -n $ranks $julia $script $args`; timeout = timeout)
end
