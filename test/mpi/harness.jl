# Running commands, and MPI programs on several ranks, with a hard timeout, so a deadlock becomes a reported failure.

"""
    run_bounded(command; timeout) -> (status, output)

Runs `command` with stdout and stderr captured. `status` is `:ok` (exit 0), `:failed` (any other exit) or `:timeout`:
after `timeout` seconds the process gets SIGTERM, and SIGKILL 10 s later. The command runs in its own process group,
and whatever of that group is still running when the command ends (ranks that outlive their launcher) is killed with
it. Output still held open by a process that left the group is waited for at most 10 s.

Where GNU `timeout` exists (Linux), it enforces the limit: it puts the command in its own process group and signals
that group, and a run is a timeout only when timeout reports that it fired (`--verbose`); an exit status of 124 or 137
or a SIGKILL without that report (the OOM killer, a crash, an external kill) is a failure. The group is outside this
process's, so a part timeout of run_regression.sh that ends this Julia process does not reach it: a watchdog in the
group, beside the command, waits for end-of-file on a pipe whose only writer is this process, and then sends the group
TERM and KILL 10 s later. The pipe closes when this process exits however it ends, reaped or not. Elsewhere the command
is detached into its own session and this function enforces the limit. The command's stdin is /dev/null.
"""
function run_bounded(command::Cmd; timeout::Real)
    gnu_timeout = Sys.islinux() && Sys.which("timeout") !== nothing
    # either way the first process is the leader of a new process group, so its pid is the group id
    environment = command.env === nothing ? nothing : filter(!startswith("LC_ALL="), command.env)
    command = gnu_timeout ?
        addenv(Cmd(Cmd(["timeout", "--verbose", "--kill-after=10", string(Float64(timeout)), "bash", "-c", _WATCHDOG,
                        "_", command.exec...]); env = environment, dir = command.dir), "LC_ALL" => "C") :
        Cmd(command; detach = true)
    pipe = Pipe()
    lifetime = Pipe()                   # the watchdog's stdin; its write end stays in this process alone
    Base.link_pipe!(lifetime; reader_supports_async = false, writer_supports_async = true)
    process = run(pipeline(ignorestatus(command); stdin = gnu_timeout ? lifetime.out : devnull, stdout = pipe,
                           stderr = pipe); wait = false)
    group = getpid(process)
    close(pipe.in)
    close(lifetime.out)
    reader = @async read(pipe, String)
    # GNU timeout ends by itself; the margin only guards against it hanging
    timed_out = timedwait(() -> process_exited(process), timeout + (gnu_timeout ? 30 : 0); pollint = 0.2) === :timed_out
    if timed_out
        _signal(group, "TERM")
        timedwait(() -> process_exited(process), 10; pollint = 0.2) === :timed_out && _signal(group, "KILL")
    end
    wait(process)
    _signal(group, "KILL")               # the rest of the group, the watchdog included
    close(lifetime.in)
    if timedwait(() -> istaskdone(reader), 10; pollint = 0.2) === :ok
        output = fetch(reader)
    else
        close(pipe)
        output = "(output still held open by a process outside this group)"
    end
    # GNU timeout says when it fired; an exit status alone (124, 137, a SIGKILL) can also come from elsewhere
    timed_out |= gnu_timeout && occursin(r"(?m)^timeout: sending signal TERM to command", output)
    status = timed_out ? :timeout : success(process) ? :ok : :failed
    return status, output
end

# Runs inside the case's process group (as GNU timeout's command): a watchdog in the background and the command beside
# it, both children of this shell, so that the command never sees the watchdog as a child of its own. The watchdog reads
# its stdin (fd 3 here), the supervisor's lifetime pipe, until end-of-file, then sends the whole group TERM and KILL 10 s
# later; it ignores TERM itself to survive until the KILL. The shell waits for the command alone and exits with its
# status. (A background job's stdin would be /dev/null, hence the explicit fd 3.)
const _WATCHDOG = raw"""
exec 3<&0 </dev/null
( trap '' TERM; exec >/dev/null 2>&1; cat <&3; kill -TERM 0; sleep 10; kill -KILL 0 ) &
"$@" 3<&- &
command=$!
exec 3<&-
wait "$command"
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
