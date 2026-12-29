# Running commands, and MPI programs on several ranks, with a hard timeout, so a deadlock becomes a reported failure.

"""
    run_bounded(command; timeout) -> (status, output)

Runs `command` with stdout and stderr captured and stdin from /dev/null. `status` is `:ok` (exit 0), `:failed` (any
other end) or `:timeout`.

The command runs in a session of its own (so in its own process group), under a wrapper shell beside a watchdog. The
watchdog enforces the limit: when `timeout` seconds have passed it writes "expired" to a file of its own, then sends
the whole group SIGTERM and SIGKILL 10 s later. A run is a timeout only when that file says so; an end by any other
cause (an external SIGTERM or SIGKILL, the OOM killer, an exit status of its own) is a failure, whatever the command
printed. The
watchdog also ends the group, in the same way, when this process ends: it waits on a pipe whose only writer is this
process, which reaches end-of-file however this process ends (killed, reaped or not). When the command ends, whatever of
its group is still running (ranks that outlive their launcher) is killed. Output still held open by a process that left
the group is waited for at most 10 s.
"""
function run_bounded(command::Cmd; timeout::Real)
    expiry = tempname()
    wrapped = Cmd(Cmd(["bash", "-c", _WATCHDOG, "_", expiry, string(Float64(timeout)), command.exec...]);
                  env = command.env, dir = command.dir, detach = true)
    pipe = Pipe()
    lifetime = Pipe()                   # the watchdog's stdin; its write end stays in this process alone
    Base.link_pipe!(lifetime; reader_supports_async = false, writer_supports_async = true)
    process = run(pipeline(ignorestatus(wrapped); stdin = lifetime.out, stdout = pipe, stderr = pipe); wait = false)
    group = getpid(process)             # detach: a new session, so the wrapper's pid is the group id
    close(pipe.in)
    close(lifetime.out)
    reader = @async read(pipe, String)
    # the watchdog ends the case by itself; this only guards against the watchdog failing
    if timedwait(() -> process_exited(process), timeout + 30; pollint = 0.2) === :timed_out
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
    timed_out = isfile(expiry) && strip(read(expiry, String)) == "expired"
    rm(expiry; force = true); rm(expiry * ".claim"; force = true, recursive = true)
    status = timed_out ? :timeout : success(process) ? :ok : :failed
    return status, output
end

# The case's process group: this wrapper shell, the watchdog in the background and the command beside it (children of
# the wrapper both, so the command never sees the watchdog as a child of its own). The watchdog reads the supervisor's
# lifetime pipe (fd 3 here; a background job's stdin would be /dev/null) for at most the limit. Whether the command
# ended before the limit is decided once, by an atomic claim (mkdir of $1.claim) that the first of the two takes: the
# wrapper when the command ends, the watchdog when the limit passes. If the watchdog takes it, it records "expired" in
# its file ($1) and sends the whole group TERM, then KILL 10 s later (it ignores TERM to survive until the KILL); if the
# wrapper takes it, it kills and reaps the watchdog and exits with the command's status. When the supervisor is gone
# (end-of-file), the watchdog ends the group without a claim.
const _WATCHDOG = raw"""
expiry=$1 limit=$2; shift 2
exec 3<&0 </dev/null
( trap '' TERM; exec >/dev/null 2>&1
  read -r -t "$limit" -u 3 _
  if [ $? -gt 128 ]; then
      mkdir "$expiry.claim" 2>/dev/null || exit 0      # the command ended first
      echo expired > "$expiry"
  fi
  kill -TERM 0; sleep 10; kill -KILL 0 ) &
watchdog=$!
"$@" 3<&- &
command=$!
exec 3<&-
wait "$command"
status=$?
if mkdir "$expiry.claim" 2>/dev/null; then
    kill -KILL "$watchdog" 2>/dev/null; wait "$watchdog" 2>/dev/null
fi
exit "$status"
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
