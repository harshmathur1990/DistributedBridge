# Running commands, and MPI programs on several ranks, with a hard timeout, so a deadlock becomes a reported failure.

"""
    run_bounded(command; timeout) -> (status, output)

Runs `command` with stdout and stderr captured. `status` is `:ok` (exit 0), `:failed` (any other exit) or `:timeout`:
after `timeout` seconds the process gets SIGTERM, and SIGKILL 10 s later.
"""
function run_bounded(command::Cmd; timeout::Real)
    pipe = Pipe()
    process = run(pipeline(ignorestatus(command); stdout = pipe, stderr = pipe); wait = false)
    close(pipe.in)
    reader = @async read(pipe, String)
    if timedwait(() -> process_exited(process), timeout; pollint = 0.2) === :timed_out
        kill(process, Base.SIGTERM)
        timedwait(() -> process_exited(process), 10; pollint = 0.2) === :timed_out && kill(process, Base.SIGKILL)
        wait(process)
        # a rank that outlives the launcher may keep the pipe open; do not wait for it
        output = timedwait(() -> istaskdone(reader), 10; pollint = 0.2) === :ok ? fetch(reader) : "(output not closed)"
        return :timeout, output
    end
    return success(process) ? :ok : :failed, fetch(reader)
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
