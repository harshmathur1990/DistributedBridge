# Development

## Working on the library and an application together

An application normally uses a pinned release. To try a change in the library from inside the application, point the
application's environment at a local checkout, and switch back afterwards.

Julia, in the application's environment:

```julia
using Pkg
Pkg.develop(path = "/path/to/DistributedBridge")   # use the checkout
Pkg.free("DistributedBridge")                      # back to the pinned version
```

Python, in the application's virtual environment:

```bash
pip install -e /path/to/DistributedBridge/python            # use the checkout
pip install "distributed-bridge @ git+https://github.com/harshmathur1990/DistributedBridge.git@<tag>#subdirectory=python"
```

Do not commit an application's environment while it points at a local checkout.

## Fixing a communication defect

1. Write a test here that fails because of the defect (for a hang: a test that times out).
2. Fix it here; run `./run_regression.sh`.
3. Release a new version.
4. Update the pinned version in the application, in its own pull request, and run the application's regression.

## Documentation

```bash
pip install -r docs/requirements.txt
mkdocs serve          # or: mkdocs build --strict
```

Only implemented and tested capabilities are documented as available.
