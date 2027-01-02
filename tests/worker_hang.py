"""A worker that stops answering, for the client's deadlines (test/integration/workers.jl): "handshake" accepts the
connection and never answers HELLO; "shutdown" answers the handshake (no operations) and never answers SHUTDOWN. Launched
by the Julia client, which gives it its token and port file."""
import sys
import time

from distributed_bridge.worker import Server, environment
from distributed_bridge.worker import protocol as P


def main(mode):
    launch = environment()
    listener, port = Server.listen(launch["port"], launch["bind_host"], launch["port_file"])
    stream, _ = listener.accept()
    reader = P.Reader(stream)
    reader.head()                                   # HELLO
    if mode == "shutdown":
        P.write_frame(stream, P.Frame(P.READY, metadata={"world": 1}))
        reader.head()                               # SHUTDOWN, never answered
    time.sleep(600)


if __name__ == "__main__":
    main(sys.argv[1])
