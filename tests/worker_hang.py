"""A worker that stops answering, for the client's deadlines (test/integration/workers.jl): "handshake" accepts the
connection and never answers HELLO; "shutdown" answers the handshake (two operations: "wait" waits the metadata's
seconds and answers; "sink" takes an array and never reads it) and never answers SHUTDOWN. Launched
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
        P.write_frame(stream, P.Frame(P.READY, metadata={"world": 1, "op.wait.inputs": "", "op.wait.outputs": "",
                                                         "op.sink.inputs": "x:float64:1", "op.sink.outputs": ""}))
        while True:
            frame = reader.head()
            if frame is None or frame.kind != P.REQUEST:
                break                               # SHUTDOWN (or the connection closed): never answered
            if frame.name == "sink":
                break                               # the payload is never read: the client's write stalls
            time.sleep(frame.metadata["seconds"])
            P.write_frame(stream, P.Frame(P.RESPONSE, frame.name, request_id=frame.request_id))
    time.sleep(600)


if __name__ == "__main__":
    main(sys.argv[1])
