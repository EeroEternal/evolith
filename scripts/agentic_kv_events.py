"""Count KV events from a dedicated Nebula fanout in an isolated test container."""

import zmq
import msgpack
import json
import collections
import os

s = zmq.Context.instance().socket(zmq.SUB)
s.setsockopt(zmq.SUBSCRIBE, b"")
s.bind("tcp://127.0.0.1:6001")
counts = collections.Counter()


def publish():
    with open("/tmp/events.new", "w") as out:
        json.dump(dict(counts), out)
    os.replace("/tmp/events.new", "/tmp/events.json")


publish()
while True:
    frames = s.recv_multipart()
    for e in msgpack.unpackb(frames[2], raw=False)[1]:
        counts[e.get("medium", "-") + "_" + e["type"]] += len(e.get("block_hashes", []))
    publish()
