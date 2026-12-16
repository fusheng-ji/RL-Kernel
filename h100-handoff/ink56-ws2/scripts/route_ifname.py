"""Print the name of the local IPv4 interface that routes to <addr> (the Ray head).

Multi-homed nodes can have several up interfaces; NCCL's and Gloo's own choice may
be one whose address the other node cannot reach (seen on B200: bootstrap "No route
to host"). The kernel's route to the head picks the source address; this maps that
address back to its interface. On the head node the source is the head address.
Prints nothing and exits 1 if no interface holds the source address.
usage: python3 route_ifname.py <addr>
"""

import fcntl
import socket
import struct
import sys

SIOCGIFADDR = 0x8915


def main() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # A UDP connect sends nothing; it only resolves the route and the source address.
    s.connect((sys.argv[1], 9))
    src = s.getsockname()[0]
    for _, name in socket.if_nameindex():
        try:
            raw = fcntl.ioctl(s.fileno(), SIOCGIFADDR, struct.pack("256s", name.encode()[:15]))
        except OSError:
            continue
        if socket.inet_ntoa(raw[20:24]) == src:
            print(name)
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
