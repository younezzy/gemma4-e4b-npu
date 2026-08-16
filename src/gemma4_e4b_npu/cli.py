import argparse
import json
import sys

from gemma4_e4b_npu.config import CTX_LEN, HOST, PMODE, PORT, Q_LEN
from gemma4_e4b_npu import flm


def main():
    parser = argparse.ArgumentParser(prog="gemma4-e4b-npu")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check")
    sub.add_parser("pull")

    serve = sub.add_parser("serve")
    serve.add_argument("--host", default=HOST)
    serve.add_argument("--port", type=int, default=PORT)
    serve.add_argument("--ctx-len", type=int, default=CTX_LEN)
    serve.add_argument("--pmode", default=PMODE)
    serve.add_argument("--q-len", type=int, default=Q_LEN)

    run = sub.add_parser("run")
    run.add_argument("--ctx-len", type=int, default=CTX_LEN)
    run.add_argument("--pmode", default=PMODE)

    args = parser.parse_args()

    try:
        if args.cmd == "check":
            info = flm.status()
            print(json.dumps(info, indent=2))
            if info["flm_exe_error"]:
                return 1
            if not info["weights_ready"]:
                return 2
            return 0
        if args.cmd == "pull":
            return flm.pull()
        if args.cmd == "serve":
            return flm.serve(args.host, args.port, args.ctx_len, args.pmode, args.q_len)
        if args.cmd == "run":
            return flm.run(args.ctx_len, args.pmode)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
