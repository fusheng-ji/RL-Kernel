"""Write the smoke-test protocol of stage S0: protocol_v0 with a tiny evaluation.

Same schema and values as the real protocol except evaluation cadence 1, one sample per
problem and 1024 new tokens, so S0 runs train -> checkpoint -> eval -> capture -> report in
minutes. Validated with the protocol's own validator.

usage: python make_smoke_protocol.py PROTOCOL_V0 OUT
"""

from __future__ import annotations

import copy
import sys

import yaml

from rl_engine.integrations.orchestrators.areal.experiments.protocol import validate_protocol


def main() -> int:
    source, out = sys.argv[1], sys.argv[2]
    data = yaml.safe_load(open(source, encoding="utf-8"))
    smoke = copy.deepcopy(data)
    smoke["protocol_id"] = f"{data['protocol_id']}-smoke"
    smoke["status"] = "proposal"
    smoke["evaluation"]["cadence_steps"] = 1
    smoke["evaluation"]["sampling"]["max_new_tokens"] = 1024
    for bench in smoke["evaluation"]["benchmarks"]:
        bench["samples_per_problem"] = 1
    errors = validate_protocol(smoke)
    if errors:
        print("\n".join(errors))
        return 1
    with open(out, "w", encoding="utf-8") as handle:
        yaml.safe_dump(smoke, handle, sort_keys=False)
    print(f"smoke protocol written: {smoke['protocol_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
