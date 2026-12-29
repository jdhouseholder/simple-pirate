# Simple PIRate 🏴‍☠️🏝️💰

*Arrrggg, I can't tell what ye be looking for*

Simple pir with support for large records in python implemented with numpy (and numba for large matrices)!

Based on *One Server for the Price of Two: Simple and Fast Single-Server Private Information Retrieval*
* [Repo](https://github.com/ahenzinger/simplepir/tree/main)
* [Paper](https://eprint.iacr.org/2022/949)

## Running the project

* `uv run pytest`
* `uv run -m simple_pirate.examples.demo`
* `uv run -m simple_pirate.examples.demo2`

The default tests skip five long-running stress tests. Each one sends a fresh
query for every record in a million-record database. Run them with
`uv run pytest -m slow`.

## Looking up a record

```python
import numpy as np

from simple_pirate.parameters import solve_system_parameters
from simple_pirate.simplepir import SimplePirClient, SimplePirServer

data = np.array([21, 42, 63, 84], dtype=np.uint64)
params = solve_system_parameters(entries=len(data), bits_per_entry=8)
server = SimplePirServer(params, data)
client = SimplePirClient(params, server.get_offline_data())

state, query = client.query(1)
answer = server.answer([query])[0]
assert client.recover(state, answer) == 42
```

Keep `state` on the client. Only send the query vector to the server.
Indexes are zero-based. The database is a flat array of nonnegative integers.
Records of 1–64 bits use one word each. Larger records use consecutive 64-bit
words and must be a multiple of 64 bits wide. For example, a 512-bit record
uses eight words. `entries` counts records. `recover` returns a scalar for
single-word records and a list for larger records. `recover_large_record`
always returns a list.

For arbitrary batches, `server.answer(queries)` returns one full answer per
query in input order. To scan the database once, use
`states, queries = client.query_partitioned(indices)` and
`answer = server.answer_partitioned(queries)`. Pass the same combined
`answer` to `client.recover(state, answer)` for each state. This requires
one index in each consecutive partition, in order. Partitions have equal
numbers of complete record rows, with the remainder in the last partition.

## Query privacy

The target guarantee is that a server cannot efficiently distinguish queries
for two different indexes under the decisional learning-with-errors (LWE)
assumption. The client sends `A @ s + e + delta * unit_vector(column)`
modulo `2**32`. The row and the position within a packed element stay local.
Under the paper's assumptions, `A @ s + e` looks uniform given the public
matrix. Adding the column selector preserves uniformity. Public zero padding
depends only on the database shape.

This argument assumes a properly generated public matrix, suitable LWE
parameters and fresh independent secrets and errors on every query. The
implementation expands a public server-generated seed with SHAKE-256 and
assumes honest setup. See [SimplePIR, Figure 2 and Section 4.1](https://eprint.iacr.org/2022/949.pdf#page=6)
and [Appendix C.2, including repeated queries](https://eprint.iacr.org/2022/949.pdf#page=20).

Batch size, partition schedule and request timing are visible to the server.
Keep the schedule independent of private choices. PIR alone gives no answer
authentication or database confidentiality against clients. Functional tests
cannot establish a concrete security level or side-channel resistance.
