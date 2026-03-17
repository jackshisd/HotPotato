# Hot Potato SDR Game

This repository currently focuses on a multi-SDR Hot Potato game over Pluto SDR links.

There are two main scripts:

- `HotPotatoMaster.py`: one-controller mode (single process controls all SDR nodes)
- `HotPotatoPlayer.py`: distributed player mode (one script per person/device)

Both use the same DBPSK packet transport idea:

- known preamble for sync,
- packed game payload,
- CRC validation,
- retries around SDR TX/RX timing.

## Quick Start

## Option A: Master Mode (Easiest For Testing)

Use `HotPotatoMaster.py` when one computer controls all SDR tokens.

1. Edit token list in `HotPotatoMaster.py`:

```python
TOKENS_MANUAL = [
    "token_node1",
    "token_node2",
    "token_node3",
]
```

2. Optional gameplay settings in `HotPotatoMaster.py`:

- `START_NODE_MANUAL`
- `FUSE_MS_MANUAL` (default 10000 ms)
- `RX_GAINS_MANUAL`
- `TX_GAINS_MANUAL`

3. Run:

```bash
python3.10 HotPotatoMaster.py
```

You will be prompted to choose the target node each pass.

## Option B: Player Mode (Split Across People)

Use `HotPotatoPlayer.py` when each player runs their own SDR.

Each player edits:

- `TOKEN_MANUAL` -> that player's SDR token
- `NODE_ID_MANUAL` -> unique node id
- `NODE_IDS_MANUAL` -> same list for everyone (example `[1, 2, 3]`)
- exactly one player sets `START_HOLDER_MANUAL = True`

Run on each player machine:

```bash
python3.10 HotPotatoPlayer.py
```

## How To Play

1. The current holder is shown in terminal output.
2. Holder chooses who to pass to (cannot choose self).
3. Fuse counts down in milliseconds.
4. If fuse hits 0 while holding, that node explodes and is eliminated.
5. In master mode:
   - after an elimination, game pauses for Enter,
   - then continues with remaining players,
   - final stats print when one winner remains.

## What The Code Is Doing (Logic)

## 1) Packet Layer

Each transmitted frame contains:

- `PACKET_MAGIC` marker
- game metadata (game id, sequence, holder, fuse, etc.)
- CRC32

On receive, packets are accepted only if:

- magic matches,
- CRC matches,
- fields match expected game constraints.

## 2) Physical Link Layer

- Modulation: differential BPSK (DBPSK)
- Preamble: deterministic random bit pattern
- Framing: preamble + packet bits repeated across the TX burst
- Receiver:
  - capture IQ,
  - smooth and symbol-sample at candidate phases,
  - correlate for preamble,
  - decode and CRC-check payload.

## 3) Game State Machine (Master)

In `HotPotatoMaster.py`:

1. Keep list of active nodes.
2. Track current holder and remaining fuse.
3. On each turn:
   - choose pass target (interactive or random),
   - decrement fuse by decision/pass time,
   - transmit packet from holder SDR,
   - verify target received packet.
4. If fuse expires, eliminate holder.
5. Pause for user input after elimination when more than one node remains.
6. Continue until one node remains.
7. Print final stats:
   - winner,
   - elimination order,
   - longest holder total time,
   - fastest successful pass.

## 4) Game State Machine (Player)

In `HotPotatoPlayer.py`:

1. Each player listens continuously.
2. On new packet, prints pass/elimination notifications.
3. If packet holder is this node:
   - prompt for target,
   - fuse keeps counting down while user is deciding,
   - if timer expires during choice, player explodes.
4. Broadcast updated packet to all.

## Tuning Tips

- Start with 2 nodes, then move to 3.
- If one link is weak, increase only that target node's RX gain first.
- Keep antennas similarly oriented and avoid extreme near-field saturation.
- If decode reliability drops, lower data pressure by increasing retries and/or buffer tuning.

## Notes

- This README reflects the current Hot Potato game scripts, not the old lab31-lab37 flow.
- Legacy experiment files may still exist in the repository for reference/history.
