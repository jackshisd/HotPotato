from __future__ import annotations

import argparse
import random
import select
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from remoteRF.drivers.adalm_pluto import adi


LAB3_DIR = Path(__file__).resolve().parent / "lab3"
LAB3_DIR.mkdir(exist_ok=True)

PACKET_MAGIC = b"HP01"
PREAMBLE_SEED = 132
PREAMBLE_BITS = 128

# Manual runtime config so you can run this file directly with no CLI args.
TOKENS_MANUAL = [
    "80jQiFMyBe8",  # Node 1 token
    "-Eu8VyugbJ4",  # Node 2 token
    "Yyj6TTGPVE0",  # Node 3 token
]
START_NODE_MANUAL = 1
GAME_ID_MANUAL = 1
FUSE_MS_MANUAL = 10000
PASS_MIN_MS_MANUAL = 300
PASS_MAX_MS_MANUAL = 900
INTERACTIVE_PASS_MANUAL = True
PASS_TIMEOUT_MS_MANUAL = 4500
RX_GAINS_MANUAL = [45.0, 45.0, 56.0]
TX_GAINS_MANUAL = [-30.0, -28.0, -30.0]


@dataclass
class LinkConfig:
    sample_rate: int = int(1e6)
    carrier_hz: int = int(915e6)
    tx_gain_db: float = -35.0
    rx_gain_db: float = 45.0
    rx_buffer_size: int = int(120_000)
    sps: int = 10


@dataclass
class PotatoPacket:
    game_id: int
    seq: int
    holder_id: int
    fuse_ms_remaining: int


def _bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.uint8)


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    n = (bits.size // 8) * 8
    if n <= 0:
        return b""
    return np.packbits(bits[:n].astype(np.uint8)).tobytes()


def _dbpsk_mod(bits: np.ndarray) -> np.ndarray:
    bits = bits.astype(np.uint8)
    out = np.empty(bits.size, dtype=np.complex128)
    phase = 0.0
    for i, b in enumerate(bits):
        if b == 1:
            phase += np.pi
        out[i] = np.exp(1j * phase)
    return out


def _dbpsk_demod(symbols: np.ndarray) -> np.ndarray:
    if symbols.size < 2:
        return np.zeros(0, dtype=np.uint8)
    d = symbols[1:] * np.conj(symbols[:-1])
    return (np.real(d) < 0).astype(np.uint8)


def _upsample_rect(symbols: np.ndarray, sps: int) -> np.ndarray:
    return np.repeat(symbols, sps)


def _preamble_bits() -> np.ndarray:
    rng = np.random.default_rng(PREAMBLE_SEED)
    return rng.integers(0, 2, size=PREAMBLE_BITS, dtype=np.uint8)


def encode_packet(pkt: PotatoPacket) -> bytes:
    body = struct.pack(
        ">HHBI",
        int(pkt.game_id) & 0xFFFF,
        int(pkt.seq) & 0xFFFF,
        int(pkt.holder_id) & 0xFF,
        int(pkt.fuse_ms_remaining) & 0xFFFFFFFF,
    )
    crc = (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    return PACKET_MAGIC + body + crc


def decode_packet(packet_bytes: bytes) -> PotatoPacket | None:
    if len(packet_bytes) < 4 + 2 + 2 + 1 + 4 + 4:
        return None
    if packet_bytes[:4] != PACKET_MAGIC:
        return None

    body = packet_bytes[4 : 4 + 2 + 2 + 1 + 4]
    crc_rx = packet_bytes[4 + 2 + 2 + 1 + 4 : 4 + 2 + 2 + 1 + 4 + 4]
    crc_calc = (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    if crc_rx != crc_calc:
        return None

    game_id, seq, holder_id, fuse_ms_remaining = struct.unpack(
        ">HHBI", body
    )
    return PotatoPacket(
        game_id=game_id,
        seq=seq,
        holder_id=holder_id,
        fuse_ms_remaining=fuse_ms_remaining,
    )


def build_tx_waveform(packet_bytes: bytes, cfg: LinkConfig, repeats: int = 20) -> np.ndarray:
    preamble = _preamble_bits()
    packet_bits = _bytes_to_bits(packet_bytes)
    frame_bits = np.concatenate([preamble, packet_bits])

    stream_bits = np.tile(frame_bits, int(repeats))
    tx_syms = _dbpsk_mod(stream_bits)
    tx = _upsample_rect(tx_syms, cfg.sps)
    tx = tx / (np.max(np.abs(tx)) + 1e-12)
    return tx.astype(np.complex64)


def decode_capture(rx: np.ndarray, cfg: LinkConfig) -> PotatoPacket | None:
    preamble_bits = _preamble_bits()

    rx = rx.astype(np.complex128)
    rx = rx / (np.max(np.abs(rx)) + 1e-12)
    smooth = np.convolve(rx, np.ones(cfg.sps) / cfg.sps, mode="same")

    for phase in range(cfg.sps):
        syms = smooth[phase:: cfg.sps]
        bits = _dbpsk_demod(syms)
        pkt = _find_packet_from_bits(bits, preamble_bits)
        if pkt is not None:
            return pkt

    return None


def _find_packet_from_bits(hard_bits: np.ndarray, preamble_bits: np.ndarray) -> PotatoPacket | None:
    min_packet_bytes = 4 + 2 + 2 + 1 + 4 + 4
    min_total_bits = preamble_bits.size + (min_packet_bytes * 8)
    if hard_bits.size < min_total_bits:
        return None

    a = 2 * hard_bits.astype(np.int16) - 1
    b = 2 * preamble_bits.astype(np.int16) - 1
    corr = np.correlate(a, b, mode="valid")
    if corr.size == 0:
        return None

    order = np.argsort(corr)[::-1]
    for start in order[:20]:
        if corr[start] < 0.45 * preamble_bits.size:
            continue

        pos = start + preamble_bits.size
        packet_bits = hard_bits[pos : pos + min_packet_bytes * 8]
        if packet_bits.size < min_packet_bytes * 8:
            continue

        packet_bytes = _bits_to_bytes(packet_bits)
        pkt = decode_packet(packet_bytes)
        if pkt is not None:
            return pkt

    return None


def setup_sdr(token: str, cfg: LinkConfig) -> adi.Pluto:
    sdr = adi.Pluto(token=token)
    sdr.sample_rate = int(cfg.sample_rate)

    sdr.tx_destroy_buffer()
    sdr.tx_rf_bandwidth = int(cfg.sample_rate)
    sdr.tx_lo = int(cfg.carrier_hz)
    sdr.tx_hardwaregain_chan0 = float(cfg.tx_gain_db)
    sdr.tx_cyclic_buffer = True

    sdr.rx_destroy_buffer()
    sdr.rx_lo = int(cfg.carrier_hz)
    sdr.rx_rf_bandwidth = int(cfg.sample_rate)
    sdr.rx_buffer_size = int(cfg.rx_buffer_size)
    sdr.gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = float(cfg.rx_gain_db)
    return sdr


def set_sdr_rx_gain(sdr: adi.Pluto, gain_db: float) -> None:
    sdr.rx_hardwaregain_chan0 = float(gain_db)


def set_sdr_tx_gain(sdr: adi.Pluto, gain_db: float) -> None:
    sdr.tx_hardwaregain_chan0 = float(gain_db)


def teardown_sdr(sdr: adi.Pluto) -> None:
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass
    try:
        sdr.rx_destroy_buffer()
    except Exception:
        pass


def _build_scaled_tx_for_packet(pkt: PotatoPacket, cfg: LinkConfig) -> np.ndarray:
    payload = encode_packet(pkt)
    tx = build_tx_waveform(payload, cfg, repeats=60)
    tx_scaled = tx / (np.max(np.abs(tx)) + 1e-12) * (2**14)
    return tx_scaled


def start_packet_tx(sdr: adi.Pluto, tx_scaled: np.ndarray) -> None:
    sdr.tx_destroy_buffer()
    sdr.tx(tx_scaled)


def stop_packet_tx(sdr: adi.Pluto) -> None:
    sdr.tx_destroy_buffer()


def recv_packet_once(sdr: adi.Pluto, cfg: LinkConfig) -> PotatoPacket | None:
    sdr.rx_destroy_buffer()
    _ = sdr.rx()
    rx = sdr.rx()
    return decode_capture(rx, cfg)


def choose_target_with_fuse(
    candidates: list[int],
    fuse_start_ms: int,
) -> tuple[int | None, int]:
    print(f"Pass to node # ({candidates}): ", flush=True)
    t0 = time.monotonic()
    last_print_mono = 0.0

    while True:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        remaining_ms = int(fuse_start_ms) - elapsed_ms
        if remaining_ms <= 0:
            return None, 0

        now = time.monotonic()
        if (now - last_print_mono) >= 0.5:
            print(f"  Fuse: {remaining_ms} ms", flush=True)
            last_print_mono = now

        ready, _, _ = select.select([sys.stdin], [], [], 0.2)
        if not ready:
            continue

        raw = sys.stdin.readline().strip()
        try:
            choice = int(raw)
        except ValueError:
            print("Invalid entry. Enter a node number.", flush=True)
            continue
        if choice not in candidates:
            print(f"Node {choice} is not a valid target right now.", flush=True)
            continue

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        remaining_ms = int(fuse_start_ms) - elapsed_ms
        if remaining_ms <= 0:
            return None, 0
        return choice, remaining_ms


def _recv_packet_for_target(
    sdr: adi.Pluto,
    cfg: LinkConfig,
    expected_game_id: int,
    expected_seq: int,
    expected_holder: int,
    attempts: int = 10,
    max_wait_ms: int | None = None,
) -> PotatoPacket | None:
    t0 = time.monotonic()
    for i in range(attempts):
        if max_wait_ms is not None:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if elapsed_ms >= max_wait_ms:
                print(f"    RX local timeout after {elapsed_ms} ms", flush=True)
                break
        print(f"    RX attempt {i + 1}/{attempts}", flush=True)
        pkt = recv_packet_once(sdr, cfg)
        if max_wait_ms is not None:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if elapsed_ms >= max_wait_ms and pkt is None:
                print(f"    RX local timeout after {elapsed_ms} ms", flush=True)
                break
        if pkt is None:
            continue
        if pkt.game_id != expected_game_id:
            continue
        if pkt.seq < expected_seq:
            continue
        if pkt.holder_id != expected_holder:
            continue
        return pkt
    return None


def run_phase1(args: argparse.Namespace) -> None:
    cfg = LinkConfig(
        sample_rate=args.sample_rate,
        carrier_hz=args.carrier_hz,
        tx_gain_db=args.tx_gain_db,
        rx_gain_db=args.rx_gain_db,
        rx_buffer_size=args.rx_buffer_size,
        sps=args.sps,
    )

    tokens = [t for t in args.tokens if t]
    if len(tokens) < 2:
        raise ValueError("need at least two SDR tokens (set TOKENS_MANUAL or pass --tokens)")

    sdrs: dict[int, adi.Pluto] = {}
    for i, token in enumerate(tokens, start=1):
        sdrs[i] = setup_sdr(token, cfg)

    node_rx_gain: dict[int, float] = {}
    node_tx_gain: dict[int, float] = {}
    for i in sdrs.keys():
        if i - 1 < len(args.rx_gains):
            node_rx_gain[i] = float(args.rx_gains[i - 1])
        else:
            node_rx_gain[i] = float(cfg.rx_gain_db)
        set_sdr_rx_gain(sdrs[i], node_rx_gain[i])

        if i - 1 < len(args.tx_gains):
            node_tx_gain[i] = float(args.tx_gains[i - 1])
        else:
            node_tx_gain[i] = float(cfg.tx_gain_db)
        set_sdr_tx_gain(sdrs[i], node_tx_gain[i])

    configured_nodes = list(sdrs.keys())
    if args.start_node not in configured_nodes:
        raise ValueError(f"start node {args.start_node} is not in configured nodes {configured_nodes}")

    current_game_id = int(args.game_id)
    active_nodes = list(configured_nodes)
    holder = args.start_node
    fuse_remaining = int(args.fuse_ms)
    seq = 0
    eliminated_order: list[int] = []

    hold_time_ms: dict[int, int] = {n: 0 for n in configured_nodes}
    fastest_pass: tuple[int, int, int, int] | None = None

    try:
        print(
            f"Controller online. nodes={active_nodes} start={holder} fuse={fuse_remaining} ms game_id={current_game_id}",
            flush=True,
        )

        while len(active_nodes) > 1:
            candidates = [n for n in active_nodes if n != holder]
            if not candidates:
                break

            print(
                f"Current holder: node {holder} | fuse remaining: {fuse_remaining} ms",
                flush=True,
            )

            fuse_before_turn = int(fuse_remaining)

            if args.interactive_pass:
                print(
                    f"Holder is node {holder}. Choose next holder from {candidates}.",
                    flush=True,
                )
                target, remaining_after_choice = choose_target_with_fuse(
                    candidates=candidates,
                    fuse_start_ms=fuse_remaining,
                )
                fuse_remaining = remaining_after_choice
                consumed = max(0, fuse_before_turn - int(fuse_remaining))
                hold_time_ms[holder] += consumed
                if target is None or fuse_remaining <= 0:
                    exploded_node = holder
                    eliminated_order.append(exploded_node)
                    print(f"BOOM! Node {holder} exploded while choosing target.", flush=True)
                    active_nodes.remove(holder)
                    if len(active_nodes) > 1:
                        input("Press Enter to continue with remaining players... ")
                        holder = random.choice(active_nodes)
                        fuse_remaining = int(args.fuse_ms)
                        print(
                            f"Next round: active={active_nodes}, start={holder}, fuse={fuse_remaining} ms",
                            flush=True,
                        )
                    continue
            else:
                target = random.choice(candidates)

                upper = min(args.pass_max_ms, max(100, fuse_remaining - 150))
                lower = min(args.pass_min_ms, upper)
                if upper <= 0:
                    upper = 100
                    lower = 50

                delay_ms = random.randint(lower, upper)
                time.sleep(delay_ms / 1000.0)
                fuse_remaining -= delay_ms
                consumed = max(0, fuse_before_turn - int(fuse_remaining))
                hold_time_ms[holder] += consumed

            if fuse_remaining <= 0:
                exploded_node = holder
                eliminated_order.append(exploded_node)
                print(f"BOOM! Node {holder} exploded.", flush=True)
                active_nodes.remove(holder)
                if len(active_nodes) > 1:
                    input("Press Enter to continue with remaining players... ")
                    holder = random.choice(active_nodes)
                    fuse_remaining = int(args.fuse_ms)
                    print(
                        f"Next round: active={active_nodes}, start={holder}, fuse={fuse_remaining} ms",
                        flush=True,
                    )
                continue

            seq += 1
            pkt = PotatoPacket(
                game_id=current_game_id,
                seq=seq,
                holder_id=target,
                fuse_ms_remaining=fuse_remaining,
            )
            tx_scaled = _build_scaled_tx_for_packet(pkt, cfg)

            rx_pkt = None
            pass_t0 = time.monotonic()
            for r in range(args.pass_retries):
                elapsed_ms = int((time.monotonic() - pass_t0) * 1000)
                if elapsed_ms >= args.pass_timeout_ms:
                    print(
                        f"  pass timeout after {elapsed_ms} ms waiting for node {target}",
                        flush=True,
                    )
                    break

                print(
                    f"  pass retry {r + 1}/{args.pass_retries} to node {target}",
                    flush=True,
                )
                set_sdr_tx_gain(sdrs[holder], node_tx_gain[holder])
                start_packet_tx(sdrs[holder], tx_scaled)
                time.sleep(0.03)
                try:
                    remaining_ms = max(50, args.pass_timeout_ms - elapsed_ms)
                    rx_pkt = _recv_packet_for_target(
                        sdr=sdrs[target],
                        cfg=cfg,
                        expected_game_id=current_game_id,
                        expected_seq=seq,
                        expected_holder=target,
                        attempts=args.rx_attempts,
                        max_wait_ms=remaining_ms,
                    )
                finally:
                    stop_packet_tx(sdrs[holder])
                if rx_pkt is not None:
                    break

            if rx_pkt is None:
                fuse_remaining = max(1, fuse_remaining - 120)
                hold_time_ms[holder] += 120
                print(
                    f"Pass {holder}->{target} failed decode. seq={seq} fuse~{fuse_remaining} ms",
                    flush=True,
                )
                continue

            pass_ms = max(1, fuse_before_turn - int(rx_pkt.fuse_ms_remaining))
            if fastest_pass is None or pass_ms < fastest_pass[0]:
                fastest_pass = (pass_ms, seq, holder, target)

            holder = target
            fuse_remaining = int(rx_pkt.fuse_ms_remaining)
            print(
                f"Pass {seq}: holder -> node {holder}, fuse={fuse_remaining} ms",
                flush=True,
            )

        winner = active_nodes[0] if len(active_nodes) == 1 else None
        print("\n=== Game Stats ===", flush=True)
        if winner is not None:
            print(f"Winner: node {winner}", flush=True)
        else:
            print("Winner: unknown", flush=True)

        if eliminated_order:
            print(f"Elimination order: {eliminated_order}", flush=True)

        longest_node = max(hold_time_ms, key=lambda n: hold_time_ms[n])
        print(
            f"Longest holder: node {longest_node} ({hold_time_ms[longest_node]} ms total)",
            flush=True,
        )

        if fastest_pass is not None:
            p_ms, p_seq, p_from, p_to = fastest_pass
            print(
                f"Fastest pass: seq {p_seq} node {p_from}->{p_to} ({p_ms} ms)",
                flush=True,
            )
        else:
            print("Fastest pass: none recorded", flush=True)

    finally:
        for node in sdrs.values():
            teardown_sdr(node)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 1: single-process multi-SDR hot potato runtime")
    p.add_argument(
        "--tokens",
        nargs="*",
        default=TOKENS_MANUAL,
        help="list of Pluto tokens, one per SDR node",
    )
    p.add_argument("--start-node", type=int, default=START_NODE_MANUAL)
    p.add_argument("--game-id", type=int, default=GAME_ID_MANUAL)
    p.add_argument("--fuse-ms", type=int, default=FUSE_MS_MANUAL, help="initial fuse for starting holder")
    p.add_argument("--pass-min-ms", type=int, default=PASS_MIN_MS_MANUAL)
    p.add_argument("--pass-max-ms", type=int, default=PASS_MAX_MS_MANUAL)
    p.add_argument(
        "--interactive-pass",
        action="store_true",
        default=INTERACTIVE_PASS_MANUAL,
        help="prompt for next holder node each pass",
    )
    p.add_argument("--pass-timeout-ms", type=int, default=PASS_TIMEOUT_MS_MANUAL)
    p.add_argument(
        "--rx-gains",
        nargs="*",
        type=float,
        default=RX_GAINS_MANUAL,
        help="per-node RX gains in dB, aligned with token order",
    )
    p.add_argument(
        "--tx-gains",
        nargs="*",
        type=float,
        default=TX_GAINS_MANUAL,
        help="per-node TX gains in dB, aligned with token order",
    )
    p.add_argument("--rx-attempts", type=int, default=6)
    p.add_argument("--pass-retries", type=int, default=3)

    p.add_argument("--sample-rate", type=int, default=int(1e6))
    p.add_argument("--carrier-hz", type=int, default=int(915e6))
    p.add_argument("--tx-gain-db", type=float, default=-35.0)
    p.add_argument("--rx-gain-db", type=float, default=45.0)
    p.add_argument("--rx-buffer-size", type=int, default=int(120_000))
    p.add_argument("--sps", type=int, default=10)
    return p


def main() -> None:
    args = build_parser().parse_args()

    if len(sys.argv) == 1:
        args.tokens = TOKENS_MANUAL

    run_phase1(args)


if __name__ == "__main__":
    main()
