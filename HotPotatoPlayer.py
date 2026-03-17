from __future__ import annotations

import argparse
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

PACKET_MAGIC = b"HPP1"
PREAMBLE_SEED = 132
PREAMBLE_BITS = 128

KIND_POTATO = 1
KIND_ELIM = 2

# Manual per-player config. Each player edits TOKEN_MANUAL and NODE_ID_MANUAL.
TOKEN_MANUAL = ""
NODE_ID_MANUAL = 1
NODE_IDS_MANUAL = [1, 2, 3]
START_HOLDER_MANUAL = False
GAME_ID_MANUAL = 1
INITIAL_FUSE_MS_MANUAL = 10000


@dataclass
class LinkConfig:
    sample_rate: int = int(1e6)
    carrier_hz: int = int(915e6)
    tx_gain_db: float = -30.0
    rx_gain_db: float = 50.0
    rx_buffer_size: int = int(120_000)
    sps: int = 10


@dataclass
class HotPotatoPacket:
    kind: int
    game_id: int
    seq: int
    sender_id: int
    holder_id: int
    fuse_ms_remaining: int
    alive_mask: int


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


def _id_to_bit(node_id: int) -> int:
    return 1 << (int(node_id) - 1)


def _mask_from_ids(node_ids: list[int]) -> int:
    m = 0
    for nid in node_ids:
        m |= _id_to_bit(nid)
    return m


def _alive_ids(mask: int, known_ids: list[int]) -> list[int]:
    return [nid for nid in known_ids if (mask & _id_to_bit(nid)) != 0]


def encode_packet(pkt: HotPotatoPacket) -> bytes:
    body = struct.pack(
        ">BHHBBIB",
        int(pkt.kind) & 0xFF,
        int(pkt.game_id) & 0xFFFF,
        int(pkt.seq) & 0xFFFF,
        int(pkt.sender_id) & 0xFF,
        int(pkt.holder_id) & 0xFF,
        int(pkt.fuse_ms_remaining) & 0xFFFFFFFF,
        int(pkt.alive_mask) & 0xFF,
    )
    crc = (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    return PACKET_MAGIC + body + crc


def decode_packet(packet_bytes: bytes) -> HotPotatoPacket | None:
    min_len = 4 + 1 + 2 + 2 + 1 + 1 + 4 + 1 + 4
    if len(packet_bytes) < min_len:
        return None
    if packet_bytes[:4] != PACKET_MAGIC:
        return None

    body = packet_bytes[4 : 4 + 1 + 2 + 2 + 1 + 1 + 4 + 1]
    crc_rx = packet_bytes[4 + 1 + 2 + 2 + 1 + 1 + 4 + 1 : min_len]
    crc_calc = (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    if crc_rx != crc_calc:
        return None

    kind, game_id, seq, sender_id, holder_id, fuse_ms_remaining, alive_mask = struct.unpack(
        ">BHHBBIB", body
    )
    return HotPotatoPacket(
        kind=kind,
        game_id=game_id,
        seq=seq,
        sender_id=sender_id,
        holder_id=holder_id,
        fuse_ms_remaining=fuse_ms_remaining,
        alive_mask=alive_mask,
    )


def build_tx_waveform(packet_bytes: bytes, cfg: LinkConfig, repeats: int = 50) -> np.ndarray:
    preamble = _preamble_bits()
    packet_bits = _bytes_to_bits(packet_bytes)
    frame_bits = np.concatenate([preamble, packet_bits])
    stream_bits = np.tile(frame_bits, int(repeats))
    tx_syms = _dbpsk_mod(stream_bits)
    tx = _upsample_rect(tx_syms, cfg.sps)
    tx = tx / (np.max(np.abs(tx)) + 1e-12)
    return tx.astype(np.complex64)


def _find_packet_from_bits(hard_bits: np.ndarray, preamble_bits: np.ndarray) -> HotPotatoPacket | None:
    min_packet_bytes = 4 + 1 + 2 + 2 + 1 + 1 + 4 + 1 + 4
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


def decode_capture(rx: np.ndarray, cfg: LinkConfig) -> HotPotatoPacket | None:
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


def teardown_sdr(sdr: adi.Pluto) -> None:
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass
    try:
        sdr.rx_destroy_buffer()
    except Exception:
        pass


def broadcast_packet(sdr: adi.Pluto, pkt: HotPotatoPacket, cfg: LinkConfig, bursts: int = 3) -> None:
    tx = build_tx_waveform(encode_packet(pkt), cfg, repeats=50)
    tx_scaled = tx / (np.max(np.abs(tx)) + 1e-12) * (2**14)

    for i in range(max(1, bursts)):
        sdr.tx_destroy_buffer()
        sdr.tx(tx_scaled)
        time.sleep(0.09)
        sdr.tx_destroy_buffer()
        if i < bursts - 1:
            time.sleep(0.02)


def recv_packet_once(sdr: adi.Pluto, cfg: LinkConfig) -> HotPotatoPacket | None:
    sdr.rx_destroy_buffer()
    _ = sdr.rx()
    rx = sdr.rx()
    return decode_capture(rx, cfg)


def choose_target_with_fuse(
    candidates: list[int],
    hold_start_mono: float,
    fuse_start_ms: int,
) -> tuple[int | None, int]:
    print(f"Pass to node # ({candidates}): ", flush=True)
    last_print_mono = 0.0

    while True:
        elapsed_ms = int((time.monotonic() - hold_start_mono) * 1000)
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
            print("That node is not a valid target.", flush=True)
            continue

        elapsed_ms = int((time.monotonic() - hold_start_mono) * 1000)
        remaining_ms = int(fuse_start_ms) - elapsed_ms
        if remaining_ms <= 0:
            return None, 0
        return choice, remaining_ms


def run_player(args: argparse.Namespace) -> None:
    if args.node_id not in args.node_ids:
        raise ValueError("node-id must be included in node-ids")

    cfg = LinkConfig(
        sample_rate=args.sample_rate,
        carrier_hz=args.carrier_hz,
        tx_gain_db=args.tx_gain_db,
        rx_gain_db=args.rx_gain_db,
        rx_buffer_size=args.rx_buffer_size,
        sps=args.sps,
    )

    sdr = setup_sdr(args.token, cfg)
    my_bit = _id_to_bit(args.node_id)
    alive_mask = _mask_from_ids(args.node_ids)

    print(f"Player node {args.node_id} online for game {args.game_id}.", flush=True)

    last_seq_seen = -1
    current_pkt: HotPotatoPacket | None = None
    hold_seq = -1
    hold_start_mono = 0.0

    if args.start_holder:
        start_pkt = HotPotatoPacket(
            kind=KIND_POTATO,
            game_id=args.game_id,
            seq=0,
            sender_id=args.node_id,
            holder_id=args.node_id,
            fuse_ms_remaining=args.initial_fuse_ms,
            alive_mask=alive_mask,
        )
        broadcast_packet(sdr, start_pkt, cfg, bursts=5)
        current_pkt = start_pkt
        last_seq_seen = 0
        print(
            f"You started the game. Holder={start_pkt.holder_id} fuse={start_pkt.fuse_ms_remaining} ms",
            flush=True,
        )

    try:
        while True:
            pkt = recv_packet_once(sdr, cfg)
            if pkt is not None and pkt.game_id == args.game_id and pkt.seq > last_seq_seen:
                last_seq_seen = pkt.seq
                current_pkt = pkt

                alive_ids = _alive_ids(pkt.alive_mask, args.node_ids)
                if pkt.kind == KIND_POTATO:
                    print(
                        f"[notify] seq={pkt.seq} holder=node {pkt.holder_id} fuse={pkt.fuse_ms_remaining} ms alive={alive_ids}",
                        flush=True,
                    )
                elif pkt.kind == KIND_ELIM:
                    print(
                        f"[notify] seq={pkt.seq} node {pkt.sender_id} eliminated. alive={alive_ids}",
                        flush=True,
                    )

            if current_pkt is None:
                continue

            alive_mask = current_pkt.alive_mask
            if (alive_mask & my_bit) == 0:
                print("You are eliminated. Waiting for game end...", flush=True)
                break

            alive_ids = _alive_ids(alive_mask, args.node_ids)
            if len(alive_ids) <= 1:
                if alive_ids and alive_ids[0] == args.node_id:
                    print("You win!", flush=True)
                else:
                    print(f"Game over. Winner is node {alive_ids[0] if alive_ids else '?'}", flush=True)
                break

            if current_pkt.kind != KIND_POTATO or current_pkt.holder_id != args.node_id:
                continue

            if hold_seq != current_pkt.seq:
                hold_seq = current_pkt.seq
                hold_start_mono = time.monotonic()

            elapsed_ms = int((time.monotonic() - hold_start_mono) * 1000)
            remaining = int(current_pkt.fuse_ms_remaining) - elapsed_ms

            if remaining <= 0:
                new_mask = alive_mask & (~my_bit)
                elim_pkt = HotPotatoPacket(
                    kind=KIND_ELIM,
                    game_id=args.game_id,
                    seq=current_pkt.seq + 1,
                    sender_id=args.node_id,
                    holder_id=0,
                    fuse_ms_remaining=0,
                    alive_mask=new_mask,
                )
                broadcast_packet(sdr, elim_pkt, cfg, bursts=5)
                print("BOOM! You exploded and broadcast elimination.", flush=True)
                current_pkt = elim_pkt
                continue

            candidates = [nid for nid in alive_ids if nid != args.node_id]
            if not candidates:
                print("No valid targets left.", flush=True)
                break

            print(
                f"Your turn. Fuse remaining ~{remaining} ms. Choose target from {candidates}",
                flush=True,
            )

            target, remaining = choose_target_with_fuse(
                candidates=candidates,
                hold_start_mono=hold_start_mono,
                fuse_start_ms=int(current_pkt.fuse_ms_remaining),
            )

            if target is None or remaining <= 0:
                new_mask = alive_mask & (~my_bit)
                elim_pkt = HotPotatoPacket(
                    kind=KIND_ELIM,
                    game_id=args.game_id,
                    seq=current_pkt.seq + 1,
                    sender_id=args.node_id,
                    holder_id=0,
                    fuse_ms_remaining=0,
                    alive_mask=new_mask,
                )
                broadcast_packet(sdr, elim_pkt, cfg, bursts=5)
                print("BOOM! Time expired while choosing. You exploded.", flush=True)
                current_pkt = elim_pkt
                continue

            out_pkt = HotPotatoPacket(
                kind=KIND_POTATO,
                game_id=args.game_id,
                seq=current_pkt.seq + 1,
                sender_id=args.node_id,
                holder_id=target,
                fuse_ms_remaining=max(1, remaining),
                alive_mask=alive_mask,
            )
            broadcast_packet(sdr, out_pkt, cfg, bursts=4)
            print(
                f"Passed to node {target}. seq={out_pkt.seq} fuse={out_pkt.fuse_ms_remaining} ms",
                flush=True,
            )
            current_pkt = out_pkt
            last_seq_seen = out_pkt.seq
            hold_seq = -1

    finally:
        teardown_sdr(sdr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-player distributed Hot Potato node runtime")
    p.add_argument("--token", default=TOKEN_MANUAL)
    p.add_argument("--node-id", type=int, default=NODE_ID_MANUAL)
    p.add_argument("--node-ids", nargs="*", type=int, default=NODE_IDS_MANUAL)
    p.add_argument("--game-id", type=int, default=GAME_ID_MANUAL)
    p.add_argument("--start-holder", action="store_true", default=START_HOLDER_MANUAL)
    p.add_argument("--initial-fuse-ms", type=int, default=INITIAL_FUSE_MS_MANUAL)

    p.add_argument("--sample-rate", type=int, default=int(1e6))
    p.add_argument("--carrier-hz", type=int, default=int(915e6))
    p.add_argument("--tx-gain-db", type=float, default=-30.0)
    p.add_argument("--rx-gain-db", type=float, default=50.0)
    p.add_argument("--rx-buffer-size", type=int, default=int(120_000))
    p.add_argument("--sps", type=int, default=10)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.token:
        raise ValueError("set TOKEN_MANUAL in this file or pass --token")
    run_player(args)


if __name__ == "__main__":
    main()
