"""MuJoCo simulator lifecycle and request execution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Sequence

import mujoco
import numpy as np

from .controller import HandIKSolver, PianoRigIndex
from .planner import DualHandMotionPlanner
from .protocol import (
    HAND_SIM_PROTOCOL_VERSION,
    Hand,
    HandSimFrame,
    HandSimRequest,
    HandSimResponse,
    KeyContactInput,
    compute_key_contacts_hash,
)
from .validator import build_validated_frame, inspect_contacts

DEFAULT_MJCF_PATH = Path(__file__).resolve().parent.parent / "assets" / "piano_hands_m.xml"
DEFAULT_SAMPLE_RATE_HZ: float = 60.0
PRE_ROLL_SEC: float = 0.080
POST_TAIL_SEC: float = 0.250
WINDOW_PREROLL_SEC: float = 0.300
_CONTACT_CONTEXT_MARGIN_SEC: float = 0.600


class ModelNotReadyError(RuntimeError):
    """Raised when the compiled MuJoCo MJCF asset is not yet available."""


@dataclass
class WindowSimulationResult:
    """Simulated frames and final MuJoCo physics state for a time window."""

    response: HandSimResponse
    final_qpos: np.ndarray
    final_qvel: np.ndarray
    last_pad_contact_sec: dict[tuple[Hand, int, int], float]


class MuJoCoHandSimulator:
    """Loads the canonical M-hand + 88-key MJCF and executes closed-loop physics rollouts."""

    def __init__(self, mjcf_path: Path | str | None = None) -> None:
        self.mjcf_path = Path(mjcf_path) if mjcf_path is not None else DEFAULT_MJCF_PATH
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._rig_index: PianoRigIndex | None = None
        self._ik_solver: HandIKSolver | None = None
        self._lock = threading.Lock()
        if self.mjcf_path.exists():
            self._ensure_loaded()

    def _ensure_loaded(self) -> tuple[mujoco.MjModel, mujoco.MjData, PianoRigIndex, HandIKSolver]:
        if self._model is None:
            if not self.mjcf_path.exists():
                raise ModelNotReadyError(f"MJCF model not found at {self.mjcf_path}")
            self._model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
            if self._model.opt.timestep > 0.002 + 1e-9:
                self._model.opt.timestep = 0.002
            self._data = mujoco.MjData(self._model)
            self._rig_index = PianoRigIndex.from_model(self._model)
            self._ik_solver = HandIKSolver(self._model, self._rig_index)
        assert self._data is not None and self._rig_index is not None and self._ik_solver is not None
        return self._model, self._data, self._rig_index, self._ik_solver

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> mujoco.MjModel:
        model, _, _, _ = self._ensure_loaded()
        return model

    def simulate_window(
        self,
        contacts: Sequence[KeyContactInput],
        t_start: float,
        t_end: float,
        *,
        contacts_hash: str = "",
        sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
        initial_qpos: np.ndarray | None = None,
        initial_qvel: np.ndarray | None = None,
        last_pad_contact_sec: dict[tuple[Hand, int, int], float] | None = None,
        preroll_sec: float = WINDOW_PREROLL_SEC,
    ) -> WindowSimulationResult:
        """Simulate a specific `[t_start, t_end]` window with optional hot-state continuation."""
        with self._lock:
            model, data, rig_index, ik_solver = self._ensure_loaded()
            sr = float(sample_rate_hz or DEFAULT_SAMPLE_RATE_HZ)
            window_start = float(t_start)
            window_end = max(window_start, float(t_end))

            # Build strictly monotonic sample timestamps covering [window_start, window_end]
            n_intervals = max(0, int(math.floor((window_end - window_start) * sr + 1e-9)))
            sample_times = [window_start + i / sr for i in range(n_intervals + 1)]
            if not sample_times or sample_times[-1] < window_end - 1e-6:
                sample_times.append(window_end)
            elif sample_times[-1] > window_end:
                sample_times[-1] = window_end

            is_cold = initial_qpos is None
            sim_start = window_start - max(0.0, float(preroll_sec)) if is_cold else window_start

            relevant_contacts = [
                c
                for c in contacts
                if float(c.endSec) >= sim_start - _CONTACT_CONTEXT_MARGIN_SEC
                and float(c.startSec) <= window_end + _CONTACT_CONTEXT_MARGIN_SEC
            ]
            planner = DualHandMotionPlanner(
                rig_index,
                ik_solver,
                relevant_contacts,
                cold_start_sec=sim_start if is_cold else None,
            )

            dt = float(model.opt.timestep)
            mujoco.mj_resetData(model, data)
            if not is_cold:
                assert initial_qpos is not None
                if len(initial_qpos) != model.nq:
                    raise ValueError(f"Expected initial_qpos length {model.nq}, got {len(initial_qpos)}")
                data.qpos[:] = initial_qpos
                if initial_qvel is not None:
                    if len(initial_qvel) != model.nv:
                        raise ValueError(f"Expected initial_qvel length {model.nv}, got {len(initial_qvel)}")
                    data.qvel[:] = initial_qvel
            else:
                for hand in ("LH", "RH"):
                    rig = rig_index.hands[hand]
                    data.qpos[rig.qpos_idx] = planner.initial_qpos(hand, sim_start)
            mujoco.mj_forward(model, data)

            frames: list[HandSimFrame] = []
            sample_idx = 0
            t_sim = sim_start
            total_steps = max(1, int(math.ceil((window_end - sim_start) / dt)) + 2)
            pad_contact_sec: dict[tuple[Hand, int, int], float] = (
                dict(last_pad_contact_sec) if last_pad_contact_sec is not None else {}
            )

            for _ in range(total_steps):
                # Record fingerpad-key force timestamps across 500 Hz substeps for stop-bounce stability
                if int(data.ncon) > 0:
                    diag = inspect_contacts(model, data, rig_index)
                    for pair in diag.pad_key_forces:
                        pad_contact_sec[pair] = t_sim

                while sample_idx < len(sample_times) and t_sim >= sample_times[sample_idx] - 0.5 * dt:
                    frames.append(
                        build_validated_frame(
                            model,
                            data,
                            rig_index,
                            relevant_contacts,
                            sample_times[sample_idx],
                            last_pad_contact_sec=pad_contact_sec,
                        )
                    )
                    sample_idx += 1

                if sample_idx >= len(sample_times):
                    break

                planner.apply_controls(data, t_sim)
                mujoco.mj_step(model, data)
                t_sim += dt

            while sample_idx < len(sample_times):
                frames.append(
                    build_validated_frame(
                        model,
                        data,
                        rig_index,
                        relevant_contacts,
                        sample_times[sample_idx],
                        last_pad_contact_sec=pad_contact_sec,
                    )
                )
                sample_idx += 1

            response = HandSimResponse(
                protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                contactsHash=contacts_hash or compute_key_contacts_hash(contacts),
                handModel="M",
                sampleRateHz=sr,
                windowStartSec=window_start,
                windowEndSec=window_end,
                frames=frames,
                complete=True,
            )
            return WindowSimulationResult(
                response=response,
                final_qpos=data.qpos.copy(),
                final_qvel=data.qvel.copy(),
                last_pad_contact_sec=dict(pad_contact_sec),
            )

    def simulate(self, request: HandSimRequest) -> HandSimResponse:
        sample_rate_hz = float(request.sampleRateHz or DEFAULT_SAMPLE_RATE_HZ)

        if request.windowStartSec is not None:
            window_start = float(request.windowStartSec)
        elif request.contacts:
            window_start = min(0.0, min(float(c.startSec) for c in request.contacts))
        else:
            window_start = 0.0

        if request.windowEndSec is not None:
            window_end = float(request.windowEndSec)
        elif request.contacts:
            window_end = max(float(c.endSec) for c in request.contacts) + POST_TAIL_SEC
        else:
            window_end = window_start + 0.20

        if window_end < window_start:
            window_end = window_start

        result = self.simulate_window(
            request.contacts,
            window_start,
            window_end,
            contacts_hash=request.contactsHash,
            sample_rate_hz=sample_rate_hz,
            preroll_sec=PRE_ROLL_SEC,
        )
        return result.response
