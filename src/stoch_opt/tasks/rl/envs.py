"""Fabryka środowisk Gymnasium z automatycznym preprocessingiem dla gier Atari (84x84, 4 klatki)."""

from __future__ import annotations

import gymnasium as gym


def is_atari_env(env_id: str) -> bool:
    return env_id.startswith("ALE/") or "NoFrameskip" in env_id


def make_env(env_id: str, frame_stack: int = 4, screen_size: int = 84) -> gym.Env:
    """Tworzy środowisko Gymnasium; dla Atari nakłada standardowy preprocessing DeepMind.

    Dla środowisk `ALE/*` rejestruje `ale_py`, stosuje:
        - `AtariPreprocessing` (noop_max=30, frame_skip=4, grayscale 84x84),
        - `FrameStackObservation(4)` -> kształt obserwacji `(4, 84, 84)` zgodny z `NatureCNN`.
    """
    if is_atari_env(env_id):
        try:
            import ale_py

            gym.register_envs(ale_py)
        except ImportError as exc:
            raise ImportError(
                "Środowiska Atari wymagają pakietu `ale-py`. Zainstaluj: `pip install ale-py`."
            ) from exc

        # Dla ALE/*-v5 wbudowany frameskip wynosi 4, więc w AtariPreprocessing ustawiamy
        # frame_skip=1 jeśli środowisko samo już pomija klatki (v5), albo 4 dla NoFrameskip-v4.
        if "NoFrameskip" in env_id:
            env = gym.make(env_id)
            env = gym.wrappers.AtariPreprocessing(
                env,
                noop_max=30,
                frame_skip=4,
                screen_size=screen_size,
                terminal_on_life_loss=False,
                grayscale_obs=True,
                scale_obs=False,
            )
        else:
            env = gym.make(env_id, frameskip=1)
            env = gym.wrappers.AtariPreprocessing(
                env,
                noop_max=30,
                frame_skip=4,
                screen_size=screen_size,
                terminal_on_life_loss=False,
                grayscale_obs=True,
                scale_obs=False,
            )
        env = gym.wrappers.FrameStackObservation(env, stack_size=frame_stack)
        return env

    return gym.make(env_id)
