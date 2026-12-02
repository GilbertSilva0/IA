"""Cliente UDP/Protobuf reutilizável para o FIRASim.

A visão fornece orientação em radianos. O receptor de ``Replacement`` do
FIRASim chama ``CRobot::setDir``, que interpreta graus; a conversão é feita
somente na borda de serialização em :meth:`replace`.
"""

from __future__ import annotations

import math
import socket
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATED_PROTOCOL = PROJECT_ROOT / "protocol" / "generated"
if str(GENERATED_PROTOCOL) not in sys.path:
    sys.path.insert(0, str(GENERATED_PROTOCOL))

import packet_pb2  # type: ignore  # gerado a partir dos .proto do FIRASim


UINT32_HALF = 1 << 31
UINT32_MASK = (1 << 32) - 1


class FIRASimProtocolError(RuntimeError):
    pass


class FIRASimTimeout(TimeoutError):
    pass


@dataclass(frozen=True)
class RobotState:
    robot_id: int
    yellow: bool
    x: float
    y: float
    orientation: float
    vx: float
    vy: float
    angular_velocity: float

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class BallState:
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclass(frozen=True)
class FieldState:
    width: float
    length: float
    goal_width: float
    goal_depth: float


@dataclass(frozen=True)
class WorldFrame:
    step: int
    received_monotonic: float
    ball: BallState
    blue: tuple[RobotState, ...]
    yellow: tuple[RobotState, ...]
    field: FieldState
    goals_blue: int
    goals_yellow: int

    def robot(self, robot_id: int, yellow: bool = False) -> RobotState:
        collection = self.yellow if yellow else self.blue
        for robot in collection:
            if robot.robot_id == robot_id:
                return robot
        color = "amarelo" if yellow else "azul"
        raise FIRASimProtocolError(f"robô {color} {robot_id} ausente no quadro {self.step}")


@dataclass(frozen=True)
class RobotPlacement:
    robot_id: int
    yellow: bool
    x: float
    y: float
    orientation_rad: float
    turn_on: bool = True


@dataclass
class ClientStats:
    valid_frames: int = 0
    invalid_datagrams: int = 0
    stale_or_repeated_frames: int = 0


def is_newer_step(candidate: int, reference: int) -> bool:
    """Compara contadores uint32, incluindo a eventual volta em 2**32."""

    delta = (int(candidate) - int(reference)) & UINT32_MASK
    return 0 < delta < UINT32_HALF


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class FIRASimClient:
    def __init__(
        self,
        vision_group: str = "224.0.0.1",
        vision_port: int = 10002,
        command_host: str = "127.0.0.1",
        command_port: int = 20011,
        default_timeout: float = 2.0,
    ) -> None:
        self.vision_group = vision_group
        self.vision_port = vision_port
        self.command_host = command_host
        self.command_port = command_port
        self.default_timeout = default_timeout
        self.stats = ClientStats()
        self.last_step: int | None = None
        self.closed = False

        self._vision = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self._vision.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._vision.bind(("", vision_port))
        membership = struct.pack(
            "=4s4s", socket.inet_aton(vision_group), socket.inet_aton("0.0.0.0")
        )
        self._vision.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        self._command = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def __enter__(self) -> "FIRASimClient":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _send(self, packet: packet_pb2.Packet) -> int:
        if self.closed:
            raise FIRASimProtocolError("cliente FIRASim fechado")
        payload = packet.SerializeToString()
        return self._command.sendto(payload, (self.command_host, self.command_port))

    def send_wheels(
        self, robot_id: int, left: float, right: float, yellow: bool = False
    ) -> int:
        if not all(math.isfinite(v) for v in (left, right)):
            raise ValueError("velocidades de roda devem ser finitas")
        packet = packet_pb2.Packet()
        command = packet.cmd.robot_commands.add()
        command.id = robot_id
        command.yellowteam = yellow
        command.wheel_left = left
        command.wheel_right = right
        return self._send(packet)

    def send_wheel_commands(
        self, commands: Iterable[tuple[int, bool, float, float]]
    ) -> int:
        packet = packet_pb2.Packet()
        count = 0
        for robot_id, yellow, left, right in commands:
            if not all(math.isfinite(v) for v in (left, right)):
                raise ValueError("velocidades de roda devem ser finitas")
            command = packet.cmd.robot_commands.add()
            command.id = robot_id
            command.yellowteam = yellow
            command.wheel_left = left
            command.wheel_right = right
            count += 1
        if count == 0:
            raise ValueError("lista de comandos vazia")
        return self._send(packet)

    def stop_all(self, robot_count: int = 3) -> int:
        return self.send_wheel_commands(
            (robot_id, yellow, 0.0, 0.0)
            for yellow in (False, True)
            for robot_id in range(robot_count)
        )

    def replace(
        self,
        placements: Iterable[RobotPlacement],
        ball: BallState | None = None,
    ) -> int:
        packet = packet_pb2.Packet()
        if ball is not None:
            packet.replace.ball.x = ball.x
            packet.replace.ball.y = ball.y
            packet.replace.ball.vx = ball.vx
            packet.replace.ball.vy = ball.vy

        count = 0
        for placement in placements:
            values = (placement.x, placement.y, placement.orientation_rad)
            if not all(math.isfinite(v) for v in values):
                raise ValueError("posição de reposicionamento deve ser finita")
            robot = packet.replace.robots.add()
            robot.position.robot_id = placement.robot_id
            robot.position.x = placement.x
            robot.position.y = placement.y
            # Inconsistência confirmada no FIRASim: visão rad, replacement graus.
            robot.position.orientation = math.degrees(placement.orientation_rad)
            robot.position.vx = 0.0
            robot.position.vy = 0.0
            robot.position.vorientation = 0.0
            robot.yellowteam = placement.yellow
            robot.turnon = placement.turn_on
            count += 1
        if count == 0 and ball is None:
            raise ValueError("replacement vazio")
        return self._send(packet)

    @staticmethod
    def _robot_from_proto(robot: object, yellow: bool) -> RobotState:
        return RobotState(
            robot_id=int(robot.robot_id),
            yellow=yellow,
            x=float(robot.x),
            y=float(robot.y),
            orientation=wrap_angle(float(robot.orientation)),
            vx=float(robot.vx),
            vy=float(robot.vy),
            angular_velocity=float(robot.vorientation),
        )

    @classmethod
    def _decode(cls, data: bytes, received: float) -> WorldFrame:
        environment = packet_pb2.Environment()
        environment.ParseFromString(data)
        if not environment.HasField("frame") or not environment.HasField("field"):
            raise FIRASimProtocolError("datagrama não contém Environment completo")
        frame = environment.frame
        ball = frame.ball
        return WorldFrame(
            step=int(environment.step),
            received_monotonic=received,
            ball=BallState(
                x=float(ball.x), y=float(ball.y), z=float(ball.z),
                vx=float(ball.vx), vy=float(ball.vy), vz=float(ball.vz),
            ),
            blue=tuple(cls._robot_from_proto(r, False) for r in frame.robots_blue),
            yellow=tuple(cls._robot_from_proto(r, True) for r in frame.robots_yellow),
            field=FieldState(
                width=float(environment.field.width),
                length=float(environment.field.length),
                goal_width=float(environment.field.goal_width),
                goal_depth=float(environment.field.goal_depth),
            ),
            goals_blue=int(environment.goals_blue),
            goals_yellow=int(environment.goals_yellow),
        )

    def receive_frame(
        self,
        *,
        after_step: int | None = None,
        timeout: float | None = None,
    ) -> WorldFrame:
        if self.closed:
            raise FIRASimProtocolError("cliente FIRASim fechado")
        deadline = time.monotonic() + (self.default_timeout if timeout is None else timeout)
        reference = self.last_step if after_step is None else after_step
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise FIRASimTimeout(
                    f"nenhum quadro novo após step={reference} dentro do timeout"
                )
            self._vision.settimeout(remaining)
            try:
                data, _sender = self._vision.recvfrom(65535)
            except socket.timeout as exc:
                raise FIRASimTimeout(
                    f"nenhum quadro novo após step={reference} dentro do timeout"
                ) from exc
            received = time.monotonic()
            try:
                frame = self._decode(data, received)
            except Exception:
                self.stats.invalid_datagrams += 1
                continue
            if reference is not None and not is_newer_step(frame.step, reference):
                self.stats.stale_or_repeated_frames += 1
                continue
            self.last_step = frame.step
            self.stats.valid_frames += 1
            return frame

    def hold_wheels_until_frame(
        self,
        robot_id: int,
        left: float,
        right: float,
        *,
        yellow: bool = False,
        duration: float,
        after_step: int,
        timeout: float | None = None,
    ) -> WorldFrame:
        """Mantém o comando por tempo de parede e devolve o primeiro quadro posterior.

        O FIRASim não expõe um ``step`` bloqueante. Quadros intermediários são
        consumidos e validados; o retorno ocorre somente depois do intervalo de
        controle e nunca reutiliza ``after_step``.
        """

        if duration <= 0.0:
            raise ValueError("duration deve ser positivo")
        self.send_wheels(robot_id, left, right, yellow)
        not_before = time.monotonic() + duration
        deadline = not_before + (self.default_timeout if timeout is None else timeout)
        reference = after_step
        latest: WorldFrame | None = None
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            frame = self.receive_frame(after_step=reference, timeout=remaining)
            reference = frame.step
            latest = frame
            if frame.received_monotonic >= not_before:
                return frame
        if latest is not None:
            return latest
        raise FIRASimTimeout("nenhum quadro durante o intervalo de controle")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._vision.close()
        self._command.close()

