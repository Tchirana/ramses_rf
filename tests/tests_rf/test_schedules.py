#!/usr/bin/env python3
"""RAMSES RF - Test reading and writing schedules with ramses_rf.schedules."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from datetime import datetime as dt
from typing import Any, cast

import pytest

from ramses_rf import Gateway, exceptions as exc, schedules as module
from ramses_rf.const import HW, SZ_SCHEDULE, SZ_ZONE_INDEX
from ramses_rf.gateway import GatewayConfig
from ramses_rf.schedules import Schedules
from ramses_rf.schemas import load_schema
from ramses_rf.systems.schedule import full_schedule_to_fragments
from ramses_rf.typing import WeeklySchedule
from ramses_tx import I_, RP, W_, Code, DeviceIdT, Packet
from ramses_tx.dtos import CommandDTO
from ramses_tx.exceptions import ProtocolSendFailed

CTL = cast(DeviceIdT, "01:145038")
HGI = "18:000730"
TRV_0 = "04:000010"  # zone 00
TRV_1 = "04:000011"  # zone 01

pytestmark = pytest.mark.asyncio()


def _week(setpoint: float, changes: int = 1) -> WeeklySchedule:
    """Return a schedule for a zone."""
    return cast(
        WeeklySchedule,
        [
            {
                "day_of_week": day,
                "switchpoints": [
                    {
                        "time_of_day": f"{6 + 3 * i:02d}:{5 * day:02d}",
                        "heat_setpoint": setpoint + i,
                    }
                    for i in range(changes)
                ],
            }
            for day in range(7)
        ],
    )


DHW_WEEK = cast(
    WeeklySchedule,
    [
        {
            "day_of_week": day,
            "switchpoints": [
                {"time_of_day": "06:30", "enabled": True},
                {"time_of_day": "22:00", "enabled": False},
            ],
        }
        for day in range(7)
    ],
)


class FakeController:
    """A controller that answers what a gateway sends."""

    def __init__(self, gwy: Gateway) -> None:
        self.gwy = gwy
        self.schedules = Schedules(gwy)
        self.sent: list[str] = []
        self.versions_for: tuple[str, ...] = ("04:",)
        self.answers = True
        self.accepts = True
        self.send_error: BaseException | None = None
        self.versions = {"00": 1, "01": 1, "02": 1}
        self.weeks = {
            "0020": _week(18.0),
            "0120": _week(18.0, 5),
            "0220": _week(18.0),
            "0023": DHW_WEEK,
        }
        self.on_read: Callable[[int], None] = lambda num: None
        self.written: list[str] = []

    def change(self, idx: str, week: WeeklySchedule) -> None:
        """Change a schedule at the controller itself."""
        self.weeks[f"{idx}20"] = week
        self.versions[idx] += 1

    def take(self) -> list[str]:
        """Return what was sent since the previous call."""
        sent, self.sent = self.sent, []
        return sent

    async def send(self, command: CommandDTO) -> None:
        """Take the place of Gateway.async_send_raw_command()."""
        if self.send_error:
            raise self.send_error
        self.sent.append(
            f"{command.addr1} {command.verb} {command.code} {command.payload}"
        )
        self._receive(f"000 {command}")  # the echo
        if self.answers and (reply := self._reply(command)):
            verb, payload = reply
            self._receive(
                f"045 {verb} --- {CTL} {command.addr1} --:------"
                f" {command.code} {len(payload) // 2:03d} {payload}"
            )

    def _receive(self, frame: str) -> None:
        self.gwy._engine._protocol.packet_received(
            Packet.from_port(dt.now(), frame)
        )

    def _reply(self, cmd: CommandDTO) -> tuple[str, str] | None:
        header, num = cmd.payload[:4], cmd.payload[10:12]
        if cmd.code == Code._0006:
            if not cmd.addr1.startswith(self.versions_for):
                return None
            return RP, f"{cmd.payload}05{self.versions[cmd.payload]:04X}"

        assert cmd.code == Code._0404 and cmd.addr1 == HGI
        if cmd.verb == W_:
            self.written.append(cmd.payload[14:])
            last = num == cmd.payload[12:14]
            total = "00" if last and self.accepts else "FF"
            return I_, f"{cmd.payload[:10]}{num}{total}"

        self.on_read(int(num, 16))
        if not self.weeks[header]:
            return RP, f"{header}000800{num}FF"
        frags = _fragments(header[:2], self.weeks[header])
        frag = frags[int(num, 16) - 1]
        return RP, (
            cmd.payload[:8]
            + f"{len(frag) // 2:02X}{num}{len(frags):02X}{frag}"
        )


def _fragments(idx: str, week: WeeklySchedule) -> list[str]:
    return full_schedule_to_fragments({SZ_ZONE_INDEX: idx, SZ_SCHEDULE: week})


@pytest.fixture()
async def ctl(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[FakeController]:
    """Return a controller of three zones and DHW; zone 02 has no TRV."""
    gwy = Gateway("/dev/null", config=GatewayConfig(disable_discovery=True))
    controller = FakeController(gwy)
    monkeypatch.setattr(gwy, "async_send_raw_command", controller.send)
    monkeypatch.setattr(module, "REPLY_TIMEOUT", 0.02)
    load_schema(
        gwy,
        main_tcs=CTL,
        **{
            CTL: {
                "zones": {
                    "00": {"actuators": [TRV_0]},
                    "01": {"sensor": TRV_1, "actuators": [TRV_1]},
                    "02": {"actuators": ["13:000012"]},
                },
                "stored_hotwater": {"sensor": "07:000020"},
            }
        },
    )
    yield controller
    await gwy.stop()


def _versions(sent: list[str]) -> list[str]:
    return [f for f in sent if f" {Code._0006} " in f]


async def test_version_as_the_trv_and_schedule_as_the_gateway(
    ctl: FakeController,
) -> None:
    """The two requests are sent as different devices."""
    result = await ctl.schedules.pull(CTL, "01")

    sent = ctl.take()
    assert result == {"version": 1, "schedule": _week(18.0, 5)}
    assert set(_versions(sent)) == {f"{TRV_1} RQ 0006 01"}
    fragments = [f for f in sent if f not in _versions(sent)]
    total = len(_fragments("01", _week(18.0, 5)))
    assert total > 1
    assert fragments == [
        f"{HGI} RQ 0404 01200008000100",
        *(
            f"{HGI} RQ 0404 0120000800{num:02X}{total:02X}"
            for num in range(2, total + 1)
        ),
    ]


async def test_never_asks_for_the_version_as_the_gateway(
    ctl: FakeController,
) -> None:
    """Also not if no TRV gets a reply, the schedule is still read."""
    ctl.versions_for = ("--",)

    result = await ctl.schedules.pull(CTL, "00")

    sent = _versions(ctl.take())
    assert result == {"version": None, "schedule": _week(18.0)}
    assert {f[:9] for f in sent} == {TRV_0, TRV_1}


async def test_zone_without_a_trv_uses_that_of_another_zone(
    ctl: FakeController,
) -> None:
    """The zone number in the request is that of the zone itself."""
    result = await ctl.schedules.pull(CTL, "02")

    assert result["version"] == 1
    assert set(_versions(ctl.take())) == {f"{TRV_0} RQ 0006 02"}


async def test_silent_trv_is_not_used_again(ctl: FakeController) -> None:
    """Another TRV that does get a reply takes over."""
    ctl.versions_for = (TRV_0,)

    assert (await ctl.schedules.pull(CTL, "01"))["version"] == 1
    assert _versions(ctl.take())[0].startswith(TRV_1)

    await ctl.schedules.pull(CTL, "01")
    assert ctl.take() == [f"{TRV_0} RQ 0006 01"]


async def test_only_a_changed_schedule_is_read_again(
    ctl: FakeController,
) -> None:
    """A change by someone else is noticed, for that zone only."""
    for idx in ("00", "01"):
        await ctl.schedules.pull(CTL, idx)
    ctl.change("01", _week(21.0))
    ctl.take()

    assert (await ctl.schedules.pull(CTL, "00"))["schedule"] == _week(18.0)
    assert ctl.take() == [f"{TRV_0} RQ 0006 00"]

    result = await ctl.schedules.pull(CTL, "01")
    assert result == {"version": 2, "schedule": _week(21.0)}
    assert ctl.schedules.stored[CTL]["01"] == result
    assert ctl.schedules.stored[CTL]["00"]["version"] == 1


async def test_force_reads_an_unchanged_schedule(ctl: FakeController) -> None:
    """The stored schedule is not used."""
    await ctl.schedules.pull(CTL, "00")
    ctl.take()

    await ctl.schedules.pull(CTL, "00", force=True)

    assert [f for f in ctl.take() if " 0404 " in f]


async def test_without_a_version_it_is_always_read(
    ctl: FakeController,
) -> None:
    """A change can not be noticed, so never trust what is stored."""
    ctl.versions_for = ("--",)
    await ctl.schedules.pull(CTL, "00")
    ctl.change("00", _week(21.0))

    assert (await ctl.schedules.pull(CTL, "00"))["schedule"] == _week(21.0)


async def test_change_while_reading(ctl: FakeController) -> None:
    """A mix of two schedules is never returned."""

    def change_once(num: int) -> None:
        if num == 2 and ctl.versions["01"] == 1:
            ctl.change("01", _week(25.0, 5))

    ctl.on_read = change_once

    result = await ctl.schedules.pull(CTL, "01")

    assert result == {"version": 2, "schedule": _week(25.0, 5)}


async def test_schedule_that_keeps_changing(ctl: FakeController) -> None:
    """Give up after a few times, and store nothing."""
    ctl.on_read = lambda num: ctl.change("00", _week(18.0))

    with pytest.raises(exc.ScheduleFlowError, match="keeps changing"):
        await ctl.schedules.pull(CTL, "00")

    assert ctl.schedules.stored == {}


async def test_zone_without_a_schedule(ctl: FakeController) -> None:
    """An empty schedule is not an error."""
    ctl.weeks["0020"] = []

    assert (await ctl.schedules.pull(CTL, "00"))["schedule"] == []


async def test_dhw_has_no_version(ctl: FakeController) -> None:
    """Its number is that of zone 00, so do not use that version."""
    result = await ctl.schedules.pull(CTL, HW)

    assert result == {"version": None, "schedule": DHW_WEEK}
    assert ctl.take()[0] == f"{HGI} RQ 0404 00230008000100"


@pytest.mark.parametrize("idx", ["01", HW])
async def test_write(ctl: FakeController, idx: str) -> None:
    """The fragments arrive complete and the new version is stored."""
    week = DHW_WEEK if idx == HW else _week(20.0, 5)
    ctl.versions["01"] = 7

    result = await ctl.schedules.push(CTL, idx, week)

    number = "00" if idx == HW else idx
    assert ctl.written == _fragments(number, week)
    assert result["schedule"] == week
    assert result["version"] == (None if idx == HW else 7)
    assert ctl.schedules.stored[CTL][idx] == result


async def test_accepted_write_without_a_version(ctl: FakeController) -> None:
    """The write itself did succeed."""
    ctl.versions_for = ("--",)

    result = await ctl.schedules.push(CTL, "00", _week(20.0))

    assert result["version"] is None


async def test_rejected_write(ctl: FakeController) -> None:
    """The controller confirms the fragments, but does not store them."""
    ctl.accepts = False

    with pytest.raises(exc.ScheduleFlowError, match="rejected"):
        await ctl.schedules.push(CTL, "00", _week(20.0))

    assert ctl.schedules.stored == {}


@pytest.mark.parametrize(
    "week",
    [
        [],
        [{"day_of_week": 0}],
        [{"day_of_week": 0, "switchpoints": ["06:30"]}, *_week(20.0)[1:]],
        [*_week(20.0), *_week(21.0)[:1]],
        _week(99.0),
    ],
)
async def test_invalid_schedule_is_not_sent(
    ctl: FakeController, week: Any
) -> None:
    """Nothing may be sent."""
    with pytest.raises(exc.ScheduleError):
        await ctl.schedules.push(CTL, "00", week)

    assert ctl.take() == []


async def test_no_reply_at_all(ctl: FakeController) -> None:
    """This is an error, and no handler is left behind."""
    handlers = len(ctl.gwy._engine._protocol._msg_handlers)
    ctl.answers = False

    with pytest.raises(exc.ScheduleFlowError, match="No reply"):
        await ctl.schedules.pull(CTL, "00")

    assert len(ctl.gwy._engine._protocol._msg_handlers) == handlers


async def test_gateway_that_can_not_send(ctl: FakeController) -> None:
    """The gateway cancels the send, that must not cancel the caller."""
    ctl.send_error = asyncio.CancelledError("Gateway shutting down")

    with pytest.raises(ProtocolSendFailed, match="shutting down"):
        await ctl.schedules.pull(CTL, "00")


async def test_unknown_controller(ctl: FakeController) -> None:
    """There is no schema to find a TRV in."""
    with pytest.raises(exc.ScheduleError, match="not a known controller"):
        await ctl.schedules.pull(cast(DeviceIdT, "01:999999"), "00")


async def test_zones_are_read_one_after_the_other(ctl: FakeController) -> None:
    """The requests of several zones must not mix."""
    await asyncio.gather(
        *(ctl.schedules.pull(CTL, idx) for idx in ("00", "01", "02"))
    )

    order = [f.split()[3][:2] for f in ctl.take()]
    assert order == sorted(order)
