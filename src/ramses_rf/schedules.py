#!/usr/bin/env python3
"""RAMSES RF - Read and write the schedules of a controller.

A controller only gives the version of a schedule (0006) to a TRV that is
bound to it, and then for one zone. So, that request is sent as a TRV from
the schema. The schedule itself (0404) is requested as the gateway.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Final, TypedDict

from ramses_tx import I_, RP, RQ, W_, Code, Verb
from ramses_tx.address import HGI_DEV_ADDR, NON_DEV_ADDR
from ramses_tx.dtos import CommandDTO
from ramses_tx.exceptions import ProtocolSendFailed, ProtocolTimeoutError

from . import exceptions as exc
from .const import (
    HW,
    SZ_DAY_OF_WEEK,
    SZ_SCHEDULE,
    SZ_SWITCHPOINTS,
    SZ_ZONE_IDX,
    SZ_ZONE_INDEX,
)
from .devices import TrvActuator
from .systems.schedule import (
    fragments_to_full_schedule,
    full_schedule_to_fragments,
)

if TYPE_CHECKING:
    from ramses_tx import DeviceIdT
    from ramses_tx.dtos import PacketDTO

    from .gateway import Gateway
    from .systems import Evohome
    from .typing import WeeklySchedule


_LOGGER = logging.getLogger(__name__)

REPLY_TIMEOUT: Final = 1.0  # seconds, for each attempt
MAX_ATTEMPTS: Final = 3  # to get a reply to one request
MAX_TRVS: Final = 2  # to try, if the first one gets no reply
MAX_READS: Final = 3  # if the schedule is changed while it is read

NO_SCHEDULE: Final = ("00", "FF")  # instead of the number of fragments
WRITE_ACCEPTED: Final = "00"  # likewise, in the last reply to a write


class StoredSchedule(TypedDict):
    """The schedule of a zone, and its version (None if not known)."""

    version: int | None
    schedule: WeeklySchedule


class Schedules:
    """Read and write the schedules of the zones and of the DHW.

    The latest schedules are kept in `stored`, by controller and zone.
    """

    def __init__(self, gateway: Gateway) -> None:
        """Initialise without any schedules.

        :param gateway: The gateway to send with.
        :type gateway: Gateway
        """
        self._gateway = gateway
        self._locks: dict[DeviceIdT, asyncio.Lock] = {}
        self._silent: set[DeviceIdT] = set()  # TRVs that got no reply

        self.stored: dict[DeviceIdT, dict[str, StoredSchedule]] = {}

    async def pull(
        self, ctl_id: DeviceIdT, zone_index: str, *, force: bool = False
    ) -> StoredSchedule:
        """Return the schedule that is in the controller.

        If the version is still the one that is stored, then the stored
        schedule is returned, unless `force` is True.

        :param ctl_id: The id of the controller.
        :type ctl_id: DeviceIdT
        :param zone_index: The zone ('00'-'0F'), or 'HW' for the DHW.
        :type zone_index: str
        :param force: Read the schedule even if it did not change.
        :type force: bool
        :returns: The schedule and its version.
        :rtype: StoredSchedule
        :raises exc.ScheduleFlowError: If the controller did not reply,
            or if the schedule kept changing.
        :raises exc.ScheduleError: If the schedule is not valid.
        """
        tcs = self._system(ctl_id)

        async with self._locks.setdefault(ctl_id, asyncio.Lock()):
            version = await self._read_version(tcs, zone_index)
            stored = self.stored.get(ctl_id, {}).get(zone_index)
            if (
                not force
                and stored
                and version is not None
                and version == stored["version"]
            ):
                return stored

            for _ in range(MAX_READS):
                schedule: WeeklySchedule | None = None
                error: exc.ScheduleError | None = None
                try:
                    schedule = await self._read_schedule(tcs, zone_index)
                except exc.ScheduleFlowError:
                    raise
                except exc.ScheduleError as err:  # maybe a mix of two
                    error = err

                latest = await self._read_version(tcs, zone_index)
                if latest != version and None not in (latest, version):
                    version = latest
                    continue
                if schedule is None:
                    raise error or exc.ScheduleError("No schedule")
                return self._store(ctl_id, zone_index, version, schedule)

            raise exc.ScheduleFlowError(
                f"The schedule of {ctl_id}_{zone_index} keeps changing"
            )

    async def push(
        self, ctl_id: DeviceIdT, zone_index: str, schedule: WeeklySchedule
    ) -> StoredSchedule:
        """Write a schedule to the controller.

        :param ctl_id: The id of the controller.
        :type ctl_id: DeviceIdT
        :param zone_index: The zone ('00'-'0F'), or 'HW' for the DHW.
        :type zone_index: str
        :param schedule: The schedule, a list of days.
        :type schedule: WeeklySchedule
        :returns: The schedule and its new version.
        :rtype: StoredSchedule
        :raises exc.ScheduleFlowError: If the controller did not reply,
            or if it rejected the schedule.
        :raises exc.ScheduleError: If the schedule is not valid.
        """
        tcs = self._system(ctl_id)
        index = _index(zone_index)
        if not schedule:
            raise exc.ScheduleError("The schedule is empty")
        try:
            fragments = full_schedule_to_fragments(
                {
                    SZ_ZONE_INDEX: index,
                    SZ_ZONE_IDX: index,
                    SZ_SCHEDULE: schedule,
                }
            )
            # what is not valid may have been left out
            if _shape(schedule) != _shape(
                fragments_to_full_schedule(fragments)[SZ_SCHEDULE]
            ):
                raise ValueError("not every day or switchpoint is valid")
        except (KeyError, TypeError, ValueError) as err:
            raise exc.ScheduleError(f"Invalid schedule: {err}") from err

        async with self._locks.setdefault(ctl_id, asyncio.Lock()):
            reply = ""
            for num, fragment in enumerate(fragments, 1):
                reply = await self._ask_fragment(
                    W_, tcs, zone_index, num, len(fragments), fragment
                )
            if reply[12:14] != WRITE_ACCEPTED:
                raise exc.ScheduleFlowError(
                    f"{ctl_id} rejected the schedule of zone {zone_index}"
                )

            version = await self._read_version(tcs, zone_index)
            return self._store(ctl_id, zone_index, version, schedule)

    def _system(self, ctl_id: DeviceIdT) -> Evohome:
        """Return the system of the controller."""
        tcs = self._gateway.device_registry.system_by_id.get(ctl_id)
        if tcs is None:
            raise exc.ScheduleError(f"{ctl_id} is not a known controller")
        return tcs

    def _store(
        self,
        ctl_id: DeviceIdT,
        zone_index: str,
        version: int | None,
        schedule: WeeklySchedule,
    ) -> StoredSchedule:
        """Keep the schedule of a zone."""
        stored: StoredSchedule = {"version": version, "schedule": schedule}
        self.stored.setdefault(ctl_id, {})[zone_index] = stored
        return stored

    def _trvs(self, tcs: Evohome, zone_index: str) -> Iterator[DeviceIdT]:
        """Yield the TRVs in the schema, those of the zone itself first."""
        zones = sorted(tcs.zones, key=lambda z: z.index != zone_index)
        yield from dict.fromkeys(
            device.id
            for zone in zones
            for device in (zone.sensor, *zone.actuators)
            if isinstance(device, TrvActuator)
            and device.id not in self._silent
        )

    async def _read_version(self, tcs: Evohome, zone_index: str) -> int | None:
        """Return the version of the schedule, or None if not known.

        It is None for the DHW, as that has no zone number of its own.
        """
        # RQ --- 04:111111 01:145038 --:------ 0006 001 02
        # RP --- 01:145038 04:111111 --:------ 0006 004 02050001

        if zone_index == HW:
            return None

        silent: list[DeviceIdT] = []
        for trv_id in list(self._trvs(tcs, zone_index))[:MAX_TRVS]:
            reply = await self._ask(
                RQ, Code._0006, tcs.id, zone_index, zone_index, trv_id
            )
            if reply is not None and len(reply) == 8:
                self._silent.update(silent)  # another one does get a reply
                return int(reply[4:], 16)
            silent.append(trv_id)

        _LOGGER.debug("%s_%s: no version", tcs.id, zone_index)
        return None

    async def _read_schedule(
        self, tcs: Evohome, zone_index: str
    ) -> WeeklySchedule:
        """Return the schedule, an empty one if the zone has none."""
        fragments: list[str] = []
        total = 0
        while not fragments or len(fragments) < total:
            reply = await self._ask_fragment(
                RQ, tcs, zone_index, len(fragments) + 1, total
            )
            if reply[12:14] in NO_SCHEDULE:
                return []
            if fragments and int(reply[12:14], 16) != total:
                raise exc.ScheduleError("The number of fragments changed")
            total = int(reply[12:14], 16)
            fragments.append(reply[14:])

        return fragments_to_full_schedule(fragments)[SZ_SCHEDULE]

    async def _ask_fragment(
        self,
        verb: Verb,
        tcs: Evohome,
        zone_index: str,
        num: int,
        total: int,
        fragment: str = "",
    ) -> str:
        """Read or write one fragment, and return the reply to it."""
        # RQ --- 18:000730 01:145038 --:------ 0404 007 01200008000100
        # RP --- 01:145038 18:000730 --:------ 0404 048 0120000829010368...

        header = _index(zone_index) + (
            "230008" if zone_index == HW else "200008"
        )
        reply = await self._ask(
            verb,
            Code._0404,
            tcs.id,
            f"{header}{len(fragment) // 2:02X}{num:02X}{total:02X}{fragment}",
            header[:4],
            matches=lambda payload: payload[10:12] == f"{num:02X}",
        )
        if reply is None:
            raise exc.ScheduleFlowError(
                f"No reply from {tcs.id} about the schedule of zone"
                f" {zone_index}"
            )
        return reply

    async def _ask(
        self,
        verb: Verb,
        code: Code,
        ctl_id: DeviceIdT,
        payload: str,
        header: str,
        from_id: DeviceIdT | None = None,
        *,
        matches: Callable[[str], bool] = lambda _: True,
    ) -> str | None:
        """Return the payload of the reply, or None if there is none.

        :param from_id: The device to send as, by default the gateway.
        """
        reply: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        async def handle(dto: PacketDTO) -> None:
            if not reply.done() and matches(dto.raw_payload):
                reply.set_result(dto.raw_payload)

        def is_reply(dto: PacketDTO) -> bool:
            return (
                dto.addr1 == ctl_id
                and dto.addr2.startswith(from_id or "18:")
                and dto.code == code
                and dto.verb == (RP if verb == RQ else I_)
                and dto.raw_payload.startswith(header)
            )

        command = CommandDTO(
            verb=verb,
            addr1=from_id or HGI_DEV_ADDR.id,
            addr2=ctl_id,
            addr3=NON_DEV_ADDR.id,
            code=code,
            payload=payload,
        )
        remove = self._gateway.add_msg_handler(handle, msg_filter=is_reply)
        try:
            for _ in range(MAX_ATTEMPTS):
                try:
                    await self._send(command)
                except ProtocolTimeoutError:
                    continue
                await asyncio.wait([reply], timeout=REPLY_TIMEOUT)
                if reply.done():
                    return reply.result()
        finally:
            remove()
        return None

    async def _send(self, command: CommandDTO) -> None:
        """Send a command, a failure to do so is a ProtocolSendFailed."""
        try:
            await self._gateway.async_send_raw_command(command)
        except asyncio.CancelledError as err:
            task = asyncio.current_task()
            if task is None or task.cancelling():
                raise
            # the gateway uses this if it is not able to send
            raise ProtocolSendFailed(str(err)) from err


def _shape(schedule: WeeklySchedule) -> list[tuple[int, int]]:
    """Return each day with its number of switchpoints."""
    return sorted(
        (day[SZ_DAY_OF_WEEK], len(day[SZ_SWITCHPOINTS])) for day in schedule
    )


def _index(zone_index: str) -> str:
    """Return the zone number as used in a packet."""
    return "00" if zone_index == HW else zone_index
