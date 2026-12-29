# -*- coding: utf-8 -*-
"""The cron scheduler manager class."""
import asyncio
import json
from collections.abc import Callable, Coroutine
from datetime import datetime
from weakref import WeakValueDictionary
from zoneinfo import ZoneInfoNotFoundError

from typing import Literal, Self, TYPE_CHECKING

from ....message import HintBlock
from ....state import AgentState
from ....tool import ToolBase
from ...._logging import logger
from ...._utils._common import _generate_id
from ._tools import ScheduleCreate, ScheduleDelete, ScheduleList, ScheduleView
from ...message_bus import MessageBus, MessageBusKeys
from ..._oauth import OAUTH_TYPES
from ...workspace_manager import WorkspaceManagerBase
from ..._bus_ops import (
    SCHEDULE_POLICY_ID,
    SCHEDULE_TRIGGER_ID,
    deliver_to_inbox,
)
from ...storage import (
    StorageBase,
    ScheduleRecord,
    ChatModelConfig,
    SessionConfig,
    ScheduleOrigin,
)

if TYPE_CHECKING:
    from apscheduler.triggers.base import BaseTrigger


_MONTH_NUMBERS = {
    name: str(number)
    for number, name in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(),
        start=1,
    )
}


_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WEEKDAY_NUMBERS = {
    name: str(number) for number, name in enumerate(_WEEKDAYS, start=1)
}


def _normalize_named_ranges(
    field: str,
    field_name: Literal["month", "day of week"],
) -> list[str]:
    """Convert names to numbers before APScheduler can drop range steps."""
    numbers = _MONTH_NUMBERS if field_name == "month" else _WEEKDAY_NUMBERS
    terms = []
    for term in field.lower().split(","):
        bounds, slash, step = term.partition("/")
        if slash and (not step.isdecimal() or int(step) == 0):
            raise ValueError(f"Invalid {field_name} step: {term!r}")
        numeric = "-".join(
            numbers.get(bound, bound) for bound in bounds.split("-")
        )
        if any(char.isalpha() for char in numeric):
            raise ValueError(
                f"Invalid {field_name} in cron expression: {term!r}",
            )
        terms.append(numeric + slash + step)
    return terms


class SchedulerManager:
    """The cron scheduler manager, responsible for managing scheduled-task
    lifecycle within the agent service.

    The manager owns both the in-memory APScheduler instance and the trigger
    logic that fires scheduled tasks. Triggers do not call ``ChatService``
    directly; instead they push a :class:`HintBlock` to the target session's
    inbox and enqueue a wakeup, so that the application-wide
    :class:`WakeupDispatcher` (running on any process) picks up the work.
    This keeps the scheduler decoupled from ``ChatService`` and makes the
    fire path consistent with team / background-tool result delivery.

    The timers themselves are held by **one** node — APScheduler's
    jobstore is in-memory, so every node holding them fires every cron
    tick, and a schedule runs once per replica. Which node owns them is
    a deployment choice (``create_app(enable_scheduler=...)``), so
    writers cannot register a job in-process: they persist the record
    and call :meth:`notify_changed`, and the owner reconciles its jobs
    against storage. Storage is the source of truth; the notification
    only makes the owner look sooner than its periodic reconcile would.
    """

    RECONCILE_INTERVAL_SECS = 60
    """How often the owner re-reads storage regardless of
    notifications, so a dropped one costs at most one interval."""

    def __init__(
        self,
        storage: StorageBase,
        message_bus: MessageBus,
        workspace_manager: WorkspaceManagerBase,
        enabled: bool = True,
    ) -> None:
        """Initialize the scheduler manager.

        Args:
            storage (`StorageBase`):
                The storage backend used for persistence and session
                creation.
            message_bus (`MessageBus`):
                The application message bus. Each scheduled fire pushes
                a :class:`HintBlock` to the target session's inbox and
                enqueues a wakeup via this bus.
            workspace_manager (`WorkspaceManagerBase`):
                Binds a workspace to the sessions this manager creates,
                under the application's isolation policy.
            enabled (`bool`, defaults to ``True``):
                Whether this node owns the timers. Exactly one node in a
                deployment should enable them; the rest still create,
                edit and delete schedules — they just do not fire them.
        """
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        self._storage = storage
        self._message_bus = message_bus
        self._workspace_manager = workspace_manager
        self._enabled = enabled
        self._scheduler = AsyncIOScheduler()
        # ``updated_at`` of each registered job, so a reconcile can tell
        # an edited schedule from an unchanged one.
        self._versions: dict[str, datetime] = {}
        # Serialises reconcile. The periodic loop and the lifecycle listener
        # both call it, and a slow read must not apply its stale snapshot
        # after a newer reconcile has already changed the job set.
        self._reconcile_lock = asyncio.Lock()
        # Concurrent deletes of the same user's schedule share a lock.
        # Once the last caller leaves, the lock can be collected.
        self._delete_locks: WeakValueDictionary[
            tuple[str, str],
            asyncio.Lock,
        ] = WeakValueDictionary()
        self._deleting: set[str] = set()
        self._tasks: list[asyncio.Task] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        """Take ownership of the timers, unless this node is disabled.

        A disabled manager holds no jobs and runs no loops; it stays
        usable for :meth:`notify_changed` and :meth:`list_tools`, which
        every node needs.

        Returns:
            `Self`: This manager instance.

        Raises:
            `Exception`:
                The subscription's error if it fails before it is live,
                or `RuntimeError` if it ends cleanly before then.
                Started tasks are cleaned up, as on a cancelled startup.
        """
        if not self._enabled:
            logger.info(
                "SchedulerManager disabled on this node; schedules are "
                "owned elsewhere.",
            )
            return self

        logger.info("SchedulerManager starting APScheduler")
        self._scheduler.start()
        # Subscribe before the first reconcile, and wait for it: a
        # notification published in between would otherwise be lost, and
        # the schedule behind it would wait for the periodic pass.
        ready = asyncio.Event()
        listener = asyncio.create_task(
            self._listen(ready),
            name="schedule-lifecycle",
        )
        self._tasks = [
            listener,
            asyncio.create_task(self._periodic(), name="schedule-reconcile"),
        ]
        ready_waiter = asyncio.create_task(ready.wait())
        try:
            await asyncio.wait(
                {listener, ready_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
            ready_waiter.cancel()
            await asyncio.gather(ready_waiter, return_exceptions=True)
            if not ready.is_set():
                # The listener stopped before it was live: surface its own
                # error, or fail cleanly when it ends without one.
                await listener
                raise RuntimeError(
                    "Schedule lifecycle subscription ended before it was "
                    "ready.",
                )
            await self.reconcile()
        except BaseException:
            # __aexit__ does not run when __aenter__ raises or is
            # cancelled, so stop everything started here.
            tasks = [ready_waiter, *self._tasks]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.clear()
            if self._scheduler.running:
                self._scheduler.shutdown()
            raise
        logger.info("SchedulerManager APScheduler started")
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Stop the loops and shut down APScheduler, if it was started."""
        if not self._enabled:
            return

        logger.info("SchedulerManager shutting down APScheduler")
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._scheduler.running:
            self._scheduler.shutdown()
        logger.info("SchedulerManager APScheduler shut down")

    # ------------------------------------------------------------------
    # Trigger construction
    # ------------------------------------------------------------------

    def _build_trigger(
        self,
        record: ScheduleRecord,
    ) -> Callable[[], Coroutine]:
        """Build the zero-argument coroutine executed by APScheduler on each
        trigger fire.

        The returned coroutine:

        1. Skips disabled, deleted or superseded schedules.
        2. Resolves or creates the target session (stateful reuses a fixed
           session; non-stateful creates a fresh one on every fire).
        3. Queues the task and its original policy and trigger identities.
        4. Catches and logs all exceptions to prevent APScheduler from
           removing the job on failure.

        Args:
            record (`ScheduleRecord`):
                The persisted schedule record that describes what to run.

        Returns:
            `Callable[[], Coroutine]`:
                A zero-argument async callable suitable for APScheduler.
        """
        # Closure-friendly references so APScheduler doesn't have to
        # re-look these up on every fire.
        storage = self._storage
        message_bus = self._message_bus
        workspace_manager = self._workspace_manager

        policy_id = record.policy_id()
        trigger_id = record.trigger_id()

        async def _trigger() -> None:
            try:
                await _fire(record)
            except Exception:
                logger.exception(
                    "[Schedule:%s(%s)] Trigger failed",
                    record.id,
                    record.data.name,
                )

        async def _fire(registered: ScheduleRecord) -> None:
            # Serialize validation and delivery with PATCH and deletion.
            async with message_bus.acquire_lock(
                MessageBusKeys.schedule_lock(registered.id),
            ):
                record = await storage.get_schedule(
                    registered.user_id,
                    registered.id,
                )
                if (
                    record is None
                    or not record.data.enabled
                    or record.agent_id != registered.agent_id
                    or record.trigger_id() != trigger_id
                    or record.policy_id() != policy_id
                ):
                    logger.info("Skipped stale schedule %s", registered.id)
                    return

                if record.data.stateful:
                    stateful_session_id = f"{record.id}_stateful"
                    logger.info(
                        "[Schedule:%s(%s)] Stateful mode, "
                        "looking up session %s",
                        record.id,
                        record.data.name,
                        stateful_session_id,
                    )
                    session = await storage.get_session(
                        record.user_id,
                        record.agent_id,
                        stateful_session_id,
                    )
                    if session is None:
                        logger.info(
                            "[Schedule:%s(%s)] First fire, "
                            "creating stateful session",
                            record.id,
                            record.data.name,
                        )
                        state = AgentState()
                        record.apply_to_session(state, new_session=True)
                        session_config = SessionConfig(
                            workspace_id=(
                                await workspace_manager.assign_workspace_id(
                                    user_id=record.user_id,
                                    agent_id=record.agent_id,
                                    session_id=stateful_session_id,
                                )
                            ),
                            chat_model_config=record.data.chat_model_config,
                        )
                        session = await storage.upsert_session(
                            user_id=record.user_id,
                            agent_id=record.agent_id,
                            config=session_config,
                            state=state,
                            session_id=stateful_session_id,
                            origin=ScheduleOrigin(schedule_id=record.id),
                        )
                    else:
                        logger.info(
                            "[Schedule:%s(%s)] Reusing existing "
                            "stateful session %s",
                            record.id,
                            record.data.name,
                            session.id,
                        )
                else:
                    logger.info(
                        "[Schedule:%s(%s)] Non-stateful mode, "
                        "creating fresh session",
                        record.id,
                        record.data.name,
                    )
                    state = AgentState()
                    record.apply_to_session(state, new_session=True)
                    session = await storage.upsert_session(
                        user_id=record.user_id,
                        agent_id=record.agent_id,
                        config=SessionConfig(
                            workspace_id=(
                                await workspace_manager.assign_workspace_id(
                                    user_id=record.user_id,
                                    agent_id=record.agent_id,
                                    session_id=_generate_id(),
                                )
                            ),
                            chat_model_config=record.data.chat_model_config,
                        ),
                        state=state,
                        origin=ScheduleOrigin(schedule_id=record.id),
                    )

                logger.info(
                    "[Schedule:%s(%s)] Session ready: %s, "
                    "delivering prompt via inbox + wakeup",
                    record.id,
                    record.data.name,
                    session.id,
                )

                # Wrap the schedule prompt in an XML tag so the LLM
                # recognises it as a system-driven trigger rather than
                # a regular user turn — same shape as team / system
                # notification hints.
                hint = HintBlock(
                    hint=(
                        f"<scheduled-task>\n"
                        f"{record.data.description}\n"
                        f"</scheduled-task>"
                    ),
                    source=json.dumps(
                        {
                            "label": "schedule",
                            "sublabel": record.data.name,
                        },
                        ensure_ascii=False,
                    ),
                )
                await deliver_to_inbox(
                    message_bus,
                    user_id=record.user_id,
                    session_id=session.id,
                    agent_id=record.agent_id,
                    payload={
                        **hint.model_dump(mode="json"),
                        SCHEDULE_POLICY_ID: policy_id,
                        SCHEDULE_TRIGGER_ID: trigger_id,
                    },
                )

                logger.info(
                    "[Schedule:%s(%s)] Wakeup enqueued for session %s",
                    record.id,
                    record.data.name,
                    session.id,
                )

        return _trigger

    # ------------------------------------------------------------------
    # Schedule management
    # ------------------------------------------------------------------

    @staticmethod
    def validate_schedule(record: ScheduleRecord) -> "BaseTrigger":
        """Build the record's cron trigger, rejecting a bad schedule.

        Writers call this before persisting so an invalid schedule never
        reaches storage, and :meth:`_add_job` reuses what it returns
        rather than parsing the expression a second time.

        ``CronTrigger.from_crontab`` is not usable here: it forwards only
        the 5 parsed fields and ``timezone``, with no parameter for
        ``start_date`` / ``end_date``, so the configured activation
        window would be dropped.

        Restricted day-of-month and day-of-week fields are alternatives,
        as in standard cron: ``0 9 1 * 1`` runs at 09:00 on every month's
        first day and every Monday, once when they coincide. If either day
        field contains ``*``, both fields must match instead.

        Args:
            record (`ScheduleRecord`):
                The schedule to check.

        Returns:
            `BaseTrigger`:
                The trigger the job would fire on.

        Raises:
            `ValueError`:
                The model cannot run unattended, or the cron expression,
                timezone or activation window is invalid.
        """
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.combining import OrTrigger

        if record.data.chat_model_config.type in OAUTH_TYPES:
            raise ValueError("OAuth models cannot run scheduled tasks.")

        fields = record.data.cron_expression.split()
        if len(fields) != 5:
            raise ValueError(
                "Expected a 5-field cron expression, got "
                f"{record.data.cron_expression!r}",
            )
        minute, hour, day, month, day_of_week = fields

        if not record.data.timezone:
            # An empty one resolves to the server's local zone rather
            # than raising, which is not what the caller asked for.
            raise ValueError("timezone must be a non-empty IANA name")

        # Expand in standard cron order before mapping to APScheduler names.
        # Both 0 and 7 select Sunday, the last entry in _WEEKDAYS.
        weekdays = []
        for term in _normalize_named_ranges(day_of_week, "day of week"):
            if term == "*":
                weekdays.append(term)
                continue
            bounds, _, step = term.replace("*", "0-7").partition("/")
            first, _, last = bounds.partition("-")
            last = last or ("7" if step else first)
            days = range(int(first), int(last) + 1, int(step or 1))
            if int(last) > 7 or not days:
                raise ValueError(f"Invalid day of week: {term!r}")
            weekdays.extend(_WEEKDAYS[d - 1] for d in days)

        # Standard cron ORs the two day fields only when both are restricted.
        # Wildcards, including stepped ones, retain intersection semantics.
        union_days = "*" not in day and "*" not in day_of_week
        common = {
            "minute": minute,
            "hour": hour,
            "month": ",".join(_normalize_named_ranges(month, "month")),
            "timezone": record.data.timezone,
            "start_date": record.data.started_at,
            "end_date": record.data.ended_at,
        }
        try:
            trigger = CronTrigger(
                **common,
                day=day,
                day_of_week="*" if union_days else ",".join(weekdays),
            )
            weekday_trigger = (
                CronTrigger(
                    **common,
                    day="*",
                    day_of_week=",".join(weekdays),
                )
                if union_days
                else None
            )
        except (ValueError, ZoneInfoNotFoundError) as exc:
            # Field ranges, expression syntax and the timezone are all
            # checked by the constructor.
            raise ValueError(str(exc)) from exc

        # The window is the one thing it does not check: an inverted one
        # is accepted and simply never fires.
        if (
            trigger.end_date is not None
            and trigger.end_date <= trigger.start_date
        ):
            raise ValueError("ended_at must be later than started_at")

        if weekday_trigger is not None:
            return OrTrigger([trigger, weekday_trigger])
        return trigger

    async def delete_schedule(self, user_id: str, schedule_id: str) -> bool:
        """Stop the user's local timer before deleting its sessions."""
        # The service package also imports the manager at module load.
        from ..._service import SessionService

        service = SessionService(
            storage=self._storage,
            message_bus=self._message_bus,
        )
        lock = self._delete_locks.setdefault(
            (user_id, schedule_id),
            asyncio.Lock(),
        )
        async with lock:
            if await self._storage.get_schedule(user_id, schedule_id) is None:
                return False

            if self._enabled:
                async with self._reconcile_lock:
                    self._remove_job(schedule_id)
                    self._deleting.add(schedule_id)
            deleted = False
            try:
                deleted = await service.delete_schedule(user_id, schedule_id)
            finally:
                self._deleting.discard(schedule_id)
                if self._enabled and not deleted:
                    try:
                        await self.reconcile()
                    except Exception:
                        logger.exception(
                            "Failed to restore schedule %s after deletion",
                            schedule_id,
                        )

        if deleted:
            await self.notify_changed(schedule_id)
        return deleted

    async def notify_changed(self, schedule_id: str) -> None:
        """Tell the timer-owning node that a schedule was written.

        Call after persisting a create / update / delete. Best-effort:
        reconcile re-reads storage, so the payload is only a nudge and a
        lost notification costs at most one reconcile interval.

        Args:
            schedule_id (`str`):
                The changed schedule, for logging on the owner's side.
        """
        try:
            await self._message_bus.publish(
                MessageBusKeys.schedule_lifecycle(),
                {"schedule_id": schedule_id},
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception(
                "Failed to publish schedule change %s; the periodic "
                "reconcile will pick it up.",
                schedule_id,
            )

    async def reconcile(self) -> None:
        """Drive the local job set to match the enabled records.

        Adds jobs that are missing, drops jobs whose record is gone or
        no longer enabled, and re-registers those whose ``updated_at``
        moved. Safe to call repeatedly — that is how a dropped
        notification heals.

        Both the periodic loop and the lifecycle listener call this
        method, so concurrent runs are serialised across the storage read
        and the resulting job updates. Without that ordering an older read
        can finish last and restore a job a newer reconcile had just
        deleted or disabled, or overwrite an edited job with its previous
        record.
        """
        async with self._reconcile_lock:
            await self._reconcile_locked()

    async def _reconcile_locked(self) -> None:
        """Apply one storage snapshot; caller must hold the reconcile lock."""
        # A cascade may finish while storage returns an older snapshot.
        # New cascades cannot start until this reconcile releases the lock.
        deleting = self._deleting.copy()
        try:
            records = await self._storage.list_all_schedules()
        except Exception:  # pylint: disable=broad-except
            logger.exception("Schedule reconcile: failed to list schedules")
            return

        desired = {
            r.id: r for r in records if r.data.enabled and r.id not in deleting
        }

        for schedule_id in set(self._versions) - set(desired):
            self._remove_job(schedule_id)

        for schedule_id, record in desired.items():
            if self._versions.get(schedule_id) == record.updated_at:
                continue
            if schedule_id in self._versions:
                self._remove_job(schedule_id)
            try:
                self._add_job(record)
            except Exception:  # pylint: disable=broad-except
                # A record with an unparseable cron would otherwise take
                # every schedule after it down with it.
                logger.exception(
                    "Schedule reconcile: cannot register %s",
                    schedule_id,
                )

    # -- Loops --

    async def _listen(self, ready: asyncio.Event) -> None:
        """Reconcile on each lifecycle notification (reconnect on drop).

        Args:
            ready (`asyncio.Event`):
                Signalled once the SUBSCRIBE has landed, so
                :meth:`__aenter__` can order its first reconcile after
                it.
        """
        backoff = 1.0
        while True:
            try:
                async for _ in self._message_bus.subscribe(
                    MessageBusKeys.schedule_lifecycle(),
                    on_ready=ready.set,
                ):
                    backoff = 1.0
                    await self.reconcile()
            except asyncio.CancelledError:  # pylint: disable=try-except-raise
                raise
            except Exception:  # pylint: disable=broad-except
                if not ready.is_set():
                    # Nothing has subscribed successfully yet, so there is
                    # no working listener to retry: fail startup instead
                    # of leaving it waiting on a signal that never comes.
                    raise
                logger.warning("schedule lifecycle subscription lost")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
            else:
                # The subscription ended without raising. Before it was
                # ever ready that is a failed startup; afterwards reconnect
                # with backoff rather than spinning on a closed stream.
                if not ready.is_set():
                    raise RuntimeError(
                        "Schedule lifecycle subscription ended before it "
                        "was ready.",
                    )
                logger.warning("schedule lifecycle subscription closed")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _periodic(self) -> None:
        """Reconcile on a fixed interval, self-healing lost events."""
        while True:
            await asyncio.sleep(self.RECONCILE_INTERVAL_SECS)
            await self.reconcile()

    # -- Job set --

    def _add_job(self, record: ScheduleRecord) -> None:
        """Add one APScheduler job from its record.

        Args:
            record (`ScheduleRecord`):
                An enabled schedule record.
        """
        logger.info(
            "Registering schedule %s(%s) cron=%s tz=%s",
            record.id,
            record.data.name,
            record.data.cron_expression,
            record.data.timezone,
        )
        job = self._scheduler.add_job(
            self._build_trigger(record),
            trigger=self.validate_schedule(record),
            id=record.id,
            name=record.data.name,
            misfire_grace_time=300,
        )
        self._versions[record.id] = record.updated_at
        logger.info(
            "Schedule %s(%s) registered, next_run=%s",
            record.id,
            record.data.name,
            job.next_run_time,
        )

    def _remove_job(self, schedule_id: str) -> None:
        """Drop one APScheduler job.

        Args:
            schedule_id (`str`):
                The schedule whose job should go; it doubles as the
                APScheduler job id.
        """
        from apscheduler.jobstores.base import JobLookupError

        self._versions.pop(schedule_id, None)
        try:
            self._scheduler.remove_job(schedule_id)
            logger.info("Schedule job %s removed", schedule_id)
        except JobLookupError:
            logger.warning(
                "Schedule job %s not found in APScheduler",
                schedule_id,
            )

    async def list_tasks(self) -> list[dict]:
        """Return a summary of all currently registered APScheduler jobs.

        Returns:
            `list[dict]`:
                Each entry contains ``id``, ``name``, and ``next_run``.
        """
        return [
            {
                "id": job.id,
                "name": job.name,
                "next_run": job.next_run_time,
            }
            for job in self._scheduler.get_jobs()
        ]

    # ------------------------------------------------------------------
    # Agent tools
    # ------------------------------------------------------------------

    async def list_tools(
        self,
        user_id: str,
        agent_id: str,
        chat_model_config: ChatModelConfig | None,
    ) -> list[ToolBase]:
        """Return the agent-facing tools provided by the scheduler manager.

        Args:
            user_id (`str`):
                The authenticated user who owns the schedules.
            agent_id (`str`):
                The agent that will be run by newly created schedules.
            chat_model_config (`ChatModelConfig | None`):
                Model inherited by new schedules. Pass ``None`` to manage
                existing schedules only.

        Returns:
            `list[ToolBase]`:
                Schedule management tools, including creation only when
                the model can run unattended.
        """
        tools: list[ToolBase] = [
            ScheduleView(
                user_id=user_id,
                scheduler=self._scheduler,
                storage=self._storage,
            ),
            ScheduleDelete(
                user_id=user_id,
                scheduler_manager=self,
            ),
            ScheduleList(
                user_id=user_id,
                scheduler=self._scheduler,
                storage=self._storage,
            ),
        ]
        if (
            chat_model_config is not None
            and chat_model_config.type not in OAUTH_TYPES
        ):
            tools.insert(
                0,
                ScheduleCreate(
                    user_id=user_id,
                    agent_id=agent_id,
                    chat_model_config=chat_model_config,
                    storage=self._storage,
                    scheduler_manager=self,
                ),
            )
        return tools
