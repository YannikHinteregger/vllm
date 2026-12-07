# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated `nixl-push-writer` thread owns all push-related NIXL ops:
calls `get_new_notifs` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
`send_notif`, matches D registrations with P finished blocks, and
issues WRITE transfers via `make_prepped_xfer` / `transfer`.

The engine main thread feeds the writer through queues:
`_reg_send_inbox` (D-side regs to send), `_prefill_inbox` (P-side finished
requests, chunk jobs and retirements, in the order the engine thread queued
them) and `_pending_completion_notifs`
(non-PUSH_REG notifs forwarded back for HB / completion accounting).
The handshake-completion callback feeds `_deferred_push_inbox` with
matched pushes whose P→D handshake has finished so the writer can
(re-)issue the WRITE without ever blocking on the network.

Wake model: the writer self-polls every
`_PUSH_WRITER_POLL_INTERVAL_MS` only while it has unmatched
`_push_finished_blocks` (i.e. P-side blocks waiting for a D PUSH_REG
notif that has no other wake source). All other progress is
event-driven: the engine main thread sets `_push_writer_wake` from
`start_load_kv` (when handing it new work) and from `get_finished`
(so each engine step gives the writer a chance to drain NIXL notifs);
the handshake-completion callback sets the same event after a deferred
PUSH_REG send or a deferred push WRITE has been queued. When a request's
lease expires (the base worker reports it via `done_sending`) or the WRITE completes,
`get_finished` enqueues an eviction onto `_evict_finished_inbox` so
the writer drops any leftover `_push_finished_blocks` and stops
self-polling.
"""

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _RemoteStage,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
    NixlPushChunkJob,
    RemoteMeta,
    ReqId,
    ReqMeta,
    TransferHandle,
    TransferId,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_finished). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0
# Interval (s) between warnings about expired leases held for in-flight WRITEs.
_HELD_LEASE_WARNING_INTERVAL_S = 30.0


@dataclass
class _ChunkRequestState:
    # Jobs not finished yet.
    pending_jobs: int = 0
    # A job was not written to D.
    failed: bool = False
    # The job of the last prompt block was submitted.
    last_submitted: bool = False
    # The completion notification was sent to D, which then decodes. It is
    # sent once, after every WRITE of the request has completed.
    notified: bool = False
    # Set once the request's state is dropped; its remaining jobs are skipped.
    retired: bool = False
    # D's registration, taken from the pending ones once a job finds it.
    reg_data: dict[str, Any] | None = None
    # Set once the request finishes; its hand-off waits for pending jobs.
    finished_blocks: BlockIds | None = None
    transfer_id: TransferId | None = None


@dataclass
class _ChunkTask:
    job: NixlPushChunkJob
    event: torch.Event
    # Set by the writer when it takes the task from the inbox.
    state: _ChunkRequestState = field(init=False)


@dataclass
class _ChunkRetirement:
    """Preempted and aborted requests whose chunk jobs are dropped. `done`
    is set once none of their WRITEs is in flight."""

    preempted: set[ReqId]
    aborted: set[ReqId]
    done: threading.Event = field(default_factory=threading.Event)


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    # With UCX worker threads, posting a large WRITE waits on them.
    _DEFAULT_NUM_THREADS: int = 0

    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes must be notif-only, like the PUSH_REG path: only
        # it counts the ranks that push here.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (``_pop_done_transfers``); guarded by
        # ``_sending_transfers_lock``.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        # P-side: finished request blocks (and their transfer_id) received from
        # scheduler metadata that have not yet been matched with an incoming D
        # registration.
        self._push_finished_blocks: dict[ReqId, tuple[BlockIds, TransferId]] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request. Keyed by transfer_id
        # since D request ids can repeat across D instances.
        self._pending_d_registrations: dict[TransferId, dict[str, Any]] = {}
        # Requests being submitted or with WRITEs in flight -> destination
        # engine. Guarded by ``_sending_transfers_lock``.
        self._inflight_pushes: dict[ReqId, EngineId] = {}
        self._next_held_lease_check = 0.0

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        # One queue, so that the writer sees a request's chunk jobs before it
        # finishes and a retirement after the jobs it drops.
        self._prefill_inbox: queue.Queue[
            tuple[str, BlockIds, TransferId] | _ChunkTask | _ChunkRetirement
        ] = queue.Queue()
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # ``_push_finished_blocks`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

        extra_config = self.kv_transfer_config.kv_connector_extra_config
        self._chunked_push = bool(
            extra_config.get("enable_chunked_push", False)
            and self.kv_transfer_config.kv_role == "kv_producer"
        )
        # Chunk state belongs to the writer.
        self._chunk_deferred: list[_ChunkTask] = []
        self._chunk_retirements: list[_ChunkRetirement] = []
        self._chunk_states: dict[ReqId, _ChunkRequestState] = {}
        self._chunk_transfers: dict[str, list[TransferHandle]] = {}
        self._chunk_transfer_tasks: dict[str, _ChunkTask] = {}
        self._next_chunk_transfer_id = 0

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]):
        super().register_kv_caches(kv_caches)
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )
        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        # Unblock the writer if it's waiting in the no-active-state branch.
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=2)
            self._push_writer_thread = None
        with self._sending_transfers_lock:
            for handles in self._sending_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._sending_transfers.clear()
            self._send_failures.clear()
            self._inflight_pushes.clear()
        for handles in self._chunk_transfers.values():
            for handle in handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        self._chunk_transfers.clear()
        self._chunk_transfer_tasks.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            self._step_housekeeping()
            return

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_group
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            # Update last activity from this remote (same as pull), but only for
            # an already-connected engine so we never leave an _engine_last_active
            # entry without a _remote_agents entry (breaks _cleanup_remote_engine).
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()

            logger.debug(
                "start_load_kv (push) for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            self._recving_metadata[req_id] = meta

        # --- D-side: registrations to send to P via NIXL ---
        if metadata.push_registrations:
            for req_id, reg_data in metadata.push_registrations.items():
                self._reg_send_inbox.put((req_id, reg_data))
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
        # Rebase scheduler-clock deadlines onto this worker's clock — see the
        # equivalent block in pull_worker.start_load_kv for the rationale.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

        # --- P-side: newly finished blocks awaiting a D registration match ---
        # After lease tracking, so the writer can tell a released request.
        if metadata.push_finished_blocks:
            for req_id, (blocks, transfer_id) in metadata.push_finished_blocks.items():
                self._prefill_inbox.put((req_id, blocks, transfer_id))
            self._push_writer_wake.set()

        self._step_housekeeping()

    def finish_chunk_step(self, metadata: NixlConnectorMetadata) -> None:
        """Publish this step's chunk jobs after model execution is enqueued."""
        if not metadata.push_chunk_jobs:
            return
        event = torch.Event()
        event.record()
        for job in metadata.push_chunk_jobs:
            self._prefill_inbox.put(_ChunkTask(job, event))
        self._push_writer_wake.set()

    def handle_preemptions(self, metadata: NixlConnectorMetadata) -> None:
        """Have the writer drop the chunk jobs of preempted and aborted
        requests, and wait until none of their WRITEs is in flight, so the
        blocks are not overwritten while being read. A preempted request
        pushes its prompt again from the first block once recomputed, unless
        its last chunk already handed it off to D."""
        if not self._chunked_push or not (
            metadata.push_chunk_preemptions or metadata.push_chunk_aborts
        ):
            return
        retirement = _ChunkRetirement(
            set(metadata.push_chunk_preemptions), set(metadata.push_chunk_aborts)
        )
        self._prefill_inbox.put(retirement)
        self._push_writer_wake.set()
        if not retirement.done.wait(self._lease_extension):
            logger.error(
                "NIXL chunk WRITEs of requests %s did not complete within %ds; "
                "their blocks may be reused while still being read.",
                retirement.preempted | retirement.aborted,
                self._lease_extension,
            )

    # --- Writer thread ------------------------------------------------- #

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0

        while not self._push_writer_stop.is_set():
            try:
                # 1. D registrations to send.
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_to_p(rid, rd)

                # 2. Deferred P→D pushes whose handshake just completed; do xfer now
                while True:
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished requests, chunk jobs and retirements.
                self._take_prefill_inbox()

                # 3b. Evict finished blocks for requests that have either
                # completed (WRITE acknowledged) or whose lease expired
                # without a D registration.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._push_finished_blocks.pop(rid, None)
                    if self._chunked_push:
                        self._drop_chunk_request(rid)

                # 4. NIXL notifs: route PUSH_REG; forward the rest.
                for notifs in self.nixl_wrapper.get_new_notifs().values():
                    for notif in notifs:
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(notif)
                        else:
                            self._pending_completion_notifs.put(notif)

                if self._chunked_push:
                    self._process_chunk_jobs()
                    self._poll_chunk_transfers()
                    self._notify_completed_chunk_requests()
                    self._process_chunk_handoffs()
            except Exception:
                logger.exception("nixl-push-writer error; continuing")

            # Self-poll only while there is no other wake source: P-side
            # finished blocks waiting for a D PUSH_REG match. All other
            # progress is event-driven (see module docstring).
            if self._push_finished_blocks or (
                self._chunked_push
                and (
                    self._chunk_deferred
                    or self._chunk_transfers
                    or self._chunk_retirements
                )
            ):
                self._push_writer_stop.wait(timeout=sleep_s)
            else:
                self._push_writer_wake.wait()
                self._push_writer_wake.clear()

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return
        transfer_id = reg_data.get("transfer_id")
        if not isinstance(transfer_id, str):
            logger.warning("PUSH_REG notif for %s missing transfer_id; dropping", rid)
            return

        match = self._pop_matching_finished_blocks(transfer_id)
        if match is not None:
            fin_id, blocks = match
            self._do_start_push_kv(fin_id, blocks, reg_data)
        else:
            self._pending_d_registrations[transfer_id] = reg_data

    def _handle_finished_blocks(
        self, request_id: str, blocks: BlockIds, transfer_id: TransferId
    ) -> None:
        matched = self._pending_d_registrations.pop(transfer_id, None)
        if matched is not None:
            self._do_start_push_kv(request_id, blocks, matched)
            return
        self._push_finished_blocks[request_id] = (blocks, transfer_id)

    def _chunk_path_supported(
        self, job: NixlPushChunkJob, reg_data: dict[str, Any]
    ) -> bool:
        remote = self._as_grouped_block_ids(reg_data["local_block_ids"])
        engine_id = reg_data["decode_engine_id"]
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        if (
            remote_info.remote_tp_size != self.world_size
            or remote_info.remote_dcp_size != 1
        ):
            logger.warning_once(
                "NIXL chunked push needs a decode engine with the prefill TP "
                "size %d and DCP=1, but decode engine %s has TP=%d, DCP=%d. "
                "Falling back to whole-request push.",
                self.world_size,
                engine_id,
                remote_info.remote_tp_size,
                remote_info.remote_dcp_size,
            )
            return False
        # The slices in _chunk_block_ranges need D's blocks to fit the prompt.
        return job.total_blocks >= len(remote[0])

    def _drop_chunk_request(self, req_id: ReqId) -> None:
        """Drop the request's chunk state; its remaining jobs are skipped."""
        if (state := self._chunk_states.pop(req_id, None)) is not None:
            state.retired = True

    def _restart_chunk_request(self, req_id: ReqId) -> None:
        """Drop the request's chunk jobs; its recomputed prompt is pushed again
        to the same D blocks."""
        reg_data = self._chunk_states[req_id].reg_data
        self._drop_chunk_request(req_id)
        self._chunk_states[req_id] = _ChunkRequestState(reg_data=reg_data)

    def _take_prefill_inbox(self) -> None:
        while True:
            try:
                item = self._prefill_inbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, tuple):
                # A finished request: match it against pending registrations.
                rid, blocks, transfer_id = item
                if self._chunked_push and self._set_chunk_finished(
                    rid, blocks, transfer_id
                ):
                    continue
                self._handle_finished_blocks(rid, blocks, transfer_id)
                continue
            if isinstance(item, _ChunkRetirement):
                for req_id in item.aborted:
                    self._drop_chunk_request(req_id)
                for req_id in item.preempted:
                    state = self._chunk_states.get(req_id)
                    if state is not None and not state.notified:
                        self._restart_chunk_request(req_id)
                self._chunk_retirements.append(item)
                continue
            # Queued in order, so a retirement drops only earlier jobs.
            req_id = item.job.request_id
            state = self._chunk_states.setdefault(req_id, _ChunkRequestState())
            if state.notified:
                # Handed off before a preemption; the recompute is not sent.
                continue
            state.pending_jobs += 1
            item.state = state
            self._chunk_deferred.append(item)

    def _process_chunk_jobs(self) -> None:
        # Taken out first, so that a job is not processed twice; a job that
        # raises fails its request, which is then pushed whole.
        tasks, self._chunk_deferred = self._chunk_deferred, []
        for task in tasks:
            try:
                self._process_chunk_task(task)
            except Exception:
                logger.exception("NIXL chunk push failed for %s", task.job.request_id)
                self._finish_chunk_job(task, failed=True)

    def _process_chunk_task(self, task: _ChunkTask) -> None:
        job, state = task.job, task.state
        if state.retired:
            return
        if state.failed:
            # The request is pushed whole when it finishes.
            self._finish_chunk_job(task)
            return

        if state.reg_data is None:
            state.reg_data = self._pending_d_registrations.pop(job.transfer_id, None)
        reg_data = state.reg_data
        if reg_data is None:
            self._chunk_deferred.append(task)
            return
        if (
            self._ensure_handshake(
                reg_data["decode_engine_id"],
                reg_data["decode_host"],
                reg_data["decode_port"],
                reg_data["decode_tp_size"],
            )
            is not None
        ):
            # D is not handshaked yet; the call has started the handshake,
            # and the request is pushed whole once it finishes.
            self._finish_chunk_job(task, failed=True)
            return
        if not task.event.query():
            self._chunk_deferred.append(task)
            return
        if not self._chunk_path_supported(job, reg_data):
            self._finish_chunk_job(task, failed=True)
            return

        handles: list[TransferHandle] = []
        failed = False
        try:
            handles = self._submit_chunk_job(job, reg_data)
        except Exception:
            logger.exception("NIXL chunk push submission failed for %s", job.request_id)
            failed = True
        with self._sending_transfers_lock:
            if job.request_id in self._send_failures:
                self._send_failures.discard(job.request_id)
                failed = True
        state.last_submitted |= job.end_block == job.total_blocks
        if handles:
            state.failed |= failed
            transfer_id = f"{job.request_id}:{self._next_chunk_transfer_id}"
            self._next_chunk_transfer_id += 1
            self._chunk_transfers[transfer_id] = handles
            self._chunk_transfer_tasks[transfer_id] = task
        else:
            self._finish_chunk_job(task, failed=failed)

    def _submit_chunk_job(
        self, job: NixlPushChunkJob, reg_data: dict[str, Any]
    ) -> list[TransferHandle]:
        """WRITE the job's blocks that fall in D's uncached suffix, without a
        notification."""
        remote_groups = self._as_grouped_block_ids(reg_data["local_block_ids"])
        ranges = self._chunk_block_ranges(job, len(remote_groups[0]))
        if ranges is None:
            return []
        local_range, remote_range = ranges
        return self._push_blocks(
            job.request_id,
            (job.block_ids[local_range],),
            (list(remote_groups[0][remote_range]),),
            reg_data,
            notify=False,
        )

    @staticmethod
    def _chunk_block_ranges(
        job: NixlPushChunkJob, num_remote_blocks: int
    ) -> tuple[slice, slice] | None:
        """Map a job's range onto D's uncached suffix: slices of the job's
        `block_ids` and of D's block list."""
        remote_start = job.total_blocks - num_remote_blocks
        start = max(job.start_block, remote_start)
        if start >= job.end_block:
            return None
        return (
            slice(start - job.start_block, job.end_block - job.start_block),
            slice(start - remote_start, job.end_block - remote_start),
        )

    def _finish_chunk_job(self, task: _ChunkTask, failed: bool = False) -> None:
        task.state.pending_jobs -= 1
        task.state.failed |= failed

    def _notify_completed_chunk_requests(self) -> None:
        """Send D the completion notification of each request whose WRITEs
        have all completed. D decodes once it arrives, so it must follow all
        of the request's data: a WRITE that is DONE on P has landed on D,
        whereas a notification attached to a WRITE is sent on the flush,
        which some UCX versions complete before all of an SGL WRITE's data
        is posted. The notification is sent once the last prompt block's job
        has been submitted and no job is pending."""
        for req_id, state in self._chunk_states.items():
            if (
                state.notified
                or state.failed
                or not state.last_submitted
                or state.pending_jobs > 0
            ):
                continue
            assert state.reg_data is not None
            # Set first: a send that raises may still have reached D.
            state.notified = True
            try:
                self._send_completion_notif(state.reg_data)
            except Exception:
                logger.exception(
                    "NIXL chunk push completion notification failed for %s", req_id
                )
                state.failed = True

    def _send_completion_notif(self, reg_data: dict[str, Any]) -> None:
        """Notify each D rank written to that the request's KV cache is
        complete, as the notification attached to a whole-request push
        WRITE does."""
        engine_id = reg_data["decode_engine_id"]
        agents = self._remote_agents[engine_id]
        pp_rank = self._single_remote_stage(engine_id).pp_rank
        notif = f"{reg_data['request_id']}:{self.world_size}".encode()
        for rank in sorted(set().union(*self.source_ranks[engine_id])):
            self.nixl_wrapper.send_notif(agents[(pp_rank, rank)], notif_msg=notif)

    def _set_chunk_finished(
        self, req_id: ReqId, block_ids: BlockIds, transfer_id: TransferId
    ) -> bool:
        """Record that a request with chunk jobs finished; its hand-off then
        waits for those jobs. False if the request has no chunk jobs."""
        state = self._chunk_states.get(req_id)
        if state is None:
            return False
        state.finished_blocks = block_ids
        state.transfer_id = transfer_id
        return True

    def _process_chunk_handoffs(self) -> None:
        """Hand finished requests off to D once their chunk WRITEs are done."""
        finished = [
            (req_id, state)
            for req_id, state in self._chunk_states.items()
            if state.finished_blocks is not None
        ]
        for req_id, state in finished:
            assert state.transfer_id is not None
            if state.reg_data is None:
                state.reg_data = self._pending_d_registrations.pop(
                    state.transfer_id, None
                )
            if state.reg_data is not None and state.pending_jobs > 0:
                continue
            self._drop_chunk_request(req_id)
            assert state.finished_blocks is not None
            if state.notified:
                # D was notified after all of the request's WRITEs completed.
                # With no handle left in `_sending_transfers`,
                # `get_transfer_results` reports the request as a
                # whole-request push whose WRITEs completed. If sending the
                # notification failed, it may still have reached D, so as for
                # a failed whole-request push the request is left to the lease.
                if not state.failed:
                    with self._sending_transfers_lock:
                        self._sending_transfers[req_id] = []
            elif state.reg_data is None:
                # D has not registered yet: push the whole request on arrival.
                self._push_finished_blocks[req_id] = (
                    state.finished_blocks,
                    state.transfer_id,
                )
            else:
                # A chunk was not written and D was not notified: push the
                # whole request.
                self._do_start_push_kv(req_id, state.finished_blocks, state.reg_data)

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        """Handshake (if needed) then send PUSH_REG. `send_notif` always
        executes on the writer; the handshake runs on the background executor
        and the request is re-queued onto `_reg_send_inbox` once it
        completes (at which point `_ensure_handshake` returns `None` and we
        send directly)."""
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            # D only ever sends PUSH_REG notifs to P and never reads or writes
            # P's memory in push mode, so it never needs the transfer
            # descriptors set up by the full add_remote_agent path.
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                self._failed_recv_reqs.put(rid)
                return
            # Re-queue for the writer to send now that the handshake is done.
            self._reg_send_inbox.put((rid, rd))
            # Wake the writer so it sends the PUSH_REG promptly even if
            # otherwise parked.
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        # _remote_agents is mutated on other threads; snapshot under the lock.
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            self._failed_recv_reqs.put(req_id)
            return
        for rank, agent_name in agents.items():
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
                # Earlier registrations may still trigger WRITEs into D's blocks.
                # Keep the receive pending until those writes are finished.
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- Matching helpers --------------------------------------------- #

    def _pop_matching_finished_blocks(
        self, transfer_id: TransferId
    ) -> tuple[str, BlockIds] | None:
        """Pop the P-side finished blocks with the same *transfer_id*."""
        for fin_id, (blocks, fin_transfer_id) in self._push_finished_blocks.items():
            if fin_transfer_id == transfer_id:
                del self._push_finished_blocks[fin_id]
                return fin_id, blocks
        return None

    # --- WRITE transfer logic (writer thread) ------------------------- #

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        with self._sending_transfers_lock:
            super()._reap_expired_send_leases(done_sending)
        now = time.perf_counter()
        if now < self._next_held_lease_check:
            return
        self._next_held_lease_check = now + _HELD_LEASE_WARNING_INTERVAL_S
        # Expired leases left after reaping are held for in-flight WRITEs.
        held = [(t, r) for r, t in self._reqs_to_send.items() if now >= t]
        if held:
            expires, req_id = min(held)
            logger.warning(
                "%d expired KV lease(s) held until their in-flight WRITEs end; "
                "the oldest, request %s, expired %.0fs ago.",
                len(held),
                req_id,
                now - expires,
            )

    def _has_inflight_send(self, req_id: str) -> bool:
        # Called by the reaper above, under ``_sending_transfers_lock``.
        return req_id in self._inflight_pushes

    def _evict_stale_engines(self) -> None:
        # The writer and engine threads both start handshakes. The lock
        # serializes their evictions and keeps a push from starting meanwhile.
        with self._sending_transfers_lock:
            super()._evict_stale_engines()

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        # Called by the eviction above, under ``_sending_transfers_lock``.
        busy = super()._engines_with_inflight_transfers()
        return busy | set(self._inflight_pushes.values())

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        with self._sending_transfers_lock:
            # Released requests have left both; their blocks may be reused.
            if (
                request_id not in self._reqs_to_send
                and request_id not in self._reqs_to_process
            ):
                logger.warning("Not pushing KV for %s: already released.", request_id)
                return
            self._inflight_pushes[request_id] = registration_data["decode_engine_id"]
        try:
            self._start_push_kv(request_id, local_block_ids, registration_data)
        finally:
            with self._sending_transfers_lock:
                if not self._sending_transfers.get(request_id):
                    self._inflight_pushes.pop(request_id, None)

    def _start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Start push-based KV transfer from P worker to D node.

        The P→D handshake runs on the base worker's background executor.
        If it isn't ready yet we register a completion callback, defer the
        WRITE, and re-drive this request via `_deferred_push_inbox` once
        the handshake resolves -- so the writer thread never blocks on the
        network (mirrors `_send_registration_to_p`).
        """
        if not local_block_ids:
            logger.warning("No local blocks to push for request %s", request_id)
            return

        # ``local_block_ids`` are P's logical block IDs; ``remote_block_ids``
        # (D's, from the PUSH_REG notif) are also logical.
        decode_engine_id = registration_data["decode_engine_id"]

        # Runs on the background executor; defer the WRITE until it's ready.
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            registration_data["decode_port"],
            registration_data["decode_tp_size"],
            # A push needs the remote's DCP size to be ours.
            dcp_size=self.dcp_size,
        )
        if fut is not None:

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = request_id,
                blocks: BlockIds = local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (e := f.exception()) is not None:
                    # The engine reclaims the blocks via the TTL so we dont free here
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return

        t0 = time.perf_counter()
        handles = self._push_blocks(
            request_id,
            self._as_grouped_block_ids(local_block_ids),
            self._as_grouped_block_ids(registration_data["local_block_ids"]),
            registration_data,
        )
        # Publish all the request's WRITE handles in one locked update: a
        # partial set would let ``_pop_done_transfers`` finish the request
        # early, then double-report it as the remaining writes land. A rank
        # whose KV other ranks write (a replica) has nothing to write: done.
        if handles or not any(self.source_ranks[decode_engine_id]):
            with self._sending_transfers_lock:
                self._sending_transfers[request_id].extend(handles)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )

    def _push_blocks(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        registration_data: dict[str, Any],
        *,
        notify: bool = True,
    ) -> list[TransferHandle]:
        """WRITE P's logical `local_block_ids` into D's logical
        `remote_block_ids` and return the transfer handles."""
        decode_engine_id = registration_data["decode_engine_id"]
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[decode_engine_id] = time.perf_counter()

        physical_local = self._logical_to_kernel_block_ids(
            local_block_ids, self._physical_blocks_per_group
        )

        push_meta = ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=remote_block_ids,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=registration_data["request_id"],
            ),
        )
        return self._xfer_blocks_for_req(
            req_id=request_id, meta=push_meta, notify=notify
        )

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        """Normalise a sequence of block IDs to a tuple-of-groups shape.

        `BlockIds` is canonically a tuple of per-group lists, but some
        registration payloads collapse a single-group case to a flat
        list. Re-wrap that case so downstream group-aware helpers see a
        consistent shape."""
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _xfer_blocks_for_req(
        self,
        req_id: str,
        meta: ReqMeta,
        *,
        notify: bool = True,
    ) -> list[TransferHandle]:
        """Issue WRITE transfers to one or more remote TP ranks and return their
        handles. The WRITEs carry the request's completion notification if
        `notify`."""
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        source_ranks = self.source_ranks[engine_id]

        # Expand D's logical IDs using the ratio learned during the
        # NIXL handshake. ``meta`` is freshly built by
        # ``_push_blocks`` so mutating it here is safe.
        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids, self._remote_physical_blocks_per_group[engine_id]
        )
        stage = self._single_remote_stage(engine_id)
        if not self._groups_match(engine_id):
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(group) if rank in source_ranks[g] else []
                for g, group in enumerate(block_ids)
            ]

        # Each D rank takes the byte ranges the specs slice for it, so KV that
        # D's ranks replicate (e.g. MLA's latent) is written to every one.
        ranks = sorted(set().union(*source_ranks))
        handles: list[int] = []
        for rank in ranks:
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks on remote rank %s "
                "for req %s",
                engine_id,
                rank,
                req_id,
            )
            handle = self._xfer_blocks(
                remote_rank=rank,
                local_block_ids=group_ids(meta.local_physical_block_ids, rank),
                remote_block_ids=group_ids(meta.remote.block_ids, rank),
                request_id=req_id,
                dst_engine_id=engine_id,
                remote_request_id=meta.remote.request_id,
                stage=stage,
                notify=notify,
            )
            if handle is not None:
                handles.append(handle)
        return handles

    def _xfer_blocks(
        self,
        remote_rank: int,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        stage: _RemoteStage,
        notify: bool = True,
    ) -> int | None:
        """Post a WRITE point-to-point xfer request.

        Returns the in-flight transfer handle (so the caller can track all of
        a request's handles atomically), or `None` if nothing was submitted.
        """
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        notif_id = f"{remote_request_id}:{self.world_size}".encode() if notify else b""

        if len(local_block_ids) == 0:
            logger.warning("No blocks to push for request %s", request_id)
            return None

        # Prefix caching: D allocated only uncached blocks, so on a partial hit it
        # sends fewer than P's. End-trim P's blocks to that same suffix so we WRITE only
        # the uncomputed tail into D's slots. Runs on kernel ids, post-expansion.
        remote_block_ids, local_block_ids = self._apply_prefix_caching(
            decode_block_ids=remote_block_ids,
            prefill_block_ids=local_block_ids,
            decode_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            prefill_physical_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        local_block_ids = list(local_block_ids)
        remote_block_ids = list(remote_block_ids)
        assert len(local_block_ids) == len(remote_block_ids), (
            f"push group-count mismatch for {request_id}: {len(local_block_ids)} "
            f"local vs {len(remote_block_ids)} remote groups"
        )
        for i in range(len(local_block_ids)):
            assert len(local_block_ids[i]) == len(remote_block_ids[i]), (
                f"push block-count mismatch for {request_id} group {i}: "
                f"{len(local_block_ids[i])} local vs "
                f"{len(remote_block_ids[i])} remote blocks"
            )

        local_block_descs_ids, remote_block_descs_ids = self._compute_desc_ids(
            stage, remote_rank, local_block_ids, remote_block_ids
        )
        assert len(local_block_descs_ids) == len(remote_block_descs_ids)
        assert stage.local_descs is not None

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                stage.local_descs.handle,
                local_block_descs_ids,
                stage.xfer_side_handles[remote_rank],
                remote_block_descs_ids,
                notif_msg=notif_id,
            )
            self.nixl_wrapper.transfer(handle)
            # Caller tracks the handle (atomically with the request's other
            # writes) so P can free blocks once all of them are done.
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we
            # don't have a ``_recving_metadata`` entry to invalidate, so
            # we just release the handle and let the engine reschedule
            # via the lease / watchdog.
            with self._sending_transfers_lock:
                self._send_failures.add(request_id)
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns `nixl_wrapper.get_new_notifs` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            msg = notif.decode("utf-8")
            if msg.startswith(HB_NOTIF_PREFIX):
                self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                continue

            req_id = msg.rsplit(":", 1)[0]

            if (meta := self._recving_metadata.get(req_id)) is None:
                # The lease may have expired before the notif arrived.
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue
            # One notif per producer rank writing here, in every PP stage.
            assert meta.remote is not None
            expected_notifs = sum(self._push_senders[meta.remote.engine_id].values())
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            # P drove the transfer (we own no NIXL handle), so
            # materialise an empty ``_recving_transfers`` entry for
            # ``_pop_done_transfers`` to report done.
            self._recving_transfers.setdefault(req_id, [])
        return set()

    def _poll_chunk_transfers(self) -> None:
        done, failed = self._pop_done_transfers(self._chunk_transfers)
        # A failed WRITE may still have sibling handles in flight.
        for transfer_id in failed:
            self._chunk_transfer_tasks[transfer_id].state.failed = True
        for transfer_id in done:
            self._finish_chunk_job(self._chunk_transfer_tasks.pop(transfer_id))
        for retirement in list(self._chunk_retirements):
            retired = retirement.preempted | retirement.aborted
            if any(
                task.job.request_id in retired
                for task in self._chunk_transfer_tasks.values()
            ):
                continue
            self._chunk_retirements.remove(retirement)
            retirement.done.set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        # Engine main thread asking for completions: also wake the writer
        # so it gets a chance to drain NIXL notifs (heartbeats, completion
        # notifs, late PUSH_REGs) even if it had been parked.
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        done_sending = results.finished_sending

        # ``_pop_done_transfers`` mutates ``_sending_transfers``; the
        # writer thread also appends to it, so guard the pop.
        with self._sending_transfers_lock:
            done_pushing, failed_pushing = self._pop_done_transfers(
                self._sending_transfers
            )
            for req_id in done_pushing:
                self._inflight_pushes.pop(req_id, None)
            # Remember failures until the final sibling WRITE completes.
            self._send_failures.update(failed_pushing)
            successful = {
                req_id
                for req_id in done_pushing - self._send_failures
                if req_id in self._reqs_to_send or req_id in self._reqs_to_process
            }
            self._send_failures.difference_update(done_pushing | done_sending)
        # Expired requests were already reported, even if their WRITEs finish later.
        done_pushing = successful
        for req_id in done_pushing:
            self._reqs_to_send.pop(req_id, None)
            self._reqs_to_process.discard(req_id)
            done_sending.add(req_id)

        # Tell the writer to drop any state it still holds for any
        # request that just finished (push completed) or expired
        # (lease ran out without a D registration ever arriving).
        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        return results
