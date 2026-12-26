from __future__ import annotations

import json
import logging
import threading
import uuid
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import SessionLocal
from app.core.enums import RiskLevel, ToolJobKind, ToolJobStatus, ToolStatus
from app.core.time import utcnow
from app.models.entities import AlertRecord, DeadLetterRecord, ExcelRecord, PsychologicalReport, ToolJob
from app.services.tool_governance import ToolGovernanceService
from app.services.tools import ToolOrchestrationService


logger = logging.getLogger(__name__)


class ToolJobConflictError(RuntimeError):
    """Raised when a dead-letter retry conflicts with live or unrecoverable job state."""


class ToolQueueService:
    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings

    def enqueue_report(self, report_id: int, risk_level: str | None, *, commit: bool = True) -> list[ToolJob]:
        # Serialize enqueue operations for one report (InnoDB).
        self.db.query(PsychologicalReport).filter_by(id=report_id).with_for_update().one()
        excel_job = self._find_or_create(ToolJobKind.EXCEL_REPORT.value, report_id)
        jobs = [excel_job]
        case_job = None
        if risk_level in {RiskLevel.MEDIUM.value, RiskLevel.HIGH.value}:
            case_job = self._find_or_create(ToolJobKind.CASE_CREATE.value, report_id)
            jobs.append(case_job)
        if risk_level == RiskLevel.HIGH.value:
            alert_job = self._find_or_create(ToolJobKind.ALERT_SEND.value, report_id, case_job.id if case_job else None)
            jobs.append(alert_job)
        if commit:
            self.db.commit()
        return jobs

    def _find_or_create(self, kind: str, report_id: int, depends_on_job_id: int | None = None) -> ToolJob:
        mode = getattr(self.settings, "alert_email_delivery_mode", "").strip().lower()
        active = [ToolJobStatus.PENDING.value, ToolJobStatus.RUNNING.value, ToolJobStatus.SUCCESS.value]
        if mode == "log":
            active.append(ToolStatus.SIMULATED.value)
        existing = (
            self.db.query(ToolJob)
            .filter(ToolJob.report_id == report_id, ToolJob.kind == kind)
            .filter(ToolJob.status.in_(active))
            .with_for_update()
            .first()
        )
        if (existing and kind == ToolJobKind.ALERT_SEND.value and existing.status == ToolJobStatus.SUCCESS.value
                and mode == "smtp"):
            delivered = self.db.query(AlertRecord).filter(
                AlertRecord.report_id == report_id, AlertRecord.status == ToolStatus.SUCCESS.value,
                ~AlertRecord.message.contains("deliveryMode=log")).first()
            if not delivered:
                existing.status = ToolJobStatus.PENDING.value
                existing.run_after = utcnow()
                existing.attempts = 0
                existing.depends_on_job_id = depends_on_job_id
        if existing is not None:
            return existing
        job = ToolJob(
            report_id=report_id,
            kind=kind,
            status=ToolJobStatus.PENDING.value,
            attempts=0,
            max_attempts=self.settings.tool_queue_max_attempts,
            depends_on_job_id=depends_on_job_id,
            run_after=utcnow(),
            last_error="",
        )
        self.db.add(job)
        self.db.flush()
        return job

    def retry_dead_letter(self, dlq_id: int, actor: str) -> ToolJob:
        from app.models.entities import ToolAuditRecord

        dead_letter = (
            self.db.query(DeadLetterRecord)
            .filter(DeadLetterRecord.id == dlq_id)
            .with_for_update()
            .first()
        )
        if dead_letter is None:
            raise LookupError(f"dead letter {dlq_id} not found")
        now = utcnow()
        job = (
            self.db.query(ToolJob)
            .filter(ToolJob.id == dead_letter.job_id)
            .with_for_update()
            .first()
            if dead_letter.job_id
            else None
        )
        if job is not None:
            if job.status in {
                ToolJobStatus.PENDING.value,
                ToolJobStatus.RUNNING.value,
                ToolJobStatus.SUCCESS.value,
                ToolStatus.SIMULATED.value,
            }:
                raise ToolJobConflictError(f"关联任务 #{job.id} 当前状态为 {job.status}，不允许重复重试")
            if job.depends_on_job_id:
                dependency = (
                    self.db.query(ToolJob)
                    .filter(ToolJob.id == job.depends_on_job_id)
                    .with_for_update()
                    .first()
                )
                if dependency is None or dependency.status == ToolJobStatus.DEAD.value:
                    raise ToolJobConflictError(
                        f"前置依赖任务 #{job.depends_on_job_id} 仍处于死信或缺失状态，请先重试前置任务"
                    )
            job.status = ToolJobStatus.PENDING.value
            job.attempts = 0
            job.created_at = now
            job.run_after = now
            job.last_error = ""
            job.updated_at = now
            self.db.add(job)
        else:
            job = ToolJob(
                report_id=dead_letter.report_id,
                kind=dead_letter.kind,
                status=ToolJobStatus.PENDING.value,
                attempts=0,
                max_attempts=self.settings.tool_queue_max_attempts,
                run_after=now,
                last_error="",
                created_at=now,
                updated_at=now,
            )
            self.db.add(job)
            self.db.flush()
            dead_letter.job_id = job.id
            self.db.add(dead_letter)

        actor_name = (actor or "").strip() or "admin"
        audit = ToolAuditRecord(
            job_id=job.id,
            report_id=job.report_id,
            tool_name=job.kind,
            policy="dlq_manual_retry",
            allowed=True,
            status="REQUEUED",
            reason=f"管理员 {actor_name} 手动重试死信 #{dead_letter.id}",
            payload=json.dumps(
                {
                    "dlqId": dead_letter.id,
                    "jobId": job.id,
                    "reportId": job.report_id,
                    "kind": job.kind,
                    "actor": actor_name,
                },
                ensure_ascii=False,
            ),
            created_at=now,
            updated_at=now,
        )
        self.db.add(audit)
        self.db.commit()
        self.db.refresh(job)
        return job


class RateLimiter:
    def __init__(self, limit_per_minute: int):
        self.limit = max(0, limit_per_minute)
        self.events: deque[float] = deque()
        self.lock = threading.Lock()

    def allow(self) -> tuple[bool, float]:
        if self.limit <= 0:
            return True, 0.0
        now_ts = time.monotonic()
        with self.lock:
            while self.events and now_ts - self.events[0] >= 60.0:
                self.events.popleft()
            if len(self.events) < self.limit:
                self.events.append(now_ts)
                return True, 0.0
            retry_after = max(1.0, 60.0 - (now_ts - self.events[0]))
            return False, retry_after


class ToolQueueWorker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.stop_event = threading.Event()
        self.dispatcher: threading.Thread | None = None
        excel_workers = max(1, settings.tool_queue_excel_workers)
        email_workers = max(1, settings.tool_queue_email_workers)
        self.excel_executor = ThreadPoolExecutor(
            max_workers=excel_workers,
            thread_name_prefix="careharbor-excel",
        )
        self.email_executor = ThreadPoolExecutor(
            max_workers=email_workers,
            thread_name_prefix="careharbor-email",
        )
        self.excel_slots = threading.BoundedSemaphore(excel_workers * 2)
        self.email_slots = threading.BoundedSemaphore(email_workers * 2)
        self._active_lock = threading.Lock()
        self._active_leases: dict[int, str] = {}
        self.email_limiter = RateLimiter(settings.alert_email_rate_limit_per_minute)

    def start(self) -> None:
        if not self.settings.tool_queue_enabled or self.dispatcher is not None:
            return
        self._recover_running_jobs()
        self.dispatcher = threading.Thread(target=self._loop, name="careharbor-tool-dispatcher", daemon=True)
        self.dispatcher.start()

    def stop(self) -> None:
        global _worker
        self.stop_event.set()
        if self.dispatcher is not None:
            self.dispatcher.join(timeout=5)
            self.dispatcher = None
        self.excel_executor.shutdown(wait=False, cancel_futures=True)
        self.email_executor.shutdown(wait=False, cancel_futures=True)
        self._release_owned_leases()
        if _worker is self:
            _worker = None

    def _release_owned_leases(self) -> None:
        with self._active_lock:
            leases = list(self._active_leases.items())
            self._active_leases.clear()
        if not leases:
            return
        try:
            db = SessionLocal()
            try:
                now = utcnow()
                for job_id, owner in leases:
                    db.query(ToolJob).filter(
                        ToolJob.id == job_id,
                        ToolJob.status == ToolJobStatus.RUNNING.value,
                        ToolJob.last_error == owner,
                    ).update(
                        dict(
                            status=ToolJobStatus.PENDING.value,
                            last_error="Worker shutdown released lease",
                            run_after=now,
                            updated_at=now,
                        ),
                        synchronize_session=False,
                    )
                db.commit()
            finally:
                db.close()
        except Exception:
            logger.debug("Skipping lease release on shutdown", exc_info=True)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._recover_running_jobs()
                self._dispatch_once()
            except Exception:
                logger.exception("Tool queue dispatch failed")
            self.stop_event.wait(self.settings.tool_queue_poll_interval_seconds)

    def _slots_for(self, job: ToolJob) -> threading.BoundedSemaphore:
        if job.kind in {ToolJobKind.EXCEL_REPORT.value, ToolJobKind.CASE_CREATE.value}:
            return self.excel_slots
        return self.email_slots

    def _dispatch_once(self) -> None:
        db = SessionLocal()
        try:
            now = utcnow()
            candidates = (
                db.query(ToolJob.id, ToolJob.kind)
                .filter(ToolJob.status == ToolJobStatus.PENDING.value, ToolJob.run_after <= now)
                .order_by(ToolJob.created_at, ToolJob.id)
                .limit(self.settings.tool_queue_batch_size).all()
            )
            for job in candidates:
                if self.stop_event.is_set():
                    break
                slots = self._slots_for(job)
                if not slots.acquire(blocking=False):
                    continue
                owner = uuid.uuid4().hex
                try:
                    if self._claim(db, job.id, owner):
                        with self._active_lock:
                            self._active_leases[job.id] = owner
                        self._executor_for(job).submit(self._run_job_with_slot, job.id, owner, slots)
                    else:
                        slots.release()
                except Exception:
                    with self._active_lock:
                        self._active_leases.pop(job.id, None)
                    slots.release()
                    raise
        finally:
            db.close()

    def _executor_for(self, job: ToolJob) -> ThreadPoolExecutor:
        if job.kind in {ToolJobKind.EXCEL_REPORT.value, ToolJobKind.CASE_CREATE.value}:
            return self.excel_executor
        return self.email_executor

    @staticmethod
    def _claim(db: Session, job_id: int, owner: str) -> bool:
        # While RUNNING, run_after is the lease expiry. last_error holds
        # an opaque ownership marker so existing installations need no DDL.
        now = utcnow()
        changed = db.query(ToolJob).filter(
            ToolJob.id == job_id, ToolJob.status == ToolJobStatus.PENDING.value,
            ToolJob.run_after <= now,
        ).update(dict(status=ToolJobStatus.RUNNING.value, updated_at=now,
                      run_after=now + timedelta(minutes=5), last_error=owner),
                 synchronize_session=False)
        db.commit()
        return changed == 1

    def _run_job_with_slot(self, job_id: int, owner: str, slots: threading.BoundedSemaphore) -> None:
        try:
            self._run_job(job_id, owner)
        finally:
            with self._active_lock:
                if self._active_leases.get(job_id) == owner:
                    self._active_leases.pop(job_id, None)
            slots.release()

    def _run_job(self, job_id: int, owner: str) -> None:
        db = SessionLocal()
        try:
            now = utcnow()
            active = db.query(ToolJob).filter(
                ToolJob.id == job_id, ToolJob.status == ToolJobStatus.RUNNING.value,
                ToolJob.last_error == owner, ToolJob.run_after > now,
            ).update(dict(run_after=now + timedelta(minutes=5)), synchronize_session=False)
            if not active:
                return
            job = db.get(ToolJob, job_id)
            if not self._dependency_ready(db, job):
                dependency = db.get(ToolJob, job.depends_on_job_id) if job.depends_on_job_id else None
                if ((job.depends_on_job_id and (not dependency or dependency.status == ToolJobStatus.DEAD.value))
                        or utcnow() - job.created_at >= timedelta(minutes=10)):
                    self._fail_or_dead_letter(db, job_id, RuntimeError("dependency failed or expired"), terminal=True)
                    return
                self._requeue(db, job, self._dependency_wait_reason(job), 2.0)
                return
            if job.kind in {ToolJobKind.RISK_ALERT.value, ToolJobKind.ALERT_SEND.value}:
                allowed, retry_after = self.email_limiter.allow()
                if not allowed:
                    self._requeue(db, job, "邮件预警限流中，稍后重试", retry_after)
                    return
            job.attempts += 1
            job.updated_at = utcnow()
            db.add(job)
            db.commit()
            result = self._execute(db, job)
            db.rollback()
            job = db.query(ToolJob).filter_by(id=job_id, last_error=owner).with_for_update().first()
            if not job:
                return
            job.status = result or ToolJobStatus.SUCCESS.value
            job.last_error = ""
            job.updated_at = utcnow()
            db.add(job)
            db.commit()
        except Exception as exc:
            try:
                db.rollback()
                if db.query(ToolJob).filter_by(id=job_id, last_error=owner).with_for_update().first():
                    self._fail_or_dead_letter(db, job_id, exc)
            except Exception:
                logger.exception("Failed to record tool job failure")
        finally:
            db.close()

    def _execute(self, db: Session, job: ToolJob) -> str | None:
        report = db.get(PsychologicalReport, job.report_id)
        governance = ToolGovernanceService(db)
        audit = governance.start_job(job, report)
        if not audit.allowed:
            raise RuntimeError(audit.reason)

        tools = ToolOrchestrationService(db, self.settings)
        try:
            if job.kind == ToolJobKind.EXCEL_REPORT.value:
                record = tools.write_excel(report)
                if record.status not in {ToolStatus.SUCCESS.value, ToolStatus.SIMULATED.value}:
                    raise RuntimeError(record.message)
                result = {"recordId": record.id, "status": record.status}
            elif job.kind == ToolJobKind.CASE_CREATE.value:
                case = tools.create_case(report)
                result = {"caseId": case.id, "status": case.status}
            elif job.kind == ToolJobKind.ALERT_SEND.value:
                case = tools.create_case(report)
                record = tools.send_case_alert(case)
                if record.status not in {ToolStatus.SUCCESS.value, ToolStatus.SIMULATED.value}:
                    raise RuntimeError(record.message)
                result = {"caseId": case.id, "recordId": record.id, "status": record.status}
            elif job.kind == ToolJobKind.RISK_ALERT.value:
                record = tools.notify(report)
                if record.status not in {ToolStatus.SUCCESS.value, ToolStatus.SIMULATED.value}:
                    raise RuntimeError(record.message)
                result = {"recordId": record.id, "status": record.status}
            else:
                raise RuntimeError(f"unknown tool job kind: {job.kind}")
        except Exception as exc:
            db.rollback()
            governance.finish(audit, ToolStatus.FAILED.value, reason=f"{type(exc).__name__}: {exc}")
            raise

        if result.get("status") == ToolStatus.SIMULATED.value:
            governance.finish(audit, ToolStatus.SIMULATED.value, payload=result)
            return ToolStatus.SIMULATED.value
        governance.finish(audit, ToolStatus.SUCCESS.value, payload=result)
        return None

    def _dependency_ready(self, db: Session, job: ToolJob) -> bool:
        if job.kind not in {ToolJobKind.RISK_ALERT.value, ToolJobKind.ALERT_SEND.value}:
            return True
        if job.depends_on_job_id:
            dependency = db.get(ToolJob, job.depends_on_job_id)
            return dependency is not None and dependency.status == ToolJobStatus.SUCCESS.value
        if job.kind == ToolJobKind.ALERT_SEND.value:
            from app.models.entities import RiskCase

            return db.query(RiskCase).filter(RiskCase.report_id == job.report_id).first() is not None
        return (
            db.query(ExcelRecord)
            .filter(ExcelRecord.report_id == job.report_id, ExcelRecord.status == ToolStatus.SUCCESS.value)
            .first()
            is not None
        )

    def _dependency_wait_reason(self, job: ToolJob) -> str:
        if job.kind == ToolJobKind.ALERT_SEND.value:
            return "等待风险个案创建成功后再发送预警"
        return "等待 Excel 台账写入成功后再发送预警"

    def _requeue(self, db: Session, job: ToolJob, reason: str, delay_seconds: float) -> None:
        now = utcnow()
        job.status = ToolJobStatus.PENDING.value
        job.last_error = reason
        job.run_after = now + timedelta(seconds=max(1.0, delay_seconds))
        job.updated_at = now
        db.add(job)
        db.commit()

    def _fail_or_dead_letter(self, db: Session, job_id: int, exc: Exception, *, terminal: bool = False) -> None:
        job = db.get(ToolJob, job_id)
        if job is None:
            return
        now = utcnow()
        message = f"{type(exc).__name__}: {exc}"
        job.last_error = message
        job.updated_at = now
        if terminal or job.attempts >= job.max_attempts:
            job.status = ToolJobStatus.DEAD.value
            db.add(
                DeadLetterRecord(
                    job_id=job.id,
                    report_id=job.report_id,
                    kind=job.kind,
                    reason=message,
                    payload=json.dumps(
                        {"reportId": job.report_id, "kind": job.kind, "attempts": job.attempts},
                        ensure_ascii=False,
                    ),
                )
            )
        else:
            job.status = ToolJobStatus.PENDING.value
            job.run_after = now + timedelta(seconds=self.settings.tool_queue_retry_delay_seconds * max(1, job.attempts))
        db.add(job)
        db.commit()

    def _recover_running_jobs(self) -> None:
        db = SessionLocal()
        try:
            now = utcnow()
            db.query(ToolJob).filter(
                ToolJob.status == ToolJobStatus.RUNNING.value, ToolJob.run_after <= now,
            ).update(dict(status=ToolJobStatus.PENDING.value, last_error="Expired lease",
                          run_after=now, updated_at=now), synchronize_session=False)
            db.commit()
        finally:
            db.close()


_worker: ToolQueueWorker | None = None


def get_tool_queue_worker(settings: Settings) -> ToolQueueWorker:
    global _worker
    if _worker is None:
        _worker = ToolQueueWorker(settings)
    return _worker
