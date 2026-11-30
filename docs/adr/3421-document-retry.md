# Explicit document retry / 显式文档重试

Status: proposed; maintainer scope and ownership confirmation pending.
状态：提案，待维护者确认范围与分工；此前贡献者仍有接手意愿。

## Contract / 契约

POST /knowledge_bases/{knowledge_base_id}/documents/{document_id}/retry
requires EDIT on the parent KB. It reuses the existing document id and blob.
Only an error record with both lease fields unset can atomically become pending.
Any held lease (including an expired/incomplete lease) is rejected: the endpoint
does not steal leases or allow an old worker to write into a replacement run.
Pending, processing and ready documents return their current state without
dispatching new work. Missing KB/document is 404; missing blob/held lease is 409.

该接口要求父知识库 EDIT 权限，复用记录及源文件。只有 error 且两个租约字段均为空
的记录才能原子转为 pending；持有、过期或不完整租约均拒绝，接口不抢占旧 worker。
pending、处理中及 ready 状态幂等返回，不重新派发。知识库/文档不存在返回 404；
源文件丢失或租约未释放返回 409。

## Persistence and dispatch / 持久化与派发

SQL uses a conditional UPDATE on owner/KB/id/status/lease and snapshot timestamp;
Redis uses WATCH/MULTI. Concurrent retries have one winner. The transition clears
the prior error/chunk count. Publish follows persistence; a queue or notification
failure leaves pending for the existing sweeper, with no unsafe rollback.
Cancellation after commit likewise leaves pending. Deletion cannot be undone by
the conditional write. Third-party storage backends keep loading; their default
method fails closed with HTTP 503 until they implement the atomic contract.

SQL 使用条件 UPDATE，Redis 使用 WATCH/MULTI，并发只有一个请求完成转换。转换清除
旧错误和分块计数，持久化后派发；队列/通知失败或提交后取消仍保持 pending，交给
现有 sweeper，不回滚覆盖 worker。条件写不能复活已删除记录。第三方存储默认
不支持时返回 503，不用非原子读写冒充安全重试。

## Scope / 范围

Backend-only proposal: no automatic SQLite retry policy, UI, reindex of ready
documents, schema migration, or change to worker error handling. Source existence
is a preflight check, not a transaction spanning blob and metadata backends.
SQL SQLite and Redis contracts must be exercised; PostgreSQL/MySQL runtime
validation is separate from SQL statement portability checks.

仅后端提案：不改变自动重试策略、不做 UI、不重建 ready 文档、不迁移模式、不修改
worker 错误处理。源文件检查不是跨存储事务。SQLite 与 Redis 须实际测试，
PostgreSQL/MySQL 的语句兼容检查不等同于运行验证。
