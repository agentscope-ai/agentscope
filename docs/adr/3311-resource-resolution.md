# By-ID resource resolution / 按 ID 解析资源

Status: proposed in a Draft PR; maintainer API and ownership approval pending.
状态：Draft PR 中的提案，尚待维护者确认接口和分工。

## Context / 背景

A read check requiring owner_id cannot discover an unknown owner. Existing
policies enumerate all shared references on every cross-owner lookup.
需要 owner_id 的读取检查无法发现未知所有者；现有跨用户读取每次枚举共享引用。

## Decision / 决定

Add a non-abstract resolve_accessible(viewer_id, kind, resource_id, storage)
hook returning authorized ResourceRef candidates in priority order. Its default
filters list_accessible, so existing policies and stale/duplicate ID fallback
keep working. Indexed policies can override it without enumerating all shares.
Owner-scoped storage reads remain authoritative. The service rejects refs for
another kind/ID and continues to hide shared team agents and mask API secrets.
List endpoints still use list_accessible; edit checks still require EDIT.

新增非抽象 resolve_accessible 方法，按优先级返回指定 ID 的已授权 ResourceRef。
默认过滤 list_accessible，兼容旧策略及失效/同 ID 候选回退；索引策略可直接查找。
记录仍按所有者读取；服务拒绝种类或 ID 不符的引用，仍隐藏共享团队代理并遮盖
API 凭据内容。列表仍使用 list_accessible，修改仍须 EDIT 权限。

## Boundaries / 边界

This does not create a global owner index, cache permissions, change toolkit
enumeration, or claim a production latency improvement. Those need separate
design decisions. No new required abstract method or storage backend change.
本提案不建立全局所有者索引、不缓存权限、不修改工具集枚举，也不宣称生产延迟
改善；这些须另行设计。不增加必须实现的抽象方法，不修改存储后端。
