# Upgrading sessions that use `explore`

AgentScope loads a saved `explore` session as `mode="ask"` with
`read_only=true`. The read-only setting limits what a tool may do.
The approval mode determines who can confirm a permitted operation.

**A guarded read can now prompt for confirmation.** For example, a tool
may classify an operation as read-only and still return a safety request
(`ASK` with `bypass_immune=True`) for a sensitive document. Previously,
`explore` denied that request. After migration, an interactive session
waits for a user to approve or reject it.

| Tool decision without a matching explicit rule | Legacy `explore` | Migrated interactive session | Migrated unattended session |
| --- | --- | --- | --- |
| Ordinary read-only operation | Allow | Allow | Allow |
| Read-only operation with a safety request | Deny | Ask the user | Deny |
| Tool explicitly refuses a read | Deny | Deny | Deny |
| Operation classified as a write | Deny | Deny | Deny |

Confirmation cannot override the read-only restriction or an explicit
denial. To keep a particular read prohibited, configure a matching
`DENY` rule. To deny every request that needs human approval, set
`interactive=false`. Scheduled runs already use this setting.
