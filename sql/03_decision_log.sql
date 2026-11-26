-- Audit trail: every decision the risk officer takes on an agent recommendation
create table if not exists ews.decision_log (
  id bigint generated always as identity primary key,
  decided_at timestamptz not null,
  approver text not null,
  rec_id text not null,
  contract_id text not null,
  recommended_action text not null,
  decision text not null check (decision in ('معتمد', 'مرفوض', 'معدّل')),
  final_action text,
  reason text,
  check (decision = 'معتمد' or coalesce(reason, '') <> '')
);
alter table ews.decision_log enable row level security;
